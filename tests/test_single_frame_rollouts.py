"""Single-frame rollouts for #216.

Author: ksjung (tinker495)
The storage format must preserve what the actor saw, including reset padding and
the final bootstrap. References below come from independent deques, actual simulator
observations and the byte count of raw uint8 pixels.
"""

import threading
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env_builder.env_builder import EnvPoolVectorizedEnv, get_env_builder
from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C.a2c import A2C
from jaxbl.A2C.base_class import _device_rollout_step
from jaxbl.A2C.impala import IMPALA
from jaxbl.core.env_protocols import CompiledStep, PreparedEnvSpec, make_env_info
from jaxbl.core.epoch_buffer import EpochBuffer, _stack_series, decode_transition_flags
from jaxbl.core.rollout_frames import rollout_spec
from jaxbl.core.rollout_stats import HostEpisodes, TrainingProgress
from jaxbl.core.sebulba import Actor, VectorStep
from jaxbl.core.timeseries import LeafView, extract_windows, rollout_minibatches
from jaxbl.IMPALA.rollouts import RolloutQueue
from jaxbl.PPO.impala_ppo import IMPALA_PPO
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.impala_spo import IMPALA_SPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.impala_tppo import IMPALA_TPPO
from jaxbl.TPPO.tppo import TPPO


@contextmanager
def no_late_compiles():
    compiled = []

    def on_compile(event, seconds, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            compiled.append(metadata["fun_name"])

    jax.monitoring.register_event_duration_secs_listener(on_compile)
    try:
        yield
    finally:
        jax.monitoring.unregister_event_duration_listener(on_compile)
    assert not compiled


def model(space, action_size, action_type, options):
    def features(obs):
        x = next(iter(obs.values()))
        assert x.dtype == jnp.float32
        x = x.astype(options["compute_dtype"])
        return x.reshape(len(x), -1).mean(-1, keepdims=True).astype(jnp.float32)

    def build(key, print_model):
        def actor(params, key, obs):
            return features(obs) * params

        def critic(params, actor_params, key, obs):
            return features(obs) * params

        return actor, critic, jnp.linspace(-0.1, 0.1, action_size[0]), jnp.ones(1)

    return build


def options(steps, dtype=jnp.float32):
    return dict(
        batch_size=steps,
        optimizer_factory=make_optimizer_factory("adam"),
        policy_kwargs={"compute_dtype": dtype},
    )


class Script:
    """Worker 0 resets immediately. Worker 1 resets on a separate, ignored step."""

    frame_stack = {"image": 4}
    space = {"image": [2, 3, 12], "rgb": [2, 3, 3], "state": [1]}
    reset_count = 1
    env_info = None

    def __init__(self):
        self.t = 0
        self.done = np.zeros((16, 2), bool)
        self.done[[0, 1, 3, 10], 0] = True
        self.done[[1, 3, 5, 10], 1] = True
        self.starts = np.zeros((17, 2), bool)
        self.starts[0] = True
        self.starts[1:, 0] = self.done[:, 0]
        self.starts[2:, 1] = self.done[:-1, 1]
        frames = np.random.default_rng(4).integers(256, size=(17, 2, 2, 3, 3), dtype=np.uint8)
        images = []
        histories = [deque(maxlen=4), deque(maxlen=4)]
        for t, step in enumerate(frames):
            for w, frame in enumerate(step):
                histories[w].extend([frame] * (4 if self.starts[t, w] else 1))
            images.append(np.stack([np.concatenate(list(row), axis=-1) for row in histories]))
        self.data = dict(
            image=np.stack(images), rgb=frames, state=frames[:, :, 0, 0, :1].astype(np.float32)
        )

    def prepare_envs(self, **kwargs):
        return PreparedEnvSpec(self, Script(), self.get_info())

    def prepare_actor_env(self, **kwargs):
        return self

    def get_info(self):
        return make_env_info(self.space, [2], "discrete", worker_num=2)

    def current_obs(self):
        return {k: v[self.t] for k, v in self.data.items()}

    def step(self, actions):
        self.t += 1

    def get_result(self):
        a, b = self.done[self.t - 1]
        return (
            self.current_obs(),
            np.ones(2, np.float32),
            np.array([a, False]),
            np.array([False, b]),
            {},
        )

    def autoreset_mask(self, terminated, truncated, infos):
        return truncated

    def reset(self, **kwargs):
        self.t = 0
        return self.current_obs(), {}

    def close(self):
        pass

    def supports_compiled_steps(self, platform):
        return True

    def begin_compiled_steps(self, device):
        return jax.device_put((np.int32(self.t), self.current_obs()), device)

    def compiled_step(self, t, actions):
        obs = {k: jnp.asarray(v)[t + 1] for k, v in self.data.items()}
        ended = jnp.asarray(self.done)[t]
        timeout = ended & jnp.array([False, True])
        return t + 1, CompiledStep(obs, jnp.ones(2), ended & ~timeout, timeout, timeout)

    def end_compiled_steps(self, state, obs):
        self.t = int(jax.device_get(state))


class Bar(list):
    def set_description(self, description):
        pass


def run(agent, count, *, interrupted=None):
    batches = [] if interrupted is None else interrupted
    train = agent.train_step

    def capture(steps, logger_run, log_interval, batch=None):
        if batch is None:
            batch = agent.buffer.get_series()
        batches.append(batch)
        if interrupted is not None:
            raise KeyboardInterrupt
        return train(steps, batch=batch)

    agent.train_step = capture
    try:
        agent.run_training_loop(
            SimpleNamespace(
                pbar=Bar(range(0, agent.worker_size * agent.batch_size * count, agent.worker_size)),
                progress=TrainingProgress(),
                logger_run=SimpleNamespace(log_metric=lambda *_: None),
                log_interval=10**8,
                eval_freq=None,
            )
        )
    finally:
        agent.train_step = train
    return jax.device_get(batches)


def unpack(batch, spec):
    mask = batch["episode_starts"]
    return extract_windows(batch["obs_series"], spec, range(mask.shape[1]), episode_starts=mask)


# Check the full stack at every slot against the independent shifting deques. The interruption
# leaves a fresh SAME_STEP observation and a NEXT_STEP terminal stack at the same boundary.
@pytest.mark.parametrize("backend", ["cpu", "auto"])
@pytest.mark.parametrize("cls", [A2C, PPO, SPO, TPPO])
def test_mixed_stacks_resume_and_normalize(backend, cls):
    env = Script()
    extra = {} if cls is A2C else dict(minibatch_size=4, epoch_num=1)
    agent = cls(
        env,
        model,
        num_workers=2,
        memory_backend=backend,
        obs_rms_norm=True,
        **options(4, jnp.bfloat16),
        **extra
    )
    assert agent._series_spec["image"] == LeafView(4, 1)
    assert agent._series_spec["rgb"] == agent._series_spec["state"] == LeafView(1, 1)
    with jax.transfer_guard("disallow"):
        interrupted = []
        with pytest.raises(KeyboardInterrupt):
            run(agent, 2, interrupted=interrupted)
        batches = jax.device_get(interrupted) + run(agent, 3)
    assert env.t == 16
    for t, batch in zip((0, 4, 8, 12), batches, strict=True):
        assert batch["obs_series"]["image"].shape == (2, 8, 2, 3, 3)
        np.testing.assert_array_equal(batch["episode_starts"], env.starts[t : t + 5].T)
        restored = unpack(batch, agent._series_spec)
        for k, states in env.data.items():
            np.testing.assert_array_equal(restored[k], states[t : t + 5].swapaxes(0, 1))
    # Compare the same updates to a learner fed an independent series of full stacks.
    plain = Script()
    plain.frame_stack = {}
    reference = cls(
        plain,
        model,
        num_workers=2,
        memory_backend="cpu",
        obs_rms_norm=True,
        **options(4, jnp.bfloat16),
        **extra
    )
    for t, batch in zip((4, 8, 12), batches[1:], strict=True):
        full = {k: v[t : t + 5].swapaxes(0, 1) for k, v in env.data.items()}
        data = {k: v for k, v in batch.items() if k not in ("episode_starts", "obs_series")}
        reference.train_step(t, batch=dict(data, obs_series=full))

    def learned(a):
        return a.actor_params, a.critic_params, a._optimizer_states, a._obs_rms_state

    jax.tree.map(np.testing.assert_array_equal, learned(agent), learned(reference))
    valid = np.ones((16, 2), bool)
    valid[1:, 1] = ~env.done[:-1, 1]
    valid[:4] = False
    means, _, count = jax.device_get(agent._obs_rms_state)
    assert count == valid.sum()
    for k, states in env.data.items():
        np.testing.assert_allclose(means[k], states[:-1][valid].mean(axis=0), rtol=1e-6)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(agent.actor_params)))


# Check shuffled multi-worker batches against the actual simulator inputs. A
# minibatch can cross workers, start in the middle of history and contain resets.
def test_indexed_minibatches_match_full_stacks():
    env = Script()
    spec = rollout_spec(env.space, env.frame_stack)
    series = {k: v[4:13].swapaxes(0, 1) for k, v in env.data.items()}
    # Worker 1 reset at step 3, so its history already contains padding.
    history = np.split(env.data["image"][4], 4, axis=-1)[:-1]
    series["image"] = np.concatenate((np.stack(history, axis=1), series["rgb"]), axis=1)
    indices = np.random.default_rng(42).permutation(16).astype(np.int32).reshape(4, 4)

    @jax.jit
    def gather(series, starts, indices):
        shuffle, read = rollout_minibatches(None, series, spec, starts)
        return jax.lax.map(read, shuffle(indices))

    args = jax.device_put((series, env.starts[4:13].T, indices))
    with jax.transfer_guard("disallow"):
        gathered = gather(*args)
        with no_late_compiles():
            gather(*args)
    workers, steps = np.divmod(indices, 8)
    for key, original in env.data.items():
        np.testing.assert_array_equal(gathered[key], original[steps + 4, workers])


# The host and device step loops must distinguish the ignored action after
# life loss (history slides) from the ignored action after game over (history pads).
def test_device_and_host_stack_starts_agree_after_life_loss():
    state = (np.zeros(2, np.float32), np.zeros(2, np.int32), np.zeros(2, bool), np.ones(2, bool))
    device, count = jax.device_put((state, np.int32(0)))
    host = HostEpisodes(lambda *args, **kwargs: None, state)
    for t, expected in enumerate(([False, False], [False, True], [False, False])):
        done = np.full(2, t == 0)
        args = (np.ones(2, np.float32), done, np.zeros(2, bool), done, np.array(expected))
        active = host.step(t, *args)
        with jax.transfer_guard("disallow"):
            device, count, _, flags, _ = _device_rollout_step(device, count, *jax.device_put(args))
        np.testing.assert_array_equal(active, np.full(2, t != 1))
        np.testing.assert_array_equal(decode_transition_flags(jax.device_get(flags))[2], active)
        np.testing.assert_array_equal(host.state[3], expected)
        np.testing.assert_array_equal(jax.device_get(device[3]), expected)


# At T=32 and F=4, both the stored host steps and the compiled device stack must
# contain 3 history frames, 32 acting frames and 1 cutoff. No per-step views may pin full stacks.
def test_storage_payload_and_history_ownership():
    space = {"pixels": (84, 84, 4)}
    spec = rollout_spec(space, {"pixels": 4})
    assert rollout_spec(space)["pixels"] == LeafView(1, 1)
    assert rollout_spec({"rgb": (2, 3, 3)}, {"rgb": 1})["rgb"] == LeafView(1, 1)
    buffer = EpochBuffer(32, space, series_spec=spec)
    frames = np.arange(36, dtype=np.uint8)
    for t in range(33):
        obs = {"pixels": np.broadcast_to(frames[t : t + 4], (1, 84, 84, 4)).copy()}
        if t == 32:
            buffer.finish(obs, episode_start=np.array([False]))
        else:
            buffer.add(
                obs,
                np.zeros((1, 1)),
                np.ones(1),
                flags=np.array([4]),
                episode_start=np.array([False]),
            )
        obs["pixels"][:] = 255
    assert all(step["obses"]["pixels"].shape == (1, 84, 84, 1) for step in buffer._transitions)
    assert all("episode_starts" not in step for step in buffer._transitions)
    args = buffer._transitions, buffer._final_obs, buffer._history, buffer._final_start
    device = jax.device_put(args, jax.devices("cpu")[0])
    with jax.transfer_guard("disallow"):
        compiled = _stack_series(*device)
    for batch in (buffer.get_series(), jax.device_get(compiled)):
        pixels = batch["obs_series"]["pixels"]
        np.testing.assert_array_equal(
            pixels, np.broadcast_to(frames[None, :, None, None, None], (1, 36, 84, 84, 1))
        )
        assert pixels.nbytes == 36 * 84**2
        assert batch["episode_starts"].nbytes == 33
        assert 1 - pixels.nbytes / (2 * 32 * 4 * 84**2) == 0.859375
        assert 1 - pixels.nbytes / (33 * 4 * 84**2) == pytest.approx(8 / 11)


# The queue drops reset-only steps, so each reference row indexes a different
# sequence of real actions. A timeout on the last action still has its terminal cutoff.
@pytest.mark.parametrize("cls", [IMPALA, IMPALA_PPO, IMPALA_SPO, IMPALA_TPPO])
def test_impala_worker_histories_and_updates(cls):
    env = Script()
    agent = cls(env, model, num_workers=2, sample_size=1, **options(4, jnp.bfloat16))
    plain = Script()
    plain.frame_stack = {}
    reference = cls(plain, model, num_workers=2, sample_size=1, **options(4, jnp.bfloat16))
    if cls is not IMPALA:
        agent.minibatch_size = reference.minibatch_size = 2
    queue = RolloutQueue(4, 2, 0, 1, env.space, (1,), 0, agent._series_spec)
    assert queue._open.obs_series["image"].shape == (2, 8, 2, 3, 3)
    stopping = threading.Event()
    slots = [[], []]
    rows = 0
    for t in range(16):
        obs = env.current_obs()
        active = np.array([True, not t or not env.done[t - 1, 1]])
        env.step(None)
        nxt, rewards, term, trunc, _ = env.get_result()
        queue.add(
            VectorStep(
                obs,
                np.zeros((2, 1)),
                np.zeros((2, 1)),
                rewards,
                nxt,
                term,
                trunc,
                active,
                env.starts[t],
                env.starts[t + 1],
            ),
            stopping,
        )
        for w in np.flatnonzero(active):
            slots[w].append(t)
            if len(slots[w]) != 4:
                continue
            indexes = slots[w] + [t + 1]
            slots[w] = []
            batch = queue.sample(lambda: pytest.fail("missing row"))
            np.testing.assert_array_equal(batch.episode_starts[0], env.starts[indexes, w])
            states = extract_windows(
                batch.obs_series, agent._series_spec, range(5), episode_starts=batch.episode_starts
            )
            for k, expected in env.data.items():
                np.testing.assert_array_equal(states[k][0], expected[indexes, w])
            # The reference optimizer shuffles full stacks from the original
            # simulator. Indexed minibatches must give identical updates.
            full = {k: v[indexes, w][None] for k, v in env.data.items()}
            with jax.transfer_guard("disallow"):
                losses = agent.train_step(batch)
                expected_losses = reference.train_step(
                    batch._replace(obs_series=full, episode_starts=None)
                )
            jax.tree.map(np.testing.assert_array_equal, losses, expected_losses)
            assert all(np.isfinite(v) for v in jax.device_get(losses).values())
            rows += 1
    assert rows == 7
    for name in ("actor_params", "critic_params", "actor_opt_state", "critic_opt_state"):
        jax.tree.map(np.testing.assert_array_equal, getattr(agent, name), getattr(reference, name))


# Replay the recorded actions in a second host simulator with the same seed.
# Real EnvPool keeps frame history on life loss and pads only on game reset.
@pytest.mark.parametrize("backend", ["cpu", "auto"])
def test_envpool_breakout_matches_simulator_without_late_compiles(backend):
    pytest.importorskip("envpool")
    env, twin, evaluation = (EnvPoolVectorizedEnv("Breakout-v5", 2, seed=s) for s in (3, 3, 4))
    try:
        builder = SimpleNamespace(
            prepare_envs=lambda **_: PreparedEnvSpec(env, evaluation, env.get_info())
        )
        agent = A2C(builder, model, num_workers=2, memory_backend=backend, **options(32))
        with jax.transfer_guard("disallow"):
            batches = run(agent, 1)
            with no_late_compiles():
                batches.extend(run(agent, 9))
        pending = np.zeros(2, bool)
        starts = np.ones(2, bool)
        life = game = False
        for batch in batches:
            assert batch["obs_series"]["unified_obs"].shape == (2, 36, 84, 84, 1)
            states = np.asarray(unpack(batch, agent._series_spec)["unified_obs"])
            valid = decode_transition_flags(batch["flags"])[2]
            for t in range(33):
                np.testing.assert_array_equal(states[:, t], twin.current_obs()["unified_obs"])
                np.testing.assert_array_equal(batch["episode_starts"][:, t], starts)
                if t == 32:
                    break
                np.testing.assert_array_equal(valid[:, t], ~pending)
                twin.step(batch["actions"][:, t])
                _, _, term, trunc, info = twin.get_result()
                life |= bool(np.any(term & (info["lives"] > 0)))
                game |= bool(np.any(term & (info["lives"] == 0)))
                starts, pending = pending & (info["elapsed_step"] == 0), (term | trunc) & ~pending
        assert life and game
    finally:
        for e in (env, twin, evaluation):
            e.close()


# Use the actual Gymnasium FrameStack and the asynchronous actor, independently
# retaining the active stacks seen before the queue copies its single frames.
def test_gym_breakout_impala_rollout():
    pytest.importorskip("ale_py")
    pytest.importorskip("cv2")
    builder, _ = get_env_builder("BreakoutNoFrameskip-v4")
    agent = IMPALA(builder, model, **options(32))
    env = agent.env
    try:
        queue = RolloutQueue(32, 1, 0, 1, agent.observation_space, (1,), 0, agent._series_spec)
        reference = []

        def store(step):
            if step.active[0]:
                reference.append(
                    (step.obs["unified_obs"][0].copy(), step.next_obs["unified_obs"][0].copy())
                )
            queue.add(step, actor.stopping)

        actor = Actor(env, agent._make_policy(), store, TrainingProgress())
        actor.publish(agent.actor_params)
        with actor.running():
            batches = [queue.sample(actor.raise_if_failed) for _ in range(3)]
        assert any(b.terminateds.any() for b in batches)
        for i, batch in enumerate(batches):
            assert batch.obs_series["unified_obs"].shape == (1, 36, 84, 84, 1)
            states = extract_windows(
                batch.obs_series, agent._series_spec, range(33), episode_starts=batch.episode_starts
            )
            steps = reference[i * 32 : (i + 1) * 32]
            np.testing.assert_array_equal(
                states["unified_obs"][0], [s for s, _ in steps] + [steps[-1][1]]
            )
        with jax.transfer_guard("disallow"):
            agent.train_step(batches[0])
            with no_late_compiles():
                for batch in batches[1:]:
                    agent.train_step(batch)
    finally:
        env.close()


# With asynchronous acting, the simulator can be several steps ahead of a failed
# update. A new learn call must start there, with its actual masks and history.
def test_impala_resume_after_interruption():
    env = Script()
    agent = IMPALA(env, model, num_workers=2, sample_size=2, **options(1))
    captured = []

    def interrupt(batch):
        captured.append(batch)
        raise KeyboardInterrupt

    agent.train_step = interrupt
    for _ in range(2):
        start = env.t
        with pytest.raises(KeyboardInterrupt):
            agent._learn(Bar([0]), 10, None)
        batch = captured.pop()
        second_resetting = start > 0 and env.done[start - 1, 1]
        slots = [(start, 0), (start + 1, 0) if second_resetting else (start, 1)]
        states = extract_windows(
            batch.obs_series, agent._series_spec, range(2), episode_starts=batch.episode_starts
        )
        for row, (t, w) in enumerate(slots):
            np.testing.assert_array_equal(batch.episode_starts[row], env.starts[t : t + 2, w])
            np.testing.assert_array_equal(states["image"][row], env.data["image"][t : t + 2, w])


# The default Atari encoder has three convolutions. Two separate masked gathers
# can defeat compiler sharing even when both heads evaluate exactly the same states.
def test_impala_encodes_the_reconstructed_stacks_once():
    from model_builder.flax.ac.ac_builder import model_builder_maker

    env = Script()
    env.frame_stack = {"unified_image": 4}
    env.space = {"unified_image": [84, 84, 4]}
    agent = IMPALA_PPO(
        env,
        model_builder_maker,
        num_workers=2,
        sample_size=2,
        batch_size=32,
        optimizer_factory=make_optimizer_factory("adam"),
    )
    series = {"unified_image": jax.ShapeDtypeStruct((2, 36, 84, 84, 1), jnp.uint8)}
    column = jax.ShapeDtypeStruct((2, 32, 1), jnp.float32)
    starts = jax.ShapeDtypeStruct((2, 33), jnp.bool_)
    with jax.transfer_guard("disallow"):
        program = jax.jit(agent.preprocess).lower(
            agent.actor_params,
            agent.critic_params,
            agent._train_key,
            series,
            column,
            column,
            column,
            column,
            column,
            starts,
        )
        hlo = program.compile().as_text()
    convolutions = [line for line in hlo.splitlines() if " convolution(" in line]
    assert len(convolutions) == 3
    assert all("f32[66," in line for line in convolutions)
