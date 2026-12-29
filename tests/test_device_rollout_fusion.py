# Author: ksjung (tinker495)
"""Issue #206. A device step must record and act once, without copying a rollout.

The host EpochBuffer and independently scripted episodes specify the batch, the
behavior policy across updates and the episode accounting. CPU XLA and XSpace
check the memory and dispatch costs of the same code used by device simulators.
"""

import re
from contextlib import contextmanager
from copy import copy
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C import base_class
from jaxbl.A2C.a2c import A2C
from jaxbl.core.env_protocols import CompiledStep, PreparedEnvSpec, make_env_info
from jaxbl.core.epoch_buffer import DeviceEpochState, EpochBuffer
from jaxbl.core.rollout_stats import (
    DeviceEpisodeReports,
    EpisodeTracker,
    TrainingProgress,
)
from jaxbl.core.runtime_adapters import NoOpProgress
from jaxbl.PPO.ppo import PPO

W = 2


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


class Script:
    """Worker zero loses a life at step 2, worker one times out at the cutoff (3).

    Both ignore the next action, but only the timeout clears the frame history.
    Keep the original arrays around to catch donation of simulator inputs.
    """

    reset_count = 1

    def __init__(self, device, stacked, action_type):
        self.t = 0
        self.actions = []
        self.pending = False
        self.frame_stack = 4 if stacked else None
        self.stack_spans_resets = stacked
        shape = [2, 3, 4] if stacked else [3]
        self.env_info = make_env_info({"x": shape}, [2], action_type, worker_num=W)
        self.obs, self.results = [], []
        history = np.zeros((W, 4), np.uint8)
        for t in range(65):
            frame = np.array([t + 1, 100 + t], np.uint8)
            starts = np.array([t == 0, t in (0, 5)])
            history = np.roll(history, -1, axis=1)
            history[:, -1] = frame
            history[starts] = frame[starts, None]
            x = (
                np.tile(history[:, None, None, :], (1, 2, 3, 1))
                if stacked
                else (np.stack([frame, frame % 3, frame % 7], axis=1).astype(np.float32) / 10)
            )
            self.obs.append({"x": x})
            if t:
                reward = np.array([t != 4, 2 * (t != 5)], np.float32)
                done = np.array([t == 3, False])
                timeout = np.array([False, t == 4])
                self.results.append(
                    (reward, done, timeout, {"stack_start": starts} if stacked else {})
                )
        if device:
            self.obs, self.results = jax.device_put((self.obs, self.results), jax.devices("cpu")[0])

    def get_info(self):
        return self.env_info

    def prepare_envs(self, **kwargs):
        return PreparedEnvSpec(self, copy(self), self.env_info)

    def current_obs(self):
        return self.obs[self.t]

    def step(self, action):
        assert not self.pending
        self.pending = True
        self.actions.append(action)

    def get_result(self):
        assert self.pending
        self.pending = False
        self.t += 1
        return self.current_obs(), *self.results[self.t - 1]

    def reset(self, **kwargs):
        self.t = 0
        return self.current_obs(), {}

    def close(self):
        pass


def model(space, size, action_type, options):
    def features(obs):
        return obs["x"].reshape(len(obs["x"]), -1).mean(-1, keepdims=True)

    def actor(params, key, obs):
        out = features(obs) * params
        return (out, jnp.zeros_like(out)) if action_type == "continuous" else out

    actor.encode = lambda params, key, obs: obs

    def critic(params, actor_params, key, obs):
        return features(obs) * params

    def build(key, print_model):
        return actor, critic, jnp.array([0.25, -0.25]), jnp.array([0.5])

    return build


def make_agent(device, *, steps=4, stacked=False, action_type="discrete", rms=False, cls=PPO):
    with pytest.MonkeyPatch.context() as patch:
        if device:
            # Select device memory at initialization so the initial parameter
            # placement matches that of every update. No GPU is required.
            patch.setattr(
                base_class, "select_replay_device", lambda *a, **kw: jax.devices("cpu")[0]
            )

            def device_buffer(*args, memory_backend, memory_device, **kwargs):
                buffer = EpochBuffer(*args, **kwargs)
                buffer.memory_backend, buffer._device = memory_backend, memory_device
                return buffer

            patch.setattr(base_class, "EpochBuffer", device_buffer)
        return cls(
            Script(device, stacked, action_type),
            model,
            num_workers=W,
            memory_backend="auto" if device else "cpu",
            batch_size=steps,
            obs_rms_norm=rms,
            optimizer_factory=make_optimizer_factory("adam"),
            **({"minibatch_size": W * steps, "epoch_num": 1} if cls is PPO else {}),
        )


def run(agent, steps):
    progress = TrainingProgress()
    agent.run_training_loop(
        SimpleNamespace(
            pbar=NoOpProgress(0, W * steps, W),
            logger_run=SimpleNamespace(log_metric=lambda *_: None),
            log_interval=1000,
            progress=progress,
            eval_freq=None,
        )
    )
    return progress.env_steps, progress.update_steps


@contextmanager
def no_compiles():
    compiled = []

    def monitor(event, duration, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            compiled.append(metadata["fun_name"])

    jax.monitoring.register_event_duration_secs_listener(monitor)
    try:
        yield
    finally:
        jax.monitoring.unregister_event_duration_listener(monitor)
    assert not compiled


# Full-copy regressions can pass numerical tests. Check optimized HLO against the same
# computation without donation, including the record-only boundary.
@pytest.mark.parametrize("boundary", [False, True])
def test_only_private_epoch_aliases_without_full_copies(boundary):
    agent = make_agent(True, steps=24, stacked=True)
    episodes, count = agent._device_episode_state()
    policy = agent.actor_params, agent._action_key, agent._obs_stats, agent._acting_critic_params
    epoch, row, (action, key) = agent._begin_epoch(agent.env.current_obs(), episodes[3], policy)
    agent.env.step(action)
    obs, rewards, done, timeout, info = agent.env.get_result()
    step = CompiledStep(obs, rewards, done, timeout, None, info["stack_start"])
    policy = agent.actor_params, key, agent._obs_stats, agent._acting_critic_params
    args = epoch, agent, row, episodes, count, step, None if boundary else policy
    advance = base_class._device_rollout_advance
    plain = jax.jit(advance.__wrapped__, static_argnums=1)
    assert "values" in epoch.batch
    leaves = jax.tree.leaves(epoch)
    shapes = {",".join(map(str, leaf.shape)) for leaf in jax.tree.leaves(epoch.batch)}

    def full_copies(program):
        hlo = program.as_text()
        assert " dynamic-update-slice(" in hlo
        return [
            shape for shape in re.findall(r"\[([\d,]+)\]\{[^}]*\} copy\(", hlo) if shape in shapes
        ]

    compiled = advance.lower(*args).compile()
    assert compiled.memory_analysis().alias_size_in_bytes == sum(x.nbytes for x in leaves)
    assert not full_copies(compiled)
    control = plain.lower(*args).compile()
    assert control.memory_analysis().alias_size_in_bytes == 0
    assert len(full_copies(control)) == len(leaves) - 1  # Only the scalar index is recomputed.
    before = [x.unsafe_buffer_pointer() for x in leaves]
    updated, *_, sample = advance(*args)
    assert [x.unsafe_buffer_pointer() for x in jax.tree.leaves(updated)] == before
    assert all(not x.is_deleted() for x in jax.tree.leaves((step, episodes, policy)))
    assert (sample is None) == boundary


# Count actual executable dispatches, including eager operations. Stop the trace window at
# the report flush to exclude logging and training, which have their own compiled stages.
def test_24_steps_dispatch_25_times_without_host_reads(monkeypatch, tmp_path):
    agent = make_agent(True, steps=24)
    with jax.transfer_guard("disallow"):
        run(agent, 24)
    flush = DeviceEpisodeReports.flush

    def mark_flush(*args, **kwargs):
        with jax.profiler.TraceAnnotation("begin_logging"):
            return flush(*args, **kwargs)

    monkeypatch.setattr(DeviceEpisodeReports, "flush", mark_flush)
    with no_compiles(), jax.transfer_guard("disallow"), jax.profiler.trace(tmp_path):
        run(agent, 24)
    [path] = tmp_path.rglob("*.xplane.pb")
    events = [
        event
        for plane in jax.profiler.ProfileData.from_file(str(path)).planes
        for line in plane.lines
        for event in line.events
    ]
    [end] = [e.start_ns for e in events if e.name == "begin_logging"]
    calls = [e.name for e in events if e.start_ns < end]
    assert calls.count("CommonPjRtLoadedExecutable::ExecutePrepare") == 25
    assert "np.asarray(jax.Array)" not in calls
    assert not any("_stack_rollout" in name for name in calls)


def capture_batches(agent):
    batches = []
    train = agent.train_step

    def update(steps, logger_run, log_interval, batch=None):
        batch = agent.buffer.get_series() if batch is None else batch
        batches.append(batch)
        return train(steps, logger_run, log_interval, batch=batch)

    agent.train_step = update
    return batches


def snapshot(agent, batches):
    return jax.device_get(
        (
            batches,
            agent.env.actions,
            agent._action_key,
            agent._train_key,
            agent.actor_params,
            agent.critic_params,
            agent._optimizer_states,
            agent._obs_rms_state,
            agent._last_episodes[2],
            list(agent.lossque),
        )
    )


def assert_same(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


# Author: Codex. A plain actor makes no guarantee that acting can evaluate its critic.
def test_plain_actor_leaves_values_to_learner():
    agent = make_agent(True)
    del agent.actor.encode
    batches = capture_batches(agent)
    assert run(agent, 4) == (7, 1)  # Worker zero resets on step four.
    assert "values" not in batches[0]


# Author: Codex. Reject extra keys and partial writes even when XLA accepts a smaller slice.
@pytest.mark.parametrize("extra", [True, False])
def test_device_epoch_validates_observations_at_trace_time(extra):
    buffer = EpochBuffer(4, {"x": [3]}, worker_size=W)
    obs = {"x": np.zeros((W, 3), np.float32)}
    invalid = {**obs, "other": obs["x"]} if extra else {"x": obs["x"][:, :2]}
    message = "Observation keys" if extra else "Expected observation 'x' with shape"
    policy = {"actions": np.zeros(W, np.int32)}

    def start(x):
        return DeviceEpochState.start(buffer, x, None, policy)

    with pytest.raises(ValueError, match=message):
        jax.eval_shape(start, invalid)
    epoch = jax.eval_shape(start, obs)
    rewards = np.zeros(W, np.float32)
    flags = np.zeros(W, np.uint8)
    with pytest.raises(ValueError, match=message):
        jax.eval_shape(
            lambda e, x: e.advance(buffer, policy, rewards, flags, x, None), epoch, invalid
        )


# Each update changes the parameters (and optionally the observation statistics).
# Every subsequent action, including the leftover, must use the updated snapshot.
@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize(
    "action_type,stacked,cls",
    [
        ("discrete", False, PPO),
        ("continuous", False, PPO),
        ("discrete", True, A2C),
    ],
)
def test_matches_host_through_updates_and_leftover(monkeypatch, rms, action_type, stacked, cls):
    results = []
    record = EpisodeTracker.record
    for device in (False, True):
        reports = []

        def log(tracker, steps, **kwargs):
            reports.append((steps, kwargs))
            record(tracker, steps, **kwargs)

        monkeypatch.setattr(EpisodeTracker, "record", log)
        agent = make_agent(device, rms=rms, stacked=stacked, action_type=action_type, cls=cls)
        batches = capture_batches(agent)
        with jax.transfer_guard("disallow"):
            assert run(agent, 9) == (16, 2)
            assert reports == [
                (4, dict(episode_reward=3, episode_length=3, timeout=0)),
                (6, dict(episode_reward=8, episode_length=4, timeout=1)),
            ]
            with no_compiles():
                assert run(agent, 5) == (10, 1)
        assert len(agent.env.actions) == 14 and len(batches) == 3
        assert not agent.env.pending
        assert all(("values" in b) == (not rms) for b in batches)
        assert all(("old_policy" in b) == (cls is PPO) for b in batches)
        if stacked:
            assert batches[0]["obs_series"]["x"].shape == (W, 8, 2, 3, 1)
            # The cutoff is after a life reset but before the other worker's game reset.
            assert_same(
                jax.device_get(batches[1]["episode_starts"])[:, :2],
                np.array([[False, False], [False, True]]),
            )
        results.append(snapshot(agent, batches))
    assert_same(results[1], results[0])


# EpochBuffer takes the reward dtype from the simulator, which is first available
# after sampling. Reserving space must preserve that dtype and all previous rows.
@pytest.mark.parametrize("dtype", [np.float16, np.int32])
def test_first_result_sets_reward_dtype(dtype):
    agent = make_agent(True)
    agent.env.results = [(r.astype(dtype), *rest) for r, *rest in agent.env.results]
    batches = capture_batches(agent)
    with jax.transfer_guard("disallow"):
        run(agent, 4)
        with no_compiles():
            run(agent, 4)
    rewards = jax.device_get([b["rewards"] for b in batches])
    assert all(row.dtype == dtype for row in rewards)
    np.testing.assert_array_equal(rewards[0], [[1, 1, 1, 0], [2, 2, 2, 2]])
    np.testing.assert_array_equal(rewards[1], [[1, 1, 1, 1], [0, 2, 2, 2]])


# Interrupt after get_result, with the next step in flight, or at the learner boundary.
# A fresh learn must discard partial rows but keep every completed simulator step,
# including its pending NEXT_STEP reset and the stack that the adapter still owns.
@pytest.mark.parametrize("interrupt_at", ["received", "in_flight", "update"])
def test_interrupted_learn_resumes_like_host(monkeypatch, interrupt_at):
    device = make_agent(True, stacked=True)
    host = make_agent(False, stacked=True)
    consumed = 4 if interrupt_at == "update" else 3

    with monkeypatch.context() as patch:
        if interrupt_at == "received":

            def stop(env, *args, **kwargs):
                if env is device.env and env.t == consumed:
                    raise KeyboardInterrupt

            patch.setattr(base_class, "log_environment_metrics", stop)
        elif interrupt_at == "in_flight":
            add = DeviceEpisodeReports.add

            def stop(reports, step, completed):
                if step == (consumed - 2) * W:
                    raise KeyboardInterrupt
                add(reports, step, completed)

            patch.setattr(DeviceEpisodeReports, "add", stop)
        else:

            def stop(*args, **kwargs):
                raise KeyboardInterrupt

            patch.setattr(device, "train_step", stop)
            patch.setattr(host, "train_step", stop)

        with pytest.raises(KeyboardInterrupt), jax.transfer_guard("disallow"):
            device.learn(16, eval_num=0)
        if interrupt_at == "update":
            with pytest.raises(KeyboardInterrupt):
                host.learn(16, eval_num=0)
        else:
            run(host, consumed)

    results = []
    for agent in (host, device):
        assert agent.env.t == consumed and not agent.env.pending
        batches = capture_batches(agent)
        monkeypatch.setattr(agent, "save_params", lambda _: None)
        with jax.transfer_guard("disallow"):
            agent.learn(16, eval_num=0)
        assert len(batches) == 2
        flags = jax.device_get(batches[0]["flags"])
        assert not flags[consumed - 3, 0] & 4
        results.append(snapshot(agent, batches))
    assert_same(results[1], results[0])
