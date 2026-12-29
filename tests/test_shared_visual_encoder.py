# Author: ksjung (tinker495)
"""One pass of the shared CNN per minibatch, and acting values that the update reuses (issue #206).

Why: the policy and value losses each sent their own backward pass through the CNN that both heads
read, and the learner evaluated every observation again that the policy had just encoded.
What: the learner differentiates one pass of the encoder, and without observation normalization the
critic reads the features of acting, so an update evaluates only the final bootstrap state.
Expected values come from separately differentiated losses, from the critic at the stacks that the
scripted simulator really showed, and from counting: the encoder has 3 convolutions, whose gradient
takes 3 more for the kernels and 2 for the inputs (the pixels need none), 8 in total.
"""

from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C import base_class
from jaxbl.A2C.a2c import A2C
from jaxbl.A2C.impala import IMPALA
from jaxbl.A2C.surrogate_base import SurrogatePolicyGradient
from jaxbl.core.env_protocols import CompiledStep, PreparedEnvSpec, make_env_info
from jaxbl.core.epoch_buffer import EpochBuffer, encode_transition_flags
from jaxbl.core.rollout_stats import TrainingProgress
from jaxbl.math.param_updates import actor_critic_grads
from jaxbl.PPO.impala_ppo import IMPALA_PPO
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.impala_spo import IMPALA_SPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.impala_tppo import IMPALA_TPPO
from jaxbl.TPPO.tppo import TPPO
from model_builder.flax.ac import ac_builder as flax_builder
from model_builder.model_config import MLPConfig

FORWARD, BACKWARD = 3, 5
WEIGHT = 0.25
WORKERS, STEPS = 2, 4
# The smallest image that the three convolutions accept.
IMAGE = (36, 36, 4)

on_both_backends = pytest.mark.parametrize("lib", ["flax", "haiku"])


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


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


def builder(lib):
    if lib == "flax":
        return flax_builder.model_builder_maker
    pytest.importorskip("haiku")
    from model_builder.haiku.ac import ac_builder

    return ac_builder.model_builder_maker


def build_model(lib, action_type):
    build = builder(lib)(MIXED, [2], action_type, {})
    params = jax.jit(lambda key: build(key)[2:])(jax.random.key(0))
    return *build(), *params


def convolutions(program):
    return program.as_text().count(" convolution(")


def without_encoder(actor):
    """The same actor for a learner that does not know that it has an encoder."""
    return lambda params, key, obs: actor(params, key, obs)


def assert_close(actual, expected, atol=1e-6):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    jax.tree.map(
        lambda a, e: np.testing.assert_allclose(a, e, rtol=1e-5, atol=atol, equal_nan=False),
        jax.device_get(actual),
        jax.device_get(expected),
    )


def assert_identical(actual, expected):
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


# --- Environment --------------------------------------------------------------------------------


class Script:
    """Two workers with four-frame stacks, scripted for every loop of the learner.

    Both workers reset on a separate, ignored step. After a lost life the stack keeps the old
    frames, after a game over it repeats the first new one. With rollouts of four steps, the cutoff
    falls on an ordinary step, on the last observation of an episode, on the first one after a game
    over, and on the first one after a lost life.
    """

    frame_stack = 4
    stack_spans_resets = True
    reset_count = 1
    env_info = None
    life_losses = {(2, 0), (6, 1), (11, 0)}
    game_overs = {(3, 1), (6, 0), (10, 1)}

    def __init__(self, loop="host"):
        self.t = 0
        self.loop = loop
        self.done = np.zeros((40, WORKERS), bool)
        self.starts = np.zeros((41, WORKERS), bool)
        self.starts[0] = True
        for t, worker in self.life_losses | self.game_overs:
            self.done[t, worker] = True
            self.starts[t + 2, worker] = (t, worker) in self.game_overs
        # A reset-only step pays nothing.
        self.rewards = np.tile(np.arange(1, WORKERS + 1, dtype=np.float32), (40, 1))
        self.rewards[1:][self.done[:-1]] = 0
        rng = np.random.default_rng(206)
        frames = rng.integers(256, size=(41, WORKERS, 36, 36, 1), dtype=np.uint8)
        history = [deque(maxlen=4) for _ in range(WORKERS)]
        stacks = []
        for step, starts in zip(frames, self.starts, strict=True):
            for worker, frame in enumerate(step):
                history[worker].extend([frame] * (4 if starts[worker] else 1))
            stacks.append(np.stack([np.concatenate(list(row), axis=-1) for row in history]))
        self.stacks = np.stack(stacks)

    def prepare_envs(self, **kwargs):
        return PreparedEnvSpec(self, Script(), self.get_info())

    def get_info(self):
        return make_env_info({"unified_image": list(IMAGE)}, [3], "discrete", worker_num=WORKERS)

    def _result(self, value):
        return jax.device_put(value) if self.loop == "device" else value

    def reset(self, **kwargs):
        self.t = 0
        return self.current_obs(), {}

    def current_obs(self):
        return self._result({"unified_image": self.stacks[self.t]})

    def step(self, actions):
        self.t += 1

    def get_result(self):
        done, starts = self.done[self.t - 1], self.starts[self.t]
        none = np.zeros(WORKERS, bool)
        results = self._result((self.rewards[self.t - 1], done, none, {"stack_start": starts}))
        return self.current_obs(), *results

    def autoreset_mask(self, terminateds, truncateds, infos):
        return terminateds

    def close(self):
        pass

    def supports_compiled_steps(self, platform):
        return self.loop == "compiled"

    def begin_compiled_steps(self, device):
        obs = {"unified_image": self.stacks[self.t]}
        return jax.device_put((np.int32(self.t), obs), device)

    def compiled_step(self, t, actions):
        obs = {"unified_image": jnp.asarray(self.stacks)[t + 1]}
        done, starts = jnp.asarray(self.done)[t], jnp.asarray(self.starts)[t + 1]
        rewards = jnp.asarray(self.rewards)[t]
        return t + 1, CompiledStep(obs, rewards, done, jnp.zeros_like(done), done, starts)

    def end_compiled_steps(self, state, obs):
        self.t = int(jax.device_get(state))


def make_agent(monkeypatch, cls=PPO, lib="flax", loop="host", **kwargs):
    if loop == "device":
        # The CPU stands in for a GPU, whose rollouts stay on the device between compiled calls.
        device = jax.devices("cpu")[0]

        def device_buffer(*args, memory_backend, memory_device, **options):
            buffer = EpochBuffer(*args, **options)
            buffer.memory_backend, buffer._device = memory_backend, memory_device
            return buffer

        monkeypatch.setattr(base_class, "select_replay_device", lambda *_, **__: device)
        monkeypatch.setattr(base_class, "EpochBuffer", device_buffer)
    if cls is not A2C:
        kwargs = {"minibatch_size": 4, "epoch_num": 1, "lamda": 0.8} | kwargs
    network = MLPConfig(())
    return cls(
        Script(loop),
        builder(lib),
        num_workers=WORKERS,
        memory_backend="gpu" if loop == "device" else "auto",
        policy_kwargs={"actor_model": network, "critic_model": network},
        # A large epsilon keeps Adam from magnifying the rounding of gradients close to 0.
        optimizer_factory=make_optimizer_factory("adam", eps=1e-3, grad_max=0.5),
        val_coef=WEIGHT,
        gamma=0.9,
        **{"batch_size": STEPS, "learning_rate": 1e-3} | kwargs,
    )


def run(agent, rollouts):
    """Train and return the batches that the updates read."""
    batches = []
    train_step = agent.train_step

    def spy(steps, logger_run=None, log_interval=None, batch=None):
        batch = agent.buffer.get_series() if batch is None else batch
        batches.append(batch)
        return train_step(steps, batch=batch)

    agent.train_step = spy
    bar = type("Bar", (list,), {"set_description": lambda *_: None})
    try:
        agent.run_training_loop(
            SimpleNamespace(
                pbar=bar(range(0, rollouts * STEPS * WORKERS, WORKERS)),
                logger_run=SimpleNamespace(log_metric=lambda *_: None),
                log_interval=10**9,
                eval_freq=None,
                progress=TrainingProgress(),
            )
        )
    finally:
        agent.train_step = train_step
    return batches


def learner_state(agent):
    return agent.actor_params, agent.critic_params, *agent._optimizer_states


def train_args(agent):
    return *learner_state(agent), agent._train_key, agent._skipped_updates


def true_values(agent, params, first, count):
    """The critic at the stacks of the simulator, one call per time step."""
    actor, critic = params
    values = jax.jit(lambda obs: agent.critic(critic, actor, None, {"unified_image": obs})[:, 0])
    return np.stack(
        [values(np.float32(stacks) / 255) for stacks in agent.env.stacks[first : first + count]],
        axis=1,
    )


# --- Builders -----------------------------------------------------------------------------------


MIXED = {
    "unified_image": (36, 36, 1),
    "unified_state": (3,),
    "actor_image": (36, 36, 2),
    "critic_state": (2,),
}


def mixed_inputs(rows=4):
    rng = np.random.default_rng(0)
    return {key: rng.random((rows, *shape), dtype=np.float32) for key, shape in MIXED.items()}


# The four results of a builder are its contract with every learner. ``encode`` is an attribute of the
# actor. It replaces shared images only: the policy still encodes an image of its own.
@on_both_backends
@pytest.mark.parametrize("action_type", ["discrete", "continuous"])
def test_both_heads_accept_encoded_observations(lib, action_type):
    actor, critic, a, c = build_model(lib, action_type)
    obs = mixed_inputs()

    @jax.jit
    def outputs(a, c, obs):
        features = actor.encode(a, None, obs)
        heads = [(actor(a, None, x), critic(c, a, None, x)) for x in (features, obs)]
        return features, *heads

    features, encoded, raw = outputs(a, c, obs)
    assert features.keys() == obs.keys()
    assert features["unified_image"].ndim == 2
    for key in MIXED.keys() - {"unified_image"}:
        np.testing.assert_array_equal(features[key], obs[key])
    assert_identical(encoded, raw)


# Reference: the two losses, differentiated separately at raw observations. In both modes the shared
# encoder receives the policy gradient plus val_coef times the value gradient; the private critic
# parameters see that weight only in the joint mode. A model without ``encode`` learns the same.
@on_both_backends
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("encodes", [True, False])
def test_gradients_equal_separately_differentiated_losses(lib, joint, encodes):
    actor, critic, a, c = build_model(lib, "discrete")
    obs = mixed_inputs()
    model = actor if encodes else without_encoder(actor)

    def policy_loss(a, obs):
        log_probs = jax.nn.log_softmax(model(a, None, obs))
        return -jnp.mean(log_probs[:, 0]), {"probe": log_probs[0, 1]}

    def value_loss(c, a, obs):
        return jnp.mean(jnp.square(critic(c, a, None, obs) - 1.0))

    @jax.jit
    def update(a, c):
        return actor_critic_grads(
            model, policy_loss, value_loss, (a, c), obs, None, WEIGHT, joint=joint
        )

    policy = jax.jit(jax.value_and_grad(policy_loss, has_aux=True))
    (objective, metrics), policy_grad = policy(a, obs)
    loss, (private, shared) = jax.jit(jax.value_and_grad(value_loss, (0, 1)))(c, a, obs)
    assert optax.tree.norm(shared) > 1e-3 and optax.tree.norm(policy_grad) > 1e-3
    aux, (actor_grad, critic_grad) = update(a, c)
    assert_close(aux, (objective, loss, metrics))
    assert_close(actor_grad, jax.tree.map(lambda p, v: p + WEIGHT * v, policy_grad, shared))
    assert_close(critic_grad, jax.tree.map(lambda v: (WEIGHT if joint else 1) * v, private))


# --- Convolutions of a compiled update ------------------------------------------------------------


def surrogate_batch(agent, values):
    """A random rollout of one worker, with acting values if ``values``."""
    steps = agent.batch_size
    rng = np.random.default_rng(1)
    batch = {
        "obs_series": {
            "unified_image": rng.integers(256, size=(1, steps + 1, 36, 36, 1), dtype=np.uint8)
        },
        "actions": rng.integers(3, size=(1, steps, 1)),
        "rewards": rng.random((1, steps), dtype=np.float32),
        "flags": encode_transition_flags(*np.zeros((2, 1, steps), bool), True),
    }
    if agent._store_old_policy:
        policy = np.full((1, steps, 3), -np.log(3), np.float32)
        batch["old_policy"] = policy[..., :1], policy
    if values:
        batch["values"] = rng.random((1, steps), dtype=np.float32)
    return jax.device_put(batch)


ON_POLICY = [(A2C, False), (PPO, False), (PPO, True), (SPO, False), (SPO, True), (TPPO, False)]


# 16 steps make 4 minibatches in one epoch, which the scan unrolls. With acting values, the update
# evaluates one state in 3 convolutions: 3 + 4 * 8 = 35. Without them, it evaluates 17 states in 4
# batches, one loop body, and 1 leftover state: 6 + 4 * 8 = 38. The parameters must be those of a
# model that hides its encoder, so that every loss runs the whole network by itself.
@on_both_backends
@pytest.mark.parametrize("cls, joint", ON_POLICY)
def test_an_on_policy_minibatch_takes_eight_convolutions(monkeypatch, lib, cls, joint):
    space = {"unified_image": (36, 36, 1)}
    info = (None, None, space, [3], 1, "SingleEnv", "discrete")
    monkeypatch.setattr(base_class, "get_local_env_info", lambda *a, **kw: info)
    options = {"joint_optimization": True} if joint else {}
    if cls is not A2C:
        options |= {"minibatch_size": 4, "epoch_num": 1}
    network = MLPConfig(())
    agent, reference = (
        cls(
            None,
            builder(lib),
            memory_backend="cpu",
            policy_kwargs={"actor_model": network, "critic_model": network},
            optimizer_factory=make_optimizer_factory("adam", eps=1e-3, grad_max=0.5),
            val_coef=WEIGHT,
            batch_size=16,
            **options,
        )
        for _ in range(2)
    )
    batch = surrogate_batch(agent, values=True)
    reference.actor = without_encoder(reference.actor)
    updates = 1 if cls is A2C else 4

    def compile_update(learner, batch):
        return learner._train_step.lower(*train_args(learner), diagnostics=False, **batch).compile()

    program = compile_update(agent, batch)
    assert convolutions(program) == FORWARD + updates * (FORWARD + BACKWARD)
    if cls is PPO and not joint:
        evaluating = compile_update(agent, surrogate_batch(agent, values=False))
        assert convolutions(evaluating) == 2 * FORWARD + updates * (FORWARD + BACKWARD)
    expected = compile_update(reference, batch)
    with jax.transfer_guard("disallow"):
        actual, expected = (run(*train_args(agent), **batch)[:4] for run in (program, expected))
    assert_close(actual, expected)


class ActorEnv:
    """Only the metadata of an actor environment: these tests call the learner themselves."""

    env_info = make_env_info({"unified_image": [36, 36, 1]}, [3], "discrete", worker_num=2)
    current_obs = step = get_result = close = lambda *args: pytest.fail("the learner stepped")

    def prepare_actor_env(self, **kwargs):
        return self

    def get_info(self):
        return self.env_info


# V-trace reads all states of the rollout in 3 convolutions, whatever the learner does afterwards.
@on_both_backends
@pytest.mark.parametrize("cls", [IMPALA, IMPALA_PPO, IMPALA_SPO, IMPALA_TPPO])
def test_an_impala_minibatch_takes_eight_convolutions(lib, cls):
    network = MLPConfig(())
    agent, reference = (
        cls(
            ActorEnv(),
            builder(lib),
            num_workers=2,
            batch_size=8,
            sample_size=2,
            val_coef=WEIGHT,
            policy_kwargs={"actor_model": network, "critic_model": network},
            optimizer_factory=make_optimizer_factory("adam", eps=1e-3, grad_max=0.5),
        )
        for _ in range(2)
    )
    updates = 1 if cls is IMPALA else 4
    agent.minibatch_size = reference.minibatch_size = 4
    rng = np.random.default_rng(2)
    column = np.zeros((2, 8, 1), np.float32)
    batch = jax.device_put(
        (
            {"unified_image": rng.integers(256, size=(2, 9, 36, 36, 1), dtype=np.uint8)},
            rng.integers(3, size=(2, 8, 1)).astype(np.float32),
            column - np.float32(np.log(3)),
            column + 1,
            column,
            column,
        )
    )
    reference.actor = without_encoder(reference.actor)
    state = agent.actor_params, agent.critic_params, agent.actor_opt_state, agent.critic_opt_state
    args = *state, agent._train_key, *batch
    program, expected = (
        learner._train_step.lower(*args).compile() for learner in (agent, reference)
    )
    assert convolutions(program) == FORWARD + updates * (FORWARD + BACKWARD)
    with jax.transfer_guard("disallow"):
        actual, expected = program(*args), expected(*args)
    assert_close(actual, expected)


# The critic reads the features of the policy, so evaluating while acting costs no convolution.
@on_both_backends
@pytest.mark.parametrize("evaluate", [False, True])
def test_acting_takes_three_convolutions_with_and_without_the_critic(monkeypatch, lib, evaluate):
    agent = make_agent(monkeypatch, lib=lib, loop="compiled")
    env_state, obs = agent.env.begin_compiled_steps(None)
    critic_params = agent.critic_params if evaluate else None
    carry = env_state, obs, agent._action_key, *agent._device_episode_state()
    rollout, step = type(agent)._compiled_rollout, type(agent)._sample_actions
    args = agent, agent.actor_params, None, carry, critic_params
    assert convolutions(rollout.lower(*args).compile()) == FORWARD
    args = agent, agent.actor_params, obs, agent._action_key, None, critic_params
    assert convolutions(step.lower(*args).compile()) == FORWARD


# --- Values of acting ---------------------------------------------------------------------------


# The batch of every loop must hold V(s_t) at the stacks that the simulator showed, and the update must
# bootstrap the cutoff from the stack after the last step, wherever the episode is at that point.
@pytest.mark.parametrize("loop", ["compiled", "host", "device"])
def test_rollouts_carry_the_values_of_the_true_stacks(monkeypatch, loop):
    agent = make_agent(monkeypatch, loop=loop, learning_rate=0.0)
    params = agent.actor_params, agent.critic_params
    batches = run(agent, 4)
    starts = agent.env.starts
    # The script reaches each kind of cutoff.
    cutoffs = [(4 * k, w) for k in range(1, 5) for w in range(WORKERS)]
    assert (4, 1) in cutoffs and agent.env.done[3, 1]
    assert starts[8, 0] and agent.env.done[6, 0]
    assert not starts[8, 1] and agent.env.done[6, 1]
    for k, batch in enumerate(batches):
        expected = true_values(agent, params, k * STEPS, STEPS + 1)
        assert batch["values"].shape == (WORKERS, STEPS)
        np.testing.assert_allclose(batch["values"], expected[:, :-1], rtol=0, atol=1e-6)
        valid = np.asarray(batch["flags"]) & 4 != 0
        _, values, next_values, _ = agent._evaluate_rollout(
            *params,
            None,
            batch["obs_series"],
            valid,
            None,
            batch["episode_starts"],
            batch["values"],
        )
        _, slow_values, slow_next_values, _ = agent._evaluate_rollout(
            *params, None, batch["obs_series"], valid, None, batch["episode_starts"]
        )
        assert values.shape == next_values.shape == slow_values.shape == slow_next_values.shape
        np.testing.assert_allclose(values, slow_values, rtol=0, atol=1e-6)
        np.testing.assert_allclose(next_values[:, -1, 0], expected[:, -1], rtol=0, atol=1e-6)
        # No target reads the successor of a step before a reset-only row.
        read = np.pad(valid[:, 1:], ((0, 0), (0, 1)), constant_values=True)
        np.testing.assert_allclose(next_values[read], slow_next_values[read], rtol=0, atol=1e-6)


# With acting values the critic reads one state per worker. NaN in a reset-only row stays there.
def test_the_update_evaluates_only_the_final_state(monkeypatch):
    agent = make_agent(monkeypatch)
    batch = run(agent, 1)[0]
    rows, critic = [], agent.critic
    agent.critic = lambda *args: (rows.append(len(args[-1]["unified_image"])), critic(*args))[1]
    valid = np.array([[True, True, False, True], [True] * 4])
    values = np.where(valid, batch["values"], np.nan)
    _, *results, _ = agent._evaluate_rollout(
        agent.actor_params,
        agent.critic_params,
        None,
        batch["obs_series"],
        valid,
        None,
        batch["episode_starts"],
        values,
    )
    assert rows == [WORKERS]
    assert all(np.isfinite(result).all() for result in results)


# All loops train the same learner, and it is the one that evaluates the rollout itself. Once every
# program exists, nothing is compiled, and nothing crosses the host boundary implicitly.
@pytest.mark.parametrize("cls, joint", ON_POLICY)
def test_every_loop_trains_like_an_update_that_evaluates_the_rollout(monkeypatch, cls, joint):
    options = {"joint_optimization": True} if joint else {}
    results = []
    for loop in ("compiled", "host", "device"):
        with monkeypatch.context() as patch, jax.transfer_guard("disallow"):
            with jax.transfer_guard("allow"):
                agent = make_agent(patch, cls, loop=loop, **options)
            batches = run(agent, 2)
            with no_late_compiles():
                batches += run(agent, 2)
        assert all("values" in batch for batch in batches)
        results.append((jax.device_get(batches), jax.device_get(learner_state(agent))))
    reference = make_agent(monkeypatch, cls, **options)
    initial = jax.device_get(reference.actor_params)
    for batch in results[1][0]:
        reference.train_step(0, batch={k: v for k, v in batch.items() if k != "values"})
    expected = results[1][0], jax.device_get(learner_state(reference))
    for batches, state in results:
        assert_close(batches, expected[0], atol=1e-5)
        assert_close(state, expected[1], atol=1e-5)
    moved = jax.tree.map(lambda a, b: np.abs(a - b).max(), initial, expected[1][0])
    assert max(jax.tree.leaves(moved)) > 1e-4


# An update first moves the observation statistics, so the values of acting are out of date: rollouts
# do not carry them, and an update that receives them anyway evaluates the rollout itself.
@pytest.mark.parametrize("cls", [A2C, PPO, TPPO])
def test_observation_normalization_evaluates_the_rollout_again(monkeypatch, cls):
    states = []
    for loop in ("compiled", "host"):
        agent = make_agent(monkeypatch, cls, loop=loop, obs_rms_norm=True)
        batches = run(agent, 2)
        assert not any("values" in batch for batch in batches)
        states.append(jax.device_get((learner_state(agent), agent._obs_rms_state)))
    assert_close(*states, atol=1e-5)
    args = train_args(agent)
    results = [
        agent._train_step(
            *args,
            obs_rms_state=agent._obs_rms_state,
            diagnostics=False,
            **batches[-1],
            **values,
        )
        for values in ({}, {"values": np.full((WORKERS, STEPS), np.nan, np.float32)})
    ]
    assert_identical(*results)


def keyed_critic_builder(observation_space, action_size, action_type, policy_kwargs):
    """A custom builder with nothing but the four results, whose critic draws from its key."""

    def pixels(obs):
        return obs["unified_image"].mean(axis=(1, 2))

    def actor(params, key, obs):
        return pixels(obs) @ params

    def critic(params, actor_params, key, obs):
        values = pixels(obs) @ params
        return values + 0.01 * jax.random.normal(key, values.shape)

    def build(key=None, print_model=False):
        if key is None:
            return actor, critic
        return actor, critic, jnp.zeros((4, action_size[0])), jnp.zeros((4, 1))

    return build


# Acting has no key for the critic. Only a model with ``encode`` promises that its critic needs none,
# so a plain builder must get the evaluation of the learner, which passes one (review of #206).
@pytest.mark.parametrize("loop", ["compiled", "host", "device"])
def test_a_custom_critic_that_needs_a_key_is_evaluated_by_the_learner(monkeypatch, loop):
    monkeypatch.setitem(globals(), "builder", lambda lib: keyed_critic_builder)
    agent = make_agent(monkeypatch, loop=loop, obs_rms_norm=False)
    initial = jax.device_get(agent.critic_params)
    batches = run(agent, 2)
    assert len(batches) == 2 and not any("values" in batch for batch in batches)
    assert np.isfinite(agent.critic_params).all()
    assert np.abs(agent.critic_params - initial).max() > 1e-4


# The shipped builders keep the fast path when the learner itself decides: 4-frame Breakout-like stacks
# are encoded once while acting, and 2 workers * 8 steps make 4 minibatches, so 3 + 4 * 8 = 35.
@on_both_backends
def test_shipped_models_reuse_acting_values_in_training(monkeypatch, lib):
    agent = make_agent(monkeypatch, lib=lib, loop="compiled", batch_size=8)
    env_state, obs = agent.env.begin_compiled_steps(None)
    carry = env_state, obs, agent._action_key, *agent._device_episode_state()
    args = agent, agent.actor_params, None, carry, agent._acting_critic_params
    rollout = type(agent)._compiled_rollout.lower(*args).compile()
    assert convolutions(rollout) == FORWARD
    batch = type(agent)._compiled_rollout(*args)[1]
    assert batch["values"].shape == (WORKERS, 8)
    update = agent._train_step.lower(*train_args(agent), diagnostics=False, **batch).compile()
    assert convolutions(update) == FORWARD + 4 * (FORWARD + BACKWARD) == 35


# --- TPPO ---------------------------------------------------------------------------------------


# TPPO shares the surrogate learner, but its objective has no clip, no adaptive rate and no joint mode.
# An option without effect must not pass silently.
@pytest.mark.parametrize(
    "option", [{"joint_optimization": True}, {"desired_kl": 0.01}, {"ppo_eps": 0.2}]
)
def test_tppo_rejects_the_options_of_other_surrogates(monkeypatch, option):
    assert issubclass(TPPO, SurrogatePolicyGradient)
    with pytest.raises(TypeError, match=next(iter(option))):
        make_agent(monkeypatch, TPPO, **option)


# TPPO had this positional order before it shared the surrogate learner, whose order differs after
# ``epoch_num``. Callers that rely on it must keep getting the same options (review of #206).
def test_tppo_keeps_its_positional_parameters():
    names = "lamda gae_normalize gae_normalize_scope minibatch_size epoch_num kl_range kl_coef value_clip"
    values = 0.9, True, "minibatch", 4, 2, 0.02, 3, 1.5
    network = MLPConfig(())
    options = {
        "num_workers": WORKERS,
        "batch_size": STEPS,
        "policy_kwargs": {"actor_model": network, "critic_model": network},
        "optimizer_factory": make_optimizer_factory("adam"),
    }
    agent = TPPO(Script(), builder("flax"), *values, **options)
    assert tuple(getattr(agent, name) for name in names.split()) == values
    assert TPPO(Script(), builder("flax"), 0.95, **options).lamda == 0.95
