"""IMPALA rollout and learner contract for #212.

Author: ksjung (tinker495)
A single raw series must serve V-trace and every optimizer step, even when workers
reset at different times. A timeout has no stored successor inside a rollout.
"""

import threading

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jaxbl.A2C.impala import IMPALA
from jaxbl.core.env_protocols import make_env_info
from jaxbl.core.rollout_stats import TrainingProgress
from jaxbl.core.sebulba import Actor, VectorStep
from jaxbl.IMPALA.base_class import IMPALA_Family
from jaxbl.IMPALA.rollouts import RolloutQueue
from jaxbl.math.returns import get_vtrace
from jaxbl.optim import track_optimizer
from jaxbl.PPO.impala_ppo import IMPALA_PPO
from jaxbl.SPO.impala_spo import IMPALA_SPO
from jaxbl.TPPO.impala_tppo import IMPALA_TPPO

IMAGE = (3, 4, 1)


def observations(ids):
    state = np.asarray(ids, np.float32)[:, None]
    pixels = np.broadcast_to(state[:, None, None], (len(ids), *IMAGE)).astype(np.uint8)
    return {"state": state, "image": pixels}


# Both queue modes must copy completed rows before either worker reuses its slots.
@pytest.mark.parametrize("buffer_size", [0, 2])
def test_queue_skips_resets_and_keeps_each_workers_own_cutoff(buffer_size):
    queue = RolloutQueue(3, 2, buffer_size, 2, {"state": (1,), "image": IMAGE}, (1,), seed=7)
    stopping = threading.Event()

    def add(ids, successors, active=(True, True), term=(False, False), trunc=(False, False)):
        values = np.asarray(ids, np.float32)
        queue.add(
            VectorStep(
                observations(ids),
                values[:, None],
                -values[:, None],
                values,
                observations(successors),
                np.asarray(term),
                np.asarray(trunc),
                np.asarray(active),
            ),
            stopping,
        )

    def sample(expected):
        batch = queue.sample(lambda: pytest.fail("missing finished rollout"))
        series = batch.obs_series
        assert series["state"].dtype == np.float32
        assert series["image"].dtype == np.uint8
        assert series["image"].shape == (2, 4, *IMAGE)
        order = np.argsort(series["state"][:, 0, 0])
        if buffer_size == 0:
            # Worker 1 fills first on both passes.
            np.testing.assert_array_equal(order, [1, 0])
        np.testing.assert_array_equal(series["state"][order, :, 0], expected)
        pixels = np.broadcast_to(np.asarray(expected)[..., None, None, None], (2, 4, *IMAGE))
        np.testing.assert_array_equal(series["image"][order], pixels)
        for field in (batch.actions, batch.rewards, -batch.mu_log_prob):
            np.testing.assert_array_equal(field[order, :, 0], np.asarray(expected)[:, :-1])
        return batch, order

    # Worker 0 skips a NEXT_STEP reset. Worker 1 times out with SAME_STEP reset.
    add([1, 101], [99, 102], term=(True, False))
    add([99, 102], [10, 199], active=(False, True), trunc=(False, True))
    add([10, 110], [11, 111])
    add([11, 111], [12, 112])
    add([12, 112], [13, 113])
    first = [[1, 10, 11, 12], [101, 102, 110, 111]]
    batch, order = sample(first)
    w0, w1 = order
    np.testing.assert_array_equal(batch.terminateds[w0, :, 0], [1, 0, 0])
    np.testing.assert_array_equal(batch.truncateds[w1, :, 0], [0, 1, 0])
    add([13, 113], [14, 114], trunc=(False, True))
    add([14, 114], [15, 120], active=(True, False))
    second = [[12, 13, 14, 15], [111, 112, 113, 114]]
    sample(second)
    np.testing.assert_array_equal(batch.obs_series["state"][order, :, 0], first)


# Independent scalar recursion: the value correction uses c_t, while the policy
# advantage uses the corrected successor. Both stop at either kind of boundary.
def test_vtrace_targets_and_advantages_agree_on_timeouts_and_cutoffs():
    agent = IMPALA_Family.__new__(IMPALA_Family)
    agent.gamma, agent.lamda, agent.rho_max, agent.cut_max = 0.75, 0.5, 1.5, 1.0
    values = np.array([[1, 2, 30, 4, 50], [6, 7, 80, 9, 100], [2, 3, 4, 5, 6]], np.float32)
    rewards = np.arange(12, dtype=np.float32).reshape(3, 4) - 4
    term = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 1]], bool)
    trunc = np.array([[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1]], bool)
    ratios = np.array([[2, 0.5, 1, 0.5], [1, 2, 0.5, 1], [0.5, 1, 2, 1]], np.float32)
    rho = np.minimum(ratios, 1.5)
    c = 0.5 * np.minimum(ratios, 1)
    targets, advantages = np.empty_like(rewards), np.empty_like(rewards)
    for w in range(3):
        correction = 0.0
        for t in reversed(range(4)):
            v = values[w, t]
            successor = values[w, t + 1]
            if term[w, t] or trunc[w, t]:
                correction = 0.0
                successor = 0.0 if term[w, t] else v
            delta = rho[w, t] * (rewards[w, t] + 0.75 * successor - v)
            advantages[w, t] = delta + 0.75 * rho[w, t] * correction
            correction = delta + 0.75 * c[w, t] * correction
            targets[w, t] = v + correction

    def column(x):
        return jnp.asarray(x, jnp.float32)[..., None]

    args = tuple(map(column, (term, trunc, values[:, :-1], values[:, 1:])))
    direct = jax.vmap(get_vtrace, in_axes=(0, 0, 0, 0, 0, 0, 0, None))(
        column(rewards), column(rho), column(c), *args, agent.gamma
    )
    vs, weights, adv = jax.jit(agent._compute_vtrace)(
        column(np.log(ratios / 4)),
        column(np.full_like(ratios, np.log(0.25))),
        column(rewards),
        *args
    )
    for actual, expected in ((direct, targets), (vs, targets), (weights, rho), (adv, advantages)):
        assert actual.shape == (3, 4, 1)
        np.testing.assert_allclose(actual[..., 0], expected, rtol=1e-6, atol=1e-6)


class ScriptedEnv:
    """Two workers with distinct states and asynchronous episode boundaries."""

    def __init__(self, action_type, images):
        self.t = 0
        self.images = images
        space = {"image": IMAGE} if images else {"state": (1,)}
        self.env_info = make_env_info(space, [2], action_type, worker_num=2)

    def prepare_actor_env(self, **kwargs):
        return self

    def get_info(self):
        return self.env_info

    def current_obs(self):
        obs = observations([self.t + 1, self.t + 11])
        return {"image": obs["image"]} if self.images else {"state": obs["state"]}

    def step(self, actions):
        self.t += 1

    def get_result(self):
        return (
            self.current_obs(),
            np.array([1.0, -0.5]),
            np.array([self.t == 2, False]),
            np.array([False, self.t == 3]),
            {},
        )

    def close(self):
        pass


def small_model(space, action_size, action_type, policy_kwargs):
    def features(obs):
        x = next(iter(obs.values()))
        assert x.dtype == jnp.float32
        return x.reshape(x.shape[0], -1).mean(axis=1, keepdims=True)

    def actor(params, key, obs):
        out = features(obs) * params
        return out if action_type == "discrete" else (out, jnp.zeros((1, 2)))

    def critic(params, actor_params, key, obs):
        return features(obs) * params

    def build(key, print_model=False):
        return actor, critic, jnp.array([[0.125, -0.125]]), jnp.array([[0.25]])

    return build


def scan_images(jaxpr):
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            for arg in eqn.invars:
                if arg.aval.shape[-3:] == IMAGE:
                    yield arg.aval.shape, arg.aval.dtype
        for param in eqn.params.values():
            if hasattr(param, "jaxpr"):
                yield from scan_images(param.jaxpr)


# Training must use one T+1 target pass per rollout. The two image scans may
# receive only raw pixels, and the losses must see normalized float32 inputs.
@pytest.mark.parametrize("cls", [IMPALA, IMPALA_PPO, IMPALA_SPO, IMPALA_TPPO])
@pytest.mark.parametrize("action_type", ["discrete", "continuous"])
@pytest.mark.parametrize("images", [False, True], ids=["vectors", "pixels"])
def test_rollout_to_optimizer(cls, action_type, images):
    env = ScriptedEnv(action_type, images)
    agent = cls(
        env,
        small_model,
        num_workers=2,
        batch_size=4,
        sample_size=2,
        optimizer_factory=lambda lr: track_optimizer(optax.sgd(lr), lr),
    )
    if cls is not IMPALA:
        agent.minibatch_size = 4
    queue = RolloutQueue(
        4, 2, 0, 2, agent.observation_space, (1,) if action_type == "discrete" else (2,), 0
    )
    actor = Actor(
        env, agent._make_policy(), lambda step: queue.add(step, actor.stopping), TrainingProgress()
    )
    actor.publish(agent._acting_params())
    with actor.running():
        batch = queue.sample(actor.raise_if_failed)

    before = agent.actor_params, agent.critic_params
    rows = []
    critic = agent.critic

    def count_rows(params, actor_params, key, obs):
        rows.append(next(iter(obs.values())).shape[0])
        return critic(params, actor_params, key, obs)

    agent.critic = count_rows
    raw, _, targets, *_ = agent.preprocess(*before, agent._train_key, *jax.device_put(batch))
    assert rows == [2 * (4 + 1)]
    agent.critic = critic
    for key, leaf in batch.obs_series.items():
        assert raw[key].dtype == leaf.dtype
        np.testing.assert_array_equal(raw[key], leaf[:, :-1].reshape(8, *leaf.shape[2:]))

    # The policy is unchanged and both rollouts cut off normally. The scripted
    # critic predicts one quarter of the mean input after scaling pixels.
    end = next(iter(batch.obs_series.values()))[:, -1].reshape(2, -1).mean(axis=1)
    cutoff = batch.rewards[:, -1, 0] + agent.gamma * 0.25 * end / (255 if images else 1)
    np.testing.assert_allclose(targets.reshape(2, 4)[:, -1], cutoff, rtol=1e-5, atol=1e-6)

    if images and cls is not IMPALA:
        traced = jax.make_jaxpr(agent._train_step)(
            *before, agent.actor_opt_state, agent.critic_opt_state, agent._train_key, *batch
        )
        inputs = list(scan_images(traced.jaxpr))
        assert ((8, *IMAGE), np.uint8) in inputs
        assert ((2, 4, *IMAGE), np.uint8) in inputs
        assert all(dtype == np.uint8 for _, dtype in inputs)

    with jax.transfer_guard("disallow"):
        metrics = agent.train_step(batch)
    assert all(np.isfinite(x) for x in jax.device_get(metrics).values())
    for previous, current in zip(before, (agent.actor_params, agent.critic_params), strict=True):
        assert np.isfinite(current).all()
        assert not np.array_equal(previous, current)
    expected_steps = 1 if cls is IMPALA else 3 * 2
    assert int(agent.actor_opt_state.count) == int(agent.critic_opt_state.count) == expected_steps


# Cutoff writes must accept the same reshape-compatible env data as regular writes.
@pytest.mark.parametrize("shape, incoming", [((4,), (4, 1)), ((4, 1), (4,))])
def test_cutoff_reshapes_like_a_regular_step(shape, incoming):
    queue = RolloutQueue(1, 1, 0, 1, {"state": shape}, (1,), seed=0)
    state = np.arange(4, dtype=np.float32).reshape(1, *incoming)
    zeros = np.zeros(1)
    queue.add(
        VectorStep(
            {"state": state},
            zeros,
            zeros,
            zeros,
            {"state": state + 4},
            zeros,
            zeros,
            np.ones(1, bool),
        ),
        threading.Event(),
    )
    batch = queue.sample(lambda: pytest.fail("missing cutoff"))
    np.testing.assert_array_equal(batch.obs_series["state"], np.arange(8).reshape(1, 2, *shape))


# The weight belongs to the behavior policy. Unequal weights and distinct
# probabilities expose a swapped mixture even when both policies are valid.
def test_tppo_mu_ratio_weights_the_behavior_policy():
    agent = IMPALA_TPPO(
        ScriptedEnv("discrete", False),
        small_model,
        num_workers=2,
        mu_ratio=0.3,
        optimizer_factory=optax.sgd,
    )
    mu = np.log([[0.2], [0.9]])
    pi = np.log([[0.8], [0.1]])
    policy = jnp.log(jnp.array([[0.8, 0.2], [0.1, 0.9]]))
    reference, mixed = agent._policy_reference(policy, jnp.asarray(mu), jnp.asarray(pi))
    np.testing.assert_array_equal(reference, policy)
    np.testing.assert_allclose(mixed, np.logaddexp(np.log(0.3) + mu, np.log(0.7) + pi), rtol=1e-6)


# The default Atari encoder has three convolutions. After CPU XLA optimization,
# each must see the complete series once, shared between the policy and value heads.
def test_ppo_preprocess_encodes_one_atari_series():
    from model_builder.flax.ac.ac_builder import model_builder_maker

    with jax.default_device(jax.devices("cpu")[0]):
        rows, steps = 4, 256
        env = ScriptedEnv("discrete", True)
        env.env_info["observation_space"] = {"unified_image": (84, 84, 4)}
        agent = IMPALA_PPO(
            env,
            model_builder_maker,
            num_workers=2,
            batch_size=steps,
            sample_size=rows,
            optimizer_factory=optax.sgd,
        )
        series = {"unified_image": jax.ShapeDtypeStruct((rows, steps + 1, 84, 84, 4), jnp.uint8)}
        column = jax.ShapeDtypeStruct((rows, steps, 1), jnp.float32)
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
        )
        hlo = program.compile().as_text()
    convolutions = [line for line in hlo.splitlines() if " convolution(" in line]
    assert len(convolutions) == 3
    batch_shape = "f32[{},".format(rows * (steps + 1))
    assert all(batch_shape in line for line in convolutions)


# The actor can share the T+1 encoder only if the per-worker cutoff is removed
# before log-probabilities and V-trace. Compare with the analytic two-action model.
@pytest.mark.parametrize("action_type", ["discrete", "continuous"])
@pytest.mark.parametrize("images", [False, True], ids=["vectors", "pixels"])
def test_preprocess_uses_only_the_first_t_policy_outputs_per_worker(action_type, images):
    agent = IMPALA_PPO(
        ScriptedEnv(action_type, images), small_model, num_workers=2, optimizer_factory=optax.sgd
    )
    ids = np.array([[1, 2, 99], [3, 4, 199]])
    key = "image" if images else "state"
    obs = observations(ids.ravel())[key]
    series = {key: obs.reshape(2, 3, *obs.shape[1:])}
    states = ids[:, :-1].reshape(4, 1) / (255 if images else 1)
    output = states * np.array([[0.125, -0.125]])
    if action_type == "discrete":
        actions = np.array([[0], [1], [1], [0]])
        expected = output - np.logaddexp(output[:, :1], output[:, 1:])
        log_prob = np.take_along_axis(expected, actions, axis=1)
    else:
        actions = np.array([[0, 1], [1, 0], [-1, 0], [0, -1]])
        expected = (output, np.zeros((1, 2)))
        log_prob = -0.5 * np.sum((actions - output) ** 2, axis=1, keepdims=True) - np.log(2 * np.pi)

    zeros = np.zeros((2, 2, 1), np.float32)
    ones = np.ones_like(zeros)
    _, _, targets, policy, pi, rho, adv = jax.jit(agent.preprocess)(
        agent.actor_params,
        agent.critic_params,
        agent._train_key,
        series,
        actions.reshape(2, 2, -1).astype(np.float32),
        zeros,
        ones,
        ones,
        zeros,
    )
    for leaf, reference in zip(jax.tree.leaves(policy), jax.tree.leaves(expected), strict=True):
        assert leaf.shape == reference.shape
        np.testing.assert_allclose(leaf, reference, atol=1e-6)
    # All transitions terminate with reward 1 and behavior log-probability 0.
    values = states * 0.25
    delta = np.exp(log_prob) * (1 - values)
    for actual, reference in (
        (pi, log_prob),
        (rho, np.exp(log_prob)),
        (adv, delta),
        (targets, values + delta),
    ):
        np.testing.assert_allclose(actual, reference, atol=1e-6)
