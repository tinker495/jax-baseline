"""Regression tests for the nested learner scans in issue #171.

Author: ksjung (tinker495)
The epoch loop must keep one copy of the unrolled minibatch loop in the compiled
learner while preserving the shuffled update sequence and the complete learner state.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C import base_class
from jaxbl.core.epoch_buffer import encode_transition_flags
from jaxbl.math.returns import normalize_advantage
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.tppo import TPPO
from model_builder.flax.ac.ac_builder import model_builder_maker
from model_builder.model_config import LayerConfig, MLPConfig


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _learner(monkeypatch, algorithm, action_type, size, minibatch_size):
    # Only the environment metadata is needed for a synthetic single-worker rollout.
    info = (None, None, {"unified_obs": (17,)}, [6], 1, "SingleEnv", action_type)
    monkeypatch.setattr(base_class, "get_local_env_info", lambda *a, **kw: info)
    network = MLPConfig((LayerConfig(64, "tanh"),) * 2)
    return algorithm(
        None,
        model_builder_maker,
        memory_backend="cpu",
        policy_kwargs={"actor_model": network, "critic_model": network},
        optimizer_factory=make_optimizer_factory("adam", eps=1e-5, grad_max=0.5),
        batch_size=size,
        minibatch_size=minibatch_size,
        epoch_num=10,
        gae_normalize=True,
        gae_normalize_scope="minibatch",
    )


def _inputs(agent):
    size = agent.batch_size
    rng = np.random.default_rng(171)
    obs = rng.standard_normal((size + 1, 17), dtype=np.float32)
    # Encode row IDs exactly so the test can observe the order seen by the actor.
    obs[:size, 0] = np.arange(size) / size
    actions, _, policy, _ = agent._sample_actions(
        agent.actor_params, {"unified_obs": obs[:-1]}, agent._action_key
    )
    rollout = (
        {"unified_obs": obs[None, :-1]},
        actions[None],
        rng.standard_normal((1, size), dtype=np.float32),
        {"unified_obs": obs[None, 1:]},
        encode_transition_flags(*np.zeros((2, 1, size), dtype=bool), True),
        jax.tree.map(lambda x: x[None], policy),
    )
    state = (agent.actor_params, agent.critic_params, agent.actor_opt_state, agent.critic_opt_state)
    return state, agent._train_key, jax.device_put(rollout)


@pytest.mark.parametrize("algorithm", [PPO, SPO, TPPO])
def test_learner_stablehlo_size(monkeypatch, algorithm):
    # The #171 HalfCheetah workload has 32 minibatches per epoch. Unrolling both
    # loops duplicates the actor and critic gradients across all ten epochs.
    agent = _learner(monkeypatch, algorithm, "continuous", 2048, 64)
    state, key, rollout = _inputs(agent)
    lowered = agent._train_step.lower(*state, key, jnp.int32(0), *rollout, diagnostics=False)
    ir = lowered.as_text(dialect="stablehlo")
    ops = ir.count("stablehlo.")
    dots = ir.count("stablehlo.dot_general")
    print(f"{algorithm.__name__}: {ops} StableHLO ops, {dots} dot_general")
    assert 0 < ops < 10_000
    assert 0 < dots < 200


def _reference(agent, state, key, rollout):
    # Freeze GAE and the old policy once. Execute each update independently of
    # both scans, sharing only the learner's loss functions and optimizer.
    *data, _ = agent._preprocess(*state[:2], key, *rollout)

    @jax.jit
    def update(state, batch, loss_key):
        actor, critic, actor_opt, critic_opt = state
        obs, actions, old_value, target, *policy, adv, valid = batch
        actor_grad, _ = jax.grad(agent._actor_loss, has_aux=True)(
            actor, obs, actions, *policy, normalize_advantage(adv, valid), loss_key, valid
        )
        # Vector observations have no shared encoder parameters.
        loss, critic_grad = jax.value_and_grad(agent._critic_loss)(
            critic, actor, obs, old_value, target, loss_key, valid
        )

        def step(params, opt_state, grad):
            delta, opt_state = agent.optimizer.update(grad, opt_state, params, diagnostics=False)
            return optax.apply_updates(params, delta), opt_state

        actor, actor_opt = step(actor, actor_opt, actor_grad)
        critic, critic_opt = step(critic, critic_opt, critic_grad)
        return (actor, critic, actor_opt, critic_opt), loss

    batches, keys, epoch_losses = [], [], []
    for _ in range(agent.epoch_num):
        shuffle_key, key = jax.random.split(key)
        permutation = jax.random.permutation(shuffle_key, agent.batch_size)
        losses = []
        for rows in permutation.reshape(-1, agent.minibatch_size):
            loss_key, key = jax.random.split(key)
            state, loss = update(state, jax.tree.map(lambda x: x[rows], data), loss_key)
            batches.append(rows)
            keys.append(loss_key)
            losses.append(loss)
        epoch_losses.append(jnp.mean(jnp.stack(losses)))
    metrics = {"loss/critic_loss": jnp.mean(jnp.stack(epoch_losses))}
    return (*state, key, jnp.int32(0), metrics), batches, keys


@pytest.mark.parametrize("algorithm", [PPO, SPO, TPPO])
@pytest.mark.parametrize("action_type", ["discrete", "continuous"])
def test_epoch_scan_matches_reference(monkeypatch, algorithm, action_type):
    # Each epoch consumes one shuffle key, then one key and one Adam step per
    # minibatch. Record the actual inputs to the loss, including the order within
    # each minibatch, since final parameters alone cannot establish this contract.
    agent = _learner(monkeypatch, algorithm, action_type, 32, 8)
    state, key, rollout = _inputs(agent)
    expected, batches, keys = _reference(agent, state, key, rollout)
    seen = []
    actor_loss = agent._actor_loss

    def observe(actor, obs, *args):
        rows = obs["unified_obs"][:, 0] * agent.batch_size
        jax.debug.callback(seen.append, (rows, args[-2]), ordered=True)
        return actor_loss(actor, obs, *args)

    monkeypatch.setattr(agent, "_actor_loss", observe)
    actual = jax.device_get(
        agent._train_step(*state, key, jnp.int32(0), *rollout, diagnostics=False)
    )
    jax.effects_barrier()
    count = agent.epoch_num * (agent.batch_size // agent.minibatch_size)
    assert len(seen) == agent._optimizer_updates_per_train_step() == count
    assert actual[2].count == actual[3].count == count
    seen_batches, seen_keys = zip(*seen)
    np.testing.assert_array_equal(seen_batches, batches)
    np.testing.assert_array_equal(seen_keys, keys)

    # All integer leaves (returned PRNG key and Adam counters) are exact.
    # Compare parameters, moments and loss with a strict absolute FP32 bound.
    max_diff = 0.0
    expected = jax.device_get(expected)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for value, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if np.issubdtype(value.dtype, np.integer):
            np.testing.assert_array_equal(value, reference)
        else:
            max_diff = max(max_diff, np.max(np.abs(value - reference)))
            np.testing.assert_allclose(value, reference, rtol=0, atol=1e-6, equal_nan=False)
    print(f"{algorithm.__name__} {action_type}: max abs diff {max_diff:.9g}")
