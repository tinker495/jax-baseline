"""Discrete policy losses and diagnostics for issue #187.

Author: ksjung (tinker495)
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxbl.math.policy_math import kl_divergence_discrete
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.impala_tppo import IMPALA_TPPO
from jaxbl.TPPO.tppo import TPPO

CURRENT = np.tile([0.5, 0.25, 0.25], (4, 1))
OLD = CURRENT.copy()
OLD[0] = [0.25, 0.5, 0.25]


def policy(cls):
    agent = cls.__new__(cls)
    agent.actor = lambda params, key, obs: obs
    agent.get_logprob = agent.get_logprob_discrete
    agent.use_entropy_adv_shaping = False
    agent.ent_coef = 0.0
    agent.kl_coef = 2.0
    agent.kl_range = 0.05
    agent.ppo_eps = 0.2
    return agent


def reference_kl(old):
    return np.sum(old * np.log(old / CURRENT), axis=-1, keepdims=True)


# A scalar per vmap slice used to broadcast against [B, 1] advantages as [B, B].
def test_discrete_kl_preserves_the_action_axis_as_a_singleton():
    args = jnp.log(OLD), jnp.log(CURRENT)
    for kl in (kl_divergence_discrete(*args), jax.vmap(kl_divergence_discrete)(*args)):
        assert kl.shape == (4, 1)
        np.testing.assert_allclose(kl, reference_kl(OLD), rtol=0, atol=1e-6)


# Only row zero exceeds the KL threshold. Reverse its advantage too, since TPPO's
# inclusive ratio test admits all unchanged rows and can mask the bug in the mean.
@pytest.mark.parametrize("cls", [TPPO, IMPALA_TPPO])
@pytest.mark.parametrize("first_adv", [0.5, -0.5])
def test_discrete_penalty_is_local_to_each_sample(cls, first_adv):
    agent = policy(cls)
    adv = np.array([[first_adv], [-0.25], [0.75], [-1.0]])

    def contributions(old):
        def loss(rows):
            logits = jnp.log(CURRENT[rows])
            actions = jnp.zeros((len(rows), 1), dtype=jnp.int32)
            log_p = jnp.log(old[rows])
            objective, _ = agent._actor_loss_discrete(
                None, logits, actions, log_p, log_p[:, :1], jnp.asarray(adv[rows]), None
            )
            return float(objective)

        # Recover each row's contribution from the change in total loss on removing it.
        rows = np.arange(len(old))
        mean = loss(rows)
        actual = np.array(
            [len(rows) * mean - (len(rows) - 1) * loss(rows[rows != i]) for i in rows]
        )
        ratio = CURRENT[:, :1] / old[:, :1]
        kl = reference_kl(old)
        if cls is TPPO:
            penalty = np.where((kl >= agent.kl_range) & (ratio * adv >= adv), kl, agent.kl_range)
        else:
            penalty = np.where((kl >= agent.kl_range) & (adv * (ratio - 1) > 0), kl, 0.0)
        expected = agent.kl_coef * penalty - ratio * adv
        np.testing.assert_allclose(mean, expected.mean(), rtol=0, atol=1e-6)
        np.testing.assert_allclose(actual, expected[:, 0], rtol=0, atol=1e-6)
        return actual

    changed = OLD.copy()
    changed[0] = [0.25, 0.625, 0.125]  # Change KL alone, keeping the action ratio fixed.
    delta = contributions(changed) - contributions(OLD)
    np.testing.assert_allclose(delta[1:], 0, rtol=0, atol=1e-6)
    if first_adv > 0:
        assert delta[0] > 0
    else:
        assert abs(delta[0]) < 1e-6


# PPO and SPO log the mean across samples, independent of the singleton action axis.
@pytest.mark.parametrize("cls", [PPO, SPO])
def test_discrete_kl_metric_is_the_scalar_batch_mean(cls):
    agent = policy(cls)
    actions = jnp.zeros((len(OLD), 1), dtype=jnp.int32)
    log_p = jnp.log(OLD)
    _, metrics = agent._actor_loss_discrete(
        None, jnp.log(CURRENT), actions, (log_p[:, :1], log_p), jnp.ones((len(OLD), 1)), None
    )
    kl = metrics["loss/kl_divergence"]
    assert kl.shape == ()
    assert np.isfinite(kl)
    np.testing.assert_allclose(kl, reference_kl(OLD).mean(), rtol=0, atol=1e-6)
