"""Specification of TQC's ``critic_num``, on CPU.

Author: ksjung (tinker495)
Why: issue #186. ``critic_num`` changed how many quantiles TQC truncates, while both model builders
always built two critics, so any other value truncated the wrong share of the mixture.
What: ``critic_num`` is the number of critics N of TQC (https://arxiv.org/abs/2005.04269). Each has
``n_support`` quantiles M. The critic target pools all N * M quantiles and drops the largest ones,
the critic loss sums the quantile Huber loss of every critic, and the actor maximizes the mean of
all N * M quantiles. Expected values are computed here with NumPy from those definitions, on known
quantiles, never from the output of the implementation.
"""

import importlib
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from experiments.optimizers import make_optimizer_factory
from jaxbl.core.env_protocols import PreparedEnvSpec, make_env_info
from jaxbl.math.policy_math import truncated_mixture
from jaxbl.TQC.tqc import TQC

BATCH = 4
N_SUPPORT = 5
OBSERVATION_SPACE = {"unified_obs": [3]}
ACTION_SIZE = [2]
CRITIC_NUMS = (1, 2, 3, 5)
# round(N * 5 * 0.2) is exactly N: every critic adds one dropped quantile.
QUANTILE_DROP = 0.2


class FakeEnv:
    """The members that the ``SingleEnv`` protocol asks for. No test steps the environment."""

    observation_space = None
    action_space = None

    def reset(self, *args, **kwargs):
        return {"unified_obs": np.zeros((1, 3), np.float32)}, {}

    def step(self, action):
        raise NotImplementedError

    def close(self):
        pass


class FakeEnvAdapter:
    def prepare_envs(self, *, num_workers=1, seed=None):
        info = make_env_info(OBSERVATION_SPACE, ACTION_SIZE, "continuous", seed=seed)
        return PreparedEnvSpec(FakeEnv(), FakeEnv(), info)


@pytest.fixture(params=["flax", "haiku"])
def model_builder_maker(request):
    if request.param == "haiku":
        pytest.importorskip("haiku")
    return importlib.import_module(
        f"model_builder.{request.param}.dpg.tqc_builder"
    ).model_builder_maker


def make_agent(maker, critic_num, **kwargs):
    options = {"n_support": N_SUPPORT, "quantile_drop": QUANTILE_DROP, "gamma": 0.9, **kwargs}
    return TQC(
        FakeEnvAdapter(),
        maker,
        critic_num=critic_num,
        optimizer_factory=make_optimizer_factory("adam"),
        replay_factory=lambda need: SimpleNamespace(
            series_spec=lambda: {key: (1, 1) for key in need.observation_space},
            sample_series=lambda *_: pytest.fail("the test supplies its own batch"),
        ),
        memory_backend="cpu",
        **options,
    )


def make_batch():
    rng = np.random.default_rng(0)
    return {
        "obses": {"unified_obs": rng.normal(size=(BATCH, 3)).astype(np.float32)},
        "actions": rng.uniform(-1, 1, size=(BATCH, 2)).astype(np.float32),
        "rewards": rng.normal(size=(BATCH, 1)).astype(np.float32),
        "nxtobses": {"unified_obs": rng.normal(size=(BATCH, 3)).astype(np.float32)},
        "terminateds": np.array([[0], [1], [0], [0]], np.float32),
    }


def known_quantiles(critic_num):
    """Distinct quantiles for every critic, shaped like the output of a critic ensemble."""
    rng = np.random.default_rng(1)
    return rng.normal(scale=3, size=(critic_num, BATCH, N_SUPPORT)).astype(np.float32)


def use_known_quantiles(agent):
    """Let the critic return its parameters, so that a test chooses the quantiles."""
    agent.critic = lambda critic_params, policy_params, key, obses, actions: critic_params


def all_finite(tree):
    return all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(jax.device_get(tree)))


@pytest.mark.parametrize("critic_num", CRITIC_NUMS)
def test_builder_makes_critic_num_critics(model_builder_maker, critic_num):
    """#186: both builders build ``critic_num`` critics of ``n_support`` quantiles each."""
    builder = model_builder_maker(
        OBSERVATION_SPACE, ACTION_SIZE, N_SUPPORT, None, critic_num=critic_num
    )
    _, critic, policy_params, critic_params = builder(jax.random.key(0))
    batch = make_batch()
    qnets = critic(critic_params, policy_params, None, batch["obses"], batch["actions"])

    assert len(qnets) == critic_num
    assert all(q.shape == (BATCH, N_SUPPORT) for q in qnets)
    # Independently initialized members, not one critic repeated.
    for index in range(1, critic_num):
        assert not np.allclose(qnets[0], qnets[index])


def test_builder_defaults_to_two_critics(model_builder_maker):
    """Callers that predate ``critic_num`` pass four arguments and still get two critics."""
    builder = model_builder_maker(OBSERVATION_SPACE, ACTION_SIZE, N_SUPPORT, None)
    _, critic, policy_params, critic_params = builder(jax.random.key(0))
    batch = make_batch()
    qnets = critic(critic_params, policy_params, None, batch["obses"], batch["actions"])
    assert qnets.shape == (2, BATCH, N_SUPPORT)


@pytest.mark.parametrize("mixture_type", ["truncated", "min"])
@pytest.mark.parametrize("critic_num", CRITIC_NUMS)
def test_agent_trains_with_critic_num_critics(model_builder_maker, critic_num, mixture_type):
    """#186: ``TQC`` passes ``critic_num`` to its networks, and one compiled update trains them."""
    agent = make_agent(model_builder_maker, critic_num, mixture_type=mixture_type)
    batch = make_batch()
    key = jax.random.key(1)

    qnets = agent.critic(
        agent.critic_params, agent.policy_params, None, batch["obses"], batch["actions"]
    )
    assert qnets.shape == (critic_num, BATCH, N_SUPPORT)

    targets = agent._target(
        agent.policy_params,
        agent.target_critic_params,
        batch["rewards"],
        batch["nxtobses"],
        1 - batch["terminateds"],
        key,
        0.1,
    )
    kept = critic_num * N_SUPPORT - critic_num if mixture_type == "truncated" else N_SUPPORT
    assert targets.shape == (BATCH, kept)
    assert all_finite(targets)

    before = jax.device_get((agent.policy_params, agent.critic_params))
    # Step 1 updates the actor too; diagnostics add the metrics of every critic.
    plan = agent._update_plan([agent._update_flags(1, diagnostics=True)])
    batch["obs_series"] = jax.tree.map(
        lambda obs, nxt: np.stack((obs, nxt), axis=1), batch.pop("obses"), batch.pop("nxtobses")
    )
    report = agent._train_chunk(jax.tree.map(lambda value: value[None], batch), plan)
    after = jax.device_get((agent.policy_params, agent.critic_params))

    assert all_finite(report.metrics)
    assert "loss/actor_loss" in report.metrics
    logged = {name for name in report.metrics if name.endswith("/quantile_spread")}
    assert logged == {f"loss/critic{index}/quantile_spread" for index in range(1, critic_num + 1)}
    assert all_finite(after)
    for old, new in zip(before, after, strict=True):
        changed = jax.tree.map(lambda a, b: not np.array_equal(a, b), old, new)
        assert any(jax.tree.leaves(changed))
    # The leading axis of a critic parameter is the ensemble: each member must have been trained.
    for index in range(critic_num):
        changed = jax.tree.map(
            lambda a, b, index=index: not np.array_equal(a[index], b[index]), before[1], after[1]
        )
        assert any(jax.tree.leaves(changed))


@pytest.mark.parametrize("critic_num", CRITIC_NUMS)
def test_target_keeps_the_smallest_pooled_quantiles(model_builder_maker, critic_num):
    """The target drops the largest of all N * M quantiles, then applies the Bellman backup."""
    agent = make_agent(model_builder_maker, critic_num)
    use_known_quantiles(agent)
    batch = make_batch()
    quantiles = known_quantiles(critic_num)
    targets = agent._target(
        agent.policy_params,
        quantiles,
        batch["rewards"],
        batch["nxtobses"],
        1 - batch["terminateds"],
        jax.random.key(1),
        0.0,
    )

    pooled = np.sort(np.concatenate(list(quantiles), axis=1), axis=1)
    kept = pooled[:, : critic_num * N_SUPPORT - critic_num]
    assert agent.quantile_drop == critic_num
    np.testing.assert_allclose(
        targets, batch["rewards"] + 0.9 * (1 - batch["terminateds"]) * kept, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize("critic_num", CRITIC_NUMS)
def test_critic_loss_sums_every_critic(model_builder_maker, critic_num, diagnostics):
    """The critic loss is the sum over all N critics of their quantile Huber loss."""
    agent = make_agent(model_builder_maker, critic_num)
    use_known_quantiles(agent)
    batch = make_batch()
    quantiles = known_quantiles(critic_num)
    targets = np.random.default_rng(2).normal(size=(BATCH, 7)).astype(np.float32)
    loss, (priorities, _) = agent._critic_loss(
        quantiles,
        agent.policy_params,
        batch["obses"],
        batch["actions"],
        targets,
        1,
        jax.random.key(1),
        diagnostics,
    )

    taus = (np.arange(N_SUPPORT) + 0.5) / N_SUPPORT
    error = targets[None, :, :, None] - quantiles[:, :, None, :]
    huber = np.where(np.abs(error) <= 1, 0.5 * error**2, np.abs(error) - 0.5)
    # Per critic and sample: mean over the target quantiles, sum over the predicted ones.
    per_critic = (np.abs(taus - (error < 0)) * huber).mean(axis=2).sum(axis=2)
    np.testing.assert_allclose(loss, per_critic.mean(axis=1).sum(), rtol=1e-5)
    np.testing.assert_allclose(priorities, per_critic[0], rtol=1e-5)


@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize("critic_num", CRITIC_NUMS)
def test_actor_averages_every_quantile(model_builder_maker, critic_num, diagnostics):
    """Without entropy, the actor loss is minus the mean of all N * M quantiles, untruncated."""
    agent = make_agent(model_builder_maker, critic_num)
    use_known_quantiles(agent)
    quantiles = known_quantiles(critic_num)
    loss, _ = agent._actor_loss(
        agent.policy_params,
        quantiles,
        make_batch()["obses"],
        jax.random.key(1),
        0.0,
        diagnostics,
    )
    np.testing.assert_allclose(loss, -quantiles.mean(), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("critic_num", [0, -1])
def test_critic_num_must_be_positive(model_builder_maker, critic_num):
    with pytest.raises(ValueError, match="critic_num"):
        make_agent(model_builder_maker, critic_num)


@pytest.mark.parametrize(
    ("critic_num", "n_support", "quantile_drop", "dropped"),
    [
        (3, 25, 0.1, 8),  # The example of #186: round(7.5) of 75 quantiles.
        (5, 5, 0.0, 1),  # At least one quantile is dropped.
        (1, 5, 1.0, 4),  # Dropping everything leaves one quantile.
        (5, 5, 2.0, 24),  # So does dropping more than everything.
        (1, 1, 0.05, 0),  # A single quantile is never dropped.
    ],
)
def test_truncation_always_leaves_a_target(
    model_builder_maker, critic_num, n_support, quantile_drop, dropped
):
    """An empty target would make the critic loss the NaN mean of nothing."""
    agent = make_agent(
        model_builder_maker, critic_num, n_support=n_support, quantile_drop=quantile_drop
    )
    assert agent.quantile_drop == dropped

    batch = make_batch()
    targets = agent._target(
        agent.policy_params,
        agent.target_critic_params,
        batch["rewards"],
        batch["nxtobses"],
        1 - batch["terminateds"],
        jax.random.key(1),
        0.1,
    )
    assert targets.shape == (BATCH, critic_num * n_support - dropped)
    loss, _ = agent._critic_loss(
        agent.critic_params,
        agent.policy_params,
        batch["obses"],
        batch["actions"],
        targets,
        1,
        jax.random.key(2),
        False,
    )
    assert np.isfinite(loss)


def test_truncated_mixture_without_a_cut_keeps_everything():
    """A cut of zero drops nothing."""
    quantiles = [np.array([[3.0, 1.0]]), np.array([[2.0, 0.0]])]
    np.testing.assert_array_equal(truncated_mixture(quantiles, 0), [[0.0, 1.0, 2.0, 3.0]])
