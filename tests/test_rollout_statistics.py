"""Update-frozen observation normalization for on-policy learners (issue #209).

Author comments identify the accountable maintainer. Test implementation by Codex.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.checkpoint_store import FileCheckpointStore
from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C import base_class
from jaxbl.A2C.a2c import A2C
from jaxbl.core.epoch_buffer import encode_transition_flags
from jaxbl.core.normalization import RunningMeanStd, update_moments_masked
from jaxbl.core.rollout_stats import TrainingProgress
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.tppo import TPPO

GAMMA = 0.75
LR = 3e-4
SERIES = np.array([2, 4, 6, 8, 12], np.float32)
REWARDS = np.array([1, -1, 2, 3], np.float32)


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


# Author: ksjung (tinker495). #209 requires an exact no-op even before the first valid observation.
@pytest.mark.parametrize("count", [0, 7])
def test_all_reset_rows_preserve_every_moment(count):
    state = ({"x": np.float32([3, 4])}, {"x": np.float32([7, 2])}, np.float32(count))
    xs = {"x": np.full((2, 3, 2), np.nan, np.float32)}
    valid = np.zeros((2, 3), bool)
    actual = jax.jit(update_moments_masked)(xs, valid, *state)
    jax.tree.map(np.testing.assert_array_equal, actual, state)
    # The nonzero means must not reintroduce nonzero inputs on cleared rows.
    cleared = {"x": np.zeros_like(xs["x"])}
    obs, successor, _ = jax.jit(A2C._normalize_rollout)(cleared, cleared, valid, state)
    np.testing.assert_array_equal(obs["x"], cleared["x"])
    np.testing.assert_array_equal(successor["x"], cleared["x"])


# Author: ksjung (tinker495). #209 counts each valid worker/time row once, with no initial variance
# weight. A second, differently sized batch must match the pooled population moments.
def test_masked_parallel_moments_ignore_nan_and_merge_across_rollouts():
    rms = RunningMeanStd(epsilon=0, shapes={"scalar": (), "matrix": (2, 2)})
    valid = np.array([[True, False, True], [False, True, True]])
    x = np.array([[1, np.nan, 3], [np.nan, 5, 7]], np.float32)
    xs = {"scalar": x, "matrix": x[..., None, None] + np.arange(4, dtype=np.float32).reshape(2, 2)}
    update = jax.jit(update_moments_masked)
    state = update(xs, valid, rms.means, rms.vars, rms.count)
    for key, values in xs.items():
        np.testing.assert_array_equal(state[0][key], values[valid].mean(axis=0))
        np.testing.assert_array_equal(state[1][key], values[valid].var(axis=0))
    assert state[2] == 4

    more = {"scalar": np.float32([12, 6]), "matrix": np.arange(8, dtype=np.uint8).reshape(2, 2, 2)}
    means, variances, count = update(more, np.ones(2, bool), *state)
    assert count == 6
    for key, values in xs.items():
        pooled = np.concatenate((values[valid], more[key])).astype(np.float64)
        np.testing.assert_allclose(means[key], pooled.mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(variances[key], pooled.var(axis=0), rtol=1e-6)


def linear_model(observation_space, action_size, action_type, policy_kwargs):
    def actor(params, key, obs):
        x = params * obs["x"]
        if action_type == "continuous":
            return x, jnp.zeros_like(x)
        return jnp.concatenate((x, -x), axis=-1)

    def critic(params, actor_params, key, obs):
        return params * sum(obs.values())

    def build(key, print_model=False):
        return actor, critic, jnp.ones(1, jnp.float32), jnp.ones(1, jnp.float32)

    return build


def learner(monkeypatch, algo=PPO, env=None, env_type="SingleEnv", continuous=False, **kwargs):
    if continuous:
        info = (env, None, {"x": (1,), "y": (1,)}, [1], 1, env_type, "continuous")
    else:
        info = (env, None, {"x": (1,)}, [2], 1, env_type, "discrete")
    monkeypatch.setattr(base_class, "get_local_env_info", lambda *a, **kw: info)
    if algo is not A2C:
        kwargs = dict(lamda=1.0, minibatch_size=4, epoch_num=1) | kwargs
    return algo(
        None,
        linear_model,
        memory_backend="cpu",
        optimizer_factory=make_optimizer_factory("adam"),
        checkpoint_store=FileCheckpointStore(),
        batch_size=4,
        gamma=GAMMA,
        learning_rate=LR,
        obs_rms_norm=True,
        **kwargs,
    )


def log_policy(x):
    logits = np.stack((x, -x), axis=-1)
    return logits - np.logaddexp(x, -x)[..., None]


def rollout(algo=PPO, valid=None):
    valid = np.ones((1, 4), bool) if valid is None else valid
    obs = np.where(valid, SERIES[None, :-1], np.nan)
    successor = np.where(valid, SERIES[None, 1:], np.nan)
    batch = dict(
        obses={"x": obs[..., None]},
        nxtobses={"x": successor[..., None]},
        rewards=np.where(valid, REWARDS[None], np.nan),
        actions=np.zeros((1, 4, 1), np.int32),
        flags=encode_transition_flags(np.zeros_like(valid), np.zeros_like(valid), valid),
    )
    if algo is not A2C:
        # The rollout policy sees mean 0 and variance 1 before its first update.
        policy = np.where(valid[..., None], log_policy(SERIES[:-1] / 1.01), np.nan)
        batch["old_policy"] = (policy[..., :1], policy)
    return batch


def discounted_targets(rewards, bootstrap):
    targets = []
    for reward in reversed(rewards):
        bootstrap = reward + GAMMA * bootstrap
        targets.append(bootstrap)
    return np.array(targets[::-1])


# Author: ksjung (tinker495). #209 requires a single snapshot for the critic and every minibatch.
# With lambda=1, all interior values must cancel, leaving only the cutoff bootstrap.
@pytest.mark.parametrize("algo", [PPO, SPO, TPPO])
def test_gae_telescopes_under_new_snapshot_and_preserves_behavior(monkeypatch, algo):
    agent = learner(monkeypatch, algo)
    batch = rollout(algo)
    rms = agent.obs_rms
    data, _ = agent._preprocess(
        agent.actor_params,
        agent.critic_params,
        None,
        **batch,
        obs_rms_state=(rms.means, rms.vars, rms.count),
    )
    norm = (SERIES - SERIES[:-1].mean()) / (SERIES[:-1].std() + 0.01)
    expected = discounted_targets(REWARDS, norm[-1])
    np.testing.assert_allclose(data[0]["x"][:, 0], norm[:-1], atol=1e-6)
    np.testing.assert_allclose(data[2][:, 0], norm[:-1], atol=1e-6)
    np.testing.assert_allclose(data[3][:, 0], expected, atol=1e-6)
    np.testing.assert_allclose(data[-3][:, 0], expected - norm[:-1], atol=1e-6)
    old_logp, old_policy = (data[5], data[4]) if algo is TPPO else data[4]
    np.testing.assert_array_equal(old_logp, batch["old_policy"][0][0])
    np.testing.assert_array_equal(old_policy, batch["old_policy"][1][0])


# Author: ksjung (tinker495). #209 excludes invalid rows and all successors from the moment update.
# A unit-slope critic gives a closed-form loss for the first and only optimizer step.
@pytest.mark.parametrize("algo", [A2C, PPO, SPO, TPPO])
def test_learner_counts_valid_current_rows_and_isolates_nan(monkeypatch, algo):
    agent = learner(monkeypatch, algo)
    batch = rollout(algo, np.array([[False, True, True, True]]))
    with jax.transfer_guard("disallow"):
        loss = agent.train_step(0, batch=batch)
    rows = SERIES[1:-1]
    assert agent.obs_rms.count == len(rows)
    np.testing.assert_allclose(agent.obs_rms.means["x"], [rows.mean()])
    np.testing.assert_allclose(agent.obs_rms.vars["x"], [rows.var()])
    norm = (SERIES[1:] - rows.mean()) / (rows.std() + 0.01)
    targets = discounted_targets(REWARDS[1:], norm[-1])
    np.testing.assert_allclose(loss, np.mean((targets - norm[:-1]) ** 2), rtol=1e-6)
    for param in (agent.actor_params, agent.critic_params):
        assert np.isfinite(param).all()


# Author: ksjung (tinker495). #209 holds LR for every minibatch of the first nonempty rollout.
# A uniform behavior policy gives KL > 2 * desired_kl on every normalized row, so
# each later minibatch must reduce the rate by the documented factor of 1.5.
@pytest.mark.parametrize("algo", [PPO, SPO])
@pytest.mark.parametrize("joint", [False, True])
def test_adaptive_kl_waits_for_prior_observations(monkeypatch, algo, joint):
    agent = learner(
        monkeypatch,
        algo,
        desired_kl=0.01,
        joint_optimization=joint,
        minibatch_size=2,
        epoch_num=2,
    )
    batch = rollout(algo)
    uniform = np.full((1, 4, 2), -np.log(2), np.float32)
    batch["old_policy"] = (uniform[..., :1], uniform)
    agent.train_step(0, batch=rollout(algo, np.zeros((1, 4), bool)))
    assert agent.obs_rms.count == 0
    for update, expected in enumerate((LR, LR / 1.5**4)):
        agent.train_step(update + 1, batch=batch)
        assert agent.obs_rms.count == 4 * (update + 1)
        for state in agent._optimizer_states:
            if state is not None:
                np.testing.assert_allclose(state.hyperparams["learning_rate"], expected, rtol=1e-6)
                assert state.count == 4 * (update + 1)


# Author: ksjung (tinker495). #209 requires raw buffer entries and an unchanged acting snapshot at
# every step, even when stepping the next vector action before storing the current row.
@pytest.mark.parametrize("env_type", ["SingleEnv", "VectorizedEnv"])
def test_rollout_keeps_raw_endpoints_and_frozen_policy(monkeypatch, env_type):
    env = SimpleNamespace(index=0)
    agent = learner(monkeypatch, env=env, env_type=env_type)
    agent.obs_rms.update({"x": np.float32([[1], [5]])})
    initial = agent.obs_rms.to_state()

    def current_obs():
        return {"x": SERIES[env.index].reshape(1, 1)}

    def step(action):
        jax.tree.map(np.testing.assert_array_equal, agent.obs_rms.to_state(), initial)
        env.index += 1
        return {"x": SERIES[env.index : env.index + 1]}, 1.0, False, False, {}

    env.reset = lambda: ({"x": SERIES[:1]}, {})
    env.step = step
    env.current_obs = current_obs
    env.get_result = lambda: (current_obs(), np.ones(1), np.zeros(1, bool), np.zeros(1, bool), {})
    batches = []

    def collect(*args, **kwargs):
        batches.append(agent.buffer.get_buffer())
        return 0.0

    monkeypatch.setattr(agent, "train_step", collect)
    ctx = SimpleNamespace(
        pbar=range(4),
        logger_run=SimpleNamespace(log_metric=lambda *_: None),
        log_interval=100,
        eval_freq=None,
        progress=TrainingProgress(),
    )
    agent.run_training_loop(ctx)
    jax.tree.map(np.testing.assert_array_equal, agent.obs_rms.to_state(), initial)
    (batch,) = batches
    np.testing.assert_array_equal(batch["obses"]["x"][0, :, 0], SERIES[:-1])
    np.testing.assert_array_equal(batch["nxtobses"]["x"][0, :, 0], SERIES[1:])
    expected = log_policy((SERIES[:-1] - 3) / 2.01)
    np.testing.assert_allclose(batch["old_policy"][1][0], expected, atol=1e-6)
    assert agent._policy_actions({"x": np.float32([[2]])}).item() == 1


# Author: ksjung (tinker495). #209 keeps the existing checkpoint keys and restores the observation
# count so the next update pools new rows with the saved population.
def test_checkpoint_round_trip_and_continued_update(monkeypatch, tmp_path):
    agent = learner(monkeypatch)
    agent.train_step(0, batch=rollout())
    agent.save_params(tmp_path)
    saved = agent.checkpoint_store.restore(tmp_path).obs_rms_state
    assert set(saved) == {"means", "vars", "count"}
    assert saved["count"].dtype == np.float64
    assert saved["count"] == 4
    restored = learner(monkeypatch)
    restored.load_params(tmp_path)
    jax.tree.map(np.testing.assert_array_equal, restored.obs_rms.to_state(), saved)
    assert restored._policy_actions({"x": np.float32([[2]])}).item() == 1
    restored.train_step(1, batch=rollout(valid=np.array([[False, True, True, True]])))
    pooled = np.concatenate((SERIES[:-1], SERIES[1:-1]))
    assert restored.obs_rms.count == pooled.size
    np.testing.assert_allclose(restored.obs_rms.means["x"], [pooled.mean()], rtol=1e-6)
    np.testing.assert_allclose(restored.obs_rms.vars["x"], [pooled.var()], rtol=1e-6)


# Author: ksjung (tinker495). #209 requires logged continuous PPO updates to use the
# same valid-row snapshot for every key and both endpoints. A timeout still bootstraps
# from its own successor, even when the following reset-only row contains NaNs.
def test_continuous_ppo_diagnostics_with_timeout_and_masked_dict_observations(monkeypatch):
    agent = learner(monkeypatch, continuous=True)
    valid = np.array([[True, True, False, True]])
    timeout = np.array([[False, True, False, False]])
    obs = {"x": np.float32([2, 4, np.nan, 8]), "y": np.float32([1, -2, np.nan, 3])}
    successor = {"x": np.float32([4, 6, np.nan, 12]), "y": np.float32([-2, 5, np.nan, -1])}
    # Sample at the behavior mean with unit variance to give a known log density and KL.
    mu = obs["x"][None, :, None] / 1.01
    log_std = np.where(valid[..., None], np.float32(0), np.float32(np.nan))
    batch = dict(
        obses={key: x[None, :, None] for key, x in obs.items()},
        nxtobses={key: x[None, :, None] for key, x in successor.items()},
        actions=mu,
        old_policy=(log_std - np.float32(0.5 * np.log(2 * np.pi)), (mu, log_std)),
        rewards=np.where(valid, REWARDS[None], np.nan),
        flags=encode_transition_flags(np.zeros_like(valid), timeout, valid),
    )
    metrics = {}

    def log_metric(name, value, step):
        metrics[name] = value

    logger = SimpleNamespace(log_metric=log_metric)
    with jax.transfer_guard("disallow"):
        agent.train_step(1, logger_run=logger, log_interval=1, batch=batch)

    assert agent.obs_rms.count == 3
    current, bootstrap = {}, {}
    for key, x in obs.items():
        rows = x[valid[0]]
        mean, var = rows.mean(), rows.var()
        np.testing.assert_allclose(agent.obs_rms.means[key], [mean], rtol=1e-6)
        np.testing.assert_allclose(agent.obs_rms.vars[key], [var], rtol=1e-6)
        current[key] = (rows - mean) / (np.sqrt(var) + 0.01)
        bootstrap[key] = (successor[key][[1, 3]] - mean) / (np.sqrt(var) + 0.01)

    timeout_value, cutoff_value = sum(bootstrap.values())
    targets = np.concatenate(
        (
            discounted_targets(REWARDS[:2], timeout_value),
            discounted_targets(REWARDS[3:], cutoff_value),
        )
    )
    values = sum(current.values())
    critic_loss = np.mean((targets - values) ** 2)
    kl = 0.5 * np.square(mu[valid].ravel() - current["x"]).mean()
    assert all(np.isfinite(value).all() for value in metrics.values())
    np.testing.assert_allclose(metrics["loss/mean_target"], targets.mean(), rtol=1e-6)
    np.testing.assert_allclose(metrics["loss/critic_loss"], critic_loss, rtol=1e-6)
    np.testing.assert_allclose(metrics["loss/kl_divergence"], kl, rtol=1e-6)
