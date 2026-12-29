"""Rows that only reset a ``NEXT_STEP`` environment take no part in on-policy learning (issue #178).

Author: ksjung (tinker495)
Why: EnvPool ignores the action of the step after an episode end, after a life loss as well as after
a game over. A2C, PPO, SPO and TPPO trained on these rows as terminal transitions with reward 0: they
pulled the critic to 0, biased the advantage statistics and gave a policy gradient to an action that
the environment never saw.
What: the environment adapter flags every such row, the rollout loops carry the flag to the learner,
and there the row has no effect on advantages, losses, metrics, parameters or optimizer state. A
minibatch without any other row makes no update. The expected values come from the issue, from the same
computation on a batch without these rows, or from NumPy references written here, never from the
output of the learner.
"""

from __future__ import annotations

import sys
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env_builder.env_builder import EnvPoolVectorizedEnv
from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C.a2c import A2C
from jaxbl.A2C.base_class import (
    Actor_Critic_Policy_Gradient_Family,
    _device_rollout_step,
)
from jaxbl.core.env_protocols import PreparedEnvSpec, make_env_info
from jaxbl.core.epoch_buffer import (
    EpochBuffer,
    decode_transition_flags,
    encode_transition_flags,
)
from jaxbl.core.rollout_stats import DeviceEpisodeReports, TrainingProgress
from jaxbl.core.sebulba import Actor
from jaxbl.core.training_session import RunContext
from jaxbl.math.metrics import gaussian_metrics, rollout_metrics
from jaxbl.math.returns import (
    discount_with_terminated,
    get_gaes,
    masked_mean,
    normalize_advantage,
)
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.tppo import TPPO

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents" / "skills" / "perf-audit" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import perf_audit  # noqa: E402

OBS, WORKERS, STEPS, GAMMA, LAMBDA = 3, 4, 8, 0.9, 0.8
ALGOS = {"A2C": A2C, "PPO": PPO, "SPO": SPO, "TPPO": TPPO}
SURROGATES = ("PPO", "SPO", "TPPO")
every_algo = pytest.mark.parametrize("algo", ALGOS)
every_surrogate = pytest.mark.parametrize("algo", SURROGATES)
both_action_types = pytest.mark.parametrize("action_type", ["discrete", "continuous"])


# --- Scripted environments ----------------------------------------------------------------------


class NextStepEnv:
    """Vector environment that plays back given ``(step, worker)`` episode ends.

    As in EnvPool, the observation after an episode end is the terminal one, and the next step
    ignores its action and returns the first observation of the next episode.
    """

    def __init__(self, terminateds, truncateds, action_type="discrete"):
        self.terminateds, self.truncateds = terminateds, truncateds
        steps, workers = terminateds.shape
        rng = np.random.default_rng(5)
        self.obs = rng.normal(size=(steps + 1, workers, OBS)).astype(np.float32)
        self.rewards = rng.normal(size=(steps, workers)).astype(np.float32)
        self.step_count = 0
        self.env_info = make_env_info(
            {"unified_x": [OBS]},
            [2],
            action_type,
            worker_num=workers,
            core_env_type="VectorizedEnv",
        )

    def get_info(self):
        return self.env_info

    def current_obs(self):
        return {"unified_x": self.obs[self.step_count]}

    def reset(self, *, seed=None):
        self.step_count = 0
        return self.current_obs(), {}

    def step(self, action):
        pass

    def get_result(self):
        t = self.step_count
        self.step_count += 1
        return self.current_obs(), self.rewards[t], self.terminateds[t], self.truncateds[t], {}

    def autoreset_mask(self, terminateds, truncateds, infos):
        return terminateds | truncateds

    def close(self):
        pass


class TwoStepEnv:
    """Single environment whose episodes end after two steps, by termination and timeout in turn."""

    env_info = make_env_info({"unified_x": [OBS]}, [2], "discrete")
    observation_space = action_space = None

    def __init__(self):
        self.steps = 0

    def get_info(self):
        return self.env_info

    def _obs(self):
        return {"unified_x": np.full(OBS, self.steps, dtype=np.float32)}

    def reset(self, *, seed=None):
        return self._obs(), {}

    def step(self, action):
        self.steps += 1
        return self._obs(), 1.0, self.steps % 4 == 2, self.steps % 4 == 0, {}

    def close(self):
        pass


def small_model(observation_space, action_size, action_type, policy_kwargs):
    """Linear policy and value on one tanh layer that both share, as the CNN of the real models."""

    def actor(params, key, obs):
        out = jnp.tanh(obs["unified_x"] @ params["shared"]) @ params["out"]
        return (out, params["log_std"]) if action_type == "continuous" else out

    def critic(params, actor_params, key, obs):
        return jnp.tanh(obs["unified_x"] @ actor_params["shared"]) @ params["out"]

    def build(key, print_model=False):
        shared, out, value = (
            jax.random.normal(k, shape)
            for k, shape in zip(
                jax.random.split(key, 3), ((OBS, 8), (8, action_size[0]), (8, 1)), strict=True
            )
        )
        actor_params = {"shared": shared, "out": out}
        if action_type == "continuous":
            actor_params["log_std"] = jnp.zeros((1, action_size[0]))
        return actor, critic, actor_params, {"out": value}

    return build


def make_agent(algo, action_type="discrete", env=None, optimizer="adamw", **kwargs):
    if env is None:
        none = np.zeros((1, WORKERS), dtype=bool)
        env = NextStepEnv(none, none, action_type)
    spec = PreparedEnvSpec(env, copy(env), env.get_info())
    kwargs = {"batch_size": STEPS, "gamma": GAMMA, "learning_rate": 1e-2} | kwargs
    if algo in SURROGATES:
        kwargs = {"minibatch_size": 8, "epoch_num": 2, "lamda": LAMBDA} | kwargs
    return ALGOS[algo](
        SimpleNamespace(prepare_envs=lambda **_: spec),
        small_model,
        num_workers=env.get_info()["worker_num"],
        optimizer_factory=make_optimizer_factory(optimizer, weight_decay=0.1),
        memory_backend="cpu",
        **kwargs,
    )


# --- Batches ------------------------------------------------------------------------------------

# Two resets inside the rollout, one on its first row (the episode ended with the previous rollout)
# and one on its last row, after terminations and after timeouts.
TERMINATED = np.zeros((WORKERS, STEPS), dtype=bool)
TRUNCATED = np.zeros((WORKERS, STEPS), dtype=bool)
VALID = np.ones((WORKERS, STEPS), dtype=bool)
TERMINATED[0, 2] = TRUNCATED[1, 4] = TERMINATED[3, 6] = True
VALID[0, 3] = VALID[1, 5] = VALID[2, 0] = VALID[3, 7] = False


def make_batch(agent, valid=VALID, seed=0):
    """A random rollout that satisfies the data format of the learner."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(size=(WORKERS, STEPS, *shape)).astype(np.float32)

    batch = {
        "obs_series": {"unified_x": rng.normal(size=(WORKERS, STEPS + 1, OBS)).astype(np.float32)},
        "rewards": normal(),
        "flags": encode_transition_flags(TERMINATED, TRUNCATED, valid),
    }
    if agent.action_type == "discrete":
        logits = normal(2)
        distribution = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        batch["actions"] = rng.integers(0, 2, (WORKERS, STEPS, 1))
        log_prob = np.take_along_axis(distribution, batch["actions"], axis=-1)
    else:
        distribution = (normal(2), 0.1 * normal(2))
        batch["actions"] = distribution[0] + normal(2)
        log_prob = 0.1 * normal(1) - 3
    if agent._store_old_policy:
        batch["old_policy"] = (log_prob, distribution)
    return batch


def valid_entries(value):
    # The cutoff is shared with no action and must survive perturbations.
    return (
        VALID if value.shape[1] == STEPS else np.pad(VALID, ((0, 0), (0, 1)), constant_values=True)
    )


def perturb_ignored_rows(batch):
    """Change everything the learner stores for the ignored rows, except the flag itself."""

    def perturb(value):
        value = value.copy()
        ignored = ~valid_entries(value)
        value[ignored] = 1 - value[ignored] if value.dtype.kind == "i" else 3 - 7 * value[ignored]
        return value

    return {
        key: value if key == "flags" else jax.tree.map(perturb, value)
        for key, value in batch.items()
    }


def learner_state(agent):
    return (agent.actor_params, agent.critic_params, agent.actor_opt_state, agent.critic_opt_state)


def update(agent, batch):
    """One update from the current state of ``agent``: ``(new state, next key, metrics)``."""
    key = None if isinstance(agent, A2C) else jax.random.key_data(agent._train_key)
    *state, skipped, metrics = agent._train_step(
        *learner_state(agent), key, jnp.zeros((), dtype=jnp.int32), diagnostics=True, **batch
    )
    # Every planned update was either applied, which the optimizer counts, or skipped.
    applied = state[2].count - agent.actor_opt_state.count
    assert applied + skipped == agent._optimizer_updates_per_train_step()
    if key is None:
        return tuple(state), None, metrics
    return tuple(state[:-1]), state[-1], metrics


def preprocess(agent, batch):
    """Flattened rollout by name, from the preprocessing stage of a surrogate algorithm."""
    out = agent._preprocess(agent.actor_params, agent.critic_params, None, **batch)
    return {"obs": out[0]["unified_x"], "value": out[2], "targets": out[3], "adv": out[-3]}


def assert_identical(actual, expected):
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


def differs(a, b):
    return any(jax.tree.leaves(jax.tree.map(lambda x, y: bool(np.any(x != y)), a, b)))


# --- Environment adapter ------------------------------------------------------------------------


# Issue #178: the action after a life loss is ignored like the one after a game over, while a game,
# the unit of episode metrics, ends only without lives or by truncation.
def test_envpool_flags_life_loss_and_game_over_but_only_the_latter_ends_a_game():
    env = EnvPoolVectorizedEnv.__new__(EnvPoolVectorizedEnv)
    env._is_atari = True
    # Life loss, game over, timeout with lives left, ordinary step.
    terminateds = np.array([True, True, False, False])
    truncateds = np.array([False, False, True, False])
    infos = {"lives": np.array([3, 0, 2, 3])}
    assert env.autoreset_mask(terminateds, truncateds, infos).tolist() == [True, True, True, False]
    assert env.real_reset_mask(terminateds, truncateds, infos).tolist() == [
        False,
        True,
        True,
        False,
    ]


# The same claim against EnvPool itself: other actions on the flagged rows change nothing. The return
# of a whole game, summed here between game overs, is what the adapter still reports.
def test_envpool_ignores_the_action_of_every_flagged_row():
    pytest.importorskip("envpool")
    pytest.importorskip("ale_py")
    workers = 8
    env, twin = (
        EnvPoolVectorizedEnv("BreakoutNoFrameskip-v4", worker_num=workers, seed=3) for _ in range(2)
    )
    rng = np.random.default_rng(0)
    resetting = np.zeros(workers, dtype=bool)
    lives = np.zeros(workers, dtype=int)
    returns, finished, logged = np.zeros(workers), [], []
    logger = SimpleNamespace(log_metric=lambda name, value, step: logged.append((name, value)))
    after_life_loss = after_game_over = 0
    for _ in range(600):
        actions = rng.integers(0, env.env_info["action_size"][0], (workers, 1))
        results = []
        for e, a in ((env, actions), (twin, np.where(resetting[:, None], actions ^ 1, actions))):
            e.step(a)
            results.append(e.get_result())
        assert_identical(results[0][:4], results[1][:4])
        _, rewards, terminateds, truncateds, infos = results[0]
        assert not rewards[resetting].any()
        after_life_loss += int((resetting & (lives > 0)).sum())
        after_game_over += int((resetting & (lives == 0)).sum())
        returns += infos["reward"]
        ended = env.real_reset_mask(terminateds, truncateds, infos)
        finished.extend(returns[ended])
        returns[ended] = 0
        env.log_metrics(logger, 0, flush=False)
        lives = infos["lives"]
        resetting = env.autoreset_mask(terminateds, truncateds, infos)
    env.log_metrics(logger, 0)
    assert after_life_loss and after_game_over
    assert dict(logged)["rollout/original_reward"] == pytest.approx(np.mean(finished))


# --- Flags --------------------------------------------------------------------------------------


# One uint8 per transition takes the place of two boolean arrays, so the mask adds no transfer. A
# reset-only row reads as terminal: no bootstrap, no continuation.
def test_flags_are_one_byte_and_round_trip():
    terminated, truncated, valid = np.array(np.meshgrid(*[[False, True]] * 3)).reshape(3, -1)
    flags = encode_transition_flags(terminated, truncated, valid)
    assert flags.dtype == np.uint8
    decoded = jax.jit(decode_transition_flags)(flags)
    assert_identical(decoded, (terminated | ~valid, truncated, valid))

    buffer = EpochBuffer(1, {"unified_x": [OBS]}, len(flags), [1])
    obs = {"unified_x": np.zeros((len(flags), OBS), dtype=np.float32)}
    zeros = np.zeros(len(flags), dtype=np.float32)
    buffer.add(obs, zeros[:, None], zeros, flags)
    batch = buffer.get_series(obs)
    assert set(batch) == {"obs_series", "actions", "rewards", "flags"}
    assert batch["flags"].dtype == np.uint8
    assert_identical(batch["flags"][:, 0], flags)


# --- Rollout loops ------------------------------------------------------------------------------


class Bar(list):
    def set_description(self, description):
        pass


def run_loop(agent, loop, iterations, log_metric=lambda *_: None, log_interval=10**9):
    """Run a rollout loop outside a training session and return its progress."""
    progress = TrainingProgress()
    getattr(agent, loop)(
        SimpleNamespace(
            pbar=Bar(iterations),
            logger_run=SimpleNamespace(log_metric=log_metric),
            log_interval=log_interval,
            eval_freq=None,
            progress=progress,
        )
    )
    return progress


def collect(agent, loop, iterations):
    """Run a rollout loop without updates and return its batches."""
    batches = []

    def train_step(*_, **__):
        batches.append(agent.buffer.get_series())
        return 0.0

    agent.train_step = train_step
    return batches, run_loop(agent, loop, iterations)


# The flag outlives the rollout: worker 0 ends an episode on the last row of the first rollout, so
# the first row of the second one only resets it. An episode end reported on a reset-only row
# belongs to no episode and does not flag the row after it.
@every_algo
def test_reset_row_is_flagged_across_the_rollout_boundary(algo):
    terminateds = np.zeros((2 * STEPS, WORKERS), dtype=bool)
    truncateds = np.zeros((2 * STEPS, WORKERS), dtype=bool)
    terminateds[STEPS - 1, 0] = truncateds[STEPS - 1, 1] = truncateds[2, 2] = True
    terminateds[4:6, 3] = True
    expected = np.ones((2 * STEPS, WORKERS), dtype=bool)
    expected[STEPS, 0] = expected[STEPS, 1] = expected[3, 2] = expected[5, 3] = False

    env = NextStepEnv(terminateds, truncateds)
    agent = make_agent(algo, env=env)
    batches, progress = collect(
        agent, "learn_VectorizedEnv", range(0, 2 * STEPS * WORKERS, WORKERS)
    )
    assert len(batches) == 2
    terminal, timeout, valid = decode_transition_flags(
        np.concatenate([batch["flags"] for batch in batches], axis=1).T
    )
    assert_identical(valid, expected)
    assert_identical(terminal, terminateds | ~expected)
    assert_identical(timeout, truncateds)
    assert progress.env_steps == expected.sum()
    # The successor of a timeout is its own last observation, not the first one of the next episode.
    assert_identical(batches[0]["obs_series"]["unified_x"][1, -1], env.obs[STEPS, 1])


# The compiled step of the device rollout produces the same flags; it has to read the mask of the
# current step before the episode statistics replace it with that of the next one.
def test_device_rollout_step_flags_the_row_after_an_episode_end():
    terminateds = np.array([[True, False], [True, False], [False, False], [False, False]])
    truncateds = np.array([[False, False], [False, True], [False, False], [False, False]])
    expected = np.array([[True, True], [False, True], [True, False], [True, True]])
    state = (jnp.zeros(2), jnp.zeros(2, dtype=jnp.int32), jnp.zeros(2, dtype=bool))
    transitions = jnp.zeros((), dtype=jnp.int32)
    for terminated, truncated, valid in zip(terminateds, truncateds, expected, strict=True):
        terminated, truncated = jnp.asarray(terminated), jnp.asarray(truncated)
        state, transitions, _, flags, _ = _device_rollout_step(
            state, transitions, jnp.ones(2), terminated, truncated, terminated | truncated
        )
        assert flags.dtype == jnp.uint8
        assert_identical(decode_transition_flags(flags), (terminated | ~valid, truncated, valid))
    assert int(transitions) == expected.sum()


# A single environment is reset explicitly between two steps, so all of its rows are real.
def test_single_environment_has_only_valid_rows():
    agent = make_agent("PPO", env=TwoStepEnv())
    (batch,), progress = collect(agent, "learn_SingleEnv", range(STEPS))
    terminal, timeout, valid = decode_transition_flags(batch["flags"][0])
    assert valid.all()
    assert np.flatnonzero(terminal).tolist() == [1, 5]
    assert np.flatnonzero(timeout).tolist() == [3, 7]
    assert progress.env_steps == STEPS


# --- Advantages ---------------------------------------------------------------------------------


def reference_gae(rewards, terminated, truncated, valid, values, next_values):
    """Definition of GAE(lambda), one step at a time; 0 on ignored rows."""
    adv = np.zeros(rewards.shape)
    for worker, step in np.ndindex(rewards.shape):
        discount = 1.0
        for t in range(step, rewards.shape[1]):
            if not valid[worker, t]:
                break
            bootstrap = (values if truncated[worker, t] else next_values)[worker, t]
            bootstrap = 0.0 if terminated[worker, t] else bootstrap
            adv[worker, step] += discount * (
                rewards[worker, t] + GAMMA * bootstrap - values[worker, t]
            )
            if terminated[worker, t] or truncated[worker, t]:
                break
            discount *= GAMMA * LAMBDA
    return adv


def with_known_critic(agent):
    """Make the first observation feature the value."""
    agent.critic = lambda critic_params, actor_params, key, obs: obs["unified_x"][..., :1]
    return agent


# A timeout bootstraps from the value of its own observation (epic #207), a termination does not, and
# neither passes a reset-only row.
@every_surrogate
def test_advantages_bootstrap_timeouts_and_stop_at_resets(algo):
    agent = with_known_critic(make_agent(algo))
    batch = make_batch(agent)
    values = batch["obs_series"]["unified_x"][:, :-1, 0]
    adv = reference_gae(
        batch["rewards"],
        TERMINATED,
        TRUNCATED,
        VALID,
        values,
        batch["obs_series"]["unified_x"][:, 1:, 0],
    )
    out = preprocess(agent, batch)
    np.testing.assert_allclose(out["adv"][:, 0], adv.ravel(), rtol=1e-5, atol=1e-6)
    targets = (values + adv)[VALID]
    np.testing.assert_allclose(out["targets"][VALID.ravel(), 0], targets, rtol=1e-5, atol=1e-6)


# The mask alone ends the recursion: the caller need not mark an ignored row as terminal.
def test_gae_stops_at_ignored_rows_without_a_terminal_flag():
    no = np.zeros(3, dtype=bool)
    values = np.zeros((3, 1), dtype=np.float32)
    rewards = np.array([1.0, 5.0, 2.0], dtype=np.float32)
    valid = np.array([True, False, True])
    adv = get_gaes(rewards, no, no, values, values, 1.0, 1.0, valid)
    assert adv[:, 0].tolist() == [1.0, 0.0, 2.0]


# A2C uses the discounted return, which bootstraps after the last row as well.
def test_returns_bootstrap_timeouts_and_stop_at_resets():
    rng = np.random.default_rng(3)
    rewards, values, next_values = rng.normal(size=(3, WORKERS, STEPS)).astype(np.float32)
    expected = np.zeros((WORKERS, STEPS))
    for worker, step in np.argwhere(VALID):
        discount = 1.0
        for t in range(step, STEPS):
            expected[worker, step] += discount * rewards[worker, t]
            discount *= GAMMA
            if TERMINATED[worker, t]:
                break
            if TRUNCATED[worker, t]:
                expected[worker, step] += discount * values[worker, t]
                break
            if t == STEPS - 1:
                expected[worker, step] += discount * next_values[worker, t]
    # Data of an ignored row must not matter, however large it is.
    rewards[~VALID] = 1e6
    actual = jax.vmap(discount_with_terminated, in_axes=(0, 0, 0, 0, 0, None, 0))(
        rewards, TERMINATED, TRUNCATED, values[..., None], next_values[..., None], GAMMA, VALID
    )
    np.testing.assert_allclose(actual[..., 0], expected, rtol=1e-5, atol=1e-6)


def reference_normalized(adv, valid):
    """Zero mean and unit population standard deviation over the valid rows only."""
    out = np.zeros_like(adv)
    out[valid] = (adv[valid] - adv[valid].mean()) / (adv[valid].std() + 1e-6)
    return out


def test_normalization_uses_only_the_valid_rows():
    adv = np.array([[1.0], [100.0], [2.0], [6.0]], dtype=np.float32)
    valid = np.array([[True], [False], [True], [True]])
    # Mean 3 and variance (4 + 1 + 9) / 3.
    expected = np.array([[-2.0], [0.0], [-1.0], [3.0]]) / np.sqrt(14 / 3)
    np.testing.assert_allclose(normalize_advantage(adv, valid), expected, rtol=1e-5)
    assert_identical(normalize_advantage(adv, np.zeros_like(valid)), np.zeros_like(adv))


@every_surrogate
def test_batch_scope_normalizes_the_rollout(algo):
    agent = make_agent(algo, gae_normalize=True, gae_normalize_scope="batch")
    batch = make_batch(agent)
    out = preprocess(agent, batch)
    # The targets still hold the raw advantages.
    raw = np.asarray(out["targets"] - out["value"], dtype=np.float64)
    expected = reference_normalized(raw, VALID.reshape(-1, 1))
    np.testing.assert_allclose(out["adv"], expected, rtol=1e-4, atol=1e-5)


@every_surrogate
def test_minibatch_scope_normalizes_each_minibatch(algo):
    agent = make_agent(algo, gae_normalize=True, gae_normalize_scope="minibatch")
    batch = make_batch(agent)
    raw = preprocess(agent, batch)
    raw_adv = {bytes(np.asarray(o)): float(a[0]) for o, a in zip(raw["obs"], raw["adv"])}
    seen = []
    actor_loss = agent._actor_loss
    adv_index = 5 if algo == "TPPO" else 4

    def spy(*args):
        jax.debug.callback(
            lambda *values: seen.append([np.array(value) for value in values]),
            args[1]["unified_x"],
            args[adv_index],
            args[-1],
        )
        return actor_loss(*args)

    agent._actor_loss = spy
    update(agent, batch)
    jax.effects_barrier()
    assert len(seen) == agent.epoch_num * WORKERS * STEPS // agent.minibatch_size
    for obs, adv, valid in seen:
        expected = reference_normalized(np.array([[raw_adv[bytes(o)]] for o in obs]), valid)
        np.testing.assert_allclose(adv, expected, rtol=1e-4, atol=1e-5)


# --- Losses and updates -------------------------------------------------------------------------

VARIANTS = {
    "plain": {},
    "shaped": {"use_entropy_adv_shaping": True},
}


# Zero change, not a small one: what a reset-only row holds must not reach anything.
@pytest.mark.parametrize("variant", VARIANTS)
@both_action_types
@every_algo
def test_ignored_rows_do_not_change_the_update(algo, action_type, variant):
    kwargs = dict(VARIANTS[variant])
    if variant == "shaped" and algo in SURROGATES:
        kwargs |= {"gae_normalize": True, "gae_normalize_scope": "minibatch"}
    if variant == "shaped" and algo in ("PPO", "SPO"):
        kwargs |= {"desired_kl": 0.01}
    agent = make_agent(algo, action_type, **kwargs)
    batch = make_batch(agent)
    perturbed = perturb_ignored_rows(batch)
    assert_identical(
        jax.tree.map(lambda value: value[valid_entries(value)], perturbed),
        jax.tree.map(lambda value: value[valid_entries(value)], batch),
    )
    state, key, metrics = update(agent, batch)
    assert differs(state[:2], learner_state(agent)[:2])
    assert all(np.isfinite(value) for value in metrics.values())
    assert_identical(update(agent, perturbed), (state, key, metrics))
    if algo in SURROGATES:
        assert_identical(preprocess(agent, perturbed)["adv"], preprocess(agent, batch)["adv"])

    # The comparison can fail: the same change matters once the rows count as real.
    flags = encode_transition_flags(TERMINATED, TRUNCATED, True)
    real, *_ = update(agent, batch | {"flags": flags})
    changed, *_ = update(agent, perturbed | {"flags": flags})
    assert differs(real, changed)


def poison_ignored_rows(batch):
    """Make everything stored for the ignored rows unusable: NaN, or an action out of range."""

    def poison(value):
        value = value.copy()
        value[~valid_entries(value)] = 99 if value.dtype.kind == "i" else np.nan
        return value

    return {
        key: value if key == "flags" else jax.tree.map(poison, value)
        for key, value in batch.items()
    }


# A zero weight in the loss is not enough: the gradient multiplies it by the derivative at the row,
# and 0 * NaN is NaN. The minibatches here mix valid and ignored rows.
@pytest.mark.parametrize("variant", VARIANTS)
@both_action_types
@every_algo
def test_invalid_numbers_in_ignored_rows_do_not_reach_the_update(algo, action_type, variant):
    kwargs = dict(VARIANTS[variant])
    if variant == "shaped" and algo in SURROGATES:
        kwargs |= {"gae_normalize": True}
    agent = make_agent(algo, action_type, **kwargs)
    batch = make_batch(agent)
    poisoned = poison_ignored_rows(batch)
    assert np.isnan(poisoned["obs_series"]["unified_x"][:, :-1][~VALID]).all()
    result = update(agent, poisoned)
    assert all(np.isfinite(value).all() for value in jax.tree.leaves(result))
    # The test below ties the losses and gradients of this batch to those without the rows.
    assert_identical(result, update(agent, batch))


# Exclusion means that losses, metrics and gradients are those of the batch without the rows.
@both_action_types
@every_algo
def test_masked_losses_equal_those_of_the_remaining_rows(algo, action_type):
    agent = make_agent(algo, action_type)
    batch = make_batch(agent)
    valid = VALID.reshape(-1, 1)
    rng = np.random.default_rng(1)
    adv, old_value, target = rng.normal(size=(3, valid.size, 1)).astype(np.float32)
    current = jax.tree.map(lambda x: x[:, :-1], batch["obs_series"])
    flat = jax.tree.map(
        lambda value: value.reshape(-1, *value.shape[2:]), {**batch, "obs_series": current}
    )
    old_policy = ()
    if algo == "TPPO":
        old_policy = (flat["old_policy"][1], flat["old_policy"][0])
    elif algo in SURROGATES:
        old_log_prob, distribution = flat["old_policy"]
        if action_type == "continuous":
            distribution = (distribution[0], np.exp(distribution[1]))
        old_policy = ((old_log_prob, distribution),)
    actor_args = (flat["obs_series"], flat["actions"], *old_policy, adv)
    critic_args = (flat["obs_series"], *((old_value,) if algo in SURROGATES else ()), target)

    def losses(actor_args, critic_args, valid):
        actor = jax.value_and_grad(agent._actor_loss, has_aux=True)(
            agent.actor_params, *actor_args, None, valid
        )
        critic = jax.value_and_grad(agent._critic_loss)(
            agent.critic_params, agent.actor_params, *critic_args, None, valid
        )
        return actor, critic

    rows = VALID.ravel()
    kept = jax.tree.map(lambda value: value[rows], (actor_args, critic_args))
    jax.tree.map(
        lambda actual, expected: np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6),
        losses(actor_args, critic_args, valid),
        losses(*kept, valid[rows]),
    )


# Same for the rollout diagnostics, against NumPy on the remaining rows.
def test_rollout_metrics_describe_the_valid_rows():
    rng = np.random.default_rng(2)
    valid = VALID.reshape(-1, 1)
    values, targets, adv = rng.normal(size=(3, valid.size, 1)).astype(np.float32)
    v, t, a = values[valid], targets[valid], adv[valid]
    expected = {
        "loss/explained_variance": 1 - np.var(t - v) / np.var(t),
        "loss/value_mean": v.mean(),
        "loss/value_std": v.std(),
        "loss/mean_target": t.mean(),
        "loss/target_std": t.std(),
        "loss/advantage_mean": a.mean(),
        "loss/advantage_std": a.std(),
    }
    actual = rollout_metrics(values, targets, adv, valid)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_allclose(actual[name], value, rtol=1e-4, atol=1e-6, err_msg=name)


# A policy may have one standard deviation per row; the extrema must skip the ignored ones too.
def test_gaussian_metrics_skip_ignored_rows():
    log_std = np.array([[0.0, 1.0], [9.0, -9.0], [-1.0, 0.5]], dtype=np.float32)
    actual = gaussian_metrics(log_std, np.array([[True], [False], [True]]))
    kept = log_std[[0, 2]]
    for name, value in {
        "loss/log_std_mean": kept.mean(),
        "loss/log_std_min": -1.0,
        "loss/log_std_max": 1.0,
        "loss/policy_std_mean": np.exp(kept).mean(),
        "loss/policy_std_min": np.exp(-1.0),
        "loss/policy_std_max": np.exp(1.0),
    }.items():
        np.testing.assert_allclose(actual[name], value, rtol=1e-5, err_msg=name)


# Without a valid row there is nothing to describe: every statistic is 0 instead of NaN or the
# exponential of a made-up 0. Constant targets still have no explained variance.
def test_an_empty_rollout_logs_zeros():
    agent = make_agent("A2C", "continuous")
    *_, metrics = update(agent, make_batch(agent, valid=np.zeros_like(VALID)))
    losses = {name: float(value) for name, value in metrics.items() if name.startswith("loss/")}
    assert {"loss/explained_variance", "loss/policy_std_min", "loss/policy_std_max"} <= set(losses)
    assert losses == dict.fromkeys(losses, 0.0)
    assert all(np.isfinite(value) for value in metrics.values())

    ones = np.ones((4, 1), dtype=np.float32)
    metrics = rollout_metrics(ones, ones, ones, np.array([[True], [False], [True], [True]]))
    assert np.isnan(metrics["loss/explained_variance"])


# [B] against [B, 1] would broadcast to [B, B] without an error.
def test_masked_mean_rejects_a_misaligned_mask():
    with pytest.raises(ValueError, match="align"):
        masked_mean(jnp.ones(4), jnp.ones((4, 1), dtype=bool))


# --- Minibatches without a valid row ------------------------------------------------------------


# Zero gradients are not enough: Adam moves by its momentum and AdamW decays the weights. The
# schedule and the KL-adaptive learning rate must not advance either, only the PRNG key.
@pytest.mark.parametrize(
    "algo, schedule",
    [(algo, "annealed") for algo in ALGOS] + [("PPO", "adaptive"), ("SPO", "adaptive")],
)
@both_action_types
def test_an_empty_batch_changes_nothing_but_the_key(algo, action_type, schedule):
    agent = make_agent(
        algo,
        action_type,
        **({"desired_kl": 0.01} if schedule == "adaptive" else {"lr_annealing": True}),
    )
    agent.prepare_run(10 * WORKERS * STEPS)
    batch = make_batch(agent)
    state, key, _ = update(agent, batch)
    agent.actor_params, agent.critic_params, agent.actor_opt_state, agent.critic_opt_state = state
    # The state has momentum, so one more update moves the parameters.
    moved, next_key, _ = update(agent, batch)
    assert differs(moved[0], state[0]) and differs(moved[1], state[1])

    empty = make_batch(agent, valid=np.zeros_like(VALID))
    kept, empty_key, metrics = update(agent, empty)
    assert_identical(kept, state)
    assert_identical(empty_key, next_key)
    for name in ("loss/critic_loss", "loss/actor_loss", "loss/entropy_loss"):
        assert metrics[name] == 0, name
    if key is not None:
        assert differs(empty_key, jax.random.key_data(agent._train_key))


def isolated_steps(batch):
    """Independent one-step rollouts for masks with no consecutive valid actions.

    Each real action needs a cutoff for its bootstrap even when the next row is ignored.
    Keep the worker-major order used by the permutation and the NumPy reference.
    """
    steps = dict(batch)
    series = steps.pop("obs_series")
    steps = jax.tree.map(lambda x: x.reshape(-1, 1, *x.shape[2:]), steps)
    steps["obs_series"] = {
        key: np.stack((x[:, :-1], x[:, 1:]), axis=2).reshape(-1, 2, *x.shape[2:])
        for key, x in series.items()
    }
    return steps


# With one valid row, one minibatch per epoch makes an update. The logged losses are those of that
# minibatch, not diluted by the empty ones.
@every_surrogate
def test_empty_minibatches_make_no_update_and_do_not_dilute_the_losses(algo):
    # A learning rate of 0 keeps the loss of the valid row the same in every epoch.
    agent = with_known_critic(make_agent(algo, optimizer="adam", learning_rate=0.0))
    valid = np.zeros_like(VALID)
    valid[2, 4] = True
    batch = make_batch(agent, valid=valid)
    before = agent.critic_opt_state.count
    state, _, metrics = update(agent, isolated_steps(batch))
    assert state[2].count == state[3].count == before + agent.epoch_num
    # The value equals the old value, so its clipped and unclipped errors are both the advantage.
    delta = (
        batch["rewards"][2, 4]
        + GAMMA * batch["obs_series"]["unified_x"][2, 5, 0]
        - batch["obs_series"]["unified_x"][2, 4, 0]
    )
    np.testing.assert_allclose(metrics["loss/critic_loss"], delta**2, rtol=1e-4)
    np.testing.assert_allclose(metrics["loss/advantage_mean"], delta, rtol=1e-4)


def planned_minibatches(agent):
    """Rows of every minibatch, ``(epoch, minibatch, row)``.

    The learner splits its key once for the shuffle of an epoch and once for each minibatch.
    """
    key, epochs = agent._train_key, []
    rows = WORKERS * STEPS
    for _ in range(agent.epoch_num):
        shuffle, key = jax.random.split(key)
        epochs.append(np.asarray(jax.random.permutation(shuffle, rows)))
        for _ in range(rows // agent.minibatch_size):
            _, key = jax.random.split(key)
    return np.stack(epochs).reshape(agent.epoch_num, -1, agent.minibatch_size)


# Shuffling spreads the valid rows differently in every epoch. Each applied update has the same
# weight in the logged loss: 30 updates in epochs of 7, 7, 8 and 8 are not 4 equal epochs.
@every_surrogate
def test_logged_losses_average_the_applied_updates_over_all_epochs(algo):
    # A learning rate of 0 makes the loss of a row the same in every epoch.
    agent = with_known_critic(
        make_agent(algo, optimizer="adam", learning_rate=0.0, minibatch_size=4, epoch_num=4)
    )
    valid = np.arange(WORKERS * STEPS).reshape(WORKERS, STEPS) % 2 == 0
    for seed in range(500):
        agent._train_key = jax.random.PRNGKey(seed)
        minibatches = planned_minibatches(agent)
        weights = valid.ravel()[minibatches]
        applied = weights.any(-1)
        if sorted(applied.sum(-1)) == [7, 7, 8, 8]:
            break
    else:
        pytest.fail("No seed gives epochs of 7, 7, 8 and 8 updates")

    batch = make_batch(agent, valid=valid)
    # The value equals the old value, so the loss of a row is the square of its advantage.
    adv = reference_gae(
        batch["rewards"],
        TERMINATED,
        TRUNCATED,
        valid,
        batch["obs_series"]["unified_x"][:, :-1, 0],
        batch["obs_series"]["unified_x"][:, 1:, 0],
    )
    row_losses = np.square(adv.ravel()[minibatches]) * weights
    losses = row_losses.sum(-1) / np.maximum(weights.sum(-1), 1)
    expected = losses[applied].mean()
    epoch_means = losses.sum(-1) / applied.sum(-1)
    assert abs(epoch_means.mean() - expected) > 1e-3 * expected
    state, _, metrics = update(agent, isolated_steps(batch))
    assert state[2].count == state[3].count == 30
    np.testing.assert_allclose(metrics["loss/critic_loss"], expected, rtol=1e-5)


# --- Progress -----------------------------------------------------------------------------------


# With one worker, one step per rollout and an episode end on every step, every second rollout holds
# only a reset. The reported updates are those that the optimizer has made at that moment, at every
# log boundary and at the end of the run.
@pytest.mark.parametrize("log_interval", [1, 3, 10**9])
@every_algo
def test_progress_counts_only_the_applied_updates(algo, log_interval):
    steps = 5
    ends = np.ones((steps, 1), dtype=bool)
    kwargs = {"minibatch_size": 1} if algo in SURROGATES else {}
    agent = make_agent(algo, env=NextStepEnv(ends, ~ends), batch_size=1, **kwargs)
    reported = []

    def log_metric(name, value, step):
        if name == "progress/update_steps":
            assert value == agent.actor_opt_state.count == agent.critic_opt_state.count
            reported.append(value)

    progress = run_loop(agent, "learn_VectorizedEnv", range(steps), log_metric, log_interval)
    # Rollouts 0, 2 and 4 hold a real step.
    assert progress.update_steps == 3 * agent._optimizer_updates_per_train_step()
    assert reported[-1] == progress.update_steps
    assert len(reported) == {1: steps, 3: 2}.get(log_interval, 1)


@pytest.fixture
def audit(monkeypatch, tmp_path):
    """Factory for audits of a profiled window, whose hooks are gone after the test."""
    for owner, name in (
        (perf_audit._run, "_build_agent"),
        (perf_audit._run, "make_progress"),
        (TrainingProgress, "__init__"),
        (TrainingProgress, "log"),
        (DeviceEpisodeReports, "flush"),
        (Actor, "__init__"),
        (Actor_Critic_Policy_Gradient_Family, "learn_VectorizedEnv"),
    ):
        # Records the original, which the teardown puts back over the hook.
        monkeypatch.setattr(owner, name, getattr(owner, name))
    installed = []

    def start(window):
        audit = perf_audit.Audit(
            perf_audit.Options(
                strict_transfers=False,
                strict_compiles=False,
                trace_transfers=True,
                check_precision=False,
                window=window,
                profile_dir=tmp_path,
            )
        )
        audit.install()
        installed.append(audit)
        return audit

    yield start
    for audit in installed:
        jax.monitoring.unregister_event_duration_listener(audit._on_compile)
        jax.monitoring.unregister_event_listener(audit._on_event)


# The host takes skipped updates off its count only at a log boundary, so in between the performance
# audit has to look at the count on the device. Every even step is real and every odd one only
# resets, with logs after steps 10, 20 and 30: the first window lies between two logs, the second
# one contains the log that settles the skips of steps 21 to 29. The steady state lasts from the end
# of step 20 to step 39, without the window.
@pytest.mark.parametrize("window, real_steps", [((23, 27), 2), ((30, 31), 1)])
@every_algo
def test_performance_audit_counts_the_applied_updates_of_a_window(algo, window, real_steps, audit):
    steps = 40
    ends = np.ones((steps, 1), dtype=bool)
    kwargs = {"minibatch_size": 1, "epoch_num": 2} if algo in SURROGATES else {}
    agent = make_agent(algo, env=NextStepEnv(ends, ~ends), batch_size=1, **kwargs)
    # One update for each real step of A2C, one per epoch for the others.
    updates = 2 if algo in SURROGATES else 1

    running = audit(window)
    pbar = perf_audit._run.make_progress(0, steps, 1)
    logger = SimpleNamespace(log_metric=lambda *_: None)
    ctx = RunContext(logger, eval_freq=None, pbar=pbar, log_interval=10)
    with running._traced_transfers():
        agent.learn_VectorizedEnv(ctx)
    report, _ = running.report()

    assert report["profile"]["update_steps"] == updates * real_steps
    assert report["explicit_transfers"]["update_steps"] == updates * real_steps
    # Steps 22, 24, ..., 38 are real.
    assert report["steady_state"]["update_steps"] == updates * (9 - real_steps)
    assert ctx.progress.update_steps == agent.actor_opt_state.count == updates * steps // 2
    # The audit must not report its own read of the count, a single array. The loop itself only makes
    # downloads that bundle several.
    downloads = [t for t in report["explicit_transfers"]["sites"] if t["direction"] == "D2H"]
    assert downloads and all(site["arrays"] > site["calls"] for site in downloads)
