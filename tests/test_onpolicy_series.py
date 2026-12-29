"""On-policy rollouts as one ``(W, T + 1)`` observation series (issue #211, epic #207).

Author: ksjung (tinker495)
Why: rollouts stored every observation twice, compiled rollouts had a second batch format without
observation normalization, and the surrogate learners expanded a whole uint8 rollout to float32.
What: ``EpochBuffer`` and compiled rollouts give the learner the same series, a timeout bootstraps from
V(s_t) and the rollout cutoff from the exact V(s_T), pixels stay uint8 until their minibatch, and what
an ignored row holds reaches nothing. Expected values come from the issue, from closed forms written
here, or from the step-by-step loop, never from the output under test.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C import base_class
from jaxbl.A2C.a2c import A2C
from jaxbl.core.env_protocols import PreparedEnvSpec
from jaxbl.core.epoch_buffer import (
    EpochBuffer,
    _stack_series,
    decode_transition_flags,
    encode_transition_flags,
)
from jaxbl.core.rollout_stats import TrainingProgress
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.tppo import TPPO

ALGOS = {"A2C": A2C, "PPO": PPO, "SPO": SPO, "TPPO": TPPO}
every_algo = pytest.mark.parametrize("algo", ALGOS)
with_and_without_rms = pytest.mark.parametrize("obs_rms_norm", [False, True])
GAMMA = 0.5


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def assert_identical(actual, expected):
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


def assert_close(actual, expected):
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5), actual, expected
    )


# --- Buffer -------------------------------------------------------------------------------------


def filled_buffer(steps, epoch_size=3):
    """Two workers; the pixel at step ``t`` of worker ``w`` is ``10 * w + t``."""
    buffer = EpochBuffer(epoch_size, {"pixels": [2, 2, 1]}, 2, [1])
    for t in range(steps):
        buffer.add(frames(t), np.full((2, 1), t), np.full(2, t, np.float32), flags=np.full(2, 4))
    return buffer


def frames(t):
    pixels = np.array([t, 10 + t], np.uint8).reshape(2, 1, 1, 1)
    return {"pixels": np.broadcast_to(pixels, (2, 2, 2, 1)).copy()}


# #211: observations are stored once, in their stored dtype, with the final one in slot T. The two
# memory backends differ only in what stacks the steps.
def test_series_holds_each_observation_once_in_its_dtype():
    expected = np.array([[0, 1, 2, 7], [10, 11, 12, 17]], np.uint8)
    buffer = filled_buffer(3)
    compiled = _stack_series(buffer._transitions, frames(7))
    batch = buffer.get_series(frames(7))
    assert set(batch) == {"obs_series", "actions", "rewards", "flags"}
    for series in (batch["obs_series"]["pixels"], compiled["obs_series"]["pixels"]):
        assert series.dtype == np.uint8 and series.shape == (2, 4, 2, 2, 1)
        assert_identical(series[..., 0, 0, 0], expected)
    assert_identical(batch["rewards"], np.tile(np.arange(3, dtype=np.float32), (2, 1)))
    assert_identical(compiled, batch)


# A series without its last entry has no value to bootstrap the cutoff from.
def test_a_rollout_needs_its_final_observation():
    with pytest.raises(ValueError, match="after|follows"):
        filled_buffer(3).get_series()
    buffer = filled_buffer(2)
    buffer.finish(frames(2))
    with pytest.raises(ValueError, match="full"):
        buffer.add(frames(3), np.zeros((2, 1)), np.zeros(2), flags=np.full(2, 4))


# As ``add`` does: an environment may reuse the arrays that it returned.
def test_the_final_observation_is_a_copy():
    buffer, final = filled_buffer(3), frames(7)
    buffer.finish(final)
    final["pixels"][:] = 99
    assert_identical(buffer.get_series()["obs_series"]["pixels"][:, -1], frames(7)["pixels"])


# A second final observation would silently replace the state that the cutoff bootstraps from.
def test_a_rollout_ends_only_once():
    buffer = filled_buffer(3)
    buffer.finish(frames(7))
    for end in (buffer.finish, buffer.get_series):
        with pytest.raises(ValueError, match="already"):
            end(frames(8))
    assert_identical(buffer.get_series()["obs_series"]["pixels"][:, -1], frames(7)["pixels"])


def test_clear_drops_the_rows_and_the_final_observation():
    buffer = filled_buffer(3)
    buffer.finish(frames(3))
    buffer.clear()
    assert not buffer.finished
    with pytest.raises(ValueError, match="empty"):
        buffer.get_series(frames(0))


# --- Agents -------------------------------------------------------------------------------------


def linear_model(observation_space, action_size, action_type, policy_kwargs):
    """Value and logit proportional to the mean of an observation, for closed-form targets."""

    def feature(obs):
        ((_, x),) = obs.items()
        return x.reshape(len(x), -1).mean(-1, keepdims=True)

    def actor(params, key, obs):
        x = params * feature(obs)
        return jnp.concatenate((x, -x), axis=-1)

    def critic(params, actor_params, key, obs):
        return params * feature(obs)

    def build(key, print_model=False):
        return actor, critic, jnp.ones(1, jnp.float32), jnp.ones(1, jnp.float32)

    return build


def make_agent(monkeypatch, algo, *, env=None, env_type="SingleEnv", shape=(1,), steps=4, **kwargs):
    info = (env, None, {"x": shape}, [2], 1, env_type, "discrete")
    monkeypatch.setattr(base_class, "get_local_env_info", lambda *a, **kw: info)
    if algo != "A2C":
        kwargs = dict(minibatch_size=steps, epoch_num=1, lamda=1.0) | kwargs
    return ALGOS[algo](
        None,
        linear_model,
        memory_backend="cpu",
        optimizer_factory=make_optimizer_factory("adam"),
        batch_size=steps,
        gamma=GAMMA,
        **kwargs,
    )


def make_batch(algo, series, rewards, *, terminated=(), truncated=(), invalid=()):
    """One worker; the last three name the steps with that property."""
    steps = len(rewards)

    def at(rows):
        return np.isin(np.arange(steps), rows)[None]

    batch = {
        "obs_series": {"x": np.asarray(series, np.float32)[None, :, None]},
        "actions": np.zeros((1, steps, 1), np.int32),
        "rewards": np.asarray(rewards, np.float32)[None],
        "flags": encode_transition_flags(at(terminated), at(truncated), ~at(invalid)),
    }
    if algo != "A2C":
        policy = np.full((1, steps, 2), np.log(0.5), np.float32)
        batch["old_policy"] = (policy[..., :1], policy)
    return batch


# --- Bootstrap ----------------------------------------------------------------------------------


# Epic #207: the timeout at step 1 bootstraps from V(s_1) = 3 and not from the 100 of the next episode,
# while the cutoff after step 3 bootstraps from the exact V(s_4) = 7 and not from V(s_3) = 5. With
# lambda = 1, GAE targets are the discounted returns of A2C. The first update sees all rows at the
# parameters of the rollout, so its critic loss is the mean squared distance to these targets.
@every_algo
def test_timeout_bootstraps_from_its_own_value_and_cutoff_from_the_final_one(monkeypatch, algo):
    agent = make_agent(monkeypatch, algo)
    values, rewards = np.array([2.0, 3.0, 100.0, 5.0]), [1.0, -1.0, 2.0, 3.0]
    batch = make_batch(algo, [*values, 7.0], rewards, truncated=[1])
    after_timeout = -1 + GAMMA * 3
    after_cutoff = 3 + GAMMA * 7
    targets = [1 + GAMMA * after_timeout, after_timeout, 2 + GAMMA * after_cutoff, after_cutoff]
    loss = agent.train_step(0, batch=batch)
    if algo == "A2C":
        expected = np.mean((np.array(targets) - values) ** 2)
        np.testing.assert_allclose(loss, expected, rtol=1e-6)
        return
    fresh = make_agent(monkeypatch, algo)
    out = fresh._preprocess(fresh.actor_params, fresh.critic_params, None, **batch)
    np.testing.assert_allclose(out[3][:, 0], targets, rtol=1e-6)
    np.testing.assert_allclose(loss, np.mean((np.array(targets) - values) ** 2), rtol=1e-6)


# A step that is both terminal and truncated is terminal, also as the last one: nothing reads the
# entry after it.
@every_algo
def test_a_final_termination_ignores_the_entry_after_it(monkeypatch, algo):
    agent = make_agent(monkeypatch, algo, steps=2)
    batch = make_batch(algo, [2.0, 3.0, np.nan], [1.0, 4.0], terminated=[1], truncated=[1])
    loss = agent.train_step(0, batch=batch)
    # Targets 1 + 4 / 2 = 3 and 4, values 2 and 3.
    np.testing.assert_allclose(loss, 1.0, rtol=1e-6)
    assert np.isfinite(agent.actor_params).all() and np.isfinite(agent.critic_params).all()


# #211: one critic pass over W * (T + 1) rows in place of two passes over W * T.
@every_algo
def test_the_critic_reads_every_stored_observation_once(monkeypatch, algo):
    agent = make_agent(monkeypatch, algo)
    rows, critic = [], agent.critic
    agent.critic = lambda *args: (rows.append(len(args[-1]["x"])), critic(*args))[1]
    batch = make_batch(algo, range(5), [0.0] * 4)
    valid = np.ones((1, 4), bool)
    agent._evaluate_rollout(
        agent.actor_params, agent.critic_params, None, batch["obs_series"], valid, None
    )
    assert rows == [5]


# #206: as float32, the pixels of a whole rollout are the largest array of the update, so the critic
# reads uint8 observations in minibatches. 33 states do not divide into batches of 4. Vector
# observations keep the single call. The value is the mean of the pixels in [0, 1].
@pytest.mark.parametrize("dtype, batches", [(np.uint8, [4, 1]), (np.float32, [33])])
def test_the_critic_reads_only_pixels_in_minibatches(monkeypatch, dtype, batches):
    agent = make_agent(monkeypatch, "PPO", shape=(2, 2, 1), steps=32, minibatch_size=4)
    traced, critic = [], agent.critic
    agent.critic = lambda *args: (traced.append(len(args[-1]["x"])), critic(*args))[1]
    pixels = np.random.default_rng(0).integers(0, 256, (1, 33, 2, 2, 1)).astype(dtype)
    _, values, next_values, _ = agent._evaluate_rollout(
        agent.actor_params, agent.critic_params, None, {"x": pixels}, np.ones((1, 32), bool), None
    )
    assert traced == batches
    expected = pixels.mean((2, 3, 4)) / (255 if dtype == np.uint8 else 1)
    np.testing.assert_allclose(values[..., 0], expected[:, :-1], rtol=1e-6)
    np.testing.assert_allclose(next_values[..., 0], expected[:, 1:], rtol=1e-6)


# --- Ignored rows -------------------------------------------------------------------------------


# Row 2 only resets the worker after the timeout before it. Whatever it holds, also NaN, must leave the
# parameters, the optimizer, the metrics and the observation statistics alone.
@with_and_without_rms
@every_algo
def test_nan_in_ignored_rows_reaches_nothing(monkeypatch, algo, obs_rms_norm):
    results = []
    for filler in (0.0, np.nan):
        agent = make_agent(monkeypatch, algo, obs_rms_norm=obs_rms_norm)
        series, rewards = [2.0, 3.0, filler, 5.0, 7.0], [1.0, -1.0, filler, 3.0]
        batch = make_batch(algo, series, rewards, truncated=[1], invalid=[2])
        if algo != "A2C":
            for value in jax.tree.leaves(batch["old_policy"]):
                value[:, 2] = filler
        metrics = {}
        logger = SimpleNamespace(log_metric=lambda name, value, step: metrics.update({name: value}))
        agent.train_step(1, logger_run=logger, log_interval=1, batch=batch)
        state = agent.actor_params, agent.critic_params, agent.actor_opt_state
        results.append(jax.device_get((state, metrics, agent._obs_rms_state)))
        assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(results[-1]))
    assert_identical(*results)
    if obs_rms_norm:
        # Steps 0, 1 and 3 count; the reset-only row and the final entry do not.
        means, _, count = results[0][-1]
        assert count == 3
        np.testing.assert_allclose(means["x"], [10 / 3], rtol=1e-6)


# --- Stored dtype -------------------------------------------------------------------------------


def scans(jaxpr):
    """All scans of a jaxpr, also nested ones."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            yield eqn
        for param in jax.tree.leaves(
            list(eqn.params.values()), is_leaf=lambda x: hasattr(x, "eqns") or hasattr(x, "jaxpr")
        ):
            inner = getattr(param, "jaxpr", param)
            if hasattr(inner, "eqns"):
                yield from scans(inner)


def variables(jaxpr):
    for eqn in jaxpr.eqns:
        yield from (var.aval for var in (*eqn.invars, *eqn.outvars))


# #206: the epoch scan carries uint8 pixels, and inside of it only a minibatch is float32.
@with_and_without_rms
@pytest.mark.parametrize("algo", ["PPO", "SPO", "TPPO"])
def test_pixels_stay_uint8_until_their_minibatch(monkeypatch, algo, obs_rms_norm):
    steps, minibatch, shape = 32, 4, (6, 6, 2)
    agent = make_agent(
        monkeypatch,
        algo,
        shape=shape,
        steps=steps,
        minibatch_size=minibatch,
        obs_rms_norm=obs_rms_norm,
    )
    batch = make_batch(algo, np.zeros(steps + 1), np.zeros(steps))
    batch["obs_series"] = {"x": np.zeros((1, steps + 1, *shape), np.uint8)}
    closed = jax.make_jaxpr(
        lambda batch: agent._train_step(
            agent.actor_params,
            agent.critic_params,
            agent.actor_opt_state,
            agent.critic_opt_state,
            agent._train_key,
            agent._skipped_updates,
            diagnostics=False,
            obs_rms_state=agent._obs_rms_state,
            **batch,
        )
    )(batch)
    pixels = int(np.prod(shape))
    inputs, inside = [], []
    for scan in scans(closed.jaxpr):
        inputs += [var.aval for var in scan.invars]
        inside += variables(scan.params["jaxpr"].jaxpr)

    def largest(avals, dtype):
        return max((aval.size for aval in avals if aval.dtype == dtype), default=0)

    # The search finds the pixels, so it would find a float32 copy of them as well.
    assert largest(inputs, jnp.uint8) == steps * pixels
    assert largest(inputs, jnp.float32) < minibatch * pixels
    assert largest(inside, jnp.float32) == minibatch * pixels
    if not obs_rms_norm:
        # Nor does the critic pass expand the rollout. The moments of the statistics still do.
        assert largest(variables(closed.jaxpr), jnp.float32) < steps * pixels


# --- Rollout loops ------------------------------------------------------------------------------


class CountingEnv:
    """Observations count the steps. Every third step times out and resets the worker at once.

    As in a ``SAME_STEP`` vector environment, the result holds the terminal observation and
    ``current_obs`` the first one of the next episode, here moved by 100.
    """

    def __init__(self):
        self.steps = 0
        self.fail_at = None

    def _obs(self, value):
        return {"x": np.full((1, 1), value, np.float32)}

    def current_obs(self):
        return self._obs(self.steps + 100 * (self.steps // 3))

    def reset(self):
        return {"x": self.current_obs()["x"][0]}, {}

    def step(self, action):
        if self.steps == self.fail_at:
            self.fail_at = None
            raise KeyboardInterrupt
        self.steps += 1
        obs = {"x": self._obs(self.steps + 100 * ((self.steps - 1) // 3))["x"][0]}
        return obs, 1.0, False, self.steps % 3 == 0, {}

    def get_result(self):
        timeout = np.array([self.steps % 3 == 0])
        return self._obs(-1), np.ones(1, np.float32), np.zeros(1, bool), timeout, {}

    def autoreset_mask(self, terminateds, truncateds, infos):
        return np.zeros(1, bool)


def run_loop(agent, slots, step=1, batches=None):
    """Run a loop outside a session and return the batches that its updates read.

    ``batches`` also receives them, which helps if the loop raises.
    """
    batches = [] if batches is None else batches
    update = agent._train_step

    def spy(*args, **kwargs):
        batches.append(
            {k: v for k, v in kwargs.items() if k not in ("diagnostics", "obs_rms_state")}
        )
        return update(*args, **kwargs)

    agent._train_step = spy
    progress = TrainingProgress()
    bar = type("Bar", (list,), {"set_description": lambda *_: None})
    try:
        agent.run_training_loop(
            SimpleNamespace(
                pbar=bar(range(0, slots, step)),
                logger_run=SimpleNamespace(log_metric=lambda *_: None),
                log_interval=10**9,
                eval_freq=None,
                progress=progress,
            )
        )
    finally:
        agent._train_step = update
    return jax.device_get(batches), progress


# #211: rows of an interrupted rollout used to stay in the buffer and overflow it in the next run. The
# next run must train on its own steps only. This also covers a run that ends between two updates.
@pytest.mark.parametrize("env_type", ["SingleEnv", "VectorizedEnv"])
@pytest.mark.parametrize("interrupted", [True, False])
@every_algo
def test_leftover_rows_do_not_reach_the_next_run(monkeypatch, algo, env_type, interrupted):
    env = CountingEnv()
    agent = make_agent(monkeypatch, algo, env=env, env_type=env_type)
    if interrupted:
        env.fail_at = 3
        with pytest.raises(KeyboardInterrupt):
            run_loop(agent, 8)
    else:
        assert run_loop(agent, 3)[0] == []
    assert env.steps == 3
    (batch,), _ = run_loop(agent, 4)
    # Steps 3 to 6; the timeout at step 6 moves the final entry to the next episode.
    assert_identical(batch["obs_series"]["x"][0, :, 0], np.float32([103, 104, 105, 206, 207]))
    _, timeout, valid = decode_transition_flags(batch["flags"][0])
    assert valid.all() and timeout.tolist() == [False, False, True, False]


# --- Compiled rollouts --------------------------------------------------------------------------


# #207: compiled rollouts normalize with the statistics that the step-by-step loop acts with, hand the
# learner the same batch, and move the statistics once per update over the same rows. The time limit
# puts timeouts and reset-only rows into every run; one run also has steps left over at its end.
@with_and_without_rms
@every_algo
def test_compiled_rollouts_equal_the_step_by_step_loop(algo, obs_rms_norm, monkeypatch):
    envpool = pytest.importorskip("envpool")
    from env_builder.env_builder import EnvPoolVectorizedEnv

    make, workers, steps = envpool.make, 4, 8
    monkeypatch.setattr(envpool, "make", lambda *a, **kw: make(*a, max_episode_steps=11, **kw))

    def train(compiled):
        env, eval_env = (EnvPoolVectorizedEnv("CartPole-v1", workers, seed=s) for s in (3, 4))
        if not compiled:
            env.supports_compiled_steps = lambda platform: False
        spec = PreparedEnvSpec(env, eval_env, env.get_info())
        kwargs = {} if algo == "A2C" else {"minibatch_size": 8, "epoch_num": 2}
        agent = ALGOS[algo](
            SimpleNamespace(prepare_envs=lambda **_: spec),
            linear_model,
            num_workers=workers,
            optimizer_factory=make_optimizer_factory("adam", eps=1e-3),
            batch_size=steps,
            learning_rate=1e-2,
            obs_rms_norm=obs_rms_norm,
            **kwargs,
        )
        batches, progress = run_loop(agent, 4 * workers * steps + 3 * workers, workers)
        state = agent.actor_params, agent.critic_params, agent._optimizer_states
        return batches, jax.device_get((state, agent._obs_rms_state)), progress

    (batches, state, progress), (expected, expected_state, expected_progress) = map(
        train, (True, False)
    )
    assert len(batches) == len(expected) == 4
    flags = np.concatenate([batch["flags"] for batch in batches], axis=1)
    _, timeout, valid = decode_transition_flags(flags)
    assert timeout.any() and not valid.all()
    for batch, reference in zip(batches, expected, strict=True):
        assert jax.tree.structure(batch) == jax.tree.structure(reference)
        assert_identical(
            jax.tree.map(lambda x: (x.shape, str(x.dtype)), batch["obs_series"]),
            jax.tree.map(lambda x: (x.shape, str(x.dtype)), reference["obs_series"]),
        )
        for name in ("obs_series", "actions", "flags"):
            assert_identical(batch[name], reference[name])
        assert_close(batch, reference)
    assert_close(state, expected_state)
    assert progress.env_steps == expected_progress.env_steps
    if obs_rms_norm:
        assert state[1][2] == valid.sum()


# --- Interrupted runs ---------------------------------------------------------------------------


# With a limit of 8 steps, all 8 workers of CartPole time out together at step 8, and EnvPool ignores
# their next action. An interruption anywhere after that step was sent must not make the next run take
# this reset for a real transition: 0 of its 8 rows are valid. It continues at the observation that the
# environment really has, also when the interrupted loop had not collected the step yet.
@pytest.mark.parametrize(
    "compiled, interrupted",
    [
        # After the update of the first rollout, which ends with step 8.
        (True, "update"),
        (False, "update"),
        # Before the ninth action, inside a rollout or among the steps left over after the last one.
        (True, "action"),
        (False, "action"),
        # While step 7 is stored and step 8 is still in flight.
        (False, "storage"),
    ],
)
def test_an_interrupted_run_keeps_the_pending_reset(monkeypatch, compiled, interrupted):
    envpool = pytest.importorskip("envpool")
    from env_builder.env_builder import EnvPoolVectorizedEnv

    make, workers = envpool.make, 8
    monkeypatch.setattr(envpool, "make", lambda *a, **kw: make(*a, max_episode_steps=8, **kw))
    env, eval_env = (EnvPoolVectorizedEnv("CartPole-v1", workers, seed=s) for s in (3, 4))
    if not compiled:
        env.supports_compiled_steps = lambda platform: False
    spec = PreparedEnvSpec(env, eval_env, env.get_info())
    steps = 8 if interrupted == "update" else 16
    agent = PPO(
        SimpleNamespace(prepare_envs=lambda **_: spec),
        linear_model,
        num_workers=workers,
        optimizer_factory=make_optimizer_factory("adam"),
        batch_size=steps,
        minibatch_size=32,
        obs_rms_norm=True,
    )

    def interrupt(owner, name, call, after=False):
        """Raise at the given call, after its work or in place of it."""
        original, calls = getattr(owner, name), []

        def interrupted_call(*args, **kwargs):
            calls.append(name)
            if len(calls) == call and not after:
                raise KeyboardInterrupt
            result = original(*args, **kwargs)
            if len(calls) == call:
                raise KeyboardInterrupt
            return result

        patch.setattr(owner, name, interrupted_call)

    trained = []
    with monkeypatch.context() as patch:
        if interrupted == "update":
            interrupt(agent, "train_step", 1, after=True)
        elif interrupted == "action":
            interrupt(agent, "sample_actions", 9)
        else:
            interrupt(agent.buffer, "add", 7)
        with pytest.raises(KeyboardInterrupt):
            # Without a whole rollout, a compiled run takes all of its steps one by one.
            slots = (12 if compiled and steps == 16 else 2 * steps) * workers
            run_loop(agent, slots, workers, trained)
    counted = int(agent.obs_rms.count)
    assert counted == (64 if interrupted == "update" else 0)

    current = env.current_obs()
    if interrupted == "update":
        for name, value in trained[0]["obs_series"].items():
            assert_identical(current[name], value[:, -1])
    (batch,), progress = run_loop(agent, steps * workers, workers)
    for name, value in batch["obs_series"].items():
        assert_identical(value[:, 0], current[name])
    _, timeout, valid = decode_transition_flags(batch["flags"])
    # A reset, then 8 real steps, another reset and 6 steps.
    expected = np.ones((workers, steps), bool)
    expected[:, ::9] = False
    assert not valid[:, 0].any()
    assert_identical(valid, expected)
    assert timeout[:, 8:9].all()
    assert int(agent.obs_rms.count) - counted == progress.env_steps == expected.sum()
