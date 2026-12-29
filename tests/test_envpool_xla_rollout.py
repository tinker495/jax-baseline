"""Rollouts that step EnvPool inside one compiled program (issue #169), on CPU.

Author: ksjung (tinker495)
Why: A2C, PPO, SPO and TPPO made one compiled call and several downloads for every vector step of
EnvPool, uploaded each frame three times and evaluated the critic on a second copy of the rollout.
What: a rollout is one compiled call that keeps its frames on the device and reuses the values of
acting. None of this may change what is learned or reported. The expected values come from EnvPool's
host interface, from the step-by-step loop on an identically seeded environment, and from NumPy
references written here, never from the compiled path.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env_builder.env_builder import EnvPoolVectorizedEnv
from env_builder.metrics import GymEnvMetrics
from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C import base_class
from jaxbl.A2C.a2c import A2C
from jaxbl.A2C.base_class import Actor_Critic_Policy_Gradient_Family
from jaxbl.core.env_protocols import (
    CompiledVectorizedEnv,
    PreparedEnvSpec,
    log_environment_metrics,
)
from jaxbl.core.epoch_buffer import decode_transition_flags
from jaxbl.core.rollout_stats import DeviceEpisodeReports, TrainingProgress
from jaxbl.core.sebulba import Actor
from jaxbl.core.timeseries import extract_windows
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.tppo import TPPO

SCRIPTS = Path(__file__).parents[1] / ".agents" / "skills" / "perf-audit" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import perf_audit  # noqa: E402

envpool = pytest.importorskip("envpool")

BREAKOUT = "BreakoutNoFrameskip-v4"
WORKERS, STEPS, GAMMA, LAMBDA = 8, 16, 0.9, 0.8
ROLLOUT = WORKERS * STEPS
ALGOS = {"A2C": A2C, "PPO": PPO, "SPO": SPO, "TPPO": TPPO}
every_algo = pytest.mark.parametrize("algo", ALGOS)


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.fixture
def horizon(monkeypatch):
    """Set the time limit of the EnvPool environments that the test creates."""
    make = envpool.make
    return lambda steps: monkeypatch.setattr(
        envpool, "make", partial(make, max_episode_steps=steps)
    )


def assert_identical(actual, expected):
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


def assert_close(actual, expected, atol=1e-5):
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=atol), actual, expected
    )


# --- Environment adapter ------------------------------------------------------------------------


def host_steps(env, actions):
    """Results of the host interface, stacked over time, with the masks of the adapter."""
    rows = []
    for action in actions:
        env.step(action)
        obs, rewards, terminateds, truncateds, infos = env.get_result()
        rows.append(
            {
                "obs": obs,
                "rewards": rewards,
                "terminateds": terminateds,
                "truncateds": truncateds,
                "autoreset": env.autoreset_mask(terminateds, truncateds, infos),
                "game_over": env.real_reset_mask(terminateds, truncateds, infos),
                "elapsed": infos["elapsed_step"],
                "env_id": infos["env_id"],
            }
        )
        log_environment_metrics(env, SimpleNamespace(log_metric=None), 0, flush=False)
    return jax.tree.map(lambda *values: np.stack(values), *rows)


def compiled_steps(env, actions):
    """The same steps in one compiled scan; returns the results and the number of finished games."""
    state, obs = env.begin_compiled_steps(None)
    assert_identical(obs, env.current_obs())
    state, result = jax.jit(partial(jax.lax.scan, env.compiled_step))(state, jnp.asarray(actions))
    env.end_compiled_steps(state, jax.tree.map(lambda value: value[-1], result.next_obs))
    games = None if state[1] is None else int(state[1][3].sum())
    return jax.device_get(result), games


def logged(env):
    values = {}
    logger = SimpleNamespace(log_metric=lambda name, value, step: values.update({name: value}))
    log_environment_metrics(env, logger, 0)
    return values


def random_actions(env, steps, seed=0):
    rng = np.random.default_rng(seed)
    if env.env_info["action_type"] == "discrete":
        return rng.integers(0, env.env_info["action_size"][0], (steps, WORKERS, 1))
    return rng.uniform(-1, 1, (steps, WORKERS, *env.env_info["action_size"])).astype(np.float32)


def assert_same_steps(result, expected):
    assert_identical(result.next_obs, expected["obs"])
    for name in ("rewards", "terminateds", "truncateds", "autoreset"):
        assert_identical(getattr(result, name), expected[name])


# Both interfaces drive the same simulator, so equal seeds and actions give equal results: frames in
# the layout of the models, and every episode end flagged, after a life loss as after a game over.
# The adapter still reports the unclipped return of whole games. The steps alternate between the two
# interfaces, which must continue from each other.
def test_compiled_steps_equal_host_steps_on_breakout():
    env, twin = (EnvPoolVectorizedEnv(BREAKOUT, WORKERS, seed=3) for _ in range(2))
    assert isinstance(env, CompiledVectorizedEnv) and env.supports_compiled_steps("cpu")
    finished = life_losses = 0
    for seed, compiled in enumerate((True, True, False, True)):
        actions = random_actions(env, 150, seed)
        expected = host_steps(twin, actions)
        assert_identical(expected["env_id"], np.tile(np.arange(WORKERS), (150, 1)))
        if compiled:
            result, games = compiled_steps(env, actions)
            assert result.next_obs["unified_obs"].shape == (150, WORKERS, 84, 84, 4)
            assert result.next_obs["unified_obs"].dtype == np.uint8
            assert_same_steps(result, expected)
            assert games == expected["game_over"].sum()
            finished += games
        else:
            assert_identical(host_steps(env, actions), expected)
        life_losses += (expected["autoreset"] & ~expected["game_over"]).sum()
        assert isinstance(env.current_obs()["unified_obs"], np.ndarray)
        assert_identical(env.current_obs(), twin.current_obs())
    assert finished and life_losses
    returns, expected = logged(env), logged(twin)
    assert returns.keys() == expected.keys() == {"rollout/original_reward"}
    assert returns == pytest.approx(expected)
    assert returns["rollout/original_reward"] > 0


# Vector observations and rescaled continuous actions take the same way through the adapter.
@pytest.mark.parametrize("env_id", ["CartPole-v1", "Pendulum-v1"])
def test_compiled_steps_equal_host_steps_on_classic_control(env_id, horizon):
    horizon(20)
    env, twin = (EnvPoolVectorizedEnv(env_id, WORKERS, seed=3) for _ in range(2))
    actions = random_actions(env, 100)
    expected = host_steps(twin, actions)
    result, _ = compiled_steps(env, actions)
    assert expected["truncateds"].any()
    assert_same_steps(result, expected)


# The learner bootstraps a timeout from the value of the next acting observation. That is right only
# if EnvPool returns the last observation of the episode with the timeout, at the full episode
# length, and starts the next episode one step later, whatever the action.
def test_a_timeout_returns_the_last_observation_before_the_reset(horizon):
    horizon(9)
    env, twin = (EnvPoolVectorizedEnv(BREAKOUT, WORKERS, seed=3) for _ in range(2))
    horizon(1000)
    unlimited = EnvPoolVectorizedEnv(BREAKOUT, WORKERS, seed=3)
    actions = random_actions(env, 12)
    expected, reference = host_steps(twin, actions), host_steps(unlimited, actions)
    result, _ = compiled_steps(env, actions)
    assert_same_steps(result, expected)
    assert result.truncateds[8].all() and not result.truncateds[:8].any()
    assert (expected["elapsed"][8:11] == np.array([[9], [0], [1]])).all()
    # Without the time limit, the same game goes on from this very observation.
    assert not reference["autoreset"][:9].any()
    frames = result.next_obs["unified_obs"]
    assert_identical(frames[8], reference["obs"]["unified_obs"][8])
    assert (frames[9] != reference["obs"]["unified_obs"][9]).any(axis=(1, 2, 3)).all()
    assert not result.rewards[9].any()


def test_compiled_steps_cannot_start_while_a_host_step_is_in_flight():
    env = EnvPoolVectorizedEnv("CartPole-v1", WORKERS, seed=3)
    env.step(random_actions(env, 1)[0])
    with pytest.raises(RuntimeError, match="in flight"):
        env.begin_compiled_steps(None)


# Three games of 10, 20 and 60 points: the average weighs games, not workers.
def test_finished_games_are_averaged_per_metric_suffix():
    metrics = GymEnvMetrics(3, worker_suffixes=("_a", "_a", "_b"))
    returns, resetting, *_ = metrics.device_state()
    metrics.load_device_state(
        (returns, resetting, np.float32([30.0, 0.0, 60.0]), np.int32([2, 0, 1]))
    )
    values = {}
    metrics.log(SimpleNamespace(log_metric=lambda k, v, s: values.update({k: v})), 0)
    assert values == pytest.approx(
        {
            "rollout/original_reward": 30.0,
            "rollout/original_reward_a": 15.0,
            "rollout/original_reward_b": 60.0,
        }
    )


# --- Training loop ------------------------------------------------------------------------------


def small_model(observation_space, action_size, action_type, policy_kwargs):
    """Policy and value on one layer that both share, as the CNN of the real models."""
    ((name, shape),) = observation_space.items()
    size = 49 * shape[-1] if len(shape) == 3 else shape[0]

    def features(params, obs):
        x = obs[name]
        if x.ndim == 4:
            # Mean over 12 x 12 patches.
            x = x.reshape(len(x), 7, 12, 7, 12, -1).mean((2, 4)).reshape(len(x), -1)
        return jnp.tanh(x @ params["shared"])

    def actor(params, key, obs):
        out = features(params, obs) @ params["out"]
        return (out, params["log_std"]) if action_type == "continuous" else out

    def critic(params, actor_params, key, obs):
        return features(actor_params, obs) @ params["out"]

    def build(key, print_model=False):
        shapes = ((size, 8), (8, action_size[0]), (8, 1))
        shared, out, value = (
            jax.random.normal(k, shape, dtype=jnp.float32)
            for k, shape in zip(jax.random.split(key, 3), shapes, strict=True)
        )
        params = {"shared": shared, "out": out}
        if action_type == "continuous":
            params["log_std"] = jnp.zeros((1, action_size[0]), dtype=jnp.float32)
        return actor, critic, params, {"out": value}

    return build


def make_agent(algo, env_id=BREAKOUT, *, compiled=True, model=small_model, **kwargs):
    env, eval_env = (EnvPoolVectorizedEnv(env_id, WORKERS, seed=seed) for seed in (3, 4))
    if not compiled:
        env.supports_compiled_steps = lambda platform: False
    if algo != "A2C":
        kwargs = {"minibatch_size": 64, "epoch_num": 2, "lamda": LAMBDA} | kwargs
    spec = PreparedEnvSpec(env, eval_env, env.get_info())
    return ALGOS[algo](
        SimpleNamespace(prepare_envs=lambda **_: spec),
        model,
        num_workers=WORKERS,
        optimizer_factory=make_optimizer_factory("adam", eps=1e-3),
        **{"batch_size": STEPS, "gamma": GAMMA, "learning_rate": 1e-2, "eval_eps": 2} | kwargs,
    )


class Bar(list):
    def set_description(self, description):
        self.description = description


def run_loop(agent, slots, *, log_interval=ROLLOUT, eval_freq=None):
    """Train for ``slots`` steps; return the batches, the log and the progress."""
    batches, log = [], []
    train_step = agent.train_step

    def spy(steps, logger_run=None, log_interval=None, batch=None):
        batch = agent.buffer.get_series() if batch is None else batch
        batches.append(batch)
        return train_step(steps, logger_run, log_interval, batch=batch)

    agent.train_step = spy
    ctx = SimpleNamespace(
        pbar=Bar(range(0, slots, WORKERS)),
        logger_run=SimpleNamespace(log_metric=lambda *entry: log.append(entry)),
        log_interval=log_interval,
        eval_freq=eval_freq,
        progress=TrainingProgress(),
    )
    agent.run_training_loop(ctx)
    return jax.device_get(batches), log, ctx.progress


def learner_state(agent):
    return (agent.actor_params, agent.critic_params, agent.actor_opt_state, agent.critic_opt_state)


def rollout_states(agent, batch):
    return extract_windows(
        batch["obs_series"],
        agent._series_spec,
        range(STEPS + 1),
        episode_starts=batch.get("episode_starts"),
    )


def values_of(agent, params, obs):
    """Critic at a worker-major batch of raw observations."""
    ((name, value),) = obs.items()
    x = value.reshape(-1, *value.shape[2:]).astype(np.float32)
    x = x / 255 if value.dtype == np.uint8 else x
    return np.asarray(agent.critic(params[1], params[0], None, {name: x})).reshape(value.shape[:2])


def reference_targets(algo, batch, values, next_values):
    """Critic targets of the valid rows, one step at a time, by definition."""
    terminal, timeout, valid = decode_transition_flags(batch["flags"])
    # A2C sums discounted rewards; the others use GAE(lambda).
    trace = 1.0 if algo == "A2C" else LAMBDA
    targets = np.zeros(values.shape)
    for worker, step in np.argwhere(valid):
        discount, target = 1.0, values[worker, step]
        for t in range(step, STEPS):
            if not valid[worker, t]:
                break
            # A timeout bootstraps from its own observation (epic #207).
            bootstrap = (values if timeout[worker, t] else next_values)[worker, t]
            bootstrap = 0.0 if terminal[worker, t] else bootstrap
            delta = batch["rewards"][worker, t] + GAMMA * bootstrap - values[worker, t]
            target += discount * delta
            if terminal[worker, t] or timeout[worker, t]:
                break
            discount *= GAMMA * trace
        targets[worker, step] = target
    return targets


CASES = [(algo, BREAKOUT, 25) for algo in ALGOS] + [
    ("PPO", BREAKOUT, 27000),
    ("PPO", "Pendulum-v1", 25),
]


# Everything that the update reads and does is that of the step-by-step loop: transitions, sampled
# actions, old policy, the losses it logs, parameters and optimizer state. The compiled batch holds
# each observation once, and its entries are the observations and successors of the other loop.
# Breakout with a time limit mixes life losses and timeouts; without one, it reaches game overs.
@pytest.mark.parametrize("algo, env_id, limit", CASES)
def test_compiled_rollouts_train_like_the_step_by_step_loop(algo, env_id, limit, horizon):
    horizon(limit)
    rollouts = 20 if limit > 1000 else 5
    agent, twin = (make_agent(algo, env_id, compiled=compiled) for compiled in (True, False))
    initial = jax.device_get(learner_state(agent))
    assert_identical(learner_state(twin), initial)
    batches, log, progress = run_loop(agent, rollouts * ROLLOUT)
    expected, expected_log, expected_progress = run_loop(twin, rollouts * ROLLOUT)
    assert len(batches) == len(expected) == rollouts

    flags = np.concatenate([batch["flags"] for batch in expected], axis=1)
    terminal, timeout, valid = decode_transition_flags(flags)
    assert not valid.all()
    if limit < 1000:
        assert timeout.any()
    if env_id == BREAKOUT:
        assert (terminal & valid).any()
    for batch, reference in zip(batches, expected, strict=True):
        stored = {"obs_series", "episode_starts"} if env_id == BREAKOUT else {"obs_series"}
        assert batch.keys() == reference.keys() and stored <= batch.keys()
        assert_close(batch, reference)
        expected_states = rollout_states(twin, reference)
        for name, value in rollout_states(agent, batch).items():
            assert value.dtype == expected_states[name].dtype
            assert_identical(value[:, :-1], expected_states[name][:, :-1])
            assert_identical(value[:, 1:], expected_states[name][:, 1:])
        assert_identical(batch["flags"], reference["flags"])

    # The values of the first rollout belong to the initial parameters.
    first = values_of(agent, initial, rollout_states(twin, expected[0]))
    values, next_values = first[:, :-1], first[:, 1:]
    if algo != "A2C":
        out = agent._preprocess(initial[0], initial[1], None, **batches[0])
        targets = reference_targets(algo, expected[0], values, next_values)
        rows = decode_transition_flags(expected[0]["flags"])[2]
        assert_close(np.asarray(out[2]).reshape(rows.shape)[rows], values[rows])
        assert_close(np.asarray(out[3]).reshape(rows.shape)[rows], targets[rows], atol=1e-4)

    assert_close(learner_state(agent), learner_state(twin))
    moved = jax.tree.map(lambda a, b: np.abs(a - b).max(), agent.actor_params, initial[0])
    assert max(jax.tree.leaves(moved)) > 1e-3
    assert progress.env_steps == expected_progress.env_steps == valid.sum()
    assert progress.update_steps == expected_progress.update_steps

    # A reset-only row is ignored (#178), but a lost life's last frame remains
    # in subsequent stacks. Poison only frames discarded by a genuine reset.
    def discarded(batch):
        invalid = ~decode_transition_flags(batch["flags"])[2]
        if "episode_starts" in batch:
            invalid &= batch["episode_starts"][:, 1:]
        return invalid

    batch = next(b for b in batches if discarded(b).any())
    rows = discarded(batch)
    poisoned = jax.tree.map(np.copy, batch["obs_series"])
    for value in poisoned.values():
        value[:, -STEPS - 1 : -1][rows] = 255 if value.dtype == np.uint8 else np.nan
    key = None if algo == "A2C" else agent._train_key
    results = [
        agent._train_step(
            *learner_state(agent), key, jnp.int32(0), diagnostics=True, **jax.device_put(data)
        )
        for data in (batch, batch | {"obs_series": poisoned})
    ]
    assert_identical(*results)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(results[0][:4]))

    def entries(log, *prefixes):
        return {
            (name, step): value
            for name, value, step in log
            if name.startswith(prefixes) and step is not None
        }

    # Episode statistics at the same steps, and the losses of every logged update.
    actual, reference = (
        entries(entry, "rollout/episode", "rollout/timeout", "loss/")
        for entry in (log, expected_log)
    )
    names = {name for name, _ in reference}
    assert {"rollout/episode_reward", "rollout/episode_length", "loss/critic_loss"} <= names
    assert actual.keys() == reference.keys()
    for entry, value in reference.items():
        assert actual[entry] == pytest.approx(value, rel=1e-3, abs=1e-4), entry
    if limit > 1000:
        # Both loops log this at their own steps, so compare what the whole run averages to.
        games = [
            [value for name, value, _ in entry if name == "rollout/original_reward"]
            for entry in (log, expected_log)
        ]
        assert games[0] and sum(games[0]) == pytest.approx(sum(games[1]), rel=1e-6)


# A2C has no separate preprocessing stage, so its returns are read off the critic loss: with a
# learning rate of 0, the loss is the mean squared distance between values and returns.
def test_a2c_returns_bootstrap_timeouts_and_the_rollout_cutoff(horizon):
    horizon(25)
    agent = make_agent("A2C", learning_rate=0.0)
    params = jax.device_get((agent.actor_params, agent.critic_params))
    batches, log, _ = run_loop(agent, 3 * ROLLOUT)
    losses = {step: value for name, value, step in log if name == "loss/critic_loss"}
    assert decode_transition_flags(batches[1]["flags"])[1].any()
    batch = batches[1]
    # The entry after the last step is the first observation of the next rollout.
    states = rollout_states(agent, batch)
    assert_identical(
        states["unified_obs"][:, -1],
        rollout_states(agent, batches[2])["unified_obs"][:, 0],
    )
    series_values = values_of(agent, params, states)
    values, successors = series_values[:, :-1], series_values[:, 1:]
    valid = decode_transition_flags(batch["flags"])[2]
    targets = reference_targets("A2C", batch, values, successors)
    expected = np.square(targets - values)[valid].mean()
    assert losses[2 * ROLLOUT - WORKERS] == pytest.approx(expected, rel=1e-3)


# A rollout is one compiled call and the update another one. Between two logs nothing else is called
# and nothing crosses the host boundary, implicitly or explicitly; after the first log nothing is
# compiled.
def test_a_rollout_is_one_compiled_call_without_transfers(monkeypatch, tmp_path):
    agent = make_agent("PPO")
    events, compiles = [], []

    def record_transfers(name, crosses):
        function = getattr(jax, name)

        def recorded(tree, *args, **kwargs):
            if any(crosses(leaf) for leaf in jax.tree.leaves(tree)):
                events.append(name)
            return function(tree, *args, **kwargs)

        monkeypatch.setattr(jax, name, recorded)

    record_transfers("device_put", lambda leaf: not isinstance(leaf, jax.Array))
    record_transfers("device_get", lambda leaf: isinstance(leaf, jax.Array))
    for name in ("_compiled_rollout", "_train_step"):
        function = getattr(agent, name)
        monkeypatch.setattr(
            agent, name, lambda *a, n=name, f=function, **kw: (events.append(n), f(*a, **kw))[1]
        )

    def on_compile(event, seconds, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            compiles.append((metadata["fun_name"], len(boundaries)))

    boundaries = []
    ctx = SimpleNamespace(
        pbar=Bar(range(0, 12 * ROLLOUT, WORKERS)),
        logger_run=SimpleNamespace(log_metric=lambda *_: None),
        # Logs after rollouts 4, 8 and 12.
        log_interval=4 * ROLLOUT - WORKERS,
        eval_freq=None,
        progress=SimpleNamespace(
            env_steps=0, update_steps=0, log=lambda *_: boundaries.append(len(events))
        ),
    )
    jax.monitoring.register_event_duration_secs_listener(on_compile)
    try:
        with jax.transfer_guard("disallow"), jax.profiler.trace(tmp_path):
            agent.run_training_loop(ctx)
    finally:
        jax.monitoring.unregister_event_duration_listener(on_compile)

    assert len(boundaries) == 3
    interval = events[boundaries[1] : boundaries[2]]
    # The state re-enters after the second log, and the third log follows the last rollout.
    assert interval[0] == "device_put"
    assert interval[1:9] == ["_compiled_rollout", "_train_step"] * 4
    assert set(interval[9:]) == {"device_get"}
    assert compiles and not [name for name, logs in compiles if logs > 0]

    # The profiler sees every program that the runtime executes, also eager operations.
    [trace] = tmp_path.rglob("*.xplane.pb")
    names = [
        event.name
        for plane in jax.profiler.ProfileData.from_file(str(trace)).planes
        for line in plane.lines
        for event in line.events
    ]
    # Two for each rollout, one for each log that stacks the episode rows, and at the start the
    # acting of steps that may be left over at the end.
    assert names.count("CommonPjRtLoadedExecutable::ExecutePrepare") == 2 * 12 + 3 + 1


# A rollout only acts, which takes the three convolutions of the policy. The learner evaluates the
# critic in one batch.
def test_acting_evaluates_the_shared_cnn_once():
    from model_builder.flax.ac.ac_builder import model_builder_maker

    agent = make_agent("PPO", model=model_builder_maker)
    env_state, obs = agent.env.begin_compiled_steps(None)
    carry = env_state, obs, agent._action_key, *agent._device_episode_state()
    program = type(agent)._compiled_rollout.lower(agent, agent.actor_params, None, carry)
    assert program.compile().as_text().count(" convolution(") == 3


# Evaluation uses its own environments and the parameters at its step, so it neither disturbs
# training nor depends on when the rollout around it runs.
def test_evaluation_inside_a_rollout_matches_the_step_by_step_loop():
    results = []
    for compiled in (True, False):
        agent = make_agent("PPO", "CartPole-v1", compiled=compiled)
        _, log, _ = run_loop(agent, 4 * ROLLOUT, eval_freq=5 * WORKERS)
        evals = [entry for entry in log if entry[0].startswith("eval/")]
        results.append((evals, jax.device_get(agent.actor_params)))
    (evals, params), (expected_evals, expected_params) = results
    assert len({step for *_, step in evals}) == 13
    assert evals == expected_evals
    assert_close(params, expected_params)


def assert_same_run(agent, twin, slots, **options):
    """Train both agents; they must agree in everything that a run leaves behind or reports."""
    batches, log, progress = run_loop(agent, slots, **options)
    expected, expected_log, expected_progress = run_loop(twin, slots, **options)
    assert len(batches) == len(expected) == slots // ROLLOUT
    assert progress.env_steps == expected_progress.env_steps
    assert progress.update_steps == expected_progress.update_steps
    assert_close(learner_state(agent), learner_state(twin))
    assert_identical(agent._action_key, twin._action_key)
    assert_identical(agent.env.current_obs(), twin.env.current_obs())

    def reported(log, *prefixes):
        return [entry for entry in log if entry[0].startswith(prefixes)]

    prefixes = "rollout/episode", "rollout/timeout", "eval/"
    actual, reference = reported(log, *prefixes), reported(expected_log, *prefixes)
    assert sorted((n, s) for n, _, s in actual) == sorted((n, s) for n, _, s in reference)
    for (_, value, _), (_, other, _) in zip(sorted(actual), sorted(reference), strict=True):
        assert value == pytest.approx(other, rel=1e-4, abs=1e-4)
    return progress, log


# Steps after the last whole rollout cannot train, but they are part of the requested run: they move
# the simulator and count as env steps and episodes, also when there is no whole rollout at all.
@pytest.mark.parametrize("slots", [248, 120])
@pytest.mark.parametrize("env_id", [BREAKOUT, "Pendulum-v1"])
def test_leftover_steps_match_the_step_by_step_loop(env_id, slots, horizon):
    horizon(12)
    agent, twin = (make_agent("PPO", env_id, compiled=compiled) for compiled in (True, False))
    progress, log = assert_same_run(agent, twin, slots, eval_freq=5 * WORKERS, log_interval=WORKERS)
    # The time limit alone gives 12 real steps and a reset; a lost life ends an episode earlier.
    steps = slots // WORKERS
    if env_id == "Pendulum-v1":
        assert progress.env_steps == slots - WORKERS * (steps // 13)
    assert {"rollout/episode_length", "eval/episode_length"} <= {name for name, *_ in log}
    assert progress.update_steps == agent.actor_opt_state.count == 4 * (slots // ROLLOUT)


# The program for leftover steps is compiled at the start: a compile at the end of training would
# count as a late one.
def test_leftover_steps_compile_nothing_at_the_end(monkeypatch):
    agent = make_agent("PPO", "Pendulum-v1")
    events = []

    def on_compile(event, seconds, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            events.append(metadata["fun_name"])

    rollout = agent._compiled_rollout
    monkeypatch.setattr(
        agent, "_compiled_rollout", lambda *args: (events.append("rollout"), rollout(*args))[1]
    )
    leftover = agent._step_without_training
    monkeypatch.setattr(
        agent, "_step_without_training", lambda *a: (events.append("leftover"), leftover(*a))[1]
    )
    jax.monitoring.register_event_duration_secs_listener(on_compile)
    try:
        run_loop(agent, 4 * ROLLOUT + 3 * WORKERS)
    finally:
        jax.monitoring.unregister_event_duration_listener(on_compile)
    assert events[-1] == "leftover"
    assert any("_sample_actions" in name for name in events[: events.index("rollout")])


# --- Consecutive runs ---------------------------------------------------------------------------


# The environment goes on where the last run left it, so splitting a run changes nothing. With a
# limit of 16 steps, every episode ends with a rollout, and the first row of the next one only
# resets: of 32 steps per worker, 31 are real.
@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("algo", ["A2C", "PPO"])
def test_two_runs_equal_one_run_of_both_lengths(algo, compiled, horizon):
    horizon(STEPS)
    whole, split = (make_agent(algo, compiled=compiled) for _ in range(2))
    # Without logs, all updates run the same program, so even rounding agrees.
    batches, _, progress = run_loop(whole, 2 * ROLLOUT, log_interval=10**9)
    first, _, first_progress = run_loop(split, ROLLOUT, log_interval=10**9)
    second, _, second_progress = run_loop(split, ROLLOUT, log_interval=10**9)

    assert progress.env_steps == 248
    assert (first_progress.env_steps, second_progress.env_steps) == (128, 120)
    assert not decode_transition_flags(second[0]["flags"])[2][:, 0].any()
    assert_identical(first + second, batches)
    assert_identical(learner_state(split), learner_state(whole))
    assert_identical(split.env.current_obs(), whole.env.current_obs())


# An episode that spans two runs is reported whole. The split may also fall into leftover steps.
@pytest.mark.parametrize("slots", [ROLLOUT, ROLLOUT + 3 * WORKERS])
def test_an_episode_across_two_runs_keeps_its_length(slots, horizon):
    horizon(30)
    agent = make_agent("PPO", "Pendulum-v1")
    _, log, _ = run_loop(agent, slots, log_interval=WORKERS)
    assert not [name for name, *_ in log if name.startswith("rollout/episode")]
    _, log, _ = run_loop(agent, ROLLOUT, log_interval=WORKERS)
    assert {value for name, value, _ in log if name == "rollout/episode_length"} == {30.0}


# A reset starts new episodes: no row of the next run only resets, and no score carries over.
@pytest.mark.parametrize("compiled", [True, False])
def test_a_reset_between_runs_starts_new_episodes(compiled, horizon):
    horizon(STEPS)
    agent = make_agent("PPO", "Pendulum-v1", compiled=compiled)
    run_loop(agent, ROLLOUT)
    agent.env.reset()
    batches, log, progress = run_loop(agent, ROLLOUT, log_interval=WORKERS)
    assert decode_transition_flags(batches[0]["flags"])[2].all()
    assert progress.env_steps == ROLLOUT
    assert {value for name, value, _ in log if name == "rollout/episode_length"} == {16.0}


# --- Choice of the loop -------------------------------------------------------------------------


# "cpu" asks for rollouts in host memory, which a compiled rollout does not have.
@pytest.mark.parametrize("backend, compiled", [("auto", True), ("gpu", True), ("cpu", False)])
def test_an_explicit_cpu_memory_backend_steps_from_the_host(backend, compiled, monkeypatch):
    if backend == "gpu":
        # Stand in for the GPU; a compiled rollout does not use the buffer.
        device = jax.devices("cpu")[0]
        monkeypatch.setattr(base_class, "select_replay_device", lambda *_, **__: device)
        monkeypatch.setattr(base_class, "EpochBuffer", lambda *_, **__: None)
    agent = make_agent("PPO", "CartPole-v1", memory_backend=backend)
    assert agent.memory_backend == ("gpu" if backend == "gpu" else "cpu")
    # Both loops emit series. Only the compiled loop invokes _compiled_rollout.
    calls = []
    rollout = agent._compiled_rollout

    def record(*args):
        calls.append(True)
        return rollout(*args)

    monkeypatch.setattr(agent, "_compiled_rollout", record)
    batches, _, progress = run_loop(agent, 2 * ROLLOUT)
    assert len(batches) == 2 and all("obs_series" in batch for batch in batches)
    assert len(calls) == (2 if compiled else 0)
    assert progress.update_steps == agent.actor_opt_state.count == 8


# Observation statistics stay frozen until the update (issue #209), so a compiled rollout can act with
# them and stores raw observations.
def test_observation_normalization_runs_compiled_rollouts():
    agent = make_agent("PPO", "CartPole-v1", obs_rms_norm=True)
    batches, _, progress = run_loop(agent, 2 * ROLLOUT)
    assert len(batches) == 2 and all("obs_series" in batch for batch in batches)
    # Every real step counts once, the entry after the last step does not.
    assert agent.obs_rms.count == progress.env_steps > 0


# --- 64-bit mode --------------------------------------------------------------------------------


# With 64-bit types enabled, a count without an explicit type becomes int64 and no longer fits the
# carry of the scan.
@pytest.mark.parametrize("algo, env_id", [("A2C", "CartPole-v1"), ("PPO", "Pendulum-v1")])
def test_compiled_rollouts_run_with_x64_enabled(algo, env_id, horizon):
    horizon(12)
    with jax.enable_x64(True):
        agent, twin = (make_agent(algo, env_id, compiled=compiled) for compiled in (True, False))
        assert_same_run(agent, twin, 2 * ROLLOUT)


# --- Performance audit --------------------------------------------------------------------------


@pytest.fixture
def audited_run(monkeypatch, tmp_path):
    """Train under the audit's own hooks with a profiled window; they are gone after the test."""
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

    def run(agent, slots, window):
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
        ctx = SimpleNamespace(
            pbar=perf_audit._run.make_progress(0, slots, WORKERS),
            logger_run=SimpleNamespace(log_metric=lambda *_: None),
            # Logs after rollouts 4, 7, 10, ...: every third one.
            log_interval=3 * ROLLOUT,
            eval_freq=None,
            progress=TrainingProgress(),
        )
        with audit._traced_transfers():
            agent.run_training_loop(ctx)
        return audit.report()[0], ctx.progress

    yield run
    for audit in installed:
        jax.monitoring.unregister_event_duration_listener(audit._on_compile)
        jax.monitoring.unregister_event_listener(audit._on_event)


# A rollout runs at once, so a window covers every rollout that it touches, and it counts the real
# transitions, which the loop itself downloads only when it logs. With a limit of 16 steps, a worker
# spends every 17th step on a reset.
@pytest.mark.parametrize(
    "window, covered",
    [
        ((256, 320), (256, 384)),
        ((256, 384), (256, 384)),
        ((300, 310), (256, 384)),
        # Beyond a log, inside the steady state, which starts after rollout 7.
        ((1200, 1300), (1152, 1408)),
        # The leftover steps run one by one.
        ((1552, 1560), (1536, 1560)),
    ],
)
def test_performance_audit_counts_whole_rollouts(window, covered, audited_run, horizon):
    horizon(STEPS)
    agent = make_agent("PPO", "Pendulum-v1")
    report, progress = audited_run(agent, 1560, window)

    def real(start, end):
        return WORKERS * sum(step % 17 != 16 for step in range(start // WORKERS, end // WORKERS))

    profile, steady = report["profile"], report["steady_state"]
    rollouts = (covered[1] - covered[0]) // ROLLOUT
    assert profile["requested_steps"] == list(window)
    assert profile["steps"] == list(covered)
    assert not profile["cut_short"]
    assert profile["env_steps"] == report["explicit_transfers"]["env_steps"] == real(*covered)
    assert profile["update_steps"] == 4 * rollouts
    if covered == (256, 384):
        assert profile["env_steps"] == 120 and profile["dispatches"] == 2
    assert progress.env_steps == real(0, 1560)
    start = 7 * ROLLOUT
    inside = covered[0] >= start
    assert steady["env_steps"] == real(start, 1560) - inside * real(*covered)
    assert steady["update_steps"] == 4 * (12 - 7) - inside * 4 * rollouts
