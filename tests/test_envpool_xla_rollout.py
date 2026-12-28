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

from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env_builder.env_builder import EnvPoolVectorizedEnv
from env_builder.metrics import GymEnvMetrics
from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C.a2c import A2C
from jaxbl.core.env_protocols import (
    CompiledVectorizedEnv,
    PreparedEnvSpec,
    log_environment_metrics,
)
from jaxbl.core.epoch_buffer import decode_transition_flags
from jaxbl.core.rollout_stats import TrainingProgress
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.spo import SPO
from jaxbl.TPPO.tppo import TPPO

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
            jax.random.normal(k, shape)
            for k, shape in zip(jax.random.split(key, 3), shapes, strict=True)
        )
        params = {"shared": shared, "out": out}
        if action_type == "continuous":
            params["log_std"] = jnp.zeros((1, action_size[0]))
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
        batch = agent.buffer.get_buffer() if batch is None else batch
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
            bootstrap = 0.0 if terminal[worker, t] else next_values[worker, t]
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
# actions, old policy, the losses it logs, parameters and optimizer state. The compiled batch has
# acting-time values in place of successor observations, and these equal the critic at the
# successors that the other loop stores, for timeouts and for the last row as well. Breakout with a
# time limit mixes life losses and timeouts; without one, it reaches game overs.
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
    assert batches[0]["nxtobses"] is None
    for batch, reference in zip(batches, expected, strict=True):
        shared = reference.keys() - {"nxtobses"}
        assert_close({k: batch[k] for k in shared}, {k: reference[k] for k in shared})
        assert_identical(batch["obses"], reference["obses"])
        assert_identical(batch["flags"], reference["flags"])

    # The values of the first rollout belong to the initial parameters.
    values, next_values = (
        values_of(agent, initial, expected[0][name]) for name in ("obses", "nxtobses")
    )
    assert_close(batches[0]["values"], (values[..., None], next_values[..., None]))
    if algo != "A2C":
        out = agent._preprocess(initial[0], initial[1], None, **batches[0])
        targets = reference_targets(algo, expected[0], values, next_values)
        rows = decode_transition_flags(expected[0]["flags"])[2]
        assert_close(np.asarray(out[3]).reshape(rows.shape)[rows], targets[rows], atol=1e-4)

    assert_close(learner_state(agent), learner_state(twin))
    moved = jax.tree.map(lambda a, b: np.abs(a - b).max(), agent.actor_params, initial[0])
    assert max(jax.tree.leaves(moved)) > 1e-3
    assert progress.env_steps == expected_progress.env_steps == valid.sum()
    assert progress.update_steps == expected_progress.update_steps

    # What a reset-only row holds, now also its value, reaches nothing (issue #178).
    batch = next(b for b in batches if not decode_transition_flags(b["flags"])[2].all())
    rows = decode_transition_flags(batch["flags"])[2]
    poisoned = jax.tree.map(
        lambda x: np.where(rows.reshape(rows.shape + (1,) * (x.ndim - 2)), x, np.nan),
        batch["values"],
    )
    key = None if algo == "A2C" else agent._train_key
    results = [
        agent._train_step(
            *learner_state(agent), key, jnp.int32(0), diagnostics=True, **jax.device_put(data)
        )
        for data in (batch, batch | {"values": poisoned})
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
def test_a2c_returns_bootstrap_from_acting_values(horizon):
    horizon(25)
    agent = make_agent("A2C", learning_rate=0.0)
    params = jax.device_get((agent.actor_params, agent.critic_params))
    batches, log, _ = run_loop(agent, 3 * ROLLOUT)
    losses = {step: value for name, value, step in log if name == "loss/critic_loss"}
    assert decode_transition_flags(batches[1]["flags"])[1].any()
    batch = batches[1]
    values = values_of(agent, params, batch["obses"])
    successors = np.concatenate(
        (values[:, 1:], values_of(agent, params, batches[2]["obses"])[:, :1]), 1
    )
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
    # Two for each rollout, and one for each log that stacks the episode rows.
    assert names.count("CommonPjRtLoadedExecutable::ExecutePrepare") == 2 * 12 + 3


# Policy and value share the CNN, whose features a step needs once: three convolutions for the steps
# of the rollout and three for the value after its last one.
def test_acting_evaluates_the_shared_cnn_once():
    from model_builder.flax.ac.ac_builder import model_builder_maker

    agent = make_agent("PPO", model=model_builder_maker)
    env_state, obs = agent.env.begin_compiled_steps(None)
    carry = env_state, obs, agent._action_key, *agent._initial_episode_state()
    program = type(agent)._compiled_rollout.lower(
        agent, agent.actor_params, agent.critic_params, carry
    )
    assert program.compile().as_text().count(" convolution(") == 6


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


# Steps after the last whole rollout could not train, so they do not run and are not counted.
def test_leftover_steps_do_not_run():
    agent = make_agent("PPO", "CartPole-v1")
    batches, _, progress = run_loop(agent, 2 * ROLLOUT + 3 * WORKERS)
    assert len(batches) == 2
    valid = [decode_transition_flags(batch["flags"])[2] for batch in batches]
    assert progress.env_steps == np.sum(valid)
    assert progress.update_steps == agent.actor_opt_state.count


# A second run continues from the environment that the first one left.
def test_training_continues_across_runs():
    agent = make_agent("PPO", "CartPole-v1")
    first, *_ = run_loop(agent, ROLLOUT)
    last = agent.env.current_obs()["unified_obs"]
    second, *_ = run_loop(agent, ROLLOUT)
    assert_identical(second[0]["obses"]["unified_obs"][:, 0], last)
    assert (first[0]["obses"]["unified_obs"][:, 0] != last).any()


# Running observation statistics change with every step, so this option keeps the other loop.
def test_observation_normalization_keeps_the_step_by_step_loop():
    agent = make_agent("PPO", "CartPole-v1", obs_rms_norm=True)
    agent._compiled_rollout = None
    batches, _, progress = run_loop(agent, 2 * ROLLOUT)
    assert len(batches) == 2 and batches[0]["nxtobses"] is not None
    assert progress.env_steps > 0
