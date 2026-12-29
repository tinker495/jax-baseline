"""Contract of the Isaac Lab adapter, on CPU and without Isaac Sim.

Author: ksjung (tinker495)
Why: issue #164 connects Isaac Lab to the vector environment contract of
``jaxbl.core.env_protocols``. Isaac Lab resets finished episodes inside ``step()`` and returns only
the observation after the reset, so the adapter has to supply the terminal observation itself.
What: each test names the requirement of #164 that it specifies. The expected values come from the
hand-computable dynamics of ``FakeIsaacEnv``, which follows the documented order of
``ManagerBasedRLEnv.step`` (physics, terminations, rewards, reset, observations), never from the
adapter's output.
"""

from __future__ import annotations

import json
import multiprocessing
import pickle
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from gymnasium import spaces

from env_builder.env_builder import get_env_builder
from experiments.cli._validation import parse_runner_args
from experiments.cli.apex_dpg import APEX_DPG_RUNNER
from experiments.cli.apex_qnet import APEX_QNET_RUNNER
from experiments.cli.dpg import DPG_RUNNER
from experiments.cli.impala import IMPALA_RUNNER
from experiments.cli.qnet import QNET_RUNNER
from jaxbl.core.env_info import get_local_env_info
from jaxbl.core.env_protocols import (
    PreparedEnvSpec,
    VectorizedEvalEnv,
    vector_autoreset_mask,
)
from jaxbl.core.eval import evaluate_policy

torch = pytest.importorskip("torch")

from env_builder import isaaclab_env as adapter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/isaaclab/flashsac_isaaclab_g1.yaml"
RESET_POSITION = 100.0


def observe_position(env):
    return env.position


def observe_height(env):
    return env.position * 10


def observe_cached(env):
    """Read a derived quantity as Isaac Lab's asset data does: once per simulation time."""
    cache = env.scene.articulations["robot"].data._projected_gravity_b
    if cache.timestamp < env.time:
        cache.value, cache.timestamp = env.position.clone(), env.time
    return cache.value


class FakeObservationManager:
    def __init__(self, env, groups):
        self._env = env
        self.active_terms = {name: [name] for name in groups}
        self._group_obs_term_cfgs = {
            name: [SimpleNamespace(func=func, history_length=0, modifiers=None, noise=None)]
            for name, func in groups.items()
        }

    def compute(self, update_history=False):
        return {name: terms[0].func(self._env) for name, terms in self._group_obs_term_cfgs.items()}


class FakeIsaacEnv:
    """Each row moves by its action; it terminates above ``bound`` and times out at ``length``.

    A reset puts a row at RESET_POSITION. Every returned tensor is a reused simulator buffer.
    """

    def __init__(self, workers=3, length=4, bound=5.0, groups=None):
        self.num_envs, self.max_episode_length, self.bound = workers, length, bound
        self.device = torch.device("cpu")
        self.single_action_space = spaces.Box(-np.inf, np.inf, (1,))
        self.position = torch.zeros(workers, 1)
        self.episode_length_buf = torch.zeros(workers, dtype=torch.long)
        self.reward = torch.zeros(workers)
        self.extras = {}
        self.actions = []
        self.closed = 0
        self.time = 0.0
        caches = {name: SimpleNamespace(timestamp=-1.0) for name in adapter._ROOT_STATE_CACHES}
        robot = SimpleNamespace(data=SimpleNamespace(**caches))
        self.scene = SimpleNamespace(articulations={"robot": robot}, rigid_objects={})
        self.observation_manager = FakeObservationManager(
            self, groups or {"policy": observe_position}
        )

    def _reset_idx(self, env_ids):
        self.position[env_ids] = RESET_POSITION
        self.episode_length_buf[env_ids] = 0
        self.extras["log"] = {"resets": float(len(env_ids))}

    def reset(self, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        self._reset_idx(torch.arange(self.num_envs))
        self.position[:] = 0
        return self.observation_manager.compute(), self.extras

    def step(self, action):
        self.actions.append(action.clone())
        self.position += action
        self.time += 1.0
        self.episode_length_buf += 1
        terminated = (self.position[:, 0] > self.bound).clone()
        truncated = self.episode_length_buf >= self.max_episode_length
        self.reward[:] = self.position[:, 0]
        finished = (terminated | truncated).nonzero().flatten()
        if len(finished):
            self._reset_idx(finished)
        return self.observation_manager.compute(), self.reward, terminated, truncated, self.extras

    def close(self):
        self.closed += 1


def make_adapter(fake=None, *, jax_arrays=True, env_id="Isaac-Fake-v0", **options):
    options = {"randomize_episode_starts": False, **options}
    fake = FakeIsaacEnv() if fake is None else fake
    return adapter.IsaacLabVectorizedEnv(
        env_id, fake, torch, seed=0, jax_arrays=jax_arrays, **options
    )


def step(env, *actions):
    env.step(np.array(actions, dtype=np.float32)[:, None])
    observation, reward, terminated, truncated, _ = env.get_result()
    return (
        {key: np.asarray(value)[:, 0].tolist() for key, value in observation.items()},
        np.asarray(reward).tolist(),
        np.asarray(terminated).tolist(),
        np.asarray(truncated).tolist(),
    )


def current(env, key="unified_policy"):
    return np.asarray(env.current_obs()[key])[:, 0].tolist()


# Requirement: terminated and truncated stay apart, and a partial reset never puts the next
# episode's first observation into the transition that ended the previous one.


@pytest.mark.parametrize("jax_arrays", [True, False])
def test_termination_keeps_the_terminal_observation(jax_arrays):
    fake = FakeIsaacEnv(bound=1.5)
    env = make_adapter(fake, jax_arrays=jax_arrays)
    step(env, 1.0, 0.5, 0.0)
    observation, reward, terminated, truncated = step(env, 1.0, 0.5, 0.0)
    # Row 0 reaches 2.0 > 1.5; the others go on.
    assert observation == {"unified_policy": [2.0, 1.0, 0.0]}
    assert reward == [2.0, 1.0, 0.0]
    assert terminated == [True, False, False]
    assert truncated == [False, False, False]
    assert current(env) == [RESET_POSITION, 1.0, 0.0]


@pytest.mark.parametrize("jax_arrays", [True, False])
def test_timeout_keeps_the_terminal_observation(jax_arrays):
    fake = FakeIsaacEnv(length=3)
    env = make_adapter(fake, jax_arrays=jax_arrays)
    fake.episode_length_buf[1] = 1  # Only row 1 reaches step 3 on the second step.
    step(env, 0.5, 1.0, 0.25)
    observation, _, terminated, truncated = step(env, 0.5, 1.0, 0.25)
    assert observation == {"unified_policy": [1.0, 2.0, 0.5]}
    assert terminated == [False, False, False]
    assert truncated == [False, True, False]
    assert current(env) == [1.0, RESET_POSITION, 0.5]


def test_termination_and_timeout_in_one_step_report_both_flags():
    env = make_adapter(FakeIsaacEnv(length=1, bound=0.5))
    observation, _, terminated, truncated = step(env, 1.0, 0.0, 0.0)
    assert observation == {"unified_policy": [1.0, 0.0, 0.0]}
    assert terminated == [True, False, False]
    assert truncated == [True, True, True]
    assert current(env) == [RESET_POSITION] * 3


def test_a_new_episode_does_not_show_the_finished_one_through_a_cache():
    env = make_adapter(FakeIsaacEnv(bound=0.5, groups={"policy": observe_cached}))
    observation, *_ = step(env, 1.0, 0.25, 0.0)
    assert observation == {"unified_policy": [1.0, 0.25, 0.0]}
    assert current(env) == [RESET_POSITION, 0.25, 0.0]


def test_a_step_without_a_reset_returns_the_next_observation():
    env = make_adapter()
    step(env, 1.0, 1.0, 1.0)
    observation, *_ = step(env, 1.0, 0.0, 0.0)
    assert observation == {"unified_policy": [2.0, 1.0, 1.0]}
    assert current(env) == [2.0, 1.0, 1.0]


def test_every_returned_row_is_a_real_transition():
    # Isaac Lab resets within the step, so no row is an autoreset dummy.
    env = make_adapter(FakeIsaacEnv(length=1))
    env.step(np.zeros((3, 1), dtype=np.float32))
    _, _, terminated, truncated, infos = env.get_result()
    assert not np.asarray(vector_autoreset_mask(env, terminated, truncated, infos)).any()
    assert env.env_info["autoreset_steps"] is False


@pytest.mark.parametrize(
    "stateful",
    [
        {"history_length": 3},
        {"func": type("ClassTerm", (), {"__call__": lambda self, env: env.position})()},
        {"modifiers": [SimpleNamespace(func=object())]},
        # Isaac Lab stores the instance of a NoiseModelCfg's class in func; it may hold a bias.
        {"noise": SimpleNamespace(func=type("Bias", (), {"__call__": lambda self, x: x})())},
    ],
    ids=["history", "class term", "class modifier", "class noise model"],
)
def test_observations_that_cannot_be_repeated_are_refused(stateful):
    # Requirement: a combination without the needed terminal observation is blocked.
    fake = FakeIsaacEnv()
    vars(fake.observation_manager._group_obs_term_cfgs["policy"][0]).update(stateful)
    with pytest.raises(ValueError, match="terminal observation is not available"):
        make_adapter(fake)


class CallableString(str):
    """Isaac Lab's ResolvableString: a function named in a configuration and loaded when called."""

    def __call__(self, value, cfg):
        return value


@pytest.mark.parametrize(
    "func", [lambda value, cfg: value, CallableString("noise_model:uniform_noise")]
)
def test_function_noise_is_allowed(func):
    # The G1 task draws uniform noise through a plain function, which its configuration names.
    fake = FakeIsaacEnv()
    noise = SimpleNamespace(func=func)
    fake.observation_manager._group_obs_term_cfgs["policy"][0].noise = noise
    make_adapter(fake)


# Requirement: the simulator's reused buffers never change an observation that was handed out.


@pytest.mark.parametrize("jax_arrays", [True, False])
def test_results_do_not_alias_simulator_buffers(jax_arrays):
    fake = FakeIsaacEnv(bound=0.8)
    env = make_adapter(fake, jax_arrays=jax_arrays)
    initial = env.current_obs()
    env.step(np.array([[1.0], [0.5], [0.0]], dtype=np.float32))
    result = env.get_result()
    after = env.current_obs()
    fake.position.fill_(-7.0)
    fake.reward.fill_(-7.0)
    env.step(np.zeros((3, 1), dtype=np.float32))
    assert np.asarray(initial["unified_policy"])[:, 0].tolist() == [0.0, 0.0, 0.0]
    assert np.asarray(result[0]["unified_policy"])[:, 0].tolist() == [1.0, 0.5, 0.0]
    assert np.asarray(result[1]).tolist() == [1.0, 0.5, 0.0]
    assert np.asarray(after["unified_policy"])[:, 0].tolist() == [RESET_POSITION, 0.5, 0.0]


# Requirement (AGENTS.md, transfer boundary): no forced synchronization in a step. JAX's stream waits
# for torch's on the device, through torch.Tensor.__dlpack__(stream=...), so the host never does.
# from_dlpack(copy=True) crashed real runs, so a copy is always torch's own.


class CudaLikeTensor(torch.Tensor):
    """A CPU tensor that takes the adapter's CUDA paths."""

    is_cuda = property(lambda self: True)


class CudaLikeEnv(FakeIsaacEnv):
    def __init__(self):
        super().__init__(
            bound=0.8, groups={"policy": lambda env: env.position.as_subclass(CudaLikeTensor)}
        )

    def step(self, action):
        observation, *results, extras = super().step(action)
        return observation, *(value.as_subclass(CudaLikeTensor) for value in results), extras


def test_a_step_hands_copies_to_jax_without_blocking_the_host(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("the host waits for the GPU")

    for owner, name in (
        (torch.cuda, "current_stream"),
        (torch.cuda, "synchronize"),
        (torch.cuda.Stream, "synchronize"),
        (torch.cuda.Event, "synchronize"),
        (jax, "block_until_ready"),
    ):
        monkeypatch.setattr(owner, name, refuse)
    imports = []
    from_dlpack = jax.dlpack.from_dlpack

    def record(tensor, *args, **options):
        imports.append((tensor, args, options))
        return from_dlpack(tensor, *args, **options)

    monkeypatch.setattr(jax.dlpack, "from_dlpack", record)
    fake = CudaLikeEnv()
    env = make_adapter(fake)
    imports.clear()
    env.step(np.array([[1.0], [0.5], [0.0]], dtype=np.float32))
    successor, reward, terminated, truncated, _ = env.get_result()

    # One DLPack packet carries both observations, the reward and both flags.
    assert len(imports) == 1
    assert all(isinstance(tensor, CudaLikeTensor) for tensor, _, _ in imports)
    assert all((args, options) == ((), {}) for _, args, options in imports)
    simulator = {fake.position.data_ptr(), fake.reward.data_ptr()}
    assert simulator.isdisjoint(tensor.data_ptr() for tensor, _, _ in imports)
    assert np.asarray(successor["unified_policy"])[:, 0].tolist() == [1.0, 0.5, 0.0]
    assert np.asarray(reward).tolist() == [1.0, 0.5, 0.0]
    assert np.asarray(terminated).tolist() == [True, False, False]
    assert np.asarray(truncated).tolist() == [False] * 3


# JAX 0.10.0 read unfinished copies in real training runs; 0.12.2 is the oldest version tested clean.


def test_jax_versions_without_a_tested_handoff_are_refused(monkeypatch):
    monkeypatch.setattr(jax, "__version__", "0.12.1")
    monkeypatch.setattr(jax, "__version_info__", (0, 12, 1))
    with pytest.raises(ImportError, match="needs JAX 0.12.2 or later, found 0.12.1"):
        make_adapter()
    make_adapter(jax_arrays=False)
    monkeypatch.setattr(adapter.metadata, "version", SUPPORTED.__getitem__)
    with pytest.raises(ImportError, match="needs JAX 0.12.2"):  # Before Isaac Sim starts.
        adapter.make_isaaclab_env("Isaac-Fake-v0", 2, jax_arrays=True)


# Requirement: observation groups map to actor and critic inputs explicitly.

BOTH = {"policy": observe_position, "critic": observe_height}


@pytest.mark.parametrize(
    ("groups", "options", "expected"),
    [
        ({"policy": observe_position}, {}, {"unified_policy": 1.0}),
        (BOTH, {}, {"actor_obs": 1.0, "critic_obs": 10.0}),
        (BOTH, {"share_actor_obs": True}, {"unified_obs": 1.0, "critic_obs": 10.0}),
        (BOTH, {"observation_key": "critic"}, {"unified_critic": 10.0}),
    ],
    ids=["policy only", "separate", "shared actor", "selected group"],
)
def test_observation_groups_map_to_roles(groups, options, expected):
    env = make_adapter(FakeIsaacEnv(groups=groups), **options)
    observation, *_ = step(env, 1.0, 1.0, 1.0)
    assert observation == {key: [value] * 3 for key, value in expected.items()}
    assert env.env_info["observation_space"] == {key: [1] for key in expected}


def test_sharing_the_actor_group_needs_a_critic_group():
    with pytest.raises(ValueError, match="requires actor and critic"):
        make_adapter(share_actor_obs=True)


@pytest.mark.parametrize("groups", [("policy", "teacher"), ("critic",)])
def test_groups_without_a_role_are_refused(groups):
    with pytest.raises(ValueError, match="do not map to an actor and a critic"):
        adapter.select_observation_groups(SimpleNamespace(**dict.fromkeys(groups, 1)), None)


def test_a_selected_group_drops_the_others():
    observations = SimpleNamespace(policy="policy", critic="critic", teacher="teacher")
    adapter.select_observation_groups(observations, "policy")
    assert vars(observations) == {"policy": "policy", "critic": None, "teacher": None}
    with pytest.raises(ValueError, match="is not one of"):
        adapter.select_observation_groups(observations, "typo")


# Requirement: actions follow FlashSAC's wrapper, clamp(action, -1, 1) * bound, in float32.


@pytest.mark.parametrize(
    ("env_id", "bound"), [("Isaac-Velocity-Flat-G1-v0", 1.0), ("Isaac-Lift-Cube-Franka-v0", 3.0)]
)
def test_actions_are_clipped_and_scaled(env_id, bound):
    fake = FakeIsaacEnv()
    env = make_adapter(fake, env_id=env_id)
    env.step(np.array([[-2.0], [0.5], [2.0]], dtype=np.float64))
    assert fake.actions[0].dtype == torch.float32
    assert fake.actions[0][:, 0].tolist() == [-bound, 0.5 * bound, bound]
    assert (env.action_space.low.item(), env.action_space.high.item()) == (-1.0, 1.0)


def test_a_wrong_action_shape_is_refused():
    with pytest.raises(ValueError, match="Expected actions with shape"):
        make_adapter().step(np.zeros((2, 1), dtype=np.float32))


def test_result_types_and_shapes():
    env = make_adapter()
    env.step(np.zeros((3, 1), dtype=np.float32))
    observation, reward, terminated, truncated, _ = env.get_result()
    assert (observation["unified_policy"].shape, reward.shape) == ((3, 1), (3,))
    assert (observation["unified_policy"].dtype, reward.dtype) == (np.float32, np.float32)
    assert (terminated.dtype, truncated.dtype) == (np.bool_, np.bool_)


def test_steps_and_results_alternate():
    env = make_adapter()
    with pytest.raises(RuntimeError, match="without a preceding step"):
        env.get_result()
    env.step(np.zeros((3, 1), dtype=np.float32))
    with pytest.raises(RuntimeError, match="before collecting"):
        env.step(np.zeros((3, 1), dtype=np.float32))
    with pytest.raises(RuntimeError, match="in flight"):
        env.reset()


def test_training_starts_spread_over_an_episode():
    # FlashSAC's wrapper draws the initial episode step from [0, max_episode_length).
    fake = FakeIsaacEnv(workers=256, length=4)
    make_adapter(fake, randomize_episode_starts=True)
    assert set(fake.episode_length_buf.tolist()) == {0, 1, 2, 3}


def test_the_reset_log_is_recorded_once_per_reset():
    # Isaac Lab leaves extras["log"] in place until the next reset.
    env = make_adapter(FakeIsaacEnv(length=2))
    for _ in range(5):  # Resets of all three rows at steps 2 and 4.
        step(env, 0.0, 0.0, 0.0)
    rows = adapter._MetricRows()
    env.log_metrics(rows, 7)
    assert rows.rows == [("rollout/resets", 3.0, 7)]
    assert env._metrics._weights == {}


def test_close_is_idempotent():
    fake = FakeIsaacEnv()
    env = make_adapter(fake)
    env.close()
    env.close()
    assert fake.closed == 1


def test_close_releases_the_simulator_and_its_observations():
    fake = FakeIsaacEnv(length=1)
    env = make_adapter(fake)
    env.step(np.zeros((3, 1), dtype=np.float32))
    env.close()
    assert fake._reset_idx == env._isaaclab_reset_idx  # Isaac Lab's own method is back.
    assert (env.current_obs(), env._terminal, env._pending) == ({}, None, None)


# Requirement: evaluation is isolated from the training environment and its generators, and every
# process ends with the run, also after an error. The functions below run in the spawned process.


def make_fake_evaluation(env_id, worker_num, seed, *, for_evaluation, **_):
    assert for_evaluation
    return adapter.IsaacLabVectorizedEnv(
        env_id,
        FakeIsaacEnv(workers=worker_num, bound=1.5),
        torch,
        seed,
        randomize_episode_starts=False,
    )


def fail_to_start(**_):
    raise FileNotFoundError("no asset")


def die_at_start(**_):
    import os

    os._exit(3)


@pytest.fixture
def evaluation():
    env = adapter.IsaacLabEvaluationEnv(
        make_env=make_fake_evaluation, env_id="Isaac-Fake-v0", worker_num=3, seed=1
    )
    yield env
    env.close()


def test_evaluation_runs_in_its_own_process(evaluation):
    training = make_adapter(FakeIsaacEnv(bound=1.5))
    step(training, 0.5, 0.5, 0.5)
    generator = torch.get_rng_state()

    assert isinstance(evaluation, VectorizedEvalEnv)
    observation, _, terminated, _ = step(evaluation, 1.0, 1.0, 1.0)
    observation, _, terminated, truncated = step(evaluation, 1.0, 0.0, 0.0)
    assert observation == {"unified_policy": [2.0, 1.0, 1.0]}
    assert (terminated, truncated) == ([True, False, False], [False] * 3)
    assert current(evaluation) == [RESET_POSITION, 1.0, 1.0]
    evaluation.reset(seed=5)
    assert current(evaluation) == [0.0] * 3

    assert current(training) == [0.5] * 3
    assert training.env.episode_length_buf.tolist() == [1, 1, 1]
    assert torch.equal(torch.get_rng_state(), generator)


def test_the_core_evaluation_loop_accepts_the_process(evaluation):
    rows = adapter._MetricRows()
    # Every episode starts at 0 and times out at step 4 without moving: return 0, length 4.
    result = evaluate_policy(evaluation, 3, lambda _: np.zeros((3, 1), np.float32), rows, steps=9)
    assert (result["mean_reward"], result["mean_ep_len"]) == (0.0, 4.0)
    metrics = {key: (value, at) for key, value, at in rows.rows}
    assert metrics["eval/timeout_rate"] == (1.0, 9)
    assert metrics["eval/resets"] == (3.0, 9)


def test_closing_ends_the_evaluation_process(evaluation):
    evaluation.step(np.zeros((3, 1), dtype=np.float32))  # Also with a result in flight.
    evaluation.close()
    evaluation.close()
    assert evaluation._process.exitcode == 0


def test_an_evaluation_error_reaches_the_training_process(evaluation):
    evaluation.step(np.zeros((9, 1), dtype=np.float32))
    with pytest.raises(RuntimeError, match="Expected actions with shape"):
        evaluation.get_result()


@pytest.mark.parametrize(
    ("make_env", "message"), [(fail_to_start, "no asset"), (die_at_start, "exit code 3")]
)
def test_a_failed_start_is_reported(make_env, message):
    with pytest.raises(RuntimeError, match=message):
        adapter.IsaacLabEvaluationEnv(make_env=make_env)


# Requirement (#164 follow-up): a run that never evaluates does not pay for a second simulator, so
# the process starts at the first use. What it reports must match what the training promised.


def lazy_evaluation(make_env=make_fake_evaluation, **changes):
    env_info = make_adapter().get_info() | changes
    return adapter.IsaacLabEvaluationEnv(
        make_env=make_env, env_info=env_info, env_id="Isaac-Fake-v0", worker_num=3, seed=1
    )


def test_an_unused_evaluation_never_starts_a_process(monkeypatch):
    def refuse(*_):
        raise AssertionError("a process was started")

    monkeypatch.setattr(adapter.multiprocessing, "get_context", refuse)
    env = lazy_evaluation()
    rows = adapter._MetricRows()
    assert isinstance(env, VectorizedEvalEnv)
    assert env.get_info()["observation_space"] == {"unified_policy": [1]}
    env.log_metrics(rows, 0)
    env.close()
    env.close()
    assert rows.rows == []
    with pytest.raises(RuntimeError, match="is closed"):
        env.reset()


@pytest.mark.parametrize(
    ("use", "position"),
    [
        (lambda env: env.reset(seed=5), 0.0),
        (lambda env: env.current_obs(), 0.0),
        (lambda env: step(env, 1.0, 1.0, 1.0), 1.0),
    ],
    ids=["reset", "current_obs", "step"],
)
def test_the_first_use_starts_the_process_once(use, position):
    env = lazy_evaluation()
    try:
        assert env._process is None
        use(env)
        process = env._process
        assert process.is_alive()
        assert current(env) == [position] * 3
        step(env, 0.5, 0.5, 0.5)
        assert current(env) == [position + 0.5] * 3
        assert env._process is process
    finally:
        env.close()
    assert process.exitcode == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("env_id", "Isaac-Other-v0"),
        ("worker_num", 4),
        ("observation_space", {"unified_policy": [2]}),
        ("action_size", [2]),
    ],
)
def test_an_evaluation_unlike_the_training_is_refused(key, value):
    env = lazy_evaluation(**{key: value})
    with pytest.raises(RuntimeError, match=f"differs from the training environment.*{key}"):
        env.reset()
    assert env._process.exitcode == 0


def test_a_failed_late_start_is_reported_and_not_retried():
    env = lazy_evaluation(make_env=fail_to_start)
    with pytest.raises(RuntimeError, match="no asset"):
        env.reset()
    with pytest.raises(RuntimeError, match="is closed"):
        env.reset()


def hang(**_):
    time.sleep(600)


def make_hanging_step(**options):
    env = make_fake_evaluation(**options)
    env.env.step = hang_on_step
    return env


def hang_on_step(_):
    time.sleep(600)


def test_a_hung_start_times_out_and_ends_the_process():
    with pytest.raises(TimeoutError, match="did not answer within 0.5 s"):
        adapter.IsaacLabEvaluationEnv(make_env=hang, start_timeout=0.5)
    assert multiprocessing.active_children() == []


def test_a_hung_step_times_out_and_ends_the_process():
    env = adapter.IsaacLabEvaluationEnv(
        make_env=make_hanging_step, reply_timeout=0.5, env_id="Fake", worker_num=3, seed=1
    )
    env.step(np.zeros((3, 1), dtype=np.float32))
    with pytest.raises(TimeoutError, match="did not answer within 0.5 s"):
        env.get_result()
    assert multiprocessing.active_children() == []
    with pytest.raises(RuntimeError, match="is closed"):
        env.reset()


# Requirement (review of #164): the timeout bounds a whole message in both directions. A process that
# stops in the middle of a reply, or that no longer reads, must not hang the training. The functions
# below replace the evaluation process's own side of the connection.


def send_half(connection, message, timeout=None):
    data = pickle.dumps(message)
    connection.sendall(adapter._LENGTH.pack(len(data)) + data[: len(data) // 2])
    time.sleep(600)


def send_a_trickle(connection, message, timeout=None):
    connection.sendall(adapter._LENGTH.pack(10_000))
    for _ in range(10_000):  # Every byte comes well within the timeout, the message does not.
        connection.sendall(b"x")
        time.sleep(0.05)


def send_half_and_die(connection, message, timeout=None):
    import os

    connection.sendall(adapter._LENGTH.pack(1000) + b"x")
    # A helper process that survives and keeps the connection open, so its end is not reported.
    subprocess.Popen(["sleep", "5"], pass_fds=[connection.fileno()])
    os._exit(4)


def make_evaluation_that_breaks(function, replacement, **options):
    env = make_fake_evaluation(**options)
    take_step = env.env.step

    def step_and_break(action):
        setattr(adapter, function, replacement)
        return take_step(action)

    env.env.step = step_and_break
    return env


def breaking_evaluation(function, replacement):
    return adapter.IsaacLabEvaluationEnv(
        make_env=partial(make_evaluation_that_breaks, function, replacement),
        reply_timeout=0.5,
        env_id="Fake",
        worker_num=3,
        seed=1,
    )


@pytest.mark.parametrize(
    ("replacement", "error", "message"),
    [
        (send_half, TimeoutError, "did not answer within 0.5 s"),
        (send_a_trickle, TimeoutError, "did not answer within 0.5 s"),
        (send_half_and_die, RuntimeError, "died with exit code 4"),
    ],
)
def test_an_unfinished_reply_ends_the_process(replacement, error, message):
    env = breaking_evaluation("_send_message", replacement)
    step(env, 0.0, 0.0, 0.0)  # Python has already looked up the function that sends this reply.
    env.step(np.zeros((3, 1), dtype=np.float32))
    started = time.monotonic()
    with pytest.raises(error, match=message):
        env.get_result()
    assert time.monotonic() - started < 10
    assert multiprocessing.active_children() == []


def test_a_request_that_nobody_reads_times_out_and_ends_the_process():
    env = breaking_evaluation("_receive_message", hang_on_step)
    env.step(np.zeros((3, 1), dtype=np.float32))
    env.get_result()
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="did not take a request within 0.5 s"):
        env.step(np.zeros((3, 10_000_000), dtype=np.float32))  # More than the socket buffers hold.
    assert time.monotonic() - started < 10
    assert multiprocessing.active_children() == []
    with pytest.raises(RuntimeError, match="is closed"):
        env.reset()


def test_a_process_that_dies_between_steps_is_reported(evaluation):
    evaluation._process.kill()
    evaluation._process.join()
    with pytest.raises(RuntimeError, match="died with exit code -9"):
        evaluation.step(np.zeros((3, 1), dtype=np.float32))
        evaluation.get_result()


def test_a_start_that_fails_in_the_training_process_leaves_no_process(monkeypatch):
    def refuse(self, observation):
        raise MemoryError("no room for the first observation")

    monkeypatch.setattr(adapter.IsaacLabEvaluationEnv, "_delivered", refuse)
    with pytest.raises(MemoryError, match="no room"):
        lazy_evaluation().reset()
    # A function that cannot be sent to the process fails before the process exists.
    with pytest.raises((AttributeError, pickle.PicklingError), match="local object"):
        lazy_evaluation(make_env=lambda **_: None).reset()
    assert multiprocessing.active_children() == []


def test_only_the_next_observation_goes_to_the_device():
    # The core's evaluation loop reads rewards and flags on the host and drops the successor.
    env = adapter.IsaacLabEvaluationEnv(
        make_env=make_fake_evaluation, jax_arrays=True, env_id="Fake", worker_num=3, seed=1
    )
    try:
        env.step(np.zeros((3, 1), dtype=np.float32))
        successor, *results, _ = env.get_result()
        arrays = [successor["unified_policy"], *results]
        assert [type(array) for array in arrays] == [np.ndarray] * 4
        assert isinstance(env.current_obs()["unified_policy"], jax.Array)
    finally:
        env.close()


# Requirement: Isaac Sim ends the process itself, so the adapter has to hand it the exit status.
# A failed performance audit raises SystemExit(1), and Isaac Sim must not turn that into 0.

EXIT_SCRIPT = """
import os, sys, types


class App:
    def close(self, exit_code=0):  # Like SimulationApp.close() with its default fast shutdown.
        sys.stdout.flush()
        os._exit(exit_code)


class AppLauncher:
    def __init__(self, **_):
        self.app = App()


for name in ("isaaclab", "isaaclab.app"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["isaaclab.app"].AppLauncher = AppLauncher
from env_builder import isaaclab_env

isaaclab_env._launch_app("cuda:0")


def main():
"""

# The statuses are those of the Python documentation of sys.exit(), and 128 + SIGINT for Ctrl-C.
EXITS = {
    "return": 0,
    "sys.exit()": 0,
    "sys.exit(0)": 0,
    "raise SystemExit(1)": 1,
    "sys.exit(3)": 3,
    "sys.exit('failed')": 1,
    "raise ValueError('failed')": 1,
    "raise KeyboardInterrupt": 130,
    "try: sys.exit(3)\n    except SystemExit: pass": 0,
}


def test_the_exit_status_survives_isaac_sim():
    processes = {
        ending: subprocess.Popen(
            [sys.executable, "-c", f"{EXIT_SCRIPT}    {ending}\n\nmain()"],
            cwd=ROOT,
            stderr=subprocess.PIPE,
            text=True,
        )
        for ending in EXITS
    }
    errors = {ending: process.communicate(timeout=120)[1] for ending, process in processes.items()}
    assert {ending: process.returncode for ending, process in processes.items()} == EXITS
    assert "failed" in errors["sys.exit('failed')"]
    assert "ValueError: failed" in errors["raise ValueError('failed')"]


def test_occupied_monitoring_tools_are_reported_before_isaac_sim_starts(monkeypatch):
    # Python has six tool IDs (0 to 5, documentation of sys.monitoring.use_tool_id). A failure after
    # the start would leave Isaac Sim without a hook that passes on the exit status.
    started = []
    launcher = SimpleNamespace(AppLauncher=lambda **_: started.append(True))
    monkeypatch.setitem(sys.modules, "isaaclab", SimpleNamespace(app=launcher))
    monkeypatch.setitem(sys.modules, "isaaclab.app", launcher)
    free = [number for number in range(6) if sys.monitoring.get_tool(number) is None]
    for number in free:
        sys.monitoring.use_tool_id(number, "test")
    try:
        with pytest.raises(RuntimeError, match="six sys.monitoring tool IDs"):
            adapter._launch_app("cuda:0")
    finally:
        for number in free:
            sys.monitoring.free_tool_id(number)
    assert started == []
    assert adapter._app_device is None


def test_failed_starts_do_not_use_up_the_monitoring_tools(monkeypatch):
    # Python has six tool IDs, so a start that keeps one after it fails can fail only six times.
    def fail(**_):
        raise OSError("Kit did not start")

    launcher = SimpleNamespace(AppLauncher=fail)
    monkeypatch.setitem(sys.modules, "isaaclab", SimpleNamespace(app=launcher))
    monkeypatch.setitem(sys.modules, "isaaclab.app", launcher)
    monkeypatch.setattr(adapter.faulthandler, "enable", lambda: None)  # pytest has its own.
    monitoring = sys.monitoring
    before = [monitoring.get_tool(number) for number in range(6)]
    for _ in range(7):
        with pytest.raises(OSError, match="Kit did not start"):
            adapter._launch_app("cuda:0")
    assert [monitoring.get_tool(number) for number in range(6)] == before
    assert adapter._app_device is None
    # The next owner of an ID must not inherit events or a callback either.
    for number in (number for number in range(6) if before[number] is None):
        monitoring.use_tool_id(number, "test")
        try:
            assert monitoring.get_events(number) == monitoring.events.NO_EVENTS
            assert monitoring.register_callback(number, monitoring.events.PY_UNWIND, None) is None
        finally:
            monitoring.free_tool_id(number)


def test_prepare_envs_starts_only_the_training_simulator(monkeypatch):
    monkeypatch.setattr(adapter, "make_isaaclab_env", lambda **_: make_adapter())
    builder, _ = get_env_builder("Isaac-Fake-v0", "isaaclab", jax_arrays=True)
    prepared = builder.prepare_envs(num_workers=3, seed=4)
    assert prepared.eval_env._process is None
    # The repository's rule is training seed + 1; the training metadata keeps its own seed.
    training, evaluation = prepared.env.get_info(), prepared.eval_env.get_info()
    assert (training["runtime"]["seed"], evaluation["runtime"]["seed"]) == (0, 5)
    assert training | {"runtime": None} == evaluation | {"runtime": None}


def test_prepare_envs_separates_evaluation_and_cleans_up(monkeypatch):
    fakes = []

    def make_training(**options):
        fakes.append(FakeIsaacEnv(workers=options["worker_num"]))
        return make_adapter(fakes[-1])

    class Evaluation(SimpleNamespace):
        env_info = {"core_env_type": "VectorizedEnv", "worker_num": 3}

    monkeypatch.setattr(adapter, "make_isaaclab_env", make_training)
    monkeypatch.setattr(adapter, "IsaacLabEvaluationEnv", Evaluation)
    builder, _ = get_env_builder("Isaac-Fake-v0", "isaaclab", jax_arrays=True)
    prepared = builder.prepare_envs(num_workers=3, seed=4)
    assert isinstance(prepared, PreparedEnvSpec)
    assert prepared.env is not prepared.eval_env
    assert prepared.eval_env.seed == 5  # The repository's rule: training seed + 1.
    assert builder.supports_render is False

    def fail(**_):
        raise RuntimeError("no memory")

    monkeypatch.setattr(adapter, "IsaacLabEvaluationEnv", fail)
    with pytest.raises(RuntimeError, match="no memory"):
        builder.prepare_envs(num_workers=3, seed=4)
    assert [fake.closed for fake in fakes] == [0, 1]


def test_the_core_accepts_the_pair(monkeypatch, evaluation):
    monkeypatch.setattr(adapter, "make_isaaclab_env", lambda **_: make_adapter())
    monkeypatch.setattr(adapter, "IsaacLabEvaluationEnv", lambda **_: evaluation)
    builder, _ = get_env_builder("Isaac-Fake-v0", "isaaclab", jax_arrays=True)
    _, _, observation_space, action_size, workers, kind = get_local_env_info(builder, 3, 0)[:6]
    assert (observation_space, action_size, workers, kind) == (
        {"unified_policy": [1]},
        [1],
        3,
        "VectorizedEnv",
    )


# Requirement: unsupported set-ups stop before a simulator starts.


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"worker_num": 1}, "at least 2 workers"),
        ({"worker_num": 2, "device": "cpu"}, "needs a device like"),
        ({"worker_num": 2, "episode_length": 0}, "episode_length"),
        (
            {"worker_num": 2, "share_actor_obs": True, "observation_key": "policy"},
            "drop observation_key",
        ),
    ],
)
def test_invalid_options_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        adapter.make_isaaclab_env("Isaac-Fake-v0", **options)


@pytest.mark.parametrize(
    ("versions", "message"),
    [({}, "needs Isaac Sim"), ({"isaacsim": "5.1.0.0", "isaaclab": "0.54.0"}, "found isaacsim 5")],
)
def test_missing_or_other_versions_are_refused(monkeypatch, versions, message):
    def version(name):
        if name not in versions:
            raise adapter.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(adapter.metadata, "version", version)
    with pytest.raises(ImportError, match=message):
        adapter.make_isaaclab_env("Isaac-Fake-v0", 2)


SUPPORTED = {"isaacsim": "6.0.0.1", "isaaclab": "6.1.14"}


def test_another_platform_is_refused(monkeypatch):
    monkeypatch.setattr(adapter.platform, "machine", lambda: "aarch64")
    with pytest.raises(RuntimeError, match="needs Linux on x86_64, not Linux on aarch64"):
        adapter.make_isaaclab_env("Isaac-Fake-v0", 2)


def test_jax_arrays_need_a_cuda_build_of_jax(monkeypatch):
    monkeypatch.setattr(adapter.metadata, "version", SUPPORTED.__getitem__)
    monkeypatch.setattr(adapter, "find_spec", lambda name: None)
    adapter._check_installation(jax_arrays=False)
    with pytest.raises(ImportError, match="JAX with CUDA"):
        adapter.make_isaaclab_env("Isaac-Fake-v0", 2, jax_arrays=True)


def test_a_missing_gpu_is_refused(monkeypatch):
    devices = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1))
    adapter._check_cuda(devices, "cuda:0", jax_arrays=False)
    with pytest.raises(RuntimeError, match="1 CUDA device.*cuda:1 does not exist"):
        adapter._check_cuda(devices, "cuda:1", jax_arrays=False)
    monkeypatch.setattr(adapter.jax, "default_backend", lambda: "cpu")
    with pytest.raises(RuntimeError, match="JAX on the GPU, not on cpu"):
        adapter._check_cuda(devices, "cuda:0", jax_arrays=True)


def test_an_unreachable_asset_is_reported():
    scene = SimpleNamespace(
        light=SimpleNamespace(spawn=SimpleNamespace()),
        robot=SimpleNamespace(spawn=SimpleNamespace(usd_path="https://host/robot.usd")),
    )
    adapter._check_assets(scene, lambda path: 2)
    with pytest.raises(FileNotFoundError, match="'robot': https://host/robot.usd"):
        adapter._check_assets(scene, lambda path: 0)


@pytest.mark.parametrize(("free", "warns"), [(1, True), (15, False)])
def test_low_memory_warns_for_the_one_simulator_that_starts(recwarn, capsys, free, warns):
    memory = SimpleNamespace(mem_get_info=lambda device: (free * 2**30, 16 * 2**30))
    adapter._check_memory(SimpleNamespace(cuda=memory), "cuda:0")
    assert bool(recwarn.list) is warns
    assert "first evaluation of a run starts a second one" in capsys.readouterr().out


# Requirement: Gymnasium and MJLab keep working without Isaac Lab.


def test_other_backends_never_import_isaac():
    script = """
import sys
from env_builder.env_builder import get_env_builder
import env_builder.mjlab_env, env_builder.isaaclab_env
builder, _ = get_env_builder("CartPole-v1")
prepared = builder.prepare_envs(num_workers=1, seed=0)
prepared.env.reset()
prepared.env.close()
get_env_builder("Mjlab-Velocity-Flat-Unitree-G1", "mjlab", jax_arrays=True)
get_env_builder("Isaac-Velocity-Flat-G1-v0", "isaaclab", jax_arrays=True)
roots = {name.split(".")[0] for name in sys.modules}
assert not roots & {"isaacsim", "isaaclab", "isaaclab_tasks", "omni", "torch"}, roots
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, timeout=120)


# Requirement: the regular command line selects the backend and rejects what it cannot do.

ISAAC = ["--algo", "FlashSAC", "--env", "Isaac-Velocity-Flat-G1-v0", "--env_backend", "isaaclab"]


def test_the_command_line_accepts_the_backend():
    args = parse_runner_args(
        DPG_RUNNER, [*ISAAC, "--worker", "1024", "--env_jax_arrays", "--env_share_actor_obs"]
    )
    assert (args.env_backend, args.env_jax_arrays, args.env_share_actor_obs) == (
        "isaaclab",
        True,
        True,
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([*ISAAC, "--worker", "8", "--env_reuse_for_eval"], "does not support Isaac Lab"),
        (ISAAC, "requires --worker 2 or more"),
        (
            [*ISAAC, "--worker", "8", "--env_share_actor_obs", "--env_observation_key", "policy"],
            "no observation key",
        ),
        (["--env", "Pendulum-v1", "--env_jax_arrays"], "requires --env_backend mjlab or isaaclab"),
    ],
)
def test_the_command_line_refuses_unsupported_combinations(capsys, arguments, message):
    with pytest.raises(SystemExit):
        parse_runner_args(DPG_RUNNER, arguments)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("runner", "message"),
    [
        (QNET_RUNNER, "invalid choice: 'isaaclab'"),  # Q-networks need discrete actions.
        # The actor-learner runners step host environments and have no backend option.
        (IMPALA_RUNNER, "unrecognized arguments: --env_backend isaaclab"),
        (APEX_QNET_RUNNER, "unrecognized arguments: --env_backend isaaclab"),
        (APEX_DPG_RUNNER, "unrecognized arguments: --env_backend isaaclab"),
    ],
    ids=["qnet", "impala", "apex_qnet", "apex_dpg"],
)
def test_runners_without_support_refuse_the_backend(capsys, runner, message):
    arguments = ["--env", "Isaac-Velocity-Flat-G1-v0", "--env_backend", "isaaclab"]
    with pytest.raises(SystemExit):
        parse_runner_args(runner, arguments)
    assert message in capsys.readouterr().err


def test_the_g1_config_matches_the_flashsac_recipe():
    """The numbers are those of FlashSAC 87edc906, scripts/run_isaaclab.sh and configs/."""
    command = [sys.executable, "-m", "experiments.cli.exp", str(CONFIG), "--dry-run"]
    result = subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True, timeout=120
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("[1/1]"))
    arguments = line[line.index("--") :].split()
    args = vars(parse_runner_args(DPG_RUNNER, arguments))
    expected = {
        "algo": "FlashSAC",
        "env": "Isaac-Velocity-Flat-G1-v0",
        "env_backend": "isaaclab",
        "worker": 1024,
        "steps": 50_000_896,
        "eval_eps": 1024,
        "train_freq": 1024,
        "gradient_steps": 2,
        "batch": 2048,
        "n_step": 3,
        "gamma": 0.99,
        "memory_backend": "gpu",
        "buffer_size": 10_000_000,
        "learning_starts": 100_000,
        "env_share_actor_obs": False,
    }
    assert json.dumps({name: args[name] for name in expected}) == json.dumps(expected)
