"""Periodic evaluation checkpoint saving and atomic FileCheckpointStore contracts.

Author: Gemini (Wave 3B implementation). Periodic checkpoint saving allows external
watchers (such as rollout video renderers) to read valid, complete parameter snapshots
at evaluation boundaries during long training runs without adding hot-path overhead or
changing default behavior. Expected counts, paths, and restoration invariants are
derived directly from the TrainingSession lifecycle and POSIX atomic-replace semantics.
"""

from __future__ import annotations

import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from env_builder import get_env_builder
from experiments.checkpoint_store import FileCheckpointStore
from experiments.cli._validation import parse_runner_args
from experiments.cli.exp import RUNNERS, _iter_commands
from experiments.optimizers import make_optimizer_factory
from jaxbl.core.eval import eval_due
from jaxbl.core.runtime_adapters import NoOpLoggerRun
from jaxbl.core.training_session import TrainingSession, eval_freq_from_count
from jaxbl.FlashSAC.flashsac import FlashSAC
from jaxbl.PPO.ppo import PPO
from jaxbl.SAC.sac import SAC
from model_builder.flax.ac import ac_builder
from model_builder.flax.dpg import flashsac_builder, sac_builder
from model_builder.model_config import LayerConfig, MLPConfig, ResidualConfig
from replay_memory.replay_factory import make_replay_buffer


class _RecordingLoggerRun(NoOpLoggerRun):
    """In-memory logger run rooted at a temporary directory that records logged metrics."""

    def __init__(self, local_dir: Path):
        super().__init__(str(local_dir))
        self.metrics: list[tuple[str, float, int | None]] = []

    def log_metric(self, key, value, step=None):
        self.metrics.append((key, float(value), step))


class _RecordingLogger:
    def __init__(self, local_dir: Path):
        self.run = _RecordingLoggerRun(local_dir)

    def __enter__(self):
        return self.run

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


class _StubAgent:
    """Minimal session-compatible agent recording eval/save ordering and paths."""

    def __init__(self, worker_size: int = 2, total_timesteps: int = 10):
        self.worker_size = worker_size
        self.log_dir = None
        self.total_timesteps = total_timesteps
        self.events: list[tuple[str, object]] = []

    def run_name_update(self, run_name):
        return run_name

    def prepare_run(self, total_timesteps):
        self.total_timesteps = total_timesteps

    def run_training_loop(self, ctx):
        for steps in ctx.pbar:
            ctx.progress.env_steps += self.worker_size
            ctx.progress.update_steps += 1
            if eval_due(steps, ctx.eval_freq):
                ctx.run_eval(self, steps)

    def eval(self, ctx, steps):
        self.events.append(("eval", steps))
        return {"mean_reward": float(steps)}

    def save_params(self, path):
        self.events.append(("save", path))


class _TinyContinuousEnv(gym.Env):
    """Deterministic 2D continuous Gymnasium environment for fast CPU smoke runs."""

    metadata = {"render_modes": []}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self._step += 1
        obs = np.full(4, 0.1 * self._step, dtype=np.float32)
        return obs, 1.0, False, self._step >= 4, {}


def _make_tiny_env_builder(task_id: str):
    gym.register(task_id, entry_point=_TinyContinuousEnv)
    env_builder, _ = get_env_builder(task_id)
    return env_builder


# Author: Gemini (Wave 3B implementation). FileCheckpointStore.save must atomically
# publish complete files with no leftover temp artifacts and preserve prior snapshots
# if a subsequent save fails before commit.
def test_file_checkpoint_store_atomic_replace_and_failure_safety(tmp_path: Path) -> None:
    store = FileCheckpointStore()
    params_dir = tmp_path / "params"

    state_v1 = {
        "weights": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "step": np.asarray(10, dtype=np.int64),
        "eval_snapshot": None,
    }
    store.save(str(params_dir), state_v1)

    assert sorted(p.name for p in params_dir.iterdir()) == ["arrays.npy", "tree.pkl"]
    arrays_stat = (params_dir / "arrays.npy").stat()
    tree_stat = (params_dir / "tree.pkl").stat()
    assert tree_stat.st_mtime_ns >= arrays_stat.st_mtime_ns

    restored_v1 = store.restore(str(params_dir))
    np.testing.assert_array_equal(restored_v1["weights"], state_v1["weights"])
    assert int(restored_v1["step"]) == 10
    assert restored_v1["eval_snapshot"] is None

    # Overwriting with a changed pytree structure (eval_snapshot populated) replaces atomically.
    state_v2 = {
        "weights": np.array([4.0, 5.0, 6.0], dtype=np.float32),
        "step": np.asarray(25, dtype=np.int64),
        "eval_snapshot": {"policy": np.array([7.0, 8.0], dtype=np.float32)},
    }
    store.save(str(params_dir), state_v2)

    assert sorted(p.name for p in params_dir.iterdir()) == ["arrays.npy", "tree.pkl"]
    restored_v2 = store.restore(str(params_dir))
    np.testing.assert_array_equal(restored_v2["weights"], state_v2["weights"])
    assert int(restored_v2["step"]) == 25
    np.testing.assert_array_equal(
        restored_v2["eval_snapshot"]["policy"], state_v2["eval_snapshot"]["policy"]
    )

    # A failing save during arrays.npy write must preserve v2 intact and clean up temps.
    with pytest.raises(ValueError, match="allow_pickle=False"):
        store.save(str(params_dir), {"bad": object()})

    assert sorted(p.name for p in params_dir.iterdir()) == ["arrays.npy", "tree.pkl"]
    still_v2 = store.restore(str(params_dir))
    np.testing.assert_array_equal(still_v2["weights"], state_v2["weights"])
    assert int(still_v2["step"]) == 25

    # A failing save during tree.pkl write (after arrays_tmp succeeds) must also preserve v2.
    class _UnpicklableKey:
        def __reduce__(self):
            raise RuntimeError("simulated tree serialization failure")

    with pytest.raises(RuntimeError, match="simulated tree serialization failure"):
        store.save(str(params_dir), {_UnpicklableKey(): np.array([9.0], dtype=np.float32)})

    assert sorted(p.name for p in params_dir.iterdir()) == ["arrays.npy", "tree.pkl"]
    still_v2_again = store.restore(str(params_dir))
    np.testing.assert_array_equal(still_v2_again["weights"], state_v2["weights"])
    assert int(still_v2_again["step"]) == 25


# Author: Gemini (Wave 3B implementation). TrainingSession must keep default behavior
# unchanged (single closing save) and save after each periodic in-loop evaluation when
# save_eval_checkpoint=True, without duplicating the final closing save.
def test_training_session_periodic_save_contract(tmp_path: Path) -> None:
    expected_params = os.path.join(str(tmp_path), "params")
    total_timesteps = 12
    worker_size = 2
    eval_num = 3
    eval_freq = eval_freq_from_count(eval_num, total_timesteps, worker_size)
    expected_in_loop_evals = [
        s for s in range(0, total_timesteps, worker_size) if s % eval_freq == 0
    ]

    # 1. Default off: save_params runs once at the very end, never mid-loop.
    agent_default = _StubAgent(worker_size=worker_size)
    TrainingSession().run(
        agent_default,
        total_timesteps=total_timesteps,
        callback=None,
        log_interval=4,
        experiment_name="exp",
        run_name="default_off",
        eval_num=eval_num,
        logger_factory=lambda *_: _RecordingLogger(tmp_path),
    )
    assert agent_default.events == [
        *[("eval", step) for step in expected_in_loop_evals],
        ("eval", total_timesteps),
        ("save", expected_params),
    ]

    # 2. Enabled: save_params runs after every periodic eval AND once at session end.
    logger_on = _RecordingLogger(tmp_path)
    agent_on = _StubAgent(worker_size=worker_size)
    TrainingSession().run(
        agent_on,
        total_timesteps=total_timesteps,
        callback=None,
        log_interval=100,
        experiment_name="exp",
        run_name="periodic_on",
        eval_num=eval_num,
        logger_factory=lambda *_: logger_on,
        save_eval_checkpoint=True,
    )
    expected_events = []
    for step in expected_in_loop_evals:
        expected_events.append(("eval", step))
        expected_events.append(("save", expected_params))
    expected_events.extend([("eval", total_timesteps), ("save", expected_params)])
    assert agent_on.events == expected_events

    # Progress metrics are logged at every periodic checkpoint boundary so watchers can
    # map checkpoint update_steps back to environment steps.
    progress_steps = [
        step for key, _val, step in logger_on.run.metrics if key == "progress/update_steps"
    ]
    assert progress_steps == [*expected_in_loop_evals, total_timesteps]

    # 3. Enabled with eval_num=0: zero evals, zero mid-loop saves, single final save.
    agent_no_eval = _StubAgent(worker_size=worker_size)
    TrainingSession().run(
        agent_no_eval,
        total_timesteps=total_timesteps,
        callback=None,
        log_interval=4,
        experiment_name="exp",
        run_name="no_eval",
        eval_num=0,
        logger_factory=lambda *_: _RecordingLogger(tmp_path),
        save_eval_checkpoint=True,
    )
    assert agent_no_eval.events == [("save", expected_params)]


# Author: Gemini (Wave 3B implementation). The shared --save_eval_checkpoint CLI flag
# and YAML sweep key must default to False and validate cleanly across all runner families.
@pytest.mark.parametrize(
    ("family", "algo"),
    [("dpg", "FlashSAC"), ("dpg", "SAC"), ("pg", "PPO"), ("qnet", "DQN")],
)
def test_save_eval_checkpoint_cli_and_yaml_support(family: str, algo: str) -> None:
    runner = RUNNERS[family]
    args_default = parse_runner_args(runner, ["--algo", algo, "--env", "Pendulum-v1"])
    assert args_default.save_eval_checkpoint is False

    args_enabled = parse_runner_args(
        runner, ["--algo", algo, "--env", "Pendulum-v1", "--save_eval_checkpoint"]
    )
    assert args_enabled.save_eval_checkpoint is True

    config = {
        "runner": family,
        "category": "test",
        "runtime": {"xvfb": False},
        "base": {"algo": algo, "env": "Pendulum-v1", "save_eval_checkpoint": True},
    }
    (command,) = _iter_commands(config)
    assert "--save_eval_checkpoint" in command


# Author: Gemini (Wave 3B implementation). End-to-end CPU FlashSAC and SAC smoke tests
# proving mid-run eval checkpoints are written atomically, restorable during training,
# and opt-in (disabled by default).
def test_flashsac_and_sac_periodic_eval_checkpoints_cpu_smoke(tmp_path: Path) -> None:
    store = FileCheckpointStore()
    flashsac_dir = tmp_path / "flashsac_run"
    flashsac_dir.mkdir()
    observed_mid_run_steps: list[int] = []
    task_id = "Test-TinyPeriodicCheckpoint-v0"

    class _ObservingStore(FileCheckpointStore):
        def save(self, path, state):
            super().save(path, state)
            restored = self.restore(path)
            observed_mid_run_steps.append(int(np.asarray(restored.train_steps_count).item()))

    try:
        env_builder = _make_tiny_env_builder(task_id)
        agent = FlashSAC(
            env_builder,
            flashsac_builder.model_builder_maker,
            num_workers=1,
            eval_eps=1,
            batch_size=4,
            buffer_size=64,
            learning_starts=2,
            train_freq=2,
            gradient_steps=1,
            n_step=1,
            seed=0,
            policy_kwargs={
                "actor_model": ResidualConfig("flashsac", (16,), "relu"),
                "critic_model": ResidualConfig("flashsac", (16,), "relu"),
            },
            optimizer_factory=make_optimizer_factory("adam", eps=1e-8),
            replay_factory=make_replay_buffer,
            checkpoint_store=_ObservingStore(),
            log_dir=str(flashsac_dir),
        )
        try:
            agent.learn(
                total_timesteps=10,
                log_interval=5,
                experiment_name="periodic_smoke",
                run_name="flashsac",
                eval_num=2,
                logger_factory=lambda *_: _RecordingLogger(flashsac_dir),
                save_eval_checkpoint=True,
            )
        finally:
            agent.env.close()
            if agent.eval_env is not agent.env:
                agent.eval_env.close()

        # eval_num=2 over 10 steps -> eval_freq=5 -> in-loop evals at steps 0 and 5 + final save at 10.
        assert len(observed_mid_run_steps) == 3
        assert observed_mid_run_steps[0] == 0
        assert observed_mid_run_steps[-1] >= observed_mid_run_steps[1] > 0
        params_dir = flashsac_dir / "params"
        assert sorted(p.name for p in params_dir.iterdir()) == ["arrays.npy", "tree.pkl"]
        final_state = store.restore(str(params_dir))
        assert int(np.asarray(final_state.train_steps_count).item()) == observed_mid_run_steps[-1]

        # Default off with SAC: only one checkpoint save at the end of learn().
        sac_dir = tmp_path / "sac_run"
        sac_dir.mkdir()
        sac_saves: list[int] = []

        class _CountingStore(FileCheckpointStore):
            def save(self, path, state):
                super().save(path, state)
                sac_saves.append(int(np.asarray(state.train_steps_count).item()))

        sac = SAC(
            env_builder,
            sac_builder.model_builder_maker,
            num_workers=1,
            eval_eps=1,
            batch_size=4,
            buffer_size=64,
            learning_starts=2,
            train_freq=2,
            gradient_steps=1,
            n_step=1,
            seed=0,
            policy_kwargs={
                "actor_model": MLPConfig((LayerConfig(16, "relu"),)),
                "critic_model": MLPConfig((LayerConfig(16, "relu"),)),
            },
            optimizer_factory=make_optimizer_factory("adam"),
            replay_factory=make_replay_buffer,
            checkpoint_store=_CountingStore(),
            log_dir=str(sac_dir),
        )
        try:
            sac.learn(
                total_timesteps=10,
                log_interval=5,
                experiment_name="periodic_smoke",
                run_name="sac_default",
                eval_num=2,
                logger_factory=lambda *_: _RecordingLogger(sac_dir),
            )
        finally:
            sac.env.close()
            if sac.eval_env is not sac.env:
                sac.eval_env.close()

        assert len(sac_saves) == 1
        assert sac_saves[0] > 0

        # On-policy PG family (PPO) also saves at each eval boundary when enabled.
        ppo_dir = tmp_path / "ppo_run"
        ppo_dir.mkdir()
        ppo_saves: list[bool] = []

        class _PPOCountingStore(FileCheckpointStore):
            def save(self, path, state):
                super().save(path, state)
                restored = self.restore(path)
                ppo_saves.append(restored.actor_params is not None)

        ppo = PPO(
            env_builder,
            ac_builder.model_builder_maker,
            num_workers=1,
            eval_eps=1,
            batch_size=4,
            minibatch_size=2,
            epoch_num=1,
            seed=0,
            policy_kwargs={
                "actor_model": MLPConfig((LayerConfig(16, "relu"),)),
                "critic_model": MLPConfig((LayerConfig(16, "relu"),)),
            },
            optimizer_factory=make_optimizer_factory("adam"),
            checkpoint_store=_PPOCountingStore(),
            log_dir=str(ppo_dir),
        )
        try:
            ppo.learn(
                total_timesteps=10,
                log_interval=5,
                experiment_name="periodic_smoke",
                run_name="ppo_periodic",
                eval_num=2,
                logger_factory=lambda *_: _RecordingLogger(ppo_dir),
                save_eval_checkpoint=True,
            )
        finally:
            ppo.env.close()
            if ppo.eval_env is not ppo.env:
                ppo.eval_env.close()

        assert len(ppo_saves) == 3
        assert all(ppo_saves)
    finally:
        gym.registry.pop(task_id, None)
