"""Unit, CLI, and CPU smoke tests for DPG checkpoint warm-start and critic warmup.

Author: Antigravity. Covers full (``--init_params``) and actor-only (``--init_actor_params``)
checkpoint warm-starting across the DPG family, DAgger-style actor-only checkpoint loading,
shape/structure mismatch rejection, warm-started rollout action selection during
``steps <= learning_starts``, critic-only warmup (``--actor_warmup_updates``) across chunked
updates, CLI/YAML preflight validation, and 8-algorithm construction & update smoke tests.
"""

from __future__ import annotations

import math
from contextlib import closing, nullcontext
from copy import copy
from pathlib import Path
from unittest import mock

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from env_builder import get_env_builder
from experiments.checkpoint_store import FileCheckpointStore
from experiments.cli import exp
from experiments.cli._run import _build_agent, resolve_maker
from experiments.cli._validation import parse_runner_args
from experiments.cli.dpg import ALGOS, DPG_RUNNER
from experiments.optimizers import make_optimizer_factory
from jaxbl.core.checkpoint import make_checkpoint_scaffold
from jaxbl.core.checkpoint_state import CheckpointState
from jaxbl.core.runtime_adapters import NoOpLoggerRun
from jaxbl.DDPG.base_class import UpdateFlags
from jaxbl.FlashSAC.flashsac import FlashSAC, FlashSACCheckpointParams
from jaxbl.SAC.sac import SAC
from model_builder.flax.dpg import (
    ddpg_builder,
    flashsac_builder,
    sac_builder,
    td3_builder,
)
from model_builder.model_config import LayerConfig, MLPConfig, ResidualConfig
from replay_memory.replay_factory import make_replay_buffer

ALL_DPG_ALGOS = ("DDPG", "TD3", "SAC", "FlashSAC", "CrossQ", "XQC", "TQC", "TD7")


class _TinyContinuousEnv(gym.Env):
    """Deterministic continuous-action env for fast CPU warm-start tests."""

    def __init__(
        self, obs_dim: int = 3, act_dim: int = 2, asymmetric: bool = False, render_mode=None
    ):
        self.render_mode = render_mode
        self._obs_dim = obs_dim
        self._asymmetric = asymmetric
        self.action_space = gym.spaces.Box(-1.0, 1.0, (act_dim,), dtype=np.float32)
        if asymmetric:
            self.observation_space = gym.spaces.Dict(
                {
                    "actor": gym.spaces.Box(-5.0, 5.0, (obs_dim,), dtype=np.float32),
                    "critic": gym.spaces.Box(-5.0, 5.0, (obs_dim + 2,), dtype=np.float32),
                }
            )
        else:
            self.observation_space = gym.spaces.Box(-5.0, 5.0, (obs_dim,), dtype=np.float32)
        self.t = 0

    def _obs(self):
        base = np.linspace(-0.4, 0.6, self._obs_dim, dtype=np.float32) + 0.05 * self.t
        if self._asymmetric:
            critic = np.concatenate([base, np.array([0.25 * self.t, -0.5], dtype=np.float32)])
            return {"actor": base, "critic": critic}
        return base

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        reward = float(-np.sum(np.square(action)) + 0.2)
        truncated = self.t >= 6
        return self._obs(), reward, False, truncated, {}


class _MetricRecorder(NoOpLoggerRun):
    def __init__(self, path: Path):
        super().__init__(str(path))
        self.metrics: dict[str, list[float]] = {}

    def log_metric(self, key, value, step=None):
        self.metrics.setdefault(key, []).append(float(value))


def _register_env(env_id: str, **kwargs):
    gym.register(env_id, entry_point=_TinyContinuousEnv, kwargs=kwargs)
    return get_env_builder(env_id)[0]


def _flashsac_policy(width: int = 16):
    model = ResidualConfig("flashsac", (width,), "relu")
    return {"actor_model": model, "critic_model": model}


def _mlp_policy(width: int = 16):
    model = MLPConfig((LayerConfig(width, "relu"),))
    return {"actor_model": model, "critic_model": model}


def _seed_replay(agent, count: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    act_dim = agent.action_size[0]
    for step in range(count):
        obs = {
            k: rng.normal(0.0, 1.0, size=(1, *shape)).astype(np.float32)
            for k, shape in agent.observation_space.items()
        }
        nxt = {
            k: rng.normal(0.0, 1.0, size=(1, *shape)).astype(np.float32)
            for k, shape in agent.observation_space.items()
        }
        action = rng.uniform(-1.0, 1.0, size=(1, act_dim)).astype(np.float32)
        reward = np.array([rng.normal(0.5, 0.2)], dtype=np.float32)
        terminated = np.array([step % 6 == 5], dtype=bool)
        agent.replay_buffer.add(obs, action, reward, nxt, terminated)


def _tree_equal(tree_a, tree_b) -> bool:
    leaves_a, def_a = jax.tree.flatten(tree_a)
    leaves_b, def_b = jax.tree.flatten(tree_b)
    if def_a != def_b:
        return False
    return all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(leaves_a, leaves_b, strict=True)
    )


def _leaves_identical(tree_a, tree_b) -> bool:
    return all(
        a is b for a, b in zip(jax.tree.leaves(tree_a), jax.tree.leaves(tree_b), strict=True)
    )


def _assert_tree_equal(actual, expected):
    jax.tree.map(
        lambda a, b: np.testing.assert_array_equal(np.asarray(a), np.asarray(b)),
        actual,
        expected,
    )


def _make_flashsac(env_builder, **overrides):
    kwargs = dict(
        num_workers=1,
        eval_eps=1,
        batch_size=8,
        buffer_size=64,
        n_step=1,
        gamma=0.9,
        learning_starts=4,
        train_freq=1,
        gradient_steps=2,
        learning_rate=1e-2,
        learning_rate_end=5e-3,
        lr_transition_steps=100,
        memory_backend="cpu",
        seed=0,
        policy_kwargs=_flashsac_policy(16),
        optimizer_factory=make_optimizer_factory("adam", eps=1e-5),
        replay_factory=make_replay_buffer,
        checkpoint_store=FileCheckpointStore(),
        use_checkpointing=False,
    )
    kwargs.update(overrides)
    return FlashSAC(env_builder, flashsac_builder.model_builder_maker, **kwargs)


def _make_sac(env_builder, **overrides):
    kwargs = dict(
        num_workers=1,
        eval_eps=1,
        batch_size=8,
        buffer_size=64,
        n_step=1,
        gamma=0.9,
        learning_starts=4,
        train_freq=1,
        gradient_steps=2,
        learning_rate=1e-2,
        memory_backend="cpu",
        seed=0,
        policy_kwargs=_mlp_policy(16),
        optimizer_factory=make_optimizer_factory("adam", eps=1e-5),
        replay_factory=make_replay_buffer,
        checkpoint_store=FileCheckpointStore(),
        use_checkpointing=False,
    )
    kwargs.update(overrides)
    return SAC(env_builder, sac_builder.model_builder_maker, **kwargs)


# Author: Antigravity. Full warm-start (--init_params) must restore exact actor and critic
# parameters and outputs (for both <dir>/params and <dir>), reset train_steps_count and
# _update_count to 0 for a fresh fine-tuning schedule, and run cleanly under transfer_guard.
@pytest.mark.parametrize("algo", ["FlashSAC", "SAC"])
def test_init_params_restores_exact_actor_and_critic_outputs(tmp_path: Path, algo: str):
    env_id = f"Test-WarmStart-Full-{algo}-v0"
    env_builder = _register_env(env_id)
    try:
        make = _make_flashsac if algo == "FlashSAC" else _make_sac
        extra = {"obs_rms_norm": True} if algo == "SAC" else {"reward_normalization": True}
        src = make(env_builder, seed=7, **extra)
        with closing(src.env), closing(src.eval_env):
            recorder = _MetricRecorder(tmp_path / "src_run")
            src.learn(
                total_timesteps=10,
                log_interval=2,
                eval_num=0,
                logger_factory=lambda *_: nullcontext(recorder),
            )
            assert src.train_steps_count > 0
            params_dir = tmp_path / "src_run" / "params"
            probe_obs = {"unified_obs": np.array([[0.3, -0.7, 0.5]], dtype=np.float32)}
            probe_act = jnp.array([[0.25, -0.4]], dtype=jnp.float32)
            expected_action = src.actions(probe_obs, steps=math.inf, eval=True)
            if algo == "FlashSAC":
                expected_q, _ = src.critic(
                    src.critic_params,
                    src.policy_params,
                    None,
                    jax.device_put(probe_obs, src.memory_device),
                    probe_act,
                    False,
                )
                expected_reward_state = src.reward_normalizer.to_state()
            else:
                norm_obs = src.obs_rms.normalize(probe_obs)
                expected_q = src.critic(
                    src.critic_params,
                    src.policy_params,
                    jax.random.PRNGKey(0),
                    norm_obs,
                    probe_act,
                )
                expected_obs_rms = src.obs_rms.to_state()
            expected_bundle = jax.device_get(src.checkpoint_params())

        # Both explicit .../params path and parent run directory must work.
        for path in (params_dir, tmp_path / "src_run"):
            dst = make(env_builder, seed=99, init_params=str(path), **extra)
            with closing(dst.env), closing(dst.eval_env):
                assert dst._warm_started is True
                assert dst.train_steps_count == 0
                assert int(dst._update_count) == 0
                _assert_tree_equal(dst.checkpoint_params(), expected_bundle)

                with jax.transfer_guard("disallow"):
                    got_action = dst.actions(probe_obs, steps=math.inf, eval=True)
                np.testing.assert_array_equal(got_action, expected_action)

                if algo == "FlashSAC":
                    got_q, _ = dst.critic(
                        dst.critic_params,
                        dst.policy_params,
                        None,
                        jax.device_put(probe_obs, dst.memory_device),
                        probe_act,
                        False,
                    )
                    _assert_tree_equal(got_q, expected_q)
                    _assert_tree_equal(dst.reward_normalizer.to_state(), expected_reward_state)
                else:
                    _assert_tree_equal(dst.obs_rms.to_state(), expected_obs_rms)
                    got_q = dst.critic(
                        dst.critic_params,
                        dst.policy_params,
                        jax.random.PRNGKey(0),
                        dst.obs_rms.normalize(probe_obs),
                        probe_act,
                    )
                    _assert_tree_equal(got_q, expected_q)

                ft_rec = _MetricRecorder(tmp_path / f"ft_{path.name}")
                with jax.transfer_guard("disallow"):
                    dst.learn(
                        total_timesteps=8,
                        log_interval=2,
                        eval_num=0,
                        logger_factory=lambda *_: nullcontext(ft_rec),
                    )
                assert dst.train_steps_count > 0
                assert np.isfinite(ft_rec.metrics["loss/qloss"]).all()
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. Actor-only warm-start (--init_actor_params) must load policy_params
# from BOTH full FlashSAC checkpoints and DAgger-style actor-only checkpoints (critic_params=None),
# leave critics/temperature/reward_normalizer freshly initialized, and match actor outputs bit-for-bit.
@pytest.mark.parametrize("dagger_actor_only", [False, True])
def test_init_actor_params_flashsac_full_and_dagger_checkpoints(
    tmp_path: Path, dagger_actor_only: bool
):
    env_id = f"Test-WarmStart-ActorFlashSAC-{dagger_actor_only}-v0"
    env_builder = _register_env(env_id)
    try:
        src = _make_flashsac(env_builder, seed=3, ent_coef="auto_0.2")
        with closing(src.env), closing(src.eval_env):
            src.learn(
                total_timesteps=10,
                log_interval=2,
                eval_num=0,
                logger_factory=lambda *_: nullcontext(_MetricRecorder(tmp_path / "src")),
            )
            probe_obs = {"unified_obs": np.array([[0.2, -0.5, 0.9]], dtype=np.float32)}
            expected_action = src.actions(probe_obs, steps=math.inf, eval=True)
            expected_policy = jax.device_get(src.policy_params)

            ckpt_dir = tmp_path / "ckpt" / "params"
            if dagger_actor_only:
                schedule = make_checkpoint_scaffold(
                    use_checkpointing=False,
                    checkpoint_start_fraction=0.15,
                    max_eps_before_checkpointing=10,
                    initial_checkpoint_window=1,
                    ckpt_baseline_mode="quantile",
                    ckpt_baseline_q=None,
                    snapshot=lambda: None,
                )
                dagger_state = CheckpointState(
                    params=FlashSACCheckpointParams(
                        policy_params=expected_policy,
                        critic_params=None,
                        target_critic_params=None,
                        log_ent_coef=np.asarray(math.log(0.01), dtype=np.float32),
                    ),
                    train_steps_count=np.asarray(50, dtype=np.int64),
                    ckpt_residual=np.asarray(0.0, dtype=np.float32),
                    controller_state=schedule.to_state(),
                )
                FileCheckpointStore().save(str(ckpt_dir), dagger_state)
            else:
                ckpt_dir = tmp_path / "src" / "params"

        # Fresh baseline with the same seed gives the exact freshly-initialized critic/alpha/reward_norm.
        fresh = _make_flashsac(env_builder, seed=41, ent_coef="auto_0.05")
        with closing(fresh.env), closing(fresh.eval_env):
            fresh_critic = jax.device_get(fresh.critic_params)
            fresh_target = jax.device_get(fresh.target_critic_params)
            fresh_log_ent = jax.device_get(fresh.log_ent_coef)
            fresh_reward_state = fresh.reward_normalizer.to_state()

        # Passing an actor-only DAgger checkpoint to init_params must fail with a clear ValueError.
        if dagger_actor_only:
            with pytest.raises(ValueError, match="init_actor_params"):
                _make_flashsac(env_builder, seed=41, init_params=str(ckpt_dir))

        dst = _make_flashsac(
            env_builder,
            seed=41,
            ent_coef="auto_0.05",
            init_actor_params=str(ckpt_dir),
        )
        with closing(dst.env), closing(dst.eval_env):
            assert dst._warm_started is True
            assert dst.train_steps_count == 0
            assert int(dst._update_count) == 0
            _assert_tree_equal(dst.policy_params, expected_policy)
            # Critic, target critic, entropy coef, and reward normalizer must stay freshly initialized.
            _assert_tree_equal(dst.critic_params, fresh_critic)
            _assert_tree_equal(dst.target_critic_params, fresh_target)
            _assert_tree_equal(dst.log_ent_coef, fresh_log_ent)
            _assert_tree_equal(dst.reward_normalizer.to_state(), fresh_reward_state)

            with jax.transfer_guard("disallow"):
                got_action = dst.actions(probe_obs, steps=math.inf, eval=True)
            np.testing.assert_array_equal(got_action, expected_action)

            rec = _MetricRecorder(tmp_path / "ft_actor")
            with jax.transfer_guard("disallow"):
                dst.learn(
                    total_timesteps=8,
                    log_interval=2,
                    eval_num=0,
                    logger_factory=lambda *_: nullcontext(rec),
                )
            assert dst.train_steps_count > 0
            assert np.isfinite(rec.metrics["loss/qloss"]).all()
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. When obs_rms_norm=True and an actor-only checkpoint carries actor_obs
# statistics (matching train_blind_dagger.py), init_actor_params must restore actor_obs stats,
# keep critic_obs freshly initialized, and preserve bit-exact actor eval actions.
def test_init_actor_params_restores_partial_obs_rms_for_asymmetric_sac(tmp_path: Path):
    env_id = "Test-WarmStart-AsymSAC-v0"
    env_builder = _register_env(env_id, obs_dim=3, act_dim=2, asymmetric=True)
    try:
        src = _make_sac(env_builder, seed=11, obs_rms_norm=True)
        with closing(src.env), closing(src.eval_env):
            src.obs_rms.update(
                {
                    "actor_obs": np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=np.float32),
                    "critic_obs": np.ones((2, 5), dtype=np.float32) * 9.0,
                }
            )
            probe_obs = {
                "actor_obs": np.array([[2.0, 3.5, 4.0]], dtype=np.float32),
                "critic_obs": np.array([[0.1, 0.2, 0.3, 0.4, 0.5]], dtype=np.float32),
            }
            expected_action = src.actions(probe_obs, steps=math.inf, eval=True)
            rms_full = src.obs_rms.to_state()
            actor_only_rms = {
                "means": {"actor_obs": rms_full["means"]["actor_obs"]},
                "vars": {"actor_obs": rms_full["vars"]["actor_obs"]},
                "count": rms_full["count"],
            }
            state = CheckpointState(
                params=src.checkpoint_params(),
                train_steps_count=np.asarray(12, dtype=np.int64),
                ckpt_residual=np.asarray(0.0, dtype=np.float32),
                controller_state=src.ckpt.to_state(),
                obs_rms_state=actor_only_rms,
            )
            ckpt_dir = tmp_path / "asym_actor" / "params"
            FileCheckpointStore().save(str(ckpt_dir), state)

        dst = _make_sac(env_builder, seed=29, obs_rms_norm=True, init_actor_params=str(ckpt_dir))
        with closing(dst.env), closing(dst.eval_env):
            np.testing.assert_array_equal(
                np.asarray(dst.obs_rms.means["actor_obs"]), rms_full["means"]["actor_obs"]
            )
            np.testing.assert_array_equal(
                np.asarray(dst.obs_rms.vars["actor_obs"]), rms_full["vars"]["actor_obs"]
            )
            # critic_obs was absent from the actor-only RMS state so it remains fresh (0 mean, 1 var).
            np.testing.assert_array_equal(
                np.asarray(dst.obs_rms.means["critic_obs"]), np.zeros(5, dtype=np.float32)
            )
            np.testing.assert_array_equal(
                np.asarray(dst.obs_rms.vars["critic_obs"]), np.ones(5, dtype=np.float32)
            )
            with jax.transfer_guard("disallow"):
                got_action = dst.actions(probe_obs, steps=math.inf, eval=True)
            np.testing.assert_array_equal(got_action, expected_action)
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. Mismatched network widths, observation dimensions, missing paths,
# mutually exclusive flags, and invalid warmup counts must fail with clear exceptions.
def test_warm_start_error_handling_and_shape_mismatch(tmp_path: Path):
    env_id = "Test-WarmStart-Mismatch-v0"
    env_builder = _register_env(env_id, obs_dim=3, act_dim=2)
    try:
        src = _make_flashsac(env_builder, seed=0, policy_kwargs=_flashsac_policy(16))
        with closing(src.env), closing(src.eval_env):
            ckpt_dir = tmp_path / "w16" / "params"
            src.save_params(str(ckpt_dir))

        # Hidden width mismatch (16 vs 32) raises ValueError.
        with pytest.raises(ValueError, match="shape mismatch"):
            _make_flashsac(
                env_builder,
                policy_kwargs=_flashsac_policy(32),
                init_actor_params=str(ckpt_dir),
            )

        # Pytree structure mismatch (loading FlashSAC actor into SAC MLP) raises ValueError.
        with pytest.raises(ValueError, match="structure mismatch"):
            _make_sac(env_builder, init_actor_params=str(ckpt_dir))

        # Non-existent path raises FileNotFoundError.
        with pytest.raises(FileNotFoundError):
            _make_flashsac(env_builder, init_actor_params=str(tmp_path / "missing"))

        # Mutual exclusion raises ValueError before env construction.
        with pytest.raises(ValueError, match="mutually exclusive"):
            FlashSAC(None, None, init_params=str(ckpt_dir), init_actor_params=str(ckpt_dir))

        # Negative and boolean actor_warmup_updates raise ValueError.
        with pytest.raises(ValueError, match="nonnegative integer"):
            FlashSAC(None, None, actor_warmup_updates=-1)
        with pytest.raises(ValueError, match="nonnegative integer"):
            FlashSAC(None, None, actor_warmup_updates=True)
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. With actor_warmup_updates=6, the first 6 critic gradient updates must
# freeze policy_params and opt_policy_state bit-for-bit (and preserve array identity) while
# updating critic_params, and update 7+ must update policy_params accurately across chunk sizes.
@pytest.mark.parametrize("gradient_steps", [2, 4])
@pytest.mark.parametrize("algo", ["FlashSAC", "SAC", "DDPG"])
def test_actor_warmup_updates_freezes_actor_then_unfreezes(
    tmp_path: Path, algo: str, gradient_steps: int
):
    env_id = f"Test-CriticWarmup-{algo}-g{gradient_steps}-v0"
    env_builder = _register_env(env_id)
    try:
        if algo == "FlashSAC":
            agent = _make_flashsac(
                env_builder,
                seed=5,
                gradient_steps=gradient_steps,
                actor_warmup_updates=6,
                reward_normalization=False,
            )
        elif algo == "SAC":
            agent = _make_sac(
                env_builder,
                seed=5,
                gradient_steps=gradient_steps,
                actor_warmup_updates=6,
            )
        else:
            from jaxbl.DDPG.ddpg import DDPG

            agent = DDPG(
                env_builder,
                ddpg_builder.model_builder_maker,
                num_workers=1,
                eval_eps=1,
                batch_size=8,
                buffer_size=64,
                n_step=1,
                gamma=0.9,
                learning_starts=4,
                train_freq=1,
                gradient_steps=gradient_steps,
                learning_rate=1e-2,
                memory_backend="cpu",
                seed=5,
                policy_kwargs=_mlp_policy(16),
                optimizer_factory=make_optimizer_factory("adam", eps=1e-5),
                replay_factory=make_replay_buffer,
                use_checkpointing=False,
                actor_warmup_updates=6,
            )
            agent.prepare_run(100)

        with closing(agent.env), closing(agent.eval_env):
            _seed_replay(agent, count=32, seed=1)
            init_policy = jax.tree.map(np.array, agent.policy_params)
            init_policy_refs = agent.policy_params
            init_opt_policy_refs = agent.opt_policy_state
            init_critic = jax.tree.map(np.array, agent.critic_params)
            recorder = _MetricRecorder(tmp_path)

            if gradient_steps == 2:
                # Pulses 1, 2, 3 execute updates (1,2), (3,4), (5,6): actor stays frozen bit-for-bit.
                for pulse in range(1, 4):
                    with jax.transfer_guard("disallow"):
                        agent.train_step(pulse * 2, 2, logger_run=recorder, log_interval=1)
                    assert agent.train_steps_count == pulse * 2
                    assert int(agent._update_count) == pulse * 2
                    _assert_tree_equal(agent.policy_params, init_policy)
                    assert _leaves_identical(agent.policy_params, init_policy_refs)
                    assert _leaves_identical(agent.opt_policy_state, init_opt_policy_refs)
                    assert not _tree_equal(agent.critic_params, init_critic)
                    # Pure-warmup diagnostic pulses must skip zero-count actor metrics.
                    assert "loss/actor_loss" not in recorder.metrics

                # Pulse 4 executes updates (7, 8): update 7 unfreezes the actor!
                with jax.transfer_guard("disallow"):
                    agent.train_step(8, 2, logger_run=recorder, log_interval=1)
                assert agent.train_steps_count == 8
                assert int(agent._update_count) == 8
                assert not _tree_equal(agent.policy_params, init_policy)
                assert "loss/actor_loss" in recorder.metrics
                assert np.isfinite(recorder.metrics["loss/actor_loss"]).all()
            else:
                # gradient_steps == 4:
                # Pulse 1 executes updates 1..4 -> all frozen.
                with jax.transfer_guard("disallow"):
                    agent.train_step(4, 4, logger_run=recorder, log_interval=1)
                assert agent.train_steps_count == 4
                assert int(agent._update_count) == 4
                _assert_tree_equal(agent.policy_params, init_policy)
                assert _leaves_identical(agent.policy_params, init_policy_refs)
                assert _leaves_identical(agent.opt_policy_state, init_opt_policy_refs)
                assert not _tree_equal(agent.critic_params, init_critic)
                assert "loss/actor_loss" not in recorder.metrics

                # Verify boundary pulse 2 (updates 5..8) splits cleanly into frozen (5, 6) + active (7, 8).
                flags_pulse2 = [agent._update_flags(step, False) for step in range(5, 9)]
                expected_actor_flags = [
                    False,
                    False,
                    True,  # step 7: (7-1)%2==0 for FlashSAC/SAC, (7-0)%1==0 for DDPG
                    algo == "DDPG",  # step 8: True for DDPG, False for FlashSAC/SAC (period=2)
                ]
                assert [f.actor for f in flags_pulse2] == expected_actor_flags

                with jax.transfer_guard("disallow"):
                    agent.train_step(8, 4, logger_run=recorder, log_interval=1)
                assert agent.train_steps_count == 8
                assert int(agent._update_count) == 8
                assert not _tree_equal(agent.policy_params, init_policy)
                assert "loss/actor_loss" in recorder.metrics
                assert np.isfinite(recorder.metrics["loss/actor_loss"]).all()
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. Multi-chunk pulses (gradient_steps > max_updates_per_chunk) must count
# critic updates accurately across chunk boundaries so actor_warmup_updates freezes the exact
# requested number of updates and then matches sequential per-update application bit-for-bit.
def test_actor_warmup_multi_chunk_exact_sequential_match():
    env_id = "Test-CriticWarmup-MultiChunk-v0"
    env_builder = _register_env(env_id)
    try:
        # group_size = 2, max_updates_per_chunk = 4, pulse = 8 -> two chunks of 4 updates:
        # chunk 1 = updates 1..4 (all actor=False), chunk 2 = updates 5..8 (5,6 False; 7 True; 8 False).
        agent = _make_flashsac(
            env_builder,
            seed=17,
            gradient_steps=2,
            train_freq=1,
            max_updates_per_chunk=4,
            actor_warmup_updates=6,
            reward_normalization=False,
            use_checkpointing=True,
        )
        with closing(agent.env), closing(agent.eval_env):
            agent.prepare_run(100)
            _seed_replay(agent, count=40, seed=9)
            init_policy = jax.tree.map(np.array, agent.policy_params)
            # Wrap ferrb replay buffer in a thin proxy to capture the exact 2 chunk batches.
            samples = []
            raw_replay = agent.replay_buffer

            class _RecordingReplay:
                def __getattr__(self, attr):
                    return getattr(raw_replay, attr)

                def __len__(self):
                    return len(raw_replay)

                def sample_series(self, *args, **kwargs):
                    batch = raw_replay.sample_series(*args, **kwargs)
                    samples.append(batch)
                    return batch

            agent.replay_buffer = _RecordingReplay()
            state_ref, key_ref = agent._train_state, agent._train_key
            with jax.transfer_guard("disallow"):
                agent.train_step(10, 8)
            assert agent.train_steps_count == 8
            assert int(agent._update_count) == 8
            assert len(samples) == 2  # Two chunks of 4 updates each.
            assert not _tree_equal(agent.policy_params, init_policy)

            # Replay the exact 8 minibatches sequentially with the specified warmup flags.
            step_fn = jax.jit(agent._train_step, static_argnums=3)
            step = 0
            for chunk_batch in samples:
                for idx in range(4):
                    step += 1
                    sl = slice(idx * agent.batch_size, (idx + 1) * agent.batch_size)
                    series = chunk_batch["obs_series"]
                    obses = jax.tree.map(lambda x: x[sl, 0], series)
                    nxtobses = jax.tree.map(lambda x: x[sl, 1], series)
                    key_ref, subkey = jax.random.split(key_ref)
                    flags = UpdateFlags(
                        actor=step > 6 and (step - 1) % 2 == 0,
                        reset=False,
                        diagnostics=False,
                    )
                    state_ref, _ = step_fn(
                        state_ref,
                        subkey,
                        np.int32(step),
                        flags,
                        obses=obses,
                        actions=chunk_batch["actions"][sl],
                        rewards=chunk_batch["rewards"][sl],
                        nxtobses=nxtobses,
                        terminateds=chunk_batch["terminateds"][sl],
                    )
            jax.tree.map(
                lambda a, b: np.testing.assert_allclose(
                    np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-5
                ),
                agent._train_state,
                state_ref,
            )
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. When actor_warmup_updates == 0, per-update flags and chunk plans
# must be identical to the baseline schedule across all actor periods.
def test_zero_actor_warmup_preserves_exact_schedule():
    env_id = "Test-ZeroWarmup-Plan-v0"
    env_builder = _register_env(env_id)
    try:
        agent = _make_flashsac(env_builder, actor_warmup_updates=0, actor_update_period=2)
        with closing(agent.env), closing(agent.eval_env):
            flags = [agent._update_flags(step, False) for step in range(1, 7)]
            assert flags == [
                UpdateFlags(actor=(step - 1) % 2 == 0, reset=False, diagnostics=False)
                for step in range(1, 7)
            ]
            assert agent._update_plan(flags) == (((flags[0], flags[1]), 3),)
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. Warm-started agents must act from the loaded policy during
# steps <= learning_starts instead of calling _random_warmup_actions(), while fresh
# agents preserve uniform random warmup behavior.
def test_warm_started_actions_use_loaded_policy_during_learning_starts(tmp_path: Path):
    env_id = "Test-WarmStart-Actions-v0"
    env_builder = _register_env(env_id)
    try:
        from jaxbl.TD3.td3 import TD3

        # 1. Deterministic TD3 (action_noise=0.0): warm-started behavior actions during
        # steps <= learning_starts must equal the pretrained actor output bit-for-bit.
        src_td3 = TD3(
            env_builder,
            td3_builder.model_builder_maker,
            num_workers=1,
            eval_eps=1,
            batch_size=8,
            buffer_size=64,
            learning_starts=1000,
            action_noise=0.0,
            memory_backend="cpu",
            seed=12,
            policy_kwargs=_mlp_policy(16),
            optimizer_factory=make_optimizer_factory("adam"),
            replay_factory=make_replay_buffer,
            checkpoint_store=FileCheckpointStore(),
            use_checkpointing=False,
        )
        probe_obs = {"unified_obs": np.array([[0.4, -0.3, 0.8]], dtype=np.float32)}
        with closing(src_td3.env), closing(src_td3.eval_env):
            ckpt_dir = tmp_path / "td3" / "params"
            src_td3.save_params(str(ckpt_dir))
            pretrained_action = src_td3.actions(probe_obs, steps=math.inf, eval=True)

            # Non-warm-started agent MUST call _random_warmup_actions during steps <= learning_starts.
            with mock.patch.object(
                src_td3, "_random_warmup_actions", wraps=src_td3._random_warmup_actions
            ) as spy:
                random_act = src_td3.actions(probe_obs, steps=10, eval=False)
                assert spy.call_count == 1
                assert not np.array_equal(random_act, pretrained_action)

        warm_td3 = TD3(
            env_builder,
            td3_builder.model_builder_maker,
            num_workers=1,
            eval_eps=1,
            batch_size=8,
            buffer_size=64,
            learning_starts=1000,
            action_noise=0.0,
            memory_backend="cpu",
            seed=99,
            policy_kwargs=_mlp_policy(16),
            optimizer_factory=make_optimizer_factory("adam"),
            replay_factory=make_replay_buffer,
            checkpoint_store=FileCheckpointStore(),
            use_checkpointing=False,
            init_actor_params=str(ckpt_dir),
        )
        with closing(warm_td3.env), closing(warm_td3.eval_env):
            with mock.patch.object(
                warm_td3,
                "_random_warmup_actions",
                side_effect=AssertionError("should not sample random"),
            ):
                with jax.transfer_guard("disallow"):
                    warmup_action = warm_td3.actions(probe_obs, steps=10, eval=False)
            np.testing.assert_array_equal(warmup_action, pretrained_action)

        # 2. Stochastic FlashSAC: warm-started behavior action during steps <= learning_starts
        # must come from _policy_action_from_state (matching a direct policy rollout copy).
        src_fs = _make_flashsac(env_builder, seed=4, learning_starts=1000)
        with closing(src_fs.env), closing(src_fs.eval_env):
            fs_ckpt = tmp_path / "flashsac" / "params"
            src_fs.save_params(str(fs_ckpt))

        warm_fs = _make_flashsac(
            env_builder,
            seed=77,
            learning_starts=1000,
            init_actor_params=str(fs_ckpt),
        )
        with closing(warm_fs.env), closing(warm_fs.eval_env):
            expected_stochastic = jax.device_get(
                copy(warm_fs)._policy_action_from_state(
                    warm_fs.get_behavior_state(),
                    jax.device_put(probe_obs, warm_fs.memory_device),
                    False,
                    5,
                )
            )
            with mock.patch.object(
                warm_fs,
                "_random_warmup_actions",
                side_effect=AssertionError("should not sample random"),
            ):
                with jax.transfer_guard("disallow"):
                    actual_stochastic = warm_fs.actions(probe_obs, steps=5, eval=False)
            np.testing.assert_array_equal(actual_stochastic, expected_stochastic)
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. CLI and YAML preflight must accept and forward --init_params,
# --init_actor_params, and --actor_warmup_updates for all 8 DPG algorithms, enforce mutual
# exclusion and path/range validation, and support read-only loading under --logger none.
def test_cli_and_yaml_validation_and_logger_none(tmp_path: Path, capsys):
    # Create a real dummy checkpoint directory (both run_dir and run_dir/params).
    run_dir = tmp_path / "valid_run"
    params_dir = run_dir / "params"
    FileCheckpointStore().save(str(params_dir), {"x": np.array([1.0], dtype=np.float32)})

    for algo in ALL_DPG_ALGOS:
        spec = ALGOS[algo]
        defaults = spec.build(parse_runner_args(DPG_RUNNER, ["--algo", algo]))
        assert defaults["init_params"] is None
        assert defaults["init_actor_params"] is None
        assert defaults["actor_warmup_updates"] == 0

        for ckpt_flag in ("--init_params", "--init_actor_params"):
            key = ckpt_flag.lstrip("-")
            for candidate in (params_dir, run_dir):
                args = parse_runner_args(
                    DPG_RUNNER,
                    [
                        "--algo",
                        algo,
                        ckpt_flag,
                        str(candidate),
                        "--actor_warmup_updates",
                        "12",
                    ],
                )
                built = spec.build(args)
                assert built[key] == str(candidate)
                assert built["actor_warmup_updates"] == 12

    # Mutual exclusion rejected.
    with pytest.raises(SystemExit) as err:
        parse_runner_args(
            DPG_RUNNER,
            [
                "--algo",
                "FlashSAC",
                "--init_params",
                str(params_dir),
                "--init_actor_params",
                str(params_dir),
            ],
        )
    assert err.value.code == 2
    assert "mutually exclusive" in capsys.readouterr().err

    # Negative actor_warmup_updates rejected.
    with pytest.raises(SystemExit) as err:
        parse_runner_args(DPG_RUNNER, ["--algo", "FlashSAC", "--actor_warmup_updates", "-1"])
    assert err.value.code == 2
    assert "--actor_warmup_updates" in capsys.readouterr().err

    # Missing directory and empty directory rejected.
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()
    for bad_path in (tmp_path / "nonexistent", empty_dir):
        for ckpt_flag in ("--init_params", "--init_actor_params"):
            with pytest.raises(SystemExit) as err:
                parse_runner_args(DPG_RUNNER, ["--algo", "FlashSAC", ckpt_flag, str(bad_path)])
            assert err.value.code == 2
            assert ckpt_flag in capsys.readouterr().err

    # YAML sweep + --set dry-run forwards all three options cleanly.
    config = {
        "runner": "dpg",
        "category": "warm_start",
        "runtime": {"xvfb": False},
        "base": {
            "algo": "FlashSAC",
            "init_actor_params": str(params_dir),
            "actor_warmup_updates": 6,
        },
        "variants": [{"algo": "FlashSAC"}, {"algo": "TD7"}],
    }
    yaml_path = tmp_path / "sweep.yaml"
    yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert exp.main([str(yaml_path), "--dry-run", "--set", "actor_warmup_updates=10"]) == 0
    out = capsys.readouterr().out
    assert out.count(f"--init_actor_params {params_dir}") == 2
    assert out.count("--actor_warmup_updates 10") == 2

    # _build_agent with --logger none must restore --init_actor_params AND write nothing on save_params.
    env_id = "Test-WarmStart-LoggerNone-v0"
    env_builder = _register_env(env_id)
    try:
        src = _make_flashsac(env_builder, seed=1)
        with closing(src.env), closing(src.eval_env):
            real_ckpt = tmp_path / "real_fs" / "params"
            src.save_params(str(real_ckpt))
            expected_policy = jax.device_get(src.policy_params)

        model_json = tmp_path / "flashsac.json"
        model_json.write_text('{"type": "flashsac", "blocks": [16], "activation": "relu"}\n')
        _, _, agent = _build_agent(
            DPG_RUNNER,
            [
                "--algo",
                "FlashSAC",
                "--env",
                env_id,
                "--logger",
                "none",
                "--memory_backend",
                "cpu",
                "--batch",
                "8",
                "--buffer_size",
                "64",
                "--n_step",
                "1",
                "--actor_model",
                str(model_json),
                "--critic_model",
                str(model_json),
                "--init_actor_params",
                str(real_ckpt),
                "--actor_warmup_updates",
                "4",
            ],
        )
        with closing(agent.env), closing(agent.eval_env):
            assert agent._warm_started is True
            assert agent.actor_warmup_updates == 4
            _assert_tree_equal(agent.policy_params, expected_policy)
            out_dir = tmp_path / "should_not_exist"
            agent.save_params(str(out_dir))
            assert not out_dir.exists()
    finally:
        gym.registry.pop(env_id, None)


# Author: Antigravity. All 8 DPG algorithms must construct cleanly with actor_warmup_updates=2,
# freeze actor updates during the first 2 critic updates, and support init_actor_params round-trip.
@pytest.mark.parametrize("algo", ALL_DPG_ALGOS)
def test_all_eight_dpg_algos_smoke_warmup_and_actor_warm_start(tmp_path: Path, algo: str):
    env_id = f"Test-WarmStart-All8-{algo}-v0"
    env_builder = _register_env(env_id)
    try:
        spec = ALGOS[algo]
        policy = _flashsac_policy(16) if algo == "FlashSAC" else _mlp_policy(16)
        cli_args = [
            "--algo",
            algo,
            "--memory_backend",
            "cpu",
            "--batch",
            "8",
            "--buffer_size",
            "64",
            "--learning_starts",
            "4",
            "--gradient_steps",
            "1",
            "--train_freq",
            "1",
            "--optimizer",
            "adam",
            "--actor_warmup_updates",
            "2",
        ]
        if algo != "TD7":
            cli_args.extend(["--n_step", "1"])
        args = parse_runner_args(DPG_RUNNER, cli_args)
        maker = resolve_maker(DPG_RUNNER, spec, args)

        agent = spec.cls(
            env_builder,
            maker,
            policy_kwargs=policy,
            checkpoint_store=FileCheckpointStore(),
            **spec.build(args),
        )
        with closing(agent.env), closing(agent.eval_env):
            agent.prepare_run(100)
            assert agent.actor_warmup_updates == 2
            _seed_replay(agent, count=24, seed=2)
            init_policy = jax.tree.map(np.array, agent.policy_params)
            # First 2 updates must freeze actor across every DPG algorithm.
            for step in (1, 2):
                agent.train_step(step, 1)
                _assert_tree_equal(agent.policy_params, init_policy)

            ckpt_dir = tmp_path / algo / "params"
            agent.save_params(str(ckpt_dir))
            probe_obs = {"unified_obs": np.array([[0.1, -0.2, 0.3]], dtype=np.float32)}
            expected_action = agent.actions(probe_obs, steps=math.inf, eval=True)

        # Round-trip init_actor_params into a fresh instance with a different seed.
        args_ws = parse_runner_args(
            DPG_RUNNER, [*cli_args, "--seed", "77", "--init_actor_params", str(ckpt_dir)]
        )
        warm = spec.cls(
            env_builder,
            maker,
            policy_kwargs=policy,
            checkpoint_store=FileCheckpointStore(),
            **spec.build(args_ws),
        )
        with closing(warm.env), closing(warm.eval_env):
            assert warm._warm_started is True
            _assert_tree_equal(warm.policy_params, init_policy)
            got_action = warm.actions(probe_obs, steps=math.inf, eval=True)
            np.testing.assert_array_equal(got_action, expected_action)
    finally:
        gym.registry.pop(env_id, None)
