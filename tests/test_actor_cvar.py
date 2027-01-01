"""Unit, CLI, and CPU smoke tests for categorical CVaR actor learning.

Author: Antigravity. Covers ``categorical_cvar`` analytic behavior and gradients,
CLI/YAML validation for categorical vs non-categorical DPG algorithms, risk-neutral
critic target preservation, and end-to-end CPU smoke runs for FlashSAC and XQC.
"""

from contextlib import closing, nullcontext

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env_builder import get_env_builder
from experiments.cli import exp
from experiments.cli._run import resolve_maker
from experiments.cli._validation import parse_runner_args
from experiments.cli.dpg import ALGOS, DPG_RUNNER
from jaxbl.core.runtime_adapters import NoOpLoggerRun
from jaxbl.DDPG.base_class import UpdateFlags
from jaxbl.FlashSAC.flashsac import FlashSAC
from jaxbl.math.distributional import categorical_cvar, validate_cvar_params
from jaxbl.XQC.xqc import XQC
from model_builder.model_config import LayerConfig, MLPConfig, ResidualConfig


class _TinyContinuousEnv(gym.Env):
    """Minimal continuous-action env for fast CPU smoke tests."""

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (3,), dtype=np.float32)
        self.t = 0

    def _obs(self):
        return np.array([self.t * 0.1, -self.t * 0.05, 1.0], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        reward = float(-np.sum(np.square(action)))
        truncated = self.t >= 5
        return self._obs(), reward, False, truncated, {}


class _MetricRecorder(NoOpLoggerRun):
    def __init__(self, path):
        super().__init__(str(path))
        self.metrics: dict[str, list[float]] = {}

    def log_metric(self, key, value, step=None):
        self.metrics.setdefault(key, []).append(float(value))


# Author: Antigravity. Exact analytic verification of discrete lower-tail CVaR_alpha
# against hand-derived integrals across interior, boundary, and full-support alphas.
def test_categorical_cvar_analytic_values_and_shapes():
    support = jnp.array([-2.0, 0.0, 1.0, 4.0], dtype=jnp.float32)
    probs = jnp.array([0.1, 0.3, 0.4, 0.2], dtype=jnp.float32)
    expected_mean = 1.0  # 0.1*(-2) + 0.3*0 + 0.4*1 + 0.2*4

    # alpha=1.0 and cvar_weight=0.0 must match the exact risk-neutral mean to 1e-7.
    np.testing.assert_allclose(
        categorical_cvar(probs, support, cvar_alpha=1.0, cvar_weight=1.0),
        expected_mean,
        atol=1e-7,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        categorical_cvar(probs, support, cvar_alpha=0.25, cvar_weight=0.0),
        expected_mean,
        atol=1e-7,
        rtol=0.0,
    )

    # Hand-calculated lower-tail CVaR_alpha values:
    # alpha=0.05 -> 0.05 at -2.0 -> -2.0
    # alpha=0.10 -> 0.10 at -2.0 -> -2.0
    # alpha=0.25 -> (0.10*(-2.0) + 0.15*0.0) / 0.25 = -0.8
    # alpha=0.50 -> (0.10*(-2.0) + 0.30*0.0 + 0.10*1.0) / 0.50 = -0.2
    expected_by_alpha = {
        0.05: -2.0,
        0.10: -2.0,
        0.25: -0.8,
        0.50: -0.2,
        1.00: 1.0,
    }
    jitted = jax.jit(categorical_cvar, static_argnums=(2, 3))
    for alpha, expected in expected_by_alpha.items():
        got = jitted(probs, support, alpha, 1.0)
        assert got.shape == ()
        np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0.0)

    # Arbitrary leading batch dimensions (..., n_atoms) must be preserved.
    batched = jnp.broadcast_to(probs, (2, 3, 4))
    got_batched = jitted(batched, support, 0.25, 1.0)
    assert got_batched.shape == (2, 3)
    np.testing.assert_allclose(got_batched, np.full((2, 3), -0.8, dtype=np.float32), atol=1e-6)


# Author: Antigravity. On equal-mean (or higher-mean) bimodal distributions, lower-tail
# CVaR must strictly prefer the safe distribution over the crash-prone risky distribution.
def test_categorical_cvar_prefers_safe_over_risky_bimodal():
    support = jnp.array([-5.0, 0.0, 1.0, 5.0], dtype=jnp.float32)
    safe = jnp.array([0.0, 0.0, 1.0, 0.0], dtype=jnp.float32)  # deterministic 1.0
    risky_equal_mean = jnp.array([0.4, 0.0, 0.0, 0.6], dtype=jnp.float32)  # mean 1.0
    risky_higher_mean = jnp.array([0.2, 0.0, 0.0, 0.8], dtype=jnp.float32)  # mean 3.0
    pair = jnp.stack([safe, risky_equal_mean, risky_higher_mean], axis=0)

    # Risk-neutral (alpha=1.0): safe == risky_equal_mean < risky_higher_mean.
    neutral = categorical_cvar(pair, support, cvar_alpha=1.0, cvar_weight=1.0)
    np.testing.assert_allclose(neutral, [1.0, 1.0, 3.0], atol=1e-7)

    # Lower-tail CVaR_0.5: safe=1.0, risky_equal_mean=(-2.0+0.5)/0.5=-3.0,
    # risky_higher_mean=(-1.0+1.5)/0.5=1.0.
    cvar_half = categorical_cvar(pair, support, cvar_alpha=0.5, cvar_weight=1.0)
    np.testing.assert_allclose(cvar_half, [1.0, -3.0, 1.0], atol=1e-6)
    assert float(cvar_half[0]) > float(cvar_half[1])

    # Lower-tail CVaR_0.2: safe=1.0, both risky dists have >= 0.2 mass at -5.0 -> -5.0.
    cvar_tail = categorical_cvar(pair, support, cvar_alpha=0.2, cvar_weight=1.0)
    np.testing.assert_allclose(cvar_tail, [1.0, -5.0, -5.0], atol=1e-6)
    assert float(cvar_tail[0]) > float(cvar_tail[1])
    assert float(cvar_tail[0]) > float(cvar_tail[2])


# Author: Antigravity. cvar_weight must linearly interpolate between risk-neutral mean
# (weight=0.0) and pure lower-tail CVaR_alpha (weight=1.0).
@pytest.mark.parametrize("weight", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_categorical_cvar_weight_blend(weight):
    support = jnp.array([-2.0, 0.0, 1.0, 4.0], dtype=jnp.float32)
    probs = jnp.array([0.1, 0.3, 0.4, 0.2], dtype=jnp.float32)
    mean_q = 1.0
    cvar_q = -0.8  # analytic CVaR_0.25
    expected = (1.0 - weight) * mean_q + weight * cvar_q
    got = categorical_cvar(probs, support, cvar_alpha=0.25, cvar_weight=weight)
    np.testing.assert_allclose(got, expected, atol=1e-6)


# Author: Antigravity. Gradients through probs and softmax(logits) must be finite,
# non-zero, and match the analytic lower-tail sensitivity d(CVaR_alpha)/dp.
def test_categorical_cvar_gradients_finite_and_exact():
    support = jnp.array([-2.0, 0.0, 1.0, 4.0], dtype=jnp.float32)
    probs = jnp.array([0.1, 0.3, 0.4, 0.2], dtype=jnp.float32)

    # For alpha=0.5, boundary atom is index 2 (z_2 = 1.0):
    # d(CVaR_0.5)/dp_j = (z_j - z_2) / 0.5 for j < 2, and 0 for j >= 2.
    expected_cvar_grad = np.array([-6.0, -2.0, 0.0, 0.0], dtype=np.float32)
    grad_pure = jax.grad(lambda p: categorical_cvar(p, support, 0.5, 1.0))(probs)
    assert np.all(np.isfinite(grad_pure))
    assert np.any(grad_pure != 0.0)
    np.testing.assert_allclose(grad_pure, expected_cvar_grad, atol=1e-5)

    # Blended gradient with cvar_weight=0.5 is 0.5 * support + 0.5 * expected_cvar_grad.
    grad_blend = jax.grad(lambda p: categorical_cvar(p, support, 0.5, 0.5))(probs)
    assert np.all(np.isfinite(grad_blend))
    np.testing.assert_allclose(
        grad_blend, 0.5 * np.asarray(support) + 0.5 * expected_cvar_grad, atol=1e-5
    )

    # Exact boundary kink (cdf == alpha) and logits -> softmax path must stay finite and non-zero.
    kink_probs = jnp.array([0.5, 0.5], dtype=jnp.float32)
    kink_support = jnp.array([-1.0, 3.0], dtype=jnp.float32)
    grad_kink = jax.grad(lambda p: categorical_cvar(p, kink_support, 0.5, 1.0))(kink_probs)
    assert np.all(np.isfinite(grad_kink))

    logits = jnp.array([-0.4, 0.2, 0.5, -0.1], dtype=jnp.float32)
    grad_logits = jax.grad(lambda z: categorical_cvar(jax.nn.softmax(z), support, 0.5, 0.5))(logits)
    assert np.all(np.isfinite(grad_logits))
    assert np.linalg.norm(np.asarray(grad_logits)) > 0.0


# Author: Antigravity. Invalid alpha/weight ranges must raise ValueError in the shared
# validator and in FlashSAC/XQC constructors before allocating environments.
@pytest.mark.parametrize(
    "alpha,weight",
    [
        (0.0, 1.0),
        (-0.2, 1.0),
        (1.1, 1.0),
        (float("nan"), 1.0),
        (float("inf"), 1.0),
        (0.5, -0.1),
        (0.5, 1.1),
        (0.5, float("nan")),
        (0.5, float("-inf")),
    ],
)
def test_cvar_param_validation_rejects_invalid_values(alpha, weight):
    with pytest.raises(ValueError):
        validate_cvar_params(alpha, weight)
    with pytest.raises(ValueError):
        FlashSAC(None, None, actor_cvar_alpha=alpha, actor_cvar_weight=weight)
    with pytest.raises(ValueError):
        XQC(None, None, actor_cvar_alpha=alpha, actor_cvar_weight=weight)


# Author: Antigravity. CLI and YAML sweep preflight must forward actor CVaR options
# to FlashSAC and XQC with risk-neutral defaults (1.0, 1.0).
@pytest.mark.parametrize("algo", ["FlashSAC", "XQC"])
def test_cli_and_yaml_accept_and_forward_actor_cvar_for_categorical_algos(algo):
    spec = ALGOS[algo]
    defaults = spec.build(parse_runner_args(DPG_RUNNER, ["--algo", algo]))
    assert defaults["actor_cvar_alpha"] == 1.0
    assert defaults["actor_cvar_weight"] == 1.0

    for alpha, weight in ((0.25, 1.0), (0.5, 0.5), (1.0, 0.0)):
        args = parse_runner_args(
            DPG_RUNNER,
            [
                "--algo",
                algo,
                "--actor_cvar_alpha",
                str(alpha),
                "--actor_cvar_weight",
                str(weight),
            ],
        )
        built = spec.build(args)
        assert built["actor_cvar_alpha"] == alpha
        assert built["actor_cvar_weight"] == weight

    config = dict(
        runner="dpg",
        category="cvar",
        runtime=dict(xvfb=False),
        base=dict(algo=algo, actor_cvar_alpha=0.5, actor_cvar_weight=0.75),
    )
    (command,) = exp._iter_commands(config)
    values = spec.build(parse_runner_args(DPG_RUNNER, command[3:]))
    assert values["actor_cvar_alpha"] == 0.5
    assert values["actor_cvar_weight"] == 0.75


# Author: Antigravity. CLI preflight must reject out-of-range alpha/weight values
# on supported categorical algorithms.
@pytest.mark.parametrize("algo", ["FlashSAC", "XQC"])
@pytest.mark.parametrize(
    "option,bad_value",
    [
        ("--actor_cvar_alpha", "0"),
        ("--actor_cvar_alpha", "-0.1"),
        ("--actor_cvar_alpha", "1.1"),
        ("--actor_cvar_alpha", "nan"),
        ("--actor_cvar_alpha", "inf"),
        ("--actor_cvar_weight", "-0.1"),
        ("--actor_cvar_weight", "1.1"),
        ("--actor_cvar_weight", "nan"),
        ("--actor_cvar_weight", "inf"),
    ],
)
def test_cli_rejects_invalid_actor_cvar_ranges(algo, option, bad_value, capsys):
    with pytest.raises(SystemExit) as err:
        parse_runner_args(DPG_RUNNER, ["--algo", algo, option, bad_value])
    assert err.value.code == 2
    assert option in capsys.readouterr().err


# Author: Antigravity. Non-categorical DPG algorithms must reject actor CVaR flags
# while continuing to accept default invocations that omit them.
@pytest.mark.parametrize("algo", ["SAC", "TD3", "DDPG", "CrossQ", "TQC", "TD7"])
def test_cli_rejects_actor_cvar_for_non_categorical_algos(algo, capsys):
    # Default invocation without CVaR flags remains valid.
    parse_runner_args(DPG_RUNNER, ["--algo", algo])
    for option, value in (("--actor_cvar_alpha", "0.5"), ("--actor_cvar_weight", "0.5")):
        with pytest.raises(SystemExit) as err:
            parse_runner_args(DPG_RUNNER, ["--algo", algo, option, value])
        assert err.value.code == 2
        assert f"--algo {algo} does not use {option}" in capsys.readouterr().err


# Author: Antigravity. End-to-end CPU smoke runs for FlashSAC and XQC with active
# actor CVaR (alpha=0.5, weight=0.5) must complete cleanly under the transfer guard
# with finite actor and critic losses, and keep critic backups risk-neutral.
@pytest.mark.parametrize("algo", ["FlashSAC", "XQC"])
def test_cpu_smoke_runs_with_actor_cvar(tmp_path, algo):
    model = (
        ResidualConfig("flashsac", (16,), "relu")
        if algo == "FlashSAC"
        else MLPConfig((LayerConfig(16, "relu"),))
    )
    policy = {"actor_model": model, "critic_model": model}
    args = parse_runner_args(
        DPG_RUNNER,
        [
            "--algo",
            algo,
            "--memory_backend",
            "cpu",
            "--batch",
            "8",
            "--buffer_size",
            "64",
            "--n_step",
            "1",
            "--learning_starts",
            "4",
            "--gamma",
            "0.9",
            "--gradient_steps",
            "2",
            "--optimizer",
            "adam",
            "--actor_cvar_alpha",
            "0.5",
            "--actor_cvar_weight",
            "0.5",
        ],
    )
    spec = ALGOS[algo]
    env_id = f"Test-ActorCVaR-{algo}-v0"
    gym.register(env_id, entry_point=_TinyContinuousEnv)
    try:
        agent = spec.cls(
            get_env_builder(env_id)[0],
            resolve_maker(DPG_RUNNER, spec, args),
            policy_kwargs=policy,
            **spec.build(args),
        )
        with closing(agent.env), closing(agent.eval_env):
            assert agent._actor_cvar_alpha == 0.5
            assert agent._actor_cvar_weight == 0.5

            # Verify CVaR changes _actor_loss when active while keeping critic target risk-neutral.
            obs_batch = {"unified_obs": jnp.ones((8, 3), dtype=jnp.float32)}
            act_batch = jnp.zeros((8, 1), dtype=jnp.float32)
            rew_batch = jnp.zeros((8, 1), dtype=jnp.float32)
            done_batch = jnp.zeros((8, 1), dtype=jnp.float32)
            key = jax.random.PRNGKey(0)
            ent_coef = jnp.exp(agent.log_ent_coef)

            if algo == "FlashSAC":
                joint_obs = {"unified_obs": jnp.ones((16, 3), dtype=jnp.float32)}
                loss_cvar, _ = agent._actor_loss(
                    agent.policy_params["params"],
                    agent.policy_params["batch_stats"],
                    agent.critic_params,
                    joint_obs,
                    key,
                    ent_coef,
                    False,
                )
                critic_only = UpdateFlags(actor=False, reset=False, diagnostics=True)
                state_cvar, (_, metrics_cvar, _) = agent._train_step(
                    agent._train_state,
                    key,
                    jnp.int32(1),
                    critic_only,
                    obs_batch,
                    act_batch,
                    rew_batch,
                    obs_batch,
                    done_batch,
                )
                agent._actor_cvar_alpha = 1.0
                loss_mean, _ = agent._actor_loss(
                    agent.policy_params["params"],
                    agent.policy_params["batch_stats"],
                    agent.critic_params,
                    joint_obs,
                    key,
                    ent_coef,
                    False,
                )
                state_mean, (_, metrics_mean, _) = agent._train_step(
                    agent._train_state,
                    key,
                    jnp.int32(1),
                    critic_only,
                    obs_batch,
                    act_batch,
                    rew_batch,
                    obs_batch,
                    done_batch,
                )
                agent._actor_cvar_alpha = 0.5
                assert np.isfinite(loss_cvar) and np.isfinite(loss_mean)
                # Lower-tail CVaR <= mean, so actor loss (alpha*log_pi - Q) >= risk-neutral loss.
                assert float(loss_cvar) > float(loss_mean)
                np.testing.assert_array_equal(
                    metrics_cvar["loss/targets"], metrics_mean["loss/targets"]
                )
                np.testing.assert_array_equal(
                    metrics_cvar["loss/qloss"], metrics_mean["loss/qloss"]
                )
                jax.tree.map(np.testing.assert_array_equal, state_cvar[1], state_mean[1])
            else:
                loss_cvar, _ = agent._actor_loss(
                    dict(agent.policy_params),
                    agent.critic_params,
                    obs_batch,
                    key,
                    ent_coef,
                    False,
                )
                target_cvar, _, _, _ = agent._target(
                    dict(agent.policy_params),
                    agent.target_critic_params,
                    obs_batch,
                    act_batch,
                    rew_batch,
                    obs_batch,
                    1.0 - done_batch,
                    ent_coef,
                    key,
                    False,
                )
                agent._actor_cvar_alpha = 1.0
                loss_mean, _ = agent._actor_loss(
                    dict(agent.policy_params),
                    agent.critic_params,
                    obs_batch,
                    key,
                    ent_coef,
                    False,
                )
                target_mean, _, _, _ = agent._target(
                    dict(agent.policy_params),
                    agent.target_critic_params,
                    obs_batch,
                    act_batch,
                    rew_batch,
                    obs_batch,
                    1.0 - done_batch,
                    ent_coef,
                    key,
                    False,
                )
                agent._actor_cvar_alpha = 0.5
                assert np.isfinite(loss_cvar) and np.isfinite(loss_mean)
                assert float(loss_cvar) > float(loss_mean)
                np.testing.assert_array_equal(target_cvar, target_mean)

            recorder = _MetricRecorder(tmp_path)
            with jax.transfer_guard("disallow"):
                agent.learn(
                    total_timesteps=10,
                    log_interval=2,
                    eval_num=0,
                    logger_factory=lambda *_: nullcontext(recorder),
                )
            assert agent.train_steps_count > 0
            assert recorder.metrics.get("loss/qloss")
            assert recorder.metrics.get("loss/actor_loss")
            assert np.isfinite(recorder.metrics["loss/qloss"]).all()
            assert np.isfinite(recorder.metrics["loss/actor_loss"]).all()
    finally:
        gym.registry.pop(env_id, None)
