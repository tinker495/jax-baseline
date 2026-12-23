"""PPO+: Enhancing Proximal Policy Optimization for continuous control.

Algorithm reference:
    Mahdi Kallel, Jose-Luis Holgado-Alvarez, Samuele Tosatto, Carlo D'Eramo,
    "PPO+: Enhancing proximal policy optimization", Reinforcement Learning Journal,
    vol. 7, 2026 (RLC 2026).

Key design elements relative to standard PPO:
1. Bounded continuous actions via tanh squashing with pre-tanh actions stored in
   the on-policy rollout buffer and numerically stable Jacobian log-prob correction.
2. Off-policy action-value critic ensemble Q(s, a) with LayerNorm trained without
   target networks or min-target clipping on a circular device-resident replay buffer.
3. Maximum-entropy RL objective with automatic SAC-style temperature tuning folded
   into the soft critic target and soft GAE / Q-V advantage estimates.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from jax_baselines.A2C.base_class import Actor_Critic_Policy_Gradient_Family
from jax_baselines.core.bulk_training import SCAN_UNROLL
from jax_baselines.math.jax_utils import convert_normalized_obs
from jax_baselines.math.metrics import array_metrics, td_metrics
from jax_baselines.math.policy_math import (
    gaussian_log_prob,
    parse_ent_coef,
    sample_squashed_gaussian,
    tanh_squash_log_prob,
)
from jax_baselines.math.returns import (
    get_gaes,
    normalize_advantage,
    validate_advantage_normalize_scope,
)
from jax_baselines.optim import OptimizerFactory, optimizer_metrics, track_optimizer
from jax_baselines.PPOPlus.critic_buffer import (
    CriticBufferState,
    append_critic_buffer,
    infer_obs_dtypes,
    init_critic_buffer,
)

# Empirically optimal inner unroll on GPU: faster than unroll=8 while cutting XLA compile
# time by ~35% on the interleaved critic/actor update graph.
_LOOP_UNROLL = min(SCAN_UNROLL, 4)
_MAX_LOG_ALPHA = 20.0
_MIN_LOG_ALPHA_UNFLOORED = -20.0
_LOG_RATIO_MIN = -80.0
_LOG_RATIO_MAX = 20.0


def _require_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _require_finite_float(
    name: str,
    value: Any,
    *,
    positive: bool = False,
    nonnegative: bool = False,
    unit_interval: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    if unit_interval and not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


def _masked_rollout_metrics(
    values: jax.Array, targets: jax.Array, raw_advantages: jax.Array, active: jax.Array
) -> dict[str, jax.Array]:
    weights = active.astype(jnp.float32).reshape(-1, 1)
    count = jnp.maximum(jnp.sum(weights), 1.0)

    def _mean_var(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        x_flat = x.reshape(-1, 1)
        mean = jnp.sum(weights * x_flat) / count
        var = jnp.sum(weights * jnp.square(x_flat - mean)) / count
        return mean, var

    v_mean, v_var = _mean_var(values)
    t_mean, t_var = _mean_var(targets)
    a_mean, a_var = _mean_var(raw_advantages)
    _, err_var = _mean_var(targets - values)
    return {
        "loss/explained_variance": jnp.where(t_var > 0.0, 1.0 - err_var / t_var, jnp.nan),
        "loss/value_mean": v_mean,
        "loss/value_std": jnp.sqrt(v_var),
        "loss/mean_target": t_mean,
        "loss/target_std": jnp.sqrt(t_var),
        "loss/advantage_mean": a_mean,
        "loss/advantage_std": jnp.sqrt(a_var),
    }


def _masked_gaussian_metrics(log_std: jax.Array, active: jax.Array) -> dict[str, jax.Array]:
    std = jnp.exp(log_std)
    mask = active.astype(bool).reshape(-1, 1)
    weights = mask.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(weights) * log_std.shape[-1], 1.0)
    has_active = jnp.any(mask)
    zero = jnp.zeros((), dtype=jnp.float32)
    return {
        "loss/policy_std_mean": jnp.sum(weights * std) / denom,
        "loss/policy_std_min": jnp.where(has_active, jnp.min(jnp.where(mask, std, jnp.inf)), zero),
        "loss/policy_std_max": jnp.where(has_active, jnp.max(jnp.where(mask, std, -jnp.inf)), zero),
        "loss/log_std_mean": jnp.sum(weights * log_std) / denom,
        "loss/log_std_min": jnp.where(has_active, jnp.min(jnp.where(mask, log_std, jnp.inf)), zero),
        "loss/log_std_max": jnp.where(
            has_active, jnp.max(jnp.where(mask, log_std, -jnp.inf)), zero
        ),
    }


@struct.dataclass
class PPOPlusCheckpointState:
    """Actor, Q-critic ensemble, adaptive temperature, and optional legacy obs stats slot."""

    actor_params: Any
    critic_params: Any
    log_ent_coef: Any | None = None
    obs_rms_state: dict | None = None


class PPOPlusTrainState(NamedTuple):
    """Learner parameters and optimizer states carried across compiled update epochs."""

    actor_params: Any
    critic_params: Any
    log_ent_coef: jax.Array
    actor_opt_state: Any
    critic_opt_state: Any
    ent_coef_opt_state: Any


class PPOPlus(Actor_Critic_Policy_Gradient_Family):
    _run_name = "PPOPlus"
    _store_old_policy = True
    _store_active_mask = True

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        gamma: float = 0.99,
        lamda: float = 0.5,
        learning_rate: float = 3e-4,
        critic_learning_rate: float | None = None,
        ent_coef_learning_rate: float | None = None,
        batch_size: int = 5000,
        minibatch_size: int = 250,
        critic_batch_size: int | None = None,
        epoch_num: int = 10,
        ppo_eps: float = 0.25,
        buffer_size: int = 50_000,
        critic_updates_per_epoch: int | None = None,
        ent_coef: str | float = "auto_1.0",
        target_entropy_scale: float = 0.5,
        min_temperature: float = 1e-3,
        bound_actions: bool = True,
        num_critics: int = 2,
        min_target: bool = False,
        use_layer_norm: bool = True,
        num_value_samples: int = 10,
        on_policy_critic: bool = False,
        gae_normalize: bool = False,
        gae_normalize_scope: str = "batch",
        critic_optimizer_factory: OptimizerFactory | None = None,
        policy_kwargs: dict[str, Any] | None = None,
        obs_rms_norm: bool = False,
        use_entropy_adv_shaping: bool = False,
        **kwargs,
    ):
        if obs_rms_norm:
            raise ValueError(
                "PPOPlus does not support obs_rms_norm because its off-policy critic replay "
                "buffer would store stale pre-normalized observations; LayerNorm is enabled "
                "by default."
            )
        if use_entropy_adv_shaping:
            raise ValueError(
                "PPOPlus does not support use_entropy_adv_shaping; entropy is integrated via "
                "the soft Q/V objective."
            )
        if "entropy_adv_shaping_kappa" in kwargs:
            raise ValueError("PPOPlus does not support entropy_adv_shaping_kappa")

        gamma_f = _require_finite_float("gamma", gamma, unit_interval=True)
        lamda_f = _require_finite_float("lamda", lamda, unit_interval=True)
        lr_f = _require_finite_float("learning_rate", learning_rate, positive=True)
        critic_lr = (
            lr_f
            if critic_learning_rate is None
            else _require_finite_float("critic_learning_rate", critic_learning_rate, positive=True)
        )
        temp_lr = (
            lr_f
            if ent_coef_learning_rate is None
            else _require_finite_float(
                "ent_coef_learning_rate", ent_coef_learning_rate, positive=True
            )
        )
        batch_i = _require_positive_int("batch_size", batch_size)
        minibatch_i = _require_positive_int("minibatch_size", minibatch_size)
        c_batch_i = (
            minibatch_i
            if critic_batch_size is None
            else _require_positive_int("critic_batch_size", critic_batch_size)
        )
        epoch_i = _require_positive_int("epoch_num", epoch_num)
        ppo_eps_f = _require_finite_float("ppo_eps", ppo_eps, positive=True)
        buffer_i = _require_positive_int("buffer_size", buffer_size)
        c_updates_i = (
            None
            if critic_updates_per_epoch is None
            else _require_positive_int("critic_updates_per_epoch", critic_updates_per_epoch)
        )
        target_scale_f = _require_finite_float(
            "target_entropy_scale", target_entropy_scale, nonnegative=True
        )
        min_temp_f = _require_finite_float("min_temperature", min_temperature, nonnegative=True)
        critics_i = _require_positive_int("num_critics", num_critics)
        value_samples_i = _require_positive_int("num_value_samples", num_value_samples)

        self.auto_entropy, ent_coef_value = parse_ent_coef(ent_coef)
        if self.auto_entropy and ent_coef_value < min_temp_f:
            raise ValueError("Initial auto ent_coef must be >= min_temperature")
        self._ent_coef = ent_coef
        self._init_ent_coef_value = ent_coef_value
        self._fixed_ent_coef = None if self.auto_entropy else ent_coef_value
        self._min_log_alpha = math.log(min_temp_f) if min_temp_f > 0.0 else _MIN_LOG_ALPHA_UNFLOORED

        self.lamda = lamda_f
        self.critic_learning_rate = critic_lr
        self.ent_coef_learning_rate = temp_lr
        self.minibatch_size = minibatch_i
        self.critic_batch_size = c_batch_i
        self.epoch_num = epoch_i
        self.ppo_eps = ppo_eps_f
        self.buffer_size = buffer_i
        self.critic_updates_per_epoch = c_updates_i
        self.target_entropy_scale = target_scale_f
        self.min_temperature = min_temp_f
        self.bound_actions = bool(bound_actions)
        self.num_critics = critics_i
        self.min_target = bool(min_target)
        self.use_layer_norm = bool(use_layer_norm)
        self.num_value_samples = value_samples_i
        self.on_policy_critic = bool(on_policy_critic)
        self.gae_normalize = bool(gae_normalize)
        self.gae_normalize_scope = validate_advantage_normalize_scope(gae_normalize_scope)
        self.critic_optimizer_factory = critic_optimizer_factory
        self._requested_batch_size = batch_i

        model_options = {} if policy_kwargs is None else dict(policy_kwargs)
        if "use_layer_norm" in model_options and model_options["use_layer_norm"] != use_layer_norm:
            raise ValueError("policy_kwargs['use_layer_norm'] conflicts with use_layer_norm")
        if "num_critics" in model_options and model_options["num_critics"] != critics_i:
            raise ValueError("policy_kwargs['num_critics'] conflicts with num_critics")
        model_options["use_layer_norm"] = self.use_layer_norm
        model_options["num_critics"] = self.num_critics

        super().__init__(
            env_builder,
            model_builder_maker,
            gamma=gamma_f,
            learning_rate=lr_f,
            batch_size=batch_i,
            ent_coef=0.0,
            use_entropy_adv_shaping=False,
            obs_rms_norm=False,
            policy_kwargs=model_options,
            **kwargs,
        )
        # Restore the public user-facing ent_coef so get_hyper_params() logs the true config.
        self.ent_coef = self._ent_coef
        self.get_memory_setup()

    def _make_optimizer(self, learning_rate):
        return optax.with_extra_args_support(self.optimizer_factory(learning_rate))

    def _make_critic_optimizer(self, learning_rate):
        factory = (
            self.optimizer_factory
            if self.critic_optimizer_factory is None
            else self.critic_optimizer_factory
        )
        return optax.with_extra_args_support(factory(learning_rate))

    def get_env_setup(self):
        super().get_env_setup()
        if self.action_type != "continuous":
            raise ValueError("PPOPlus only supports continuous action spaces")
        self.target_entropy = -self.target_entropy_scale * int(np.prod(self.action_size))
        # Exact LCM alignment guarantees (batch_size * worker_size) % minibatch_size == 0.
        per_worker_step = self.minibatch_size // math.gcd(self.worker_size, self.minibatch_size)
        self.batch_size = (
            (self._requested_batch_size + per_worker_step - 1) // per_worker_step
        ) * per_worker_step
        rollout_size = self.batch_size * self.worker_size
        self._critic_buffer_capacity = (
            min(self.buffer_size, rollout_size) if self.on_policy_critic else self.buffer_size
        )

    def _sample_initial_obs(self):
        if self.env_type == "VectorizedEnv":
            return self.env.current_obs()
        if self._initial_reset is None:
            self._initial_reset = self.env.reset()
        return self._initial_reset[0]

    def _init_critic_buffer(self) -> CriticBufferState:
        return init_critic_buffer(
            self._critic_buffer_capacity,
            self.observation_space,
            self.action_size,
            self._obs_dtypes,
        )

    def _compile_train_step(self):
        # Donate critic_buffer by name so circular writes mutate the device ring buffer in place.
        self._train_step = jax.jit(
            self._train_step_impl,
            static_argnames=("diagnostics",),
            donate_argnames=("critic_buffer",),
        )

    def setup_model(self):
        self.model_builder = self.model_builder_maker(
            self.observation_space, self.action_size, self.action_type, self.policy_kwargs
        )
        self.actor, self.critic, self.actor_params, self.critic_params = self.model_builder(
            next(self.key_seq), print_model=True
        )
        self.critic_optimizer = self._make_critic_optimizer(self.critic_learning_rate)
        self.actor_opt_state = self.optimizer.init(self.actor_params)
        self.critic_opt_state = self.critic_optimizer.init(self.critic_params)

        init_log_alpha = math.log(self._init_ent_coef_value) if self.auto_entropy else 0.0
        self.log_ent_coef = jnp.asarray(init_log_alpha, dtype=jnp.float32)
        self.ent_coef_optimizer = track_optimizer(
            optax.adam(self.ent_coef_learning_rate), self.ent_coef_learning_rate
        )
        self.ent_coef_opt_state = self.ent_coef_optimizer.init(self.log_ent_coef)

        self._obs_dtypes = infer_obs_dtypes(self.observation_space, self._sample_initial_obs())
        self._critic_buffer = self._init_critic_buffer()
        self._train_key = next(self.key_seq)
        if self.memory_device is not None:
            # Commit initial carries to memory_device so R00 matches post-step committed outputs
            # instead of triggering an extra XLA recompile on R01/R02 under GPU rollouts.
            (
                self.actor_params,
                self.critic_params,
                self.log_ent_coef,
                self.actor_opt_state,
                self.critic_opt_state,
                self.ent_coef_opt_state,
                self._critic_buffer,
                self._train_key,
            ) = jax.device_put(
                (
                    self.actor_params,
                    self.critic_params,
                    self.log_ent_coef,
                    self.actor_opt_state,
                    self.critic_opt_state,
                    self.ent_coef_opt_state,
                    self._critic_buffer,
                    self._train_key,
                ),
                self.memory_device,
            )
        self._compile_train_step()

    def save_params(self, path):
        self.checkpoint_store.save(
            path,
            PPOPlusCheckpointState(
                actor_params=self.actor_params,
                critic_params=self.critic_params,
                log_ent_coef=self.log_ent_coef if self.auto_entropy else None,
            ),
        )

    def load_params(self, path):
        state = self.checkpoint_store.restore(path)
        if not isinstance(state, PPOPlusCheckpointState):
            raise TypeError("Expected PPOPlusCheckpointState")
        if state.obs_rms_state is not None:
            raise ValueError("PPOPlus does not support checkpoints with obs_rms_state")
        if self.auto_entropy and state.log_ent_coef is None:
            raise ValueError("Checkpoint is missing log_ent_coef for auto_entropy=True")
        if not self.auto_entropy and state.log_ent_coef is not None:
            raise ValueError("Checkpoint contains log_ent_coef but agent has auto_entropy=False")

        self.actor_params = jax.device_put(state.actor_params, self.memory_device)
        self.critic_params = jax.device_put(state.critic_params, self.memory_device)
        if self.auto_entropy:
            log_alpha_np = np.asarray(state.log_ent_coef, dtype=np.float32)
            if log_alpha_np.shape != () or not np.isfinite(log_alpha_np):
                raise ValueError("Checkpoint log_ent_coef must be a finite scalar")
            self.log_ent_coef = jax.device_put(log_alpha_np, self.memory_device)
        self._host_actor_params = None
        self._host_actor_source = None
        with jax.default_device(self.memory_device):
            self.actor_opt_state = jax.jit(self.optimizer.init)(self.actor_params)
            self.critic_opt_state = jax.jit(self.critic_optimizer.init)(self.critic_params)
            self.ent_coef_opt_state = jax.jit(self.ent_coef_optimizer.init)(self.log_ent_coef)
            self._critic_buffer = jax.jit(self._init_critic_buffer)()
            if self.memory_device is not None:
                self._critic_buffer = jax.device_put(self._critic_buffer, self.memory_device)

    def _expected_train_steps(self, total_timesteps: int) -> int:
        if self.env_type == "VectorizedEnv":
            vector_steps = math.ceil(int(total_timesteps) / self.worker_size)
            return max(1, vector_steps // self.batch_size)
        return max(1, int(total_timesteps) // self.batch_size)

    def _expected_critic_updates(self, train_steps: int) -> int:
        if self.critic_updates_per_epoch is not None:
            return max(1, train_steps * self.epoch_num * self.critic_updates_per_epoch)
        cap = self._critic_buffer_capacity
        if self.on_policy_critic:
            return max(1, train_steps * self.epoch_num * max(1, cap // self.critic_batch_size))
        rollout_size = self.batch_size * self.worker_size
        warmup_rollouts = min(train_steps, math.ceil(cap / rollout_size))
        warmup_batches = sum(
            max(1, min((idx + 1) * rollout_size, cap) // self.critic_batch_size)
            for idx in range(warmup_rollouts)
        )
        steady_batches = (train_steps - warmup_rollouts) * max(1, cap // self.critic_batch_size)
        return max(1, (warmup_batches + steady_batches) * self.epoch_num)

    def prepare_run(self, total_timesteps):
        if not self.lr_annealing or self.actor_params is None:
            return

        int32_max = int(np.iinfo(np.int32).max)
        train_steps = self._expected_train_steps(total_timesteps)
        actor_steps = min(int32_max, max(1, train_steps * self._optimizer_updates_per_train_step()))
        critic_steps = min(int32_max, self._expected_critic_updates(train_steps))

        self.optimizer = self._make_optimizer(
            optax.linear_schedule(
                init_value=self.learning_rate,
                end_value=0.0,
                transition_steps=actor_steps,
            )
        )
        self.critic_optimizer = self._make_critic_optimizer(
            optax.linear_schedule(
                init_value=self.critic_learning_rate,
                end_value=0.0,
                transition_steps=critic_steps,
            )
        )
        with jax.default_device(self.memory_device):
            self.actor_opt_state = jax.jit(self.optimizer.init)(self.actor_params)
            self.critic_opt_state = jax.jit(self.critic_optimizer.init)(self.critic_params)
        # Rebind compiled _train_step so the new optimizer schedules are captured.
        self._compile_train_step()

    def _sample_from_params(self, actor_params, obses, key, *, sample_shape=()):
        mu, log_std = self.actor(actor_params, None, obses)
        return sample_squashed_gaussian(
            mu, log_std, key, sample_shape=sample_shape, bound_actions=self.bound_actions
        )

    @jax.jit(static_argnums=0)
    def _sample_actions(self, actor_params, obs, key):
        key, sample_key = jax.random.split(key)
        actions, log_prob, pre_actions = self._sample_from_params(
            actor_params, convert_normalized_obs(obs), sample_key
        )
        step_actions = actions if self.bound_actions else self.conv_action(actions)
        # Store executed env actions in replay while keeping pre_actions in old_policy for exact log_prob.
        stored_actions = actions if self.bound_actions else step_actions
        return stored_actions, step_actions, (log_prob, pre_actions), key

    @jax.jit(static_argnums=0)
    def _eval_actions(self, actor_params, obs):
        mu, _ = self.actor(actor_params, None, convert_normalized_obs(obs))
        if self.bound_actions:
            return jax.nn.tanh(mu)
        return self.conv_action(mu)

    def train_step(self, steps, logger_run=None, log_interval=None):
        diagnostics = self._metrics_due(steps, logger_run, log_interval)
        state = PPOPlusTrainState(
            actor_params=self.actor_params,
            critic_params=self.critic_params,
            log_ent_coef=self.log_ent_coef,
            actor_opt_state=self.actor_opt_state,
            critic_opt_state=self.critic_opt_state,
            ent_coef_opt_state=self.ent_coef_opt_state,
        )
        state, self._critic_buffer, self._train_key, metrics = self._train_step(
            state,
            self._critic_buffer,
            self._train_key,
            diagnostics=diagnostics,
            **jax.device_put(self.buffer.get_buffer(), self.memory_device),
        )
        (
            self.actor_params,
            self.critic_params,
            self.log_ent_coef,
            self.actor_opt_state,
            self.critic_opt_state,
            self.ent_coef_opt_state,
        ) = state
        if diagnostics:
            self._log_train_metrics(metrics, steps, logger_run)
        return metrics["loss/critic_loss"]

    def _current_alpha(self, log_ent_coef):
        if self.auto_entropy:
            return jnp.exp(log_ent_coef)
        return jnp.asarray(self._fixed_ent_coef, dtype=jnp.float32)

    def _critic_targets(
        self, critic_params, actor_params, rewards, nxtobses, terminateds, alpha, key
    ):
        next_actions, next_log_probs, _ = self._sample_from_params(actor_params, nxtobses, key)
        if not self.bound_actions:
            next_actions = self.conv_action(next_actions)
        next_q = self.critic(critic_params, actor_params, None, nxtobses, next_actions)
        masks = 1.0 - terminateds
        target_q = rewards[None, ...] + self.gamma * masks[None, ...] * (
            next_q - alpha * next_log_probs[None, ...]
        )
        target_q = jax.lax.stop_gradient(target_q)
        if self.min_target:
            target_q = jnp.broadcast_to(jnp.min(target_q, axis=0, keepdims=True), target_q.shape)
        return target_q

    def _critic_loss(self, critic_params, actor_params, obses, actions, target_q, diagnostics):
        q = self.critic(critic_params, actor_params, None, obses, actions)
        errors = q - target_q
        per_critic_loss = jnp.mean(jnp.square(errors), axis=(1, 2))
        critic_loss = jnp.mean(per_critic_loss)

        if not diagnostics:
            return critic_loss, {}

        metrics = {
            "loss/critic_targets": jnp.mean(target_q),
            "loss/critic_target_std": jnp.std(target_q),
            "loss/critic_target_min": jnp.min(target_q),
            "loss/critic_target_max": jnp.max(target_q),
            **td_metrics(q, target_q),
        }
        for idx in range(self.num_critics):
            critic_num = idx + 1
            metrics[f"loss/critic{critic_num}_loss"] = per_critic_loss[idx]
            metrics.update(array_metrics(q[idx], f"loss/q{critic_num}"))
            metrics.update(td_metrics(q[idx], target_q[idx], f"loss/td{critic_num}"))
        if self.num_critics == 2:
            metrics["loss/q_disagreement"] = jnp.mean(jnp.abs(q[0] - q[1]))
        return critic_loss, metrics

    def _critic_update_step(
        self,
        critic_params,
        critic_opt_state,
        actor_params,
        alpha,
        critic_buffer: CriticBufferState,
        idx,
        key,
        diagnostics,
    ):
        obses = convert_normalized_obs(jax.tree.map(lambda x: x[idx], critic_buffer.obses))
        nxtobses = convert_normalized_obs(jax.tree.map(lambda x: x[idx], critic_buffer.nxtobses))
        actions = critic_buffer.actions[idx]
        rewards = critic_buffer.rewards[idx]
        terminateds = critic_buffer.terminateds[idx]

        # Compute stop-gradient targets outside value_and_grad to keep the AD tape minimal.
        target_q = self._critic_targets(
            critic_params, actor_params, rewards, nxtobses, terminateds, alpha, key
        )
        (c_loss, batch_metrics), grad = jax.value_and_grad(self._critic_loss, has_aux=True)(
            critic_params, actor_params, obses, actions, target_q, diagnostics
        )
        updates, critic_opt_state = self.critic_optimizer.update(
            grad, critic_opt_state, params=critic_params, diagnostics=diagnostics
        )
        critic_params = optax.apply_updates(critic_params, updates)
        if not diagnostics:
            return critic_params, critic_opt_state, {"loss/critic_loss": c_loss}
        batch_metrics["loss/critic_loss"] = c_loss
        batch_metrics.update(optimizer_metrics(critic_opt_state, "critic"))
        return critic_params, critic_opt_state, batch_metrics

    def _run_critic_epoch(
        self,
        critic_params,
        critic_opt_state,
        actor_params,
        alpha,
        critic_buffer: CriticBufferState,
        key,
        diagnostics,
    ):
        capacity = self._critic_buffer_capacity
        has_data = critic_buffer.size > 0
        safe_size = jnp.maximum(critic_buffer.size, 1)

        _, _, metric_spec = jax.eval_shape(
            lambda cp, co, ap, a, cb, ix, k: self._critic_update_step(
                cp, co, ap, a, cb, ix, k, diagnostics
            ),
            critic_params,
            critic_opt_state,
            actor_params,
            alpha,
            critic_buffer,
            jnp.zeros((self.critic_batch_size,), dtype=jnp.int32),
            key,
        )
        zero_metrics = jax.tree.map(lambda spec: jnp.zeros(spec.shape, spec.dtype), metric_spec)

        if self.critic_updates_per_epoch is not None:

            def fixed_step(carry, _):
                c_params, c_opt_state, step_key = carry
                step_key, idx_key, loss_key = jax.random.split(step_key, 3)
                idx = jax.random.randint(idx_key, (self.critic_batch_size,), 0, safe_size)
                next_params, next_opt_state, metrics = self._critic_update_step(
                    c_params,
                    c_opt_state,
                    actor_params,
                    alpha,
                    critic_buffer,
                    idx,
                    loss_key,
                    diagnostics,
                )
                c_params = jax.tree.map(
                    lambda n, o: jnp.where(has_data, n, o), next_params, c_params
                )
                c_opt_state = jax.tree.map(
                    lambda n, o: jnp.where(has_data, n, o), next_opt_state, c_opt_state
                )
                metrics = jax.tree.map(
                    lambda v, z: jnp.where(has_data, v, z), metrics, zero_metrics
                )
                return (c_params, c_opt_state, step_key), metrics

            (critic_params, critic_opt_state, _), metrics = jax.lax.scan(
                fixed_step,
                (critic_params, critic_opt_state, key),
                None,
                length=self.critic_updates_per_epoch,
                unroll=_LOOP_UNROLL,
            )
            return critic_params, critic_opt_state, jax.tree.map(jnp.mean, metrics)

        # Paper schedule: one full pass over valid replay entries per epoch without
        # recompiling as the buffer fills from its initial rollout to capacity.
        key, perm_key, fallback_key = jax.random.split(key, 3)
        valid = jnp.arange(capacity, dtype=jnp.int32) < critic_buffer.size
        order = jnp.argsort(
            jnp.where(valid, jax.random.uniform(perm_key, (capacity,)), 2.0)
        ).astype(jnp.int32)
        if self.critic_batch_size > capacity:
            order = jnp.pad(order, (0, self.critic_batch_size - capacity))

        use_perm = critic_buffer.size >= self.critic_batch_size
        # Pre-fill the single fallback batch before the loop so the inner loop has no RNG/where.
        fallback = jax.random.randint(fallback_key, (self.critic_batch_size,), 0, safe_size)
        order = jnp.where(use_perm, order, order.at[: self.critic_batch_size].set(fallback))
        num_batches = jnp.where(
            has_data, jnp.maximum(1, critic_buffer.size // self.critic_batch_size), 0
        )

        def single_step(batch_idx, carry):
            c_params, c_opt_state, step_key, metric_sums = carry
            step_key, loss_key = jax.random.split(step_key)
            idx = jax.lax.dynamic_slice_in_dim(
                order, batch_idx * self.critic_batch_size, self.critic_batch_size
            )
            c_params, c_opt_state, step_metrics = self._critic_update_step(
                c_params,
                c_opt_state,
                actor_params,
                alpha,
                critic_buffer,
                idx,
                loss_key,
                diagnostics,
            )
            metric_sums = jax.tree.map(jnp.add, metric_sums, step_metrics)
            return c_params, c_opt_state, step_key, metric_sums

        n_blocks = num_batches // _LOOP_UNROLL
        block_end = n_blocks * _LOOP_UNROLL

        def block_body(block_i, carry):
            base = block_i * _LOOP_UNROLL

            def inner_step(inner_carry, offset):
                return single_step(base + offset, inner_carry), None

            carry, _ = jax.lax.scan(
                inner_step, carry, jnp.arange(_LOOP_UNROLL, dtype=jnp.int32), unroll=_LOOP_UNROLL
            )
            return carry

        carry = (critic_params, critic_opt_state, key, zero_metrics)
        carry = jax.lax.fori_loop(0, n_blocks, block_body, carry)
        carry = jax.lax.fori_loop(block_end, num_batches, single_step, carry)
        critic_params, critic_opt_state, _, metric_sums = carry
        denom = jnp.maximum(num_batches, 1).astype(jnp.float32)
        return (
            critic_params,
            critic_opt_state,
            jax.tree.map(lambda total: total / denom, metric_sums),
        )

    def _soft_value_batch(self, actor_params, critic_params, alpha, obses_flat, key):
        actions, log_probs, _ = self._sample_from_params(
            actor_params, obses_flat, key, sample_shape=(self.num_value_samples,)
        )
        if not self.bound_actions:
            actions = self.conv_action(actions)
        q_samples = jax.vmap(self.critic, in_axes=(None, None, None, None, 0))(
            critic_params, actor_params, None, obses_flat, actions
        )
        q_mean = jnp.mean(q_samples, axis=(0, 1))
        lp_mean = jnp.mean(log_probs, axis=0)
        return jax.lax.stop_gradient(q_mean - alpha * lp_mean)

    def _soft_value(self, actor_params, critic_params, alpha, obses_flat, key):
        num_states = next(iter(obses_flat.values())).shape[0]
        # Chunk large vectorized rollouts (e.g. mjlab 32k-98k states) so vmap over
        # num_value_samples does not materialize multi-GB transient critic activations.
        chunk_size = None
        if num_states > 4096:
            if num_states % 2048 == 0:
                chunk_size = 2048
            elif self.minibatch_size <= 4096 and num_states % self.minibatch_size == 0:
                chunk_size = self.minibatch_size
        if chunk_size is not None:
            num_chunks = num_states // chunk_size
            obses_chunks = jax.tree.map(
                lambda x: x.reshape((num_chunks, chunk_size, *x.shape[1:])), obses_flat
            )
            keys = jax.random.split(key, num_chunks)

            def eval_chunk(_, item):
                chunk_obs, chunk_key = item
                return None, self._soft_value_batch(
                    actor_params, critic_params, alpha, chunk_obs, chunk_key
                )

            _, values = jax.lax.scan(eval_chunk, None, (obses_chunks, keys))
            return values.reshape((num_states, 1))
        if num_states > 4096:
            mu, log_std = self.actor(actor_params, None, obses_flat)
            std = jnp.exp(log_std)
            keys = jax.random.split(key, self.num_value_samples)

            def eval_sample(total, sub_key):
                pre = mu + std * jax.random.normal(sub_key, mu.shape)
                lp = gaussian_log_prob(mu, log_std, pre)
                if self.bound_actions:
                    act = jnp.tanh(pre)
                    lp = tanh_squash_log_prob(lp, pre)
                else:
                    act = self.conv_action(pre)
                q = jnp.mean(
                    self.critic(critic_params, actor_params, None, obses_flat, act), axis=0
                )
                return total + (q - alpha * lp), None

            total, _ = jax.lax.scan(
                eval_sample, jnp.zeros((num_states, 1), dtype=jnp.float32), keys
            )
            return jax.lax.stop_gradient(total / self.num_value_samples)
        return self._soft_value_batch(actor_params, critic_params, alpha, obses_flat, key)

    def _boundary_next_values(
        self,
        actor_params,
        critic_params,
        alpha,
        nxtobses_flat,
        values_wt,
        terminateds_wt,
        truncateds_wt,
        key,
    ):
        """Reuse ``values_wt[:, 1:]`` for continuing steps and evaluate only boundary ``nxtobses``.

        Sharing the same MC estimate for ``next_values[t]`` and ``values[t + 1]`` preserves
        GAE telescoping cancellation (cutting MC variance by ~2x at lambda=0.5 and ~16x at
        lambda=0.95) while evaluating only timeout/rollout-end boundary states in static chunks.
        """
        workers, horizon, _ = values_wt.shape
        total_rollout = workers * horizon
        next_values_wt = jnp.concatenate(
            [values_wt[:, 1:, :], jnp.zeros((workers, 1, 1), dtype=values_wt.dtype)],
            axis=1,
        )
        term_wt = terminateds_wt.reshape(workers, horizon).astype(bool)
        trunc_wt = truncateds_wt.reshape(workers, horizon).astype(bool)
        is_last = jnp.arange(horizon, dtype=jnp.int32)[None, :] == (horizon - 1)
        need_next_flat = ((~term_wt) & (trunc_wt | is_last)).reshape(-1)

        n_need = jnp.sum(need_next_flat, dtype=jnp.int32)
        ranks = jnp.cumsum(need_next_flat, dtype=jnp.int32) - 1
        write_pos = jnp.where(need_next_flat, ranks, total_rollout)
        compact_idx = (
            jnp.zeros((total_rollout,), dtype=jnp.int32)
            .at[write_pos]
            .set(jnp.arange(total_rollout, dtype=jnp.int32), mode="drop")
        )
        chunk_size = min(total_rollout, self.minibatch_size)
        num_chunks = (n_need + chunk_size - 1) // chunk_size
        compact_padded = jnp.pad(compact_idx, (0, chunk_size))
        next_values_flat = next_values_wt.reshape(total_rollout, 1)

        def eval_chunk(chunk_i, carry):
            nv_flat, c_key = carry
            c_key, sub_key = jax.random.split(c_key)
            start = chunk_i * chunk_size
            chunk_idx = jax.lax.dynamic_slice_in_dim(compact_padded, start, chunk_size)
            valid_slot = (start + jnp.arange(chunk_size, dtype=jnp.int32)) < n_need
            chunk_obs = jax.tree.map(lambda x: x[chunk_idx], nxtobses_flat)
            chunk_vals = self._soft_value(actor_params, critic_params, alpha, chunk_obs, sub_key)
            dst_idx = jnp.where(valid_slot, chunk_idx, total_rollout)
            nv_flat = nv_flat.at[dst_idx].set(chunk_vals, mode="drop")
            return nv_flat, c_key

        next_values_flat, _ = jax.lax.fori_loop(0, num_chunks, eval_chunk, (next_values_flat, key))
        return next_values_flat.reshape(workers, horizon, 1)

    def _compute_advantages(
        self,
        actor_params,
        critic_params,
        alpha,
        obses_flat,
        nxtobses_flat,
        actions_flat,
        rewards_wt,
        terminateds_wt,
        truncateds_wt,
        old_log_probs_wt,
        active_flat,
        key,
        diagnostics,
    ):
        workers, horizon = rewards_wt.shape
        if self.lamda > 0.0:
            key1, key2 = jax.random.split(key)
            values_flat = self._soft_value(actor_params, critic_params, alpha, obses_flat, key1)
            values_wt = values_flat.reshape(workers, horizon, 1)
            next_values_wt = self._boundary_next_values(
                actor_params,
                critic_params,
                alpha,
                nxtobses_flat,
                values_wt,
                terminateds_wt,
                truncateds_wt,
                key2,
            )
            soft_rewards_wt = rewards_wt.reshape(workers, horizon, 1) - alpha * old_log_probs_wt
            adv_wt = jax.vmap(get_gaes, in_axes=(0, 0, 0, 0, 0, None, None))(
                soft_rewards_wt,
                terminateds_wt,
                truncateds_wt,
                values_wt,
                next_values_wt,
                self.gamma,
                self.lamda,
            )
            adv_flat = adv_wt.reshape(-1, 1)
            targets_flat = values_flat + adv_flat
        else:
            values_flat = self._soft_value(actor_params, critic_params, alpha, obses_flat, key)
            q_taken = jnp.mean(
                self.critic(critic_params, actor_params, None, obses_flat, actions_flat), axis=0
            )
            targets_flat = q_taken - alpha * old_log_probs_wt.reshape(-1, 1)
            adv_flat = targets_flat - values_flat

        adv_flat = jax.lax.stop_gradient(adv_flat)
        metrics = (
            _masked_rollout_metrics(values_flat, targets_flat, adv_flat, active_flat)
            if diagnostics
            else {}
        )
        if self.gae_normalize and self.gae_normalize_scope == "batch":
            adv_flat = normalize_advantage(adv_flat, mask=active_flat)
        return adv_flat, metrics

    def _actor_loss_continuous(
        self,
        actor_params,
        obses,
        pre_actions,
        old_log_probs,
        advantages,
        active,
        diagnostics,
    ):
        mu, log_std = self.actor(actor_params, None, obses)
        pre_log_prob = gaussian_log_prob(mu, log_std, pre_actions)
        if self.bound_actions:
            new_log_prob = tanh_squash_log_prob(pre_log_prob, pre_actions)
        else:
            new_log_prob = pre_log_prob

        active_mask = active.astype(bool).reshape(-1, 1)
        weights = active_mask.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(weights), 1.0)

        # Zero inactive entries and clamp log_ratio before exp so overflow cannot emit NaN VJP.
        raw_log_ratio = jnp.where(active_mask, new_log_prob - old_log_probs, 0.0)
        safe_log_ratio = jnp.clip(raw_log_ratio, _LOG_RATIO_MIN, _LOG_RATIO_MAX)
        ratio = jnp.exp(safe_log_ratio)
        adv = jax.lax.stop_gradient(advantages)
        surr1 = adv * ratio
        surr2 = adv * jnp.clip(ratio, 1.0 - self.ppo_eps, 1.0 + self.ppo_eps)

        actor_loss = -jnp.sum(weights * jnp.minimum(surr1, surr2)) / denom
        entropy = -jnp.sum(weights * new_log_prob) / denom

        if not diagnostics:
            return actor_loss, (entropy, {})

        approx_kl = jnp.sum(weights * (jnp.expm1(safe_log_ratio) - safe_log_ratio)) / denom
        clip_fraction = (
            jnp.sum(weights * (jnp.abs(ratio - 1.0) > self.ppo_eps).astype(jnp.float32)) / denom
        )
        metrics = {
            "loss/actor_loss": actor_loss,
            "loss/approx_kl": approx_kl,
            "loss/clip_fraction": clip_fraction,
            "loss/entropy": entropy,
            "loss/policy_target_entropy": jnp.asarray(self.target_entropy, dtype=jnp.float32),
            "loss/entropy_gap": entropy - self.target_entropy,
            **_masked_gaussian_metrics(log_std, active),
        }
        return actor_loss, (entropy, metrics)

    def _update_temperature(self, log_ent_coef, ent_coef_opt_state, entropy, diagnostics):
        entropy_sg = jax.lax.stop_gradient(entropy)

        def temp_loss_fn(log_alpha):
            alpha = jnp.exp(log_alpha)
            loss = alpha * (entropy_sg - self.target_entropy)
            # Floor alpha at min_temperature via jnp.where (no host-syncing lax.cond).
            return jnp.where((alpha <= self.min_temperature) & (loss > 0.0), 0.0, loss)

        temp_loss, grad = jax.value_and_grad(temp_loss_fn)(log_ent_coef)
        updates, ent_coef_opt_state = self.ent_coef_optimizer.update(
            grad, ent_coef_opt_state, params=log_ent_coef, diagnostics=diagnostics
        )
        # Clamp prevents Adam momentum coasting below min_temperature, float32 underflow at 0,
        # and unbounded overflow on persistent low-entropy runs.
        log_ent_coef = jnp.clip(
            optax.apply_updates(log_ent_coef, updates), self._min_log_alpha, _MAX_LOG_ALPHA
        )
        metrics = (
            {
                "loss/ent_coef_loss": temp_loss,
                **optimizer_metrics(ent_coef_opt_state, "ent_coef"),
            }
            if diagnostics
            else {}
        )
        return log_ent_coef, ent_coef_opt_state, metrics

    def _train_step_impl(
        self,
        state: PPOPlusTrainState,
        critic_buffer: CriticBufferState,
        key,
        obses,
        actions,
        rewards,
        nxtobses,
        terminateds,
        truncateds,
        old_policy,
        active=None,
        *,
        diagnostics,
    ):
        if active is None:
            active = jnp.ones_like(terminateds, dtype=bool)
        old_log_probs_wt, pre_actions_wt = old_policy

        critic_buffer = append_critic_buffer(
            critic_buffer,
            obses,
            actions,
            rewards,
            nxtobses,
            terminateds,
            active,
            reset_before_append=self.on_policy_critic,
        )

        # Zero-copy worker-major flatten (avoids W-way concatenate op from jnp.vstack).
        obses_flat = convert_normalized_obs(
            {k: v.reshape((-1, *v.shape[2:])) for k, v in obses.items()}
        )
        nxtobses_flat = convert_normalized_obs(
            {k: v.reshape((-1, *v.shape[2:])) for k, v in nxtobses.items()}
        )
        actions_flat = actions.reshape((-1, *actions.shape[2:]))
        pre_actions_flat = pre_actions_wt.reshape((-1, *pre_actions_wt.shape[2:]))
        old_log_probs_flat = old_log_probs_wt.reshape((-1, 1))
        active_flat = active.reshape(-1)
        total_rollout = actions_flat.shape[0]

        def epoch_body(carry, _):
            ep_state, ep_key = carry
            ep_key, critic_key, adv_key, perm_key = jax.random.split(ep_key, 4)

            alpha = self._current_alpha(ep_state.log_ent_coef)
            c_params, c_opt, critic_epoch_metrics = self._run_critic_epoch(
                ep_state.critic_params,
                ep_state.critic_opt_state,
                ep_state.actor_params,
                alpha,
                critic_buffer,
                critic_key,
                diagnostics,
            )

            adv_flat, value_metrics = self._compute_advantages(
                ep_state.actor_params,
                c_params,
                alpha,
                obses_flat,
                nxtobses_flat,
                actions_flat,
                rewards,
                terminateds,
                truncateds,
                old_log_probs_wt,
                active_flat,
                adv_key,
                diagnostics,
            )

            batch_idxes = jax.random.permutation(
                perm_key, jnp.arange(total_rollout, dtype=jnp.int32)
            ).reshape(-1, self.minibatch_size)
            obses_mb = {k: v[batch_idxes] for k, v in obses_flat.items()}
            pre_actions_mb = pre_actions_flat[batch_idxes]
            old_log_probs_mb = old_log_probs_flat[batch_idxes]
            adv_mb = adv_flat[batch_idxes]
            active_mb = active_flat[batch_idxes]

            def actor_minibatch(actor_carry, batch):
                mb_a_params, mb_l_alpha, mb_a_opt, mb_t_opt = actor_carry
                obs_b, pre_act_b, old_lp_b, adv_b, act_b = batch
                has_active = jnp.any(act_b)
                if self.gae_normalize and self.gae_normalize_scope == "minibatch":
                    adv_b = normalize_advantage(adv_b, mask=act_b)
                (_, (entropy, mb_metrics)), actor_grad = jax.value_and_grad(
                    self._actor_loss_continuous, has_aux=True
                )(mb_a_params, obs_b, pre_act_b, old_lp_b, adv_b, act_b, diagnostics)
                actor_updates, next_a_opt = self.optimizer.update(
                    actor_grad, mb_a_opt, params=mb_a_params, diagnostics=diagnostics
                )
                next_a_params = optax.apply_updates(mb_a_params, actor_updates)
                mb_a_params = jax.tree.map(
                    lambda n, o: jnp.where(has_active, n, o), next_a_params, mb_a_params
                )
                mb_a_opt = jax.tree.map(
                    lambda n, o: jnp.where(has_active, n, o), next_a_opt, mb_a_opt
                )

                if self.auto_entropy:
                    next_l_alpha, next_t_opt, temp_metrics = self._update_temperature(
                        mb_l_alpha, mb_t_opt, entropy, diagnostics
                    )
                    mb_l_alpha = jnp.where(has_active, next_l_alpha, mb_l_alpha)
                    mb_t_opt = jax.tree.map(
                        lambda n, o: jnp.where(has_active, n, o), next_t_opt, mb_t_opt
                    )
                    if diagnostics:
                        mb_metrics.update(temp_metrics)
                if diagnostics:
                    mb_metrics["loss/ent_coef"] = self._current_alpha(mb_l_alpha)
                    mb_metrics.update(optimizer_metrics(mb_a_opt, "actor"))
                return (mb_a_params, mb_l_alpha, mb_a_opt, mb_t_opt), (
                    has_active.astype(jnp.float32),
                    mb_metrics,
                )

            (a_params, l_alpha, a_opt, t_opt), (mb_weights, actor_mb_metrics) = jax.lax.scan(
                actor_minibatch,
                (
                    ep_state.actor_params,
                    ep_state.log_ent_coef,
                    ep_state.actor_opt_state,
                    ep_state.ent_coef_opt_state,
                ),
                (obses_mb, pre_actions_mb, old_log_probs_mb, adv_mb, active_mb),
                unroll=_LOOP_UNROLL,
            )

            next_state = PPOPlusTrainState(
                actor_params=a_params,
                critic_params=c_params,
                log_ent_coef=l_alpha,
                actor_opt_state=a_opt,
                critic_opt_state=c_opt,
                ent_coef_opt_state=t_opt,
            )
            epoch_metrics = dict(critic_epoch_metrics)
            if diagnostics:
                epoch_metrics.update(value_metrics)
                mb_count = jnp.maximum(jnp.sum(mb_weights), 1.0)
                epoch_metrics.update(
                    jax.tree.map(
                        lambda vals: jnp.sum(jnp.where(mb_weights > 0, vals * mb_weights, 0.0))
                        / mb_count,
                        actor_mb_metrics,
                    )
                )
            return (next_state, ep_key), epoch_metrics

        (state, key), all_epoch_metrics = jax.lax.scan(
            epoch_body,
            (state, key),
            None,
            length=self.epoch_num,
            unroll=1,
        )
        metrics = jax.tree.map(jnp.mean, all_epoch_metrics)
        return state, critic_buffer, key, metrics
