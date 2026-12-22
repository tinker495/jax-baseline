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
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from jax_baselines.A2C.base_class import Actor_Critic_Policy_Gradient_Family
from jax_baselines.core.bulk_training import SCAN_UNROLL
from jax_baselines.core.normalization import RunningMeanStd
from jax_baselines.math.jax_utils import convert_normalized_obs
from jax_baselines.math.metrics import (
    array_metrics,
    gaussian_metrics,
    rollout_metrics,
    td_metrics,
)
from jax_baselines.math.policy_math import gaussian_log_prob, tanh_squash_log_prob
from jax_baselines.math.returns import (
    get_gaes,
    validate_advantage_normalize_scope,
)
from jax_baselines.optim import (
    OptimizerFactory,
    optimizer_metrics,
    track_optimizer,
)


def parse_ent_coef(ent_coef: str | float | int) -> tuple[bool, float]:
    """Parse ``ent_coef`` into ``(auto_entropy, initial_or_fixed_value)``."""
    if isinstance(ent_coef, str):
        if ent_coef == "auto":
            return True, 1.0
        if ent_coef.startswith("auto_"):
            suffix = ent_coef[len("auto_") :]
            try:
                value = float(suffix)
            except ValueError as exc:
                raise ValueError(f"Invalid value for ent_coef: {ent_coef!r}") from exc
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("Initial auto ent_coef must be finite and positive")
            return True, value
        try:
            value = float(ent_coef)
        except ValueError as exc:
            raise ValueError(f"Invalid value for ent_coef: {ent_coef!r}") from exc
    elif isinstance(ent_coef, (int, float)) and not isinstance(ent_coef, bool):
        value = float(ent_coef)
    else:
        raise ValueError(f"Invalid value for ent_coef: {ent_coef!r}")

    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Fixed ent_coef must be finite and nonnegative")
    return False, value


@struct.dataclass
class PPOPlusCheckpointState:
    """Actor, Q-critic ensemble, adaptive temperature, and observation stats."""

    actor_params: Any
    critic_params: Any
    log_ent_coef: Any | None = None
    obs_rms_state: dict | None = None


class CriticBufferState(NamedTuple):
    """Fixed-capacity device-resident circular replay buffer for the Q-critic."""

    obses: dict[str, jax.Array]
    actions: jax.Array
    rewards: jax.Array
    nxtobses: dict[str, jax.Array]
    terminateds: jax.Array
    cursor: jax.Array
    size: jax.Array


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
        **kwargs,
    ):
        if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be finite and in [0, 1]")
        if not math.isfinite(lamda) or not 0.0 <= lamda <= 1.0:
            raise ValueError("lamda must be finite and in [0, 1]")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        critic_lr = learning_rate if critic_learning_rate is None else critic_learning_rate
        if not math.isfinite(critic_lr) or critic_lr <= 0.0:
            raise ValueError("critic_learning_rate must be finite and positive")
        temp_lr = learning_rate if ent_coef_learning_rate is None else ent_coef_learning_rate
        if not math.isfinite(temp_lr) or temp_lr <= 0.0:
            raise ValueError("ent_coef_learning_rate must be finite and positive")
        if minibatch_size < 1:
            raise ValueError("minibatch_size must be positive")
        c_batch_size = minibatch_size if critic_batch_size is None else critic_batch_size
        if c_batch_size < 1:
            raise ValueError("critic_batch_size must be positive")
        if epoch_num < 1:
            raise ValueError("epoch_num must be positive")
        if not math.isfinite(ppo_eps) or ppo_eps <= 0.0:
            raise ValueError("ppo_eps must be finite and positive")
        if buffer_size < 1:
            raise ValueError("buffer_size must be positive")
        if critic_updates_per_epoch is not None and critic_updates_per_epoch < 1:
            raise ValueError("critic_updates_per_epoch must be positive when set")
        if not math.isfinite(target_entropy_scale) or target_entropy_scale < 0.0:
            raise ValueError("target_entropy_scale must be finite and nonnegative")
        if not math.isfinite(min_temperature) or min_temperature < 0.0:
            raise ValueError("min_temperature must be finite and nonnegative")
        if num_critics < 1:
            raise ValueError("num_critics must be positive")
        if num_value_samples < 1:
            raise ValueError("num_value_samples must be positive")

        self.auto_entropy, ent_coef_value = parse_ent_coef(ent_coef)
        self._ent_coef = ent_coef
        self._init_ent_coef_value = ent_coef_value
        self._fixed_ent_coef = None if self.auto_entropy else ent_coef_value

        self.lamda = float(lamda)
        self.critic_learning_rate = float(critic_lr)
        self.ent_coef_learning_rate = float(temp_lr)
        self.minibatch_size = int(minibatch_size)
        self.critic_batch_size = int(c_batch_size)
        self.epoch_num = int(epoch_num)
        self.ppo_eps = float(ppo_eps)
        self.buffer_size = int(buffer_size)
        self.critic_updates_per_epoch = (
            None if critic_updates_per_epoch is None else int(critic_updates_per_epoch)
        )
        self.target_entropy_scale = float(target_entropy_scale)
        self.min_temperature = float(min_temperature)
        self.bound_actions = bool(bound_actions)
        self.num_critics = int(num_critics)
        self.min_target = bool(min_target)
        self.use_layer_norm = bool(use_layer_norm)
        self.num_value_samples = int(num_value_samples)
        self.on_policy_critic = bool(on_policy_critic)
        self.gae_normalize = bool(gae_normalize)
        self.gae_normalize_scope = validate_advantage_normalize_scope(gae_normalize_scope)
        self.critic_optimizer_factory = critic_optimizer_factory

        model_options = {} if policy_kwargs is None else dict(policy_kwargs)
        if "use_layer_norm" in model_options and model_options["use_layer_norm"] != use_layer_norm:
            raise ValueError("policy_kwargs['use_layer_norm'] conflicts with use_layer_norm")
        if "num_critics" in model_options and model_options["num_critics"] != num_critics:
            raise ValueError("policy_kwargs['num_critics'] conflicts with num_critics")
        model_options["use_layer_norm"] = self.use_layer_norm
        model_options["num_critics"] = self.num_critics

        # PPO+ integrates entropy via the soft Q/V objective rather than additive
        # advantage shaping; disable the base A2C shaping parameters.
        kwargs.pop("use_entropy_adv_shaping", None)
        kwargs.pop("entropy_adv_shaping_kappa", None)
        super().__init__(
            env_builder,
            model_builder_maker,
            gamma=gamma,
            learning_rate=learning_rate,
            batch_size=batch_size,
            ent_coef=0.0,
            use_entropy_adv_shaping=False,
            policy_kwargs=model_options,
            **kwargs,
        )

        self.batch_size = int(
            np.ceil(batch_size * self.worker_size / self.minibatch_size)
            * self.minibatch_size
            / self.worker_size
        )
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

    def _init_critic_buffer(self) -> CriticBufferState:
        def _empty_obs():
            return {
                key: jnp.zeros(
                    (self.buffer_size, *shape),
                    dtype=jnp.uint8 if len(shape) >= 3 else jnp.float32,
                )
                for key, shape in self.observation_space.items()
            }

        return CriticBufferState(
            obses=_empty_obs(),
            actions=jnp.zeros((self.buffer_size, *self.action_size), dtype=jnp.float32),
            rewards=jnp.zeros((self.buffer_size, 1), dtype=jnp.float32),
            nxtobses=_empty_obs(),
            terminateds=jnp.zeros((self.buffer_size, 1), dtype=jnp.float32),
            cursor=jnp.zeros((), dtype=jnp.int32),
            size=jnp.zeros((), dtype=jnp.int32),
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

        init_log_alpha = np.log(self._init_ent_coef_value) if self.auto_entropy else 0.0
        self.log_ent_coef = jnp.asarray(init_log_alpha, dtype=jnp.float32)
        self.ent_coef_optimizer = track_optimizer(
            optax.adam(self.ent_coef_learning_rate), self.ent_coef_learning_rate
        )
        self.ent_coef_opt_state = self.ent_coef_optimizer.init(self.log_ent_coef)

        self._critic_buffer = self._init_critic_buffer()
        self._train_key = next(self.key_seq)
        # Donate critic_buffer (arg 6) so circular updates mutate the replay buffer in place.
        self._train_step = jax.jit(
            self._train_step, static_argnames=("diagnostics",), donate_argnums=(6,)
        )

    def save_params(self, path):
        self.checkpoint_store.save(
            path,
            PPOPlusCheckpointState(
                actor_params=self.actor_params,
                critic_params=self.critic_params,
                log_ent_coef=self.log_ent_coef if self.auto_entropy else None,
                obs_rms_state=self.obs_rms.to_state() if self.obs_rms is not None else None,
            ),
        )

    def load_params(self, path):
        state = self.checkpoint_store.restore(path)
        if not isinstance(state, PPOPlusCheckpointState):
            raise TypeError("Expected PPOPlusCheckpointState")
        with jax.default_device(self.memory_device):
            obs_rms = (
                RunningMeanStd.from_state(state.obs_rms_state)
                if state.obs_rms_state is not None
                else None
            )
        if obs_rms is not None and (
            obs_rms.means.keys() != self.observation_space.keys()
            or any(
                obs_rms.means[key].shape != tuple(shape)
                for key, shape in self.observation_space.items()
            )
        ):
            raise ValueError("Checkpoint observation statistics do not match the environment")
        self.actor_params = jax.device_put(state.actor_params, self.memory_device)
        self.critic_params = jax.device_put(state.critic_params, self.memory_device)
        if self.auto_entropy and state.log_ent_coef is not None:
            self.log_ent_coef = jax.device_put(
                jnp.asarray(state.log_ent_coef, dtype=jnp.float32), self.memory_device
            )
        self.obs_rms = obs_rms
        self.obs_rms_norm = obs_rms is not None

    def prepare_run(self, total_timesteps):
        if not self.lr_annealing or self.actor_params is None:
            return

        actor_schedule = optax.linear_schedule(
            init_value=self.learning_rate,
            end_value=0.0,
            transition_steps=self._lr_annealing_transition_steps(total_timesteps),
        )
        rollout_size = max(1, int(self.batch_size) * int(self.worker_size))
        train_steps = max(1, int(total_timesteps) // rollout_size)
        critic_steps_per_epoch = (
            self.critic_updates_per_epoch
            if self.critic_updates_per_epoch is not None
            else max(1, self.buffer_size // self.critic_batch_size)
        )
        critic_schedule = optax.linear_schedule(
            init_value=self.critic_learning_rate,
            end_value=0.0,
            transition_steps=max(1, train_steps * self.epoch_num * critic_steps_per_epoch),
        )
        self.optimizer = self._make_optimizer(actor_schedule)
        self.critic_optimizer = self._make_critic_optimizer(critic_schedule)
        with jax.default_device(self.memory_device):
            self.actor_opt_state = jax.jit(self.optimizer.init)(self.actor_params)
            self.critic_opt_state = jax.jit(self.critic_optimizer.init)(self.critic_params)

    def _sample_from_params(self, actor_params, obses, key):
        mu, log_std = self.actor(actor_params, None, obses)
        std = jnp.exp(log_std)
        noise = jax.random.normal(key, mu.shape, dtype=mu.dtype)
        pre_actions = mu + std * noise
        pre_log_prob = -0.5 * jnp.sum(
            jnp.square(noise) + 2.0 * log_std + jnp.log(2.0 * np.pi),
            axis=-1,
            keepdims=True,
        )
        if self.bound_actions:
            actions = jax.nn.tanh(pre_actions)
            log_prob = tanh_squash_log_prob(pre_log_prob, pre_actions)
        else:
            actions = pre_actions
            log_prob = pre_log_prob
        return actions, log_prob, pre_actions

    @jax.jit(static_argnums=0)
    def _sample_actions(self, actor_params, obs, key):
        key, sample_key = jax.random.split(key)
        actions, log_prob, pre_actions = self._sample_from_params(
            actor_params, convert_normalized_obs(obs), sample_key
        )
        step_actions = actions if self.bound_actions else self.conv_action(actions)
        return actions, step_actions, (log_prob, pre_actions), key

    @jax.jit(static_argnums=0)
    def _eval_actions(self, actor_params, obs):
        mu, _ = self.actor(actor_params, None, convert_normalized_obs(obs))
        if self.bound_actions:
            return jax.nn.tanh(mu)
        return self.conv_action(mu)

    def train_step(self, steps, logger_run=None, log_interval=None):
        diagnostics = self._metrics_due(steps, logger_run, log_interval)
        (
            self.actor_params,
            self.critic_params,
            self.log_ent_coef,
            self.actor_opt_state,
            self.critic_opt_state,
            self.ent_coef_opt_state,
            self._critic_buffer,
            self._train_key,
            metrics,
        ) = self._train_step(
            self.actor_params,
            self.critic_params,
            self.log_ent_coef,
            self.actor_opt_state,
            self.critic_opt_state,
            self.ent_coef_opt_state,
            self._critic_buffer,
            self._train_key,
            diagnostics=diagnostics,
            **jax.device_put(self.buffer.get_buffer(), self.memory_device),
        )
        if diagnostics:
            self._log_train_metrics(metrics, steps, logger_run)
        return metrics["loss/critic_loss"]

    def _current_alpha(self, log_ent_coef):
        if self.auto_entropy:
            return jnp.exp(log_ent_coef)
        return jnp.asarray(self._fixed_ent_coef, dtype=jnp.float32)

    def _append_critic_buffer(
        self,
        buf: CriticBufferState,
        obses,
        actions,
        rewards,
        nxtobses,
        terminateds,
        active,
    ) -> CriticBufferState:
        capacity = self.buffer_size
        cursor = jnp.zeros((), dtype=jnp.int32) if self.on_policy_critic else buf.cursor
        size = jnp.zeros((), dtype=jnp.int32) if self.on_policy_critic else buf.size

        active = active.reshape(-1).astype(bool)
        ranks = jnp.cumsum(active, dtype=jnp.int32) - 1
        count = jnp.sum(active, dtype=jnp.int32)
        keep = active & (ranks >= count - capacity)
        write_offset = ranks - jnp.maximum(count - capacity, 0)
        indexes = jnp.where(keep, (cursor + write_offset) % capacity, capacity)

        new_obses = jax.tree.map(
            lambda dst, src: dst.at[indexes].set(
                src.reshape((-1, *dst.shape[1:])).astype(dst.dtype), mode="drop"
            ),
            buf.obses,
            obses,
        )
        new_nxtobses = jax.tree.map(
            lambda dst, src: dst.at[indexes].set(
                src.reshape((-1, *dst.shape[1:])).astype(dst.dtype), mode="drop"
            ),
            buf.nxtobses,
            nxtobses,
        )
        new_actions = buf.actions.at[indexes].set(
            actions.reshape((-1, *buf.actions.shape[1:])).astype(buf.actions.dtype), mode="drop"
        )
        new_rewards = buf.rewards.at[indexes].set(
            rewards.reshape((-1, 1)).astype(buf.rewards.dtype), mode="drop"
        )
        new_terminateds = buf.terminateds.at[indexes].set(
            terminateds.reshape((-1, 1)).astype(buf.terminateds.dtype), mode="drop"
        )
        written = jnp.minimum(count, capacity)
        return CriticBufferState(
            obses=new_obses,
            actions=new_actions,
            rewards=new_rewards,
            nxtobses=new_nxtobses,
            terminateds=new_terminateds,
            cursor=(cursor + written) % capacity,
            size=jnp.minimum(size + written, capacity),
        )

    def _critic_loss(
        self,
        critic_params,
        actor_params,
        obses,
        actions,
        rewards,
        nxtobses,
        terminateds,
        alpha,
        key,
        diagnostics,
    ):
        next_actions, next_log_probs, _ = self._sample_from_params(actor_params, nxtobses, key)
        next_q = self.critic(critic_params, actor_params, None, nxtobses, next_actions)
        masks = 1.0 - terminateds
        target_q = rewards[None, ...] + self.gamma * masks[None, ...] * (
            next_q - alpha * next_log_probs[None, ...]
        )
        target_q = jax.lax.stop_gradient(target_q)
        if self.min_target:
            target_q = jnp.broadcast_to(jnp.min(target_q, axis=0, keepdims=True), target_q.shape)

        q = self.critic(critic_params, actor_params, None, obses, actions)
        errors = q - target_q
        per_critic_loss = jnp.mean(jnp.square(errors), axis=(1, 2))
        critic_loss = jnp.mean(per_critic_loss)

        if not diagnostics:
            return critic_loss, {}

        metrics = {
            "loss/targets": jnp.mean(target_q),
            "loss/target_std": jnp.std(target_q),
            "loss/target_min": jnp.min(target_q),
            "loss/target_max": jnp.max(target_q),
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

    def _zero_critic_metrics(self, critic_opt_state, diagnostics):
        zero = jnp.zeros((), dtype=jnp.float32)
        if not diagnostics:
            return {"loss/critic_loss": zero}
        metrics = {
            "loss/critic_loss": zero,
            "loss/targets": zero,
            "loss/target_std": zero,
            "loss/target_min": zero,
            "loss/target_max": zero,
            "loss/td_signed_mean": zero,
            "loss/td_abs_mean": zero,
            "loss/td_abs_p95": zero,
        }
        for idx in range(1, self.num_critics + 1):
            metrics[f"loss/critic{idx}_loss"] = zero
            for suffix in ("mean", "std", "min", "max"):
                metrics[f"loss/q{idx}_{suffix}"] = zero
            for suffix in ("signed_mean", "abs_mean", "abs_p95"):
                metrics[f"loss/td{idx}_{suffix}"] = zero
        if self.num_critics == 2:
            metrics["loss/q_disagreement"] = zero
        for name in optimizer_metrics(critic_opt_state, "critic"):
            metrics[name] = zero
        return metrics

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

        (c_loss, batch_metrics), grad = jax.value_and_grad(self._critic_loss, has_aux=True)(
            critic_params,
            actor_params,
            obses,
            actions,
            rewards,
            nxtobses,
            terminateds,
            alpha,
            key,
            diagnostics,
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
        safe_size = jnp.maximum(critic_buffer.size, 1)

        if self.critic_updates_per_epoch is not None:

            def fixed_step(carry, _):
                c_params, c_opt_state, step_key = carry
                step_key, idx_key, loss_key = jax.random.split(step_key, 3)
                idx = jax.random.randint(idx_key, (self.critic_batch_size,), 0, safe_size)
                c_params, c_opt_state, metrics = self._critic_update_step(
                    c_params,
                    c_opt_state,
                    actor_params,
                    alpha,
                    critic_buffer,
                    idx,
                    loss_key,
                    diagnostics,
                )
                return (c_params, c_opt_state, step_key), metrics

            (critic_params, critic_opt_state, _), metrics = jax.lax.scan(
                fixed_step,
                (critic_params, critic_opt_state, key),
                None,
                length=self.critic_updates_per_epoch,
                unroll=SCAN_UNROLL,
            )
            return critic_params, critic_opt_state, jax.tree.map(jnp.mean, metrics)

        # Paper schedule: one full pass over the replay buffer per epoch without
        # recompiling as the buffer fills from its initial rollout to capacity.
        key, perm_key = jax.random.split(key)
        valid = jnp.arange(self.buffer_size, dtype=jnp.int32) < critic_buffer.size
        order = jnp.argsort(
            jnp.where(valid, jax.random.uniform(perm_key, (self.buffer_size,)), 2.0)
        ).astype(jnp.int32)
        if self.critic_batch_size > self.buffer_size:
            order = jnp.pad(order, (0, self.critic_batch_size - self.buffer_size))

        num_batches = jnp.maximum(1, critic_buffer.size // self.critic_batch_size)
        use_perm = critic_buffer.size >= self.critic_batch_size

        def single_step(batch_idx, carry):
            c_params, c_opt_state, step_key, metric_sums = carry
            step_key, idx_key, loss_key = jax.random.split(step_key, 3)
            perm_idx = jax.lax.dynamic_slice_in_dim(
                order, batch_idx * self.critic_batch_size, self.critic_batch_size
            )
            rand_idx = jax.random.randint(idx_key, (self.critic_batch_size,), 0, safe_size)
            idx = jnp.where(use_perm, perm_idx, rand_idx)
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

        n_blocks = num_batches // SCAN_UNROLL
        block_end = n_blocks * SCAN_UNROLL

        def block_body(block_i, carry):
            base = block_i * SCAN_UNROLL

            def inner_step(inner_carry, offset):
                return single_step(base + offset, inner_carry), None

            carry, _ = jax.lax.scan(
                inner_step, carry, jnp.arange(SCAN_UNROLL, dtype=jnp.int32), unroll=SCAN_UNROLL
            )
            return carry

        zero_metrics = self._zero_critic_metrics(critic_opt_state, diagnostics)
        carry = (critic_params, critic_opt_state, key, zero_metrics)
        carry = jax.lax.fori_loop(0, n_blocks, block_body, carry)
        carry = jax.lax.fori_loop(block_end, num_batches, single_step, carry)
        critic_params, critic_opt_state, _, metric_sums = carry
        denom = num_batches.astype(jnp.float32)
        return (
            critic_params,
            critic_opt_state,
            jax.tree.map(lambda total: total / denom, metric_sums),
        )

    def _soft_value(self, actor_params, critic_params, alpha, obses_flat, key):
        mu, log_std = self.actor(actor_params, None, obses_flat)
        std = jnp.exp(log_std)
        noise = jax.random.normal(key, (self.num_value_samples, *mu.shape), dtype=mu.dtype)
        pre_actions = mu[None, :, :] + std[None, :, :] * noise
        pre_log_probs = -0.5 * jnp.sum(
            jnp.square(noise) + 2.0 * log_std[None, :, :] + jnp.log(2.0 * np.pi),
            axis=-1,
            keepdims=True,
        )
        if self.bound_actions:
            actions = jax.nn.tanh(pre_actions)
            log_probs = tanh_squash_log_prob(pre_log_probs, pre_actions)
        else:
            actions = pre_actions
            log_probs = pre_log_probs

        q_samples = jax.vmap(self.critic, in_axes=(None, None, None, None, 0))(
            critic_params, actor_params, None, obses_flat, actions
        )
        q_mean = jnp.mean(q_samples, axis=(0, 1))
        lp_mean = jnp.mean(log_probs, axis=0)
        return jax.lax.stop_gradient(q_mean - alpha * lp_mean)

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
            next_values_flat = self._soft_value(
                actor_params, critic_params, alpha, nxtobses_flat, key2
            )
            values_wt = values_flat.reshape(workers, horizon, 1)
            next_values_wt = next_values_flat.reshape(workers, horizon, 1)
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
        metrics = rollout_metrics(values_flat, targets_flat, adv_flat) if diagnostics else {}
        if self.gae_normalize and self.gae_normalize_scope == "batch":
            adv_flat = self._normalize_masked_advantage(adv_flat, active_flat)
        return adv_flat, metrics

    @staticmethod
    def _normalize_masked_advantage(adv, active):
        weights = active.astype(jnp.float32).reshape(adv.shape)
        count = jnp.maximum(jnp.sum(weights), 1.0)
        mean = jnp.sum(weights * adv) / count
        var = jnp.sum(weights * jnp.square(adv - mean)) / count
        return (adv - mean) / (jnp.sqrt(var) + 1e-6)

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

        log_ratio = new_log_prob - old_log_probs
        ratio = jnp.exp(log_ratio)
        adv = jax.lax.stop_gradient(advantages)
        surr1 = adv * ratio
        surr2 = adv * jnp.clip(ratio, 1.0 - self.ppo_eps, 1.0 + self.ppo_eps)

        weights = active.astype(jnp.float32).reshape(-1, 1)
        denom = jnp.maximum(jnp.sum(weights), 1.0)
        actor_loss = -jnp.sum(weights * jnp.minimum(surr1, surr2)) / denom
        entropy = -jnp.sum(weights * new_log_prob) / denom

        if not diagnostics:
            return actor_loss, (entropy, {})

        approx_kl = jnp.sum(weights * (jnp.expm1(log_ratio) - log_ratio)) / denom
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
            **gaussian_metrics(log_std),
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
        log_ent_coef = optax.apply_updates(log_ent_coef, updates)
        metrics = (
            {
                "loss/ent_coef_loss": temp_loss,
                **optimizer_metrics(ent_coef_opt_state, "ent_coef"),
            }
            if diagnostics
            else {}
        )
        return log_ent_coef, ent_coef_opt_state, metrics

    def _train_step(
        self,
        actor_params,
        critic_params,
        log_ent_coef,
        actor_opt_state,
        critic_opt_state,
        ent_coef_opt_state,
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

        # Append active transitions from the newly collected rollout to the off-policy
        # device replay buffer before starting the interleaved critic/actor epochs.
        critic_buffer = self._append_critic_buffer(
            critic_buffer, obses, actions, rewards, nxtobses, terminateds, active
        )

        obses_flat = convert_normalized_obs({k: jnp.vstack(v) for k, v in obses.items()})
        nxtobses_flat = convert_normalized_obs({k: jnp.vstack(v) for k, v in nxtobses.items()})
        actions_flat = jnp.vstack(actions)
        pre_actions_flat = jnp.vstack(pre_actions_wt)
        old_log_probs_flat = jnp.vstack(old_log_probs_wt)
        active_flat = active.reshape(-1)
        total_rollout = actions_flat.shape[0]

        def epoch_body(carry, _):
            (
                a_params,
                c_params,
                l_alpha,
                a_opt,
                c_opt,
                t_opt,
                ep_key,
            ) = carry
            ep_key, critic_key, adv_key, perm_key = jax.random.split(ep_key, 4)

            alpha = self._current_alpha(l_alpha)
            c_params, c_opt, critic_epoch_metrics = self._run_critic_epoch(
                c_params, c_opt, a_params, alpha, critic_buffer, critic_key, diagnostics
            )

            adv_flat, value_metrics = self._compute_advantages(
                a_params,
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
                if self.gae_normalize and self.gae_normalize_scope == "minibatch":
                    adv_b = self._normalize_masked_advantage(adv_b, act_b)
                (_, (entropy, mb_metrics)), actor_grad = jax.value_and_grad(
                    self._actor_loss, has_aux=True
                )(mb_a_params, obs_b, pre_act_b, old_lp_b, adv_b, act_b, diagnostics)
                actor_updates, mb_a_opt = self.optimizer.update(
                    actor_grad, mb_a_opt, params=mb_a_params, diagnostics=diagnostics
                )
                mb_a_params = optax.apply_updates(mb_a_params, actor_updates)

                if self.auto_entropy:
                    mb_l_alpha, mb_t_opt, temp_metrics = self._update_temperature(
                        mb_l_alpha, mb_t_opt, entropy, diagnostics
                    )
                    if diagnostics:
                        mb_metrics.update(temp_metrics)
                if diagnostics:
                    mb_metrics["loss/ent_coef"] = self._current_alpha(mb_l_alpha)
                    mb_metrics.update(optimizer_metrics(mb_a_opt, "actor"))
                return (mb_a_params, mb_l_alpha, mb_a_opt, mb_t_opt), mb_metrics

            (a_params, l_alpha, a_opt, t_opt), actor_mb_metrics = jax.lax.scan(
                actor_minibatch,
                (a_params, l_alpha, a_opt, t_opt),
                (obses_mb, pre_actions_mb, old_log_probs_mb, adv_mb, active_mb),
                unroll=SCAN_UNROLL,
            )

            epoch_metrics = dict(critic_epoch_metrics)
            if diagnostics:
                epoch_metrics.update(value_metrics)
                epoch_metrics.update(jax.tree.map(jnp.mean, actor_mb_metrics))
            return (a_params, c_params, l_alpha, a_opt, c_opt, t_opt, ep_key), epoch_metrics

        carry, all_epoch_metrics = jax.lax.scan(
            epoch_body,
            (
                actor_params,
                critic_params,
                log_ent_coef,
                actor_opt_state,
                critic_opt_state,
                ent_coef_opt_state,
                key,
            ),
            None,
            length=self.epoch_num,
            unroll=1,
        )
        (
            actor_params,
            critic_params,
            log_ent_coef,
            actor_opt_state,
            critic_opt_state,
            ent_coef_opt_state,
            key,
        ) = carry
        metrics = jax.tree.map(jnp.mean, all_epoch_metrics)
        return (
            actor_params,
            critic_params,
            log_ent_coef,
            actor_opt_state,
            critic_opt_state,
            ent_coef_opt_state,
            critic_buffer,
            key,
            metrics,
        )
