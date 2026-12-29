import math

import jax
import jax.numpy as jnp
import optax

from jaxbl.A2C.base_class import Actor_Critic_Policy_Gradient_Family
from jaxbl.core.epoch_buffer import decode_transition_flags
from jaxbl.core.timeseries import clear_invalid_rows, rollout_minibatches
from jaxbl.core.update_schedule import SCAN_UNROLL
from jaxbl.math.metrics import rollout_metrics
from jaxbl.math.param_updates import add_shared_critic_grad, select_update
from jaxbl.math.returns import (
    get_gaes,
    masked_mean,
    normalize_advantage,
    validate_advantage_normalize_scope,
)
from jaxbl.optim import optimizer_metrics


class SurrogatePolicyGradient(Actor_Critic_Policy_Gradient_Family):
    """Shared minibatch-epoch surrogate policy-gradient machinery for PPO and SPO.

    PPO and SPO share identical rollout preprocessing (GAE) and the
    minibatch/epoch optimization loop; they differ only in the per-sample actor
    loss supplied through ``_actor_loss_discrete``/``_actor_loss_continuous``
    (wired to ``self._actor_loss`` by ``Actor_Critic_Policy_Gradient_Family``).
    """

    _store_old_policy = True

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        lamda=0.95,
        gae_normalize=False,
        gae_normalize_scope="batch",
        minibatch_size=32,
        epoch_num=4,
        ppo_eps=0.2,
        value_clip=2.0,
        batch_size=256,
        learning_rate=3e-4,
        lr_annealing=False,
        desired_kl: float | None = None,
        joint_optimization: bool = False,
        **kwargs,
    ):
        if desired_kl is not None:
            if not math.isfinite(desired_kl) or desired_kl <= 0:
                raise ValueError("desired_kl must be finite and positive")
            if lr_annealing or callable(learning_rate):
                raise ValueError("desired_kl requires a scalar learning rate without lr_annealing")
            if not math.isfinite(learning_rate) or learning_rate <= 0:
                raise ValueError("desired_kl requires a finite positive learning rate")
        self.joint_optimization = joint_optimization
        self.desired_kl = desired_kl
        self.lamda = lamda
        self.gae_normalize = gae_normalize
        self.gae_normalize_scope = validate_advantage_normalize_scope(gae_normalize_scope)
        self.ppo_eps = ppo_eps
        self.value_clip = value_clip
        self.minibatch_size = minibatch_size
        self.epoch_num = epoch_num

        super().__init__(
            env_builder,
            model_builder_maker,
            batch_size=batch_size,
            learning_rate=learning_rate,
            lr_annealing=lr_annealing,
            **kwargs,
        )

        self.batch_size = int(
            math.ceil(batch_size * self.worker_size / minibatch_size)
            * minibatch_size
            / self.worker_size
        )
        self.get_memory_setup()

    def _make_optimizer(self, learning_rate):
        if self.desired_kl is not None:
            return optax.inject_hyperparams(super()._make_optimizer)(learning_rate=learning_rate)
        return super()._make_optimizer(learning_rate)

    def setup_model(self):
        self.model_builder = self.model_builder_maker(
            self.observation_space, self.action_size, self.action_type, self.policy_kwargs
        )

        self.actor, self.critic, self.actor_params, self.critic_params = self.model_builder(
            next(self.key_seq), print_model=True
        )
        self._init_optimizer_states(self.optimizer.init)
        # Update PRNG carry: each _train_step returns the key its scans left unused.
        self._train_key = next(self.key_seq)

        self._get_actions = jax.jit(self._get_actions)
        self._preprocess = jax.jit(self._preprocess)
        self._train_step = jax.jit(self._train_step, static_argnames="diagnostics")

    def _preprocess(
        self,
        actor_params,
        critic_params,
        key,
        obses=None,
        actions=None,
        rewards=None,
        nxtobses=None,
        flags=None,
        old_policy=None,
        *,
        obs_series=None,
        episode_starts=None,
        obs_rms_state=None,
    ):
        terminateds, truncateds, valid = decode_transition_flags(flags)
        actions, rewards, old_policy = clear_invalid_rows(valid, (actions, rewards, old_policy))
        obs_series = self._as_series(obs_series, obses, nxtobses)
        # The observations keep their stored dtype; each minibatch converts its own rows.
        obses, value, next_value, obs_rms_state = self._evaluate_rollout(
            actor_params,
            critic_params,
            key,
            obs_series,
            valid,
            obs_rms_state,
            episode_starts,
        )
        pi_prob, old_distribution = old_policy
        if self.action_type == "continuous":
            old_mu, old_log_std = old_distribution
            old_distribution = (old_mu, jnp.exp(old_log_std))
        adv = jax.vmap(get_gaes, in_axes=(0, 0, 0, 0, 0, None, None, 0))(
            rewards, terminateds, truncateds, value, next_value, self.gamma, self.lamda, valid
        )
        actions = jnp.vstack(actions)
        value = jnp.vstack(value)
        old_policy = (jnp.vstack(pi_prob), jax.tree.map(jnp.vstack, old_distribution))
        adv = jnp.vstack(adv)
        valid = valid.reshape(-1, 1)
        targets = value + adv
        metrics = rollout_metrics(value, targets, adv, valid)
        if self.gae_normalize and self.gae_normalize_scope == "batch":
            adv = normalize_advantage(adv, valid)
        data = obses, actions, value, targets, old_policy, adv, valid, metrics
        return data if obs_rms_state is None else (data, obs_rms_state)

    def _joint_loss(self, params, obs, act, oldv, target, old_policy, adv, key, valid):
        # Actor parameters own the shared encoder. Both losses differentiate it through
        # the same tree, and the value weight also reaches the private critic head.
        actor, critic = params
        objective, metrics = self._actor_loss(actor, obs, act, old_policy, adv, key, valid)
        value_loss = self._critic_loss(critic, actor, obs, oldv, target, key, valid)
        return objective + self.val_coef * value_loss, (objective, value_loss, metrics)

    def _adapt_learning_rate(self, kl, *states, allow_kl_adapt=None):
        learning_rate = states[0].hyperparams["learning_rate"]
        adapted_lr = jnp.where(
            kl > 2.0 * self.desired_kl,
            jnp.maximum(1e-5, learning_rate / 1.5),
            jnp.where(
                (kl > 0.0) & (kl < self.desired_kl / 2.0),
                jnp.minimum(1e-2, learning_rate * 1.5),
                learning_rate,
            ),
        )
        if allow_kl_adapt is not None:
            adapted_lr = jnp.where(allow_kl_adapt, adapted_lr, learning_rate)
        return tuple(
            state._replace(hyperparams={**state.hyperparams, "learning_rate": adapted_lr})
            for state in states
        )

    def _train_step(
        self,
        actor_params,
        critic_params,
        actor_opt_state,
        critic_opt_state,
        key,
        skipped_updates,
        obses=None,
        actions=None,
        rewards=None,
        nxtobses=None,
        flags=None,
        old_policy=None,
        *,
        obs_series=None,
        episode_starts=None,
        diagnostics,
        obs_rms_state=None,
    ):
        data = self._preprocess(
            actor_params,
            critic_params,
            key,
            obses,
            actions,
            rewards,
            nxtobses,
            flags,
            old_policy,
            obs_series=obs_series,
            episode_starts=episode_starts,
            obs_rms_state=obs_rms_state,
        )
        obs_stats = None
        allow_kl_adapt = None
        if obs_rms_state is not None:
            # The first empirical snapshot can shift the policy before any gradient step.
            if self.desired_kl is not None:
                allow_kl_adapt = obs_rms_state[2] > 0
            data, obs_rms_state = data
            obs_stats = obs_rms_state[:2]
        obses, actions, old_values, targets, old_policy, adv, valid, metrics = data

        shuffle_obs, read_obs = rollout_minibatches(
            obses, obs_series, self._series_spec, episode_starts
        )

        def i_f(vals, _):
            actor_params, critic_params, actor_opt_state, critic_opt_state, key = vals
            use_key, key = jax.random.split(key)
            batch_idxes = jax.random.permutation(use_key, jnp.arange(targets.shape[0])).reshape(
                -1, self.minibatch_size
            )
            obses_batch = shuffle_obs(batch_idxes)
            actions_batch = actions[batch_idxes]
            old_values_batch = old_values[batch_idxes]
            targets_batch = targets[batch_idxes]
            old_policy_batch = jax.tree.map(lambda value: value[batch_idxes], old_policy)
            adv_batch = adv[batch_idxes]
            valid_batch = valid[batch_idxes]

            def f(updates, input):
                actor_params, critic_params, actor_opt_state, critic_opt_state, key = updates
                obs, act, oldv, target, old_policy, adv, valid = input
                obs = self._model_inputs(read_obs(obs, valid), obs_stats, valid)
                if self.gae_normalize and self.gae_normalize_scope == "minibatch":
                    adv = normalize_advantage(adv, valid)
                use_key, key = jax.random.split(key)
                if self.joint_optimization:
                    params = (actor_params, critic_params)
                    (total_loss, aux), grads = jax.value_and_grad(self._joint_loss, has_aux=True)(
                        params, obs, act, oldv, target, old_policy, adv, use_key, valid
                    )
                    actor_objective, c_loss, batch_metrics = aux
                    joint_opt_state = actor_opt_state
                    if self.desired_kl is not None:
                        (joint_opt_state,) = self._adapt_learning_rate(
                            batch_metrics["loss/kl_divergence"],
                            joint_opt_state,
                            allow_kl_adapt=allow_kl_adapt,
                        )
                    delta, actor_opt_state = self.optimizer.update(
                        grads, joint_opt_state, params=params, diagnostics=diagnostics
                    )
                    actor_params, critic_params = optax.apply_updates(params, delta)
                else:
                    (actor_objective, batch_metrics), actor_grad = jax.value_and_grad(
                        self._actor_loss, has_aux=True
                    )(actor_params, obs, act, old_policy, adv, use_key, valid)
                    c_loss, (critic_grad, shared_grad) = jax.value_and_grad(
                        self._critic_loss, argnums=(0, 1)
                    )(critic_params, actor_params, obs, oldv, target, use_key, valid)
                    actor_grad = add_shared_critic_grad(actor_grad, shared_grad, self.val_coef)
                    if self.desired_kl is not None:
                        actor_opt_state, critic_opt_state = self._adapt_learning_rate(
                            batch_metrics["loss/kl_divergence"],
                            actor_opt_state,
                            critic_opt_state,
                            allow_kl_adapt=allow_kl_adapt,
                        )
                    actor_updates, actor_opt_state = self.optimizer.update(
                        actor_grad, actor_opt_state, params=actor_params, diagnostics=diagnostics
                    )
                    critic_updates, critic_opt_state = self.optimizer.update(
                        critic_grad, critic_opt_state, params=critic_params, diagnostics=diagnostics
                    )
                    actor_params = optax.apply_updates(actor_params, actor_updates)
                    critic_params = optax.apply_updates(critic_params, critic_updates)
                has_valid = jnp.any(valid)
                actor_params, critic_params, actor_opt_state, critic_opt_state = select_update(
                    has_valid,
                    (actor_params, critic_params, actor_opt_state, critic_opt_state),
                    updates[:-1],
                )
                updates = (actor_params, critic_params, actor_opt_state, critic_opt_state, key)
                if not diagnostics:
                    return updates, ({"loss/critic_loss": c_loss}, has_valid)
                batch_metrics["loss/critic_loss"] = c_loss
                batch_metrics["loss/actor_objective"] = actor_objective
                if self.joint_optimization:
                    batch_metrics["loss/total_loss"] = total_loss
                    batch_metrics.update(optimizer_metrics(actor_opt_state, "joint"))
                else:
                    batch_metrics.update(optimizer_metrics(actor_opt_state, "actor"))
                    batch_metrics.update(optimizer_metrics(critic_opt_state, "critic"))
                return updates, (batch_metrics, has_valid)

            return jax.lax.scan(
                f,
                (actor_params, critic_params, actor_opt_state, critic_opt_state, key),
                (
                    obses_batch,
                    actions_batch,
                    old_values_batch,
                    targets_batch,
                    old_policy_batch,
                    adv_batch,
                    valid_batch,
                ),
                unroll=SCAN_UNROLL,
            )

        updates, (losses, has_valid) = jax.lax.scan(
            i_f,
            (actor_params, critic_params, actor_opt_state, critic_opt_state, key),
            None,
            length=self.epoch_num,
            unroll=1,
        )
        actor_params, critic_params, actor_opt_state, critic_opt_state, key = updates
        if not diagnostics:
            metrics = {}
        # Minibatches without a valid row made no update and have no loss to report. The others count
        # the same in whichever epoch they are.
        metrics.update(jax.tree.map(lambda loss: masked_mean(loss, has_valid), losses))
        skipped_updates = skipped_updates + jnp.sum(~has_valid)
        result = (
            actor_params,
            critic_params,
            actor_opt_state,
            critic_opt_state,
            key,
            skipped_updates,
            metrics,
        )
        return result if obs_rms_state is None else (result, obs_rms_state)

    def _critic_loss(self, critic_params, actor_params, obses, old_value, targets, key, valid):
        values = self.critic(critic_params, actor_params, key, obses)
        clipped_values = old_value + jnp.clip(values - old_value, -self.value_clip, self.value_clip)
        return masked_mean(
            jnp.maximum(jnp.square(values - targets), jnp.square(clipped_values - targets)), valid
        )
