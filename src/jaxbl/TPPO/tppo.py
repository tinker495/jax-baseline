import math

import jax
import jax.numpy as jnp
import optax

from jaxbl.A2C.base_class import Actor_Critic_Policy_Gradient_Family
from jaxbl.core.epoch_buffer import decode_transition_flags
from jaxbl.core.timeseries import clear_invalid_rows, rollout_minibatches
from jaxbl.core.update_schedule import SCAN_UNROLL
from jaxbl.math.metrics import gaussian_metrics, rollout_metrics
from jaxbl.math.param_updates import add_shared_critic_grad, select_update
from jaxbl.math.policy_math import (
    bounded_policy_ratio,
    categorical_entropy,
    kl_divergence_continuous,
    kl_divergence_discrete,
)
from jaxbl.math.returns import (
    get_gaes,
    masked_mean,
    normalize_advantage,
    validate_advantage_normalize_scope,
)
from jaxbl.optim import optimizer_metrics


class TPPO(Actor_Critic_Policy_Gradient_Family):
    _run_name = "TPPO"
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
        kl_range=0.008,
        kl_coef=5,
        value_clip=2.0,
        **kwargs,
    ):
        super().__init__(env_builder, model_builder_maker, **kwargs)

        self.lamda = lamda
        self.gae_normalize = gae_normalize
        self.gae_normalize_scope = validate_advantage_normalize_scope(gae_normalize_scope)
        self.value_clip = value_clip
        self.kl_range = kl_range
        self.kl_coef = kl_coef
        self.minibatch_size = minibatch_size
        self.batch_size = int(
            math.ceil(kwargs.get("batch_size", 256) * self.worker_size / minibatch_size)
            * minibatch_size
            / self.worker_size
        )
        self.epoch_num = epoch_num

        self.get_memory_setup()

    def setup_model(self):
        self.model_builder = self.model_builder_maker(
            self.observation_space, self.action_size, self.action_type, self.policy_kwargs
        )

        self.actor, self.critic, self.actor_params, self.critic_params = self.model_builder(
            next(self.key_seq), print_model=True
        )
        self.actor_opt_state = self.optimizer.init(self.actor_params)
        self.critic_opt_state = self.optimizer.init(self.critic_params)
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
        pi_prob, prob = old_policy
        adv = jax.vmap(get_gaes, in_axes=(0, 0, 0, 0, 0, None, None, 0))(
            rewards, terminateds, truncateds, value, next_value, self.gamma, self.lamda, valid
        )
        actions = jnp.vstack(actions)
        value = jnp.vstack(value)
        prob = jax.tree.map(jnp.vstack, prob)
        pi_prob = jnp.vstack(pi_prob)
        adv = jnp.vstack(adv)
        valid = valid.reshape(-1, 1)
        targets = value + adv
        metrics = rollout_metrics(value, targets, adv, valid)
        if self.gae_normalize and self.gae_normalize_scope == "batch":
            adv = normalize_advantage(adv, valid)
        data = obses, actions, value, targets, prob, pi_prob, adv, valid, metrics
        return data if obs_rms_state is None else (data, obs_rms_state)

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
        if obs_rms_state is not None:
            data, obs_rms_state = data
            obs_stats = obs_rms_state[:2]
        (
            obses,
            actions,
            old_value,
            targets,
            old_prob,
            old_act_prob,
            adv,
            valid,
            metrics,
        ) = data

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
            old_value_batch = old_value[batch_idxes]
            targets_batch = targets[batch_idxes]
            old_prob_batch = jax.tree.map(lambda p: p[batch_idxes], old_prob)
            old_act_prob_batch = old_act_prob[batch_idxes]
            adv_batch = adv[batch_idxes]
            valid_batch = valid[batch_idxes]

            def f(updates, input):
                actor_params, critic_params, actor_opt_state, critic_opt_state, key = updates
                obs, act, old_value, target, old_prob, old_act_prob, adv, valid = input
                obs = self._model_inputs(read_obs(obs, valid), obs_stats, valid)
                if self.gae_normalize and self.gae_normalize_scope == "minibatch":
                    adv = normalize_advantage(adv, valid)
                use_key, key = jax.random.split(key)
                (actor_objective, batch_metrics), actor_grad = jax.value_and_grad(
                    self._actor_loss, has_aux=True
                )(
                    actor_params,
                    obs,
                    act,
                    old_prob,
                    old_act_prob,
                    adv,
                    use_key,
                    valid,
                )
                c_loss, (critic_grad, shared_grad) = jax.value_and_grad(
                    self._critic_loss, argnums=(0, 1)
                )(critic_params, actor_params, obs, old_value, target, use_key, valid)
                actor_grad = add_shared_critic_grad(actor_grad, shared_grad, self.val_coef)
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
                batch_metrics.update(optimizer_metrics(actor_opt_state, "actor"))
                batch_metrics.update(optimizer_metrics(critic_opt_state, "critic"))
                return updates, (batch_metrics, has_valid)

            return jax.lax.scan(
                f,
                (actor_params, critic_params, actor_opt_state, critic_opt_state, key),
                (
                    obses_batch,
                    actions_batch,
                    old_value_batch,
                    targets_batch,
                    old_prob_batch,
                    old_act_prob_batch,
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

    def _actor_loss_discrete(
        self,
        actor_params,
        obses,
        actions,
        old_prob,
        old_act_prob,
        adv,
        key,
        valid=None,
    ):
        log_probs, log_prob = self.get_logprob(
            self.actor(actor_params, key, obses), actions, key, out_prob=True
        )
        # Paper's entropy: H = -sum(p * log(p)) >= 0
        entropy_h = categorical_entropy(log_probs)
        if self.use_entropy_adv_shaping:
            # Paper's shaping: psi(H) = min(alpha * H, |A| / kappa) >= 0
            psi_h = jnp.minimum(
                self.ent_coef * entropy_h, jnp.abs(adv) / self.entropy_adv_shaping_kappa
            )
            adv += psi_h
        adv = jax.lax.stop_gradient(adv)

        ratio = bounded_policy_ratio(log_prob - old_act_prob)
        kl = jax.vmap(kl_divergence_discrete)(old_prob, log_probs).reshape(log_prob.shape)
        actor_loss = -masked_mean(
            adv * ratio
            - self.kl_coef
            * jnp.where(
                (kl >= self.kl_range) & (ratio * adv >= adv),
                kl,
                self.kl_range,
            ),
            valid,
        )
        entropy_loss = -masked_mean(entropy_h, valid)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, {
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
            "loss/kl_divergence": masked_mean(kl, valid),
        }

    def _actor_loss_continuous(
        self,
        actor_params,
        obses,
        actions,
        old_prob,
        old_act_prob,
        adv,
        key,
        valid=None,
    ):
        prob, log_prob = self.get_logprob(
            self.actor(actor_params, key, obses), actions, key, out_prob=True
        )
        mu, log_std = prob
        std = jnp.broadcast_to(jnp.exp(log_std), mu.shape)
        prob_std = (mu, std)
        old_std = jnp.exp(jnp.array(old_prob[1]))
        old_prob_std = (old_prob[0], old_std)
        # Paper's Gaussian entropy: H = sum(log(sigma)) + 0.5*d*(1+log(2*pi))
        dim = mu.shape[-1]
        entropy_h = jnp.sum(log_std, axis=-1, keepdims=True) + 0.5 * dim * (
            1.0 + jnp.log(2.0 * jnp.pi)
        )
        if self.use_entropy_adv_shaping:
            # Differential entropy can be negative; shaping must preserve the advantage sign.
            psi_h = jnp.minimum(
                self.ent_coef * jnp.maximum(entropy_h, 0.0),
                jnp.abs(adv) / self.entropy_adv_shaping_kappa,
            )
            adv += psi_h
        adv = jax.lax.stop_gradient(adv)

        ratio = bounded_policy_ratio(log_prob - old_act_prob)
        kl = jax.vmap(kl_divergence_continuous)(old_prob_std, prob_std)
        actor_loss = -masked_mean(
            adv * ratio
            - self.kl_coef
            * jnp.where(
                (kl >= self.kl_range) & (ratio * adv >= adv),
                kl,
                self.kl_range,
            ),
            valid,
        )
        entropy_loss = -masked_mean(entropy_h, valid)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, {
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
            "loss/kl_divergence": masked_mean(kl, valid),
            **gaussian_metrics(log_std, valid),
        }
