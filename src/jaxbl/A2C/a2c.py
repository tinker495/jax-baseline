import jax
import jax.numpy as jnp
import optax

from jaxbl.A2C.base_class import Actor_Critic_Policy_Gradient_Family
from jaxbl.core.epoch_buffer import clear_invalid_rows, decode_transition_flags
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.metrics import gaussian_metrics, rollout_metrics
from jaxbl.math.param_updates import add_shared_critic_grad, select_update
from jaxbl.math.policy_math import categorical_entropy
from jaxbl.math.returns import discount_with_terminated, masked_mean
from jaxbl.optim import optimizer_metrics


class A2C(Actor_Critic_Policy_Gradient_Family):
    def __init__(self, env_builder, model_builder_maker, **kwargs):

        super().__init__(env_builder, model_builder_maker, **kwargs)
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
        self._get_actions = jax.jit(self._get_actions)
        self._train_step = jax.jit(self._train_step, static_argnames="diagnostics")

    def train_step(self, steps, logger_run=None, log_interval=None):
        diagnostics = self._metrics_due(steps, logger_run, log_interval)
        (
            self.actor_params,
            self.critic_params,
            self.actor_opt_state,
            self.critic_opt_state,
            self._skipped_updates,
            metrics,
        ) = self._train_step(
            self.actor_params,
            self.critic_params,
            self.actor_opt_state,
            self.critic_opt_state,
            None,
            self._skipped_updates,
            diagnostics=diagnostics,
            **jax.device_put(self.buffer.get_buffer(), self.memory_device),
        )
        if diagnostics:
            self._log_train_metrics(metrics, steps, logger_run)
        return metrics["loss/critic_loss"]

    def _train_step(
        self,
        actor_params,
        critic_params,
        actor_opt_state,
        critic_opt_state,
        key,
        skipped_updates,
        obses,
        actions,
        rewards,
        nxtobses,
        flags,
        *,
        diagnostics,
    ):
        old_state = (actor_params, critic_params, actor_opt_state, critic_opt_state)
        terminateds, truncateds, valid = decode_transition_flags(flags)
        obses, actions, rewards, nxtobses = clear_invalid_rows(
            valid, (obses, actions, rewards, nxtobses)
        )
        obses = convert_normalized_obs(obses)
        nxtobses = convert_normalized_obs(nxtobses)
        value = jax.vmap(self.critic, in_axes=(None, None, None, 0))(
            critic_params, actor_params, key, obses
        )
        next_value = jax.vmap(self.critic, in_axes=(None, None, None, 0))(
            critic_params, actor_params, key, nxtobses
        )
        targets = jax.vmap(discount_with_terminated, in_axes=(0, 0, 0, 0, None, 0))(
            rewards, terminateds, truncateds, next_value, self.gamma, valid
        )
        obses = {key: jnp.vstack(value) for key, value in obses.items()}
        actions = jnp.vstack(actions)
        value = jnp.vstack(value)
        targets = jnp.vstack(targets)
        valid = valid.reshape(-1, 1)
        adv = jnp.where(valid, targets - value, 0)
        (actor_objective, metrics), actor_grad = jax.value_and_grad(self._actor_loss, has_aux=True)(
            actor_params, obses, actions, adv, key, valid
        )
        critic_loss, (critic_grad, shared_grad) = jax.value_and_grad(
            self._critic_loss, argnums=(0, 1)
        )(critic_params, actor_params, obses, targets, key, valid)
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
        skipped_updates = skipped_updates + ~has_valid
        actor_params, critic_params, actor_opt_state, critic_opt_state = select_update(
            has_valid,
            (actor_params, critic_params, actor_opt_state, critic_opt_state),
            old_state,
        )
        if not diagnostics:
            metrics = {}
        else:
            metrics.update(rollout_metrics(value, targets, adv, valid))
            metrics.update(optimizer_metrics(actor_opt_state, "actor"))
            metrics.update(optimizer_metrics(critic_opt_state, "critic"))
            metrics["loss/actor_objective"] = actor_objective
        metrics["loss/critic_loss"] = critic_loss
        return (
            actor_params,
            critic_params,
            actor_opt_state,
            critic_opt_state,
            skipped_updates,
            metrics,
        )

    def _critic_loss(self, critic_params, actor_params, obses, targets, key, valid):
        values = self.critic(critic_params, actor_params, key, obses)
        return masked_mean(jnp.square(targets - values), valid)

    def _actor_loss_discrete(self, actor_params, obses, actions, adv, key, valid=None):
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

        actor_loss = -masked_mean(log_prob * jax.lax.stop_gradient(adv), valid)
        entropy_loss = -masked_mean(entropy_h, valid)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, {
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
        }

    def _actor_loss_continuous(self, actor_params, obses, actions, adv, key, valid=None):
        prob, log_prob = self.get_logprob(
            self.actor(actor_params, key, obses), actions, key, out_prob=True
        )
        mu, log_std = prob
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

        actor_loss = -masked_mean(log_prob * jax.lax.stop_gradient(adv), valid)
        entropy_loss = -masked_mean(entropy_h, valid)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, {
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
            **gaussian_metrics(log_std, valid),
        }
