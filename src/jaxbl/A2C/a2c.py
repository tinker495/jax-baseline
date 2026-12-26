import jax
import jax.numpy as jnp
import optax
from jax.profiler import TraceAnnotation

from jaxbl.A2C.base_class import Actor_Critic_Policy_Gradient_Family
from jaxbl.core.profiling import Stage
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.metrics import gaussian_metrics, rollout_metrics
from jaxbl.math.param_updates import add_shared_critic_grad
from jaxbl.math.policy_math import categorical_entropy
from jaxbl.math.returns import discount_with_terminated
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
        batch = self._rollout_batch()
        with TraceAnnotation(Stage.UPDATE):
            (
                self.actor_params,
                self.critic_params,
                self.actor_opt_state,
                self.critic_opt_state,
                metrics,
            ) = self._train_step(
                self.actor_params,
                self.critic_params,
                self.actor_opt_state,
                self.critic_opt_state,
                None,
                diagnostics=diagnostics,
                **batch,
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
        obses,
        actions,
        rewards,
        nxtobses,
        terminateds,
        truncateds,
        *,
        diagnostics,
    ):
        obses = convert_normalized_obs(obses)
        nxtobses = convert_normalized_obs(nxtobses)
        value = jax.vmap(self.critic, in_axes=(None, None, None, 0))(
            critic_params, actor_params, key, obses
        )
        next_value = jax.vmap(self.critic, in_axes=(None, None, None, 0))(
            critic_params, actor_params, key, nxtobses
        )
        targets = jax.vmap(discount_with_terminated, in_axes=(0, 0, 0, 0, None))(
            rewards, terminateds, truncateds, next_value, self.gamma
        )
        obses = {key: jnp.vstack(value) for key, value in obses.items()}
        actions = jnp.vstack(actions)
        value = jnp.vstack(value)
        targets = jnp.vstack(targets)
        adv = targets - value
        (actor_objective, metrics), actor_grad = jax.value_and_grad(self._actor_loss, has_aux=True)(
            actor_params, obses, actions, adv, key
        )
        critic_loss, (critic_grad, shared_grad) = jax.value_and_grad(
            self._critic_loss, argnums=(0, 1)
        )(critic_params, actor_params, obses, targets, key)
        actor_grad = add_shared_critic_grad(actor_grad, shared_grad, self.val_coef)
        actor_updates, actor_opt_state = self.optimizer.update(
            actor_grad, actor_opt_state, params=actor_params, diagnostics=diagnostics
        )
        critic_updates, critic_opt_state = self.optimizer.update(
            critic_grad, critic_opt_state, params=critic_params, diagnostics=diagnostics
        )
        actor_params = optax.apply_updates(actor_params, actor_updates)
        critic_params = optax.apply_updates(critic_params, critic_updates)
        if not diagnostics:
            metrics = {"loss/critic_loss": critic_loss}
            return actor_params, critic_params, actor_opt_state, critic_opt_state, metrics
        metrics.update(rollout_metrics(value, targets, adv))
        metrics.update(optimizer_metrics(actor_opt_state, "actor"))
        metrics.update(optimizer_metrics(critic_opt_state, "critic"))
        metrics["loss/actor_objective"] = actor_objective
        metrics["loss/critic_loss"] = critic_loss
        return (
            actor_params,
            critic_params,
            actor_opt_state,
            critic_opt_state,
            metrics,
        )

    def _critic_loss(self, critic_params, actor_params, obses, targets, key):
        return jnp.mean(jnp.square(targets - self.critic(critic_params, actor_params, key, obses)))

    def _actor_loss_discrete(self, actor_params, obses, actions, adv, key):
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

        actor_loss = -jnp.mean(log_prob * jax.lax.stop_gradient(adv))
        entropy_loss = -jnp.mean(entropy_h)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, {
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
        }

    def _actor_loss_continuous(self, actor_params, obses, actions, adv, key):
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

        actor_loss = -jnp.mean(log_prob * jax.lax.stop_gradient(adv))
        entropy_loss = -jnp.mean(entropy_h)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, {
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
            **gaussian_metrics(log_std),
        }
