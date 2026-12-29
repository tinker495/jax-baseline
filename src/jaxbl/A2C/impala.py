import jax
import jax.numpy as jnp
import optax

from jaxbl.IMPALA.base_class import IMPALA_Family
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.param_updates import add_shared_critic_grad
from jaxbl.math.policy_math import categorical_entropy


class IMPALA(IMPALA_Family):
    _run_name = "IMPALA_AC"
    _learn_log_interval = 10

    def _train_step(
        self,
        actor_params,
        critic_params,
        actor_opt_state,
        critic_opt_state,
        train_key,
        obs_series,
        actions,
        mu_log_prob,
        rewards,
        terminateds,
        truncateds,
        episode_starts=None,
    ):
        train_key, key = jax.random.split(train_key)
        obses, actions, vs, _, _, rho, adv = self.preprocess(
            actor_params,
            critic_params,
            key,
            obs_series,
            actions,
            mu_log_prob,
            rewards,
            terminateds,
            truncateds,
            episode_starts,
        )
        obses = convert_normalized_obs(obses)
        (_, (actor_loss, entropy_loss)), actor_grad = jax.value_and_grad(
            self._actor_loss, has_aux=True
        )(actor_params, obses, actions, adv, key)
        critic_loss, (critic_grad, shared_grad) = jax.value_and_grad(
            self._critic_loss, argnums=(0, 1)
        )(critic_params, actor_params, obses, vs, key)
        actor_grad = add_shared_critic_grad(actor_grad, shared_grad, self.val_coef)
        # IMPALA never logs optimizer norms, so updates skip those reductions.
        actor_updates, actor_opt_state = self.optimizer.update(
            actor_grad, actor_opt_state, params=actor_params, diagnostics=False
        )
        critic_updates, critic_opt_state = self.optimizer.update(
            critic_grad, critic_opt_state, params=critic_params, diagnostics=False
        )
        actor_params = optax.apply_updates(actor_params, actor_updates)
        critic_params = optax.apply_updates(critic_params, critic_updates)
        return (
            actor_params,
            critic_params,
            actor_opt_state,
            critic_opt_state,
            train_key,
            critic_loss,
            actor_loss,
            entropy_loss,
            jnp.mean(rho),
            jnp.mean(vs),
        )

    def _actor_loss_discrete(self, actor_params, obses, actions, adv, key):
        logit = self.actor(actor_params, key, obses)
        log_probs, log_prob = self.get_logprob(logit, actions, key, out_prob=True)
        entropy_h = categorical_entropy(log_probs)
        if self.use_entropy_adv_shaping:
            psi_h = jnp.minimum(
                self.ent_coef * entropy_h, jnp.abs(adv) / self.entropy_adv_shaping_kappa
            )
            adv += psi_h
        adv = jax.lax.stop_gradient(adv)
        actor_loss = -jnp.mean(log_prob * adv)

        entropy_loss = -jnp.mean(entropy_h)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, (actor_loss, entropy_loss)

    def _actor_loss_continuous(self, actor_params, obses, actions, adv, key):
        prob = self.actor(actor_params, key, obses)
        prob, log_prob = self.get_logprob(prob, actions, key, out_prob=True)
        mu, log_std = prob
        # Paper's Gaussian entropy: H = sum(log(sigma)) + 0.5*d*(1+log(2*pi))
        dim = mu.shape[-1]
        entropy_h = jnp.sum(log_std, axis=-1, keepdims=True) + 0.5 * dim * (
            1.0 + jnp.log(2.0 * jnp.pi)
        )
        if self.use_entropy_adv_shaping:
            psi_h = jnp.minimum(
                self.ent_coef * jnp.maximum(entropy_h, 0.0),
                jnp.abs(adv) / self.entropy_adv_shaping_kappa,
            )
            adv += psi_h
        adv = jax.lax.stop_gradient(adv)
        actor_loss = -jnp.mean(log_prob * adv)
        entropy_loss = -jnp.mean(entropy_h)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, (actor_loss, entropy_loss)
