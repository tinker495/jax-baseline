import jax
import jax.numpy as jnp

from jaxbl.IMPALA.surrogate_base import MinibatchIMPALA
from jaxbl.math.policy_math import (
    bounded_policy_ratio,
    categorical_entropy,
    kl_divergence_continuous,
    kl_divergence_discrete,
)


class IMPALA_TPPO(MinibatchIMPALA):
    _run_name = "IMPALA_TPPO"
    _learn_log_interval = 10

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        num_workers=1,
        *,
        kl_range=0.05,
        kl_coef=5,
        mu_ratio=0.0,
        epoch_num=3,
        **kwargs,
    ):
        self.mu_ratio = mu_ratio
        self.kl_range = kl_range
        self.kl_coef = kl_coef
        super().__init__(
            env_builder, model_builder_maker, num_workers, epoch_num=epoch_num, **kwargs
        )

    def _policy_reference(self, prob, mu_log_prob, pi_prob):
        # The KL penalty needs the entire pre-update distribution for each action.
        if self.action_type == "continuous":
            mu, log_std = prob
            prob = (mu, jnp.broadcast_to(log_std, mu.shape))
        if self.mu_ratio != 0.0:
            pi_prob = jnp.logaddexp(
                jnp.log(self.mu_ratio) + mu_log_prob, jnp.log(1.0 - self.mu_ratio) + pi_prob
            )
        return prob, pi_prob

    def _actor_loss_discrete(
        self,
        actor_params,
        obses,
        actions,
        old_prob,
        old_act_prob,
        adv,
        key,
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
        kl = jax.vmap(kl_divergence_discrete)(old_prob, log_probs)
        actor_loss = -jnp.mean(
            jnp.where(
                (kl >= self.kl_range) & (adv * (ratio - 1.0) > 0.0),
                adv * ratio - self.kl_coef * kl,
                adv * ratio,
            )
        )
        entropy_loss = -jnp.mean(entropy_h)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, (actor_loss, entropy_loss)

    def _actor_loss_continuous(
        self,
        actor_params,
        obses,
        actions,
        old_prob,
        old_act_prob,
        adv,
        key,
    ):
        prob, log_prob = self.get_logprob(
            self.actor(actor_params, key, obses), actions, key, out_prob=True
        )
        mu, log_std = prob
        prob_std = (mu, jnp.broadcast_to(jnp.exp(log_std), mu.shape))
        old_prob_std = (old_prob[0], jnp.exp(old_prob[1]))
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
        actor_loss = -jnp.mean(
            jnp.where(
                (kl >= self.kl_range) & (adv * (ratio - 1.0) > 0.0),
                adv * ratio - self.kl_coef * kl,
                adv * ratio,
            )
        )
        entropy_loss = -jnp.mean(entropy_h)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, (actor_loss, entropy_loss)

    def run_name_update(self, run_name):
        if self.mu_ratio != 0.0:
            run_name += f"({self.mu_ratio:.2f})"
        return super().run_name_update(run_name)
