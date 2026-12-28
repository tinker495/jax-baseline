import jax
import jax.numpy as jnp

from jaxbl.A2C.surrogate_base import SurrogatePolicyGradient
from jaxbl.math.metrics import gaussian_metrics, policy_ratio_metrics
from jaxbl.math.policy_math import (
    bounded_policy_ratio,
    categorical_entropy,
    kl_divergence_continuous,
    kl_divergence_discrete,
)
from jaxbl.math.returns import masked_mean


class SPO(SurrogatePolicyGradient):
    _run_name = "SPO"

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        lamda=0.95,
        gae_normalize=False,
        gae_normalize_scope="batch",
        minibatch_size=32,
        epoch_num=4,
        value_clip=2.0,
        ppo_eps=0.2,
        **kwargs,
    ):
        super().__init__(
            env_builder,
            model_builder_maker,
            lamda=lamda,
            gae_normalize=gae_normalize,
            gae_normalize_scope=gae_normalize_scope,
            minibatch_size=minibatch_size,
            epoch_num=epoch_num,
            ppo_eps=ppo_eps,
            value_clip=value_clip,
            **kwargs,
        )

    def _actor_loss_discrete(self, actor_params, obses, actions, old_policy, adv, key, valid=None):
        old_prob, old_distribution = old_policy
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

        ratio = bounded_policy_ratio(log_prob - old_prob, loss_degree=2)
        # SPO loss: -E{r_t(θ)·Â(s_t,a_t) - |Â(s_t,a_t)|/(2ε)·[r_t(θ) - 1]²}
        spo_term1 = ratio * adv
        spo_term2 = jnp.abs(adv) / (2 * self.ppo_eps) * jnp.square(ratio - 1)
        actor_loss = masked_mean(-spo_term1 + spo_term2, valid)
        entropy_loss = -masked_mean(entropy_h, valid)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, {
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
            "loss/kl_divergence": masked_mean(
                jax.vmap(kl_divergence_discrete)(old_distribution, log_probs).reshape(
                    log_prob.shape
                ),
                valid,
            ),
            **policy_ratio_metrics(log_prob, old_prob, self.ppo_eps, valid),
        }

    def _actor_loss_continuous(
        self, actor_params, obses, actions, old_policy, adv, key, valid=None
    ):
        old_prob, old_distribution = old_policy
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
        adv = jax.lax.stop_gradient(adv)

        ratio = bounded_policy_ratio(log_prob - old_prob, loss_degree=2)
        # SPO loss: -E{r_t(θ)·Â(s_t,a_t) - |Â(s_t,a_t)|/(2ε)·[r_t(θ) - 1]²}
        spo_term1 = ratio * adv
        spo_term2 = jnp.abs(adv) / (2 * self.ppo_eps) * jnp.square(ratio - 1)
        actor_loss = masked_mean(-spo_term1 + spo_term2, valid)
        entropy_loss = -masked_mean(entropy_h, valid)
        if self.use_entropy_adv_shaping:
            actor_objective = actor_loss
        else:
            actor_objective = actor_loss + self.ent_coef * entropy_loss
        return actor_objective, {
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
            "loss/kl_divergence": masked_mean(
                kl_divergence_continuous(old_distribution, (mu, jnp.exp(log_std))), valid
            ),
            **policy_ratio_metrics(log_prob, old_prob, self.ppo_eps, valid),
            **gaussian_metrics(log_std, valid),
        }
