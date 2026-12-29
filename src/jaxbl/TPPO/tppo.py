import jax
import jax.numpy as jnp

from jaxbl.A2C.surrogate_base import SurrogatePolicyGradient
from jaxbl.math.metrics import gaussian_metrics
from jaxbl.math.policy_math import (
    bounded_policy_ratio,
    categorical_entropy,
    kl_divergence_continuous,
    kl_divergence_discrete,
)
from jaxbl.math.returns import masked_mean


class TPPO(SurrogatePolicyGradient):
    _run_name = "TPPO"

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
        # The trust region replaces the clip and the adaptive learning rate, and the two networks
        # keep their own optimizers.
        unused = {"ppo_eps", "desired_kl", "joint_optimization"} & kwargs.keys()
        if unused:
            raise TypeError(f"TPPO does not use {sorted(unused)}")
        self.kl_range = kl_range
        self.kl_coef = kl_coef
        super().__init__(
            env_builder,
            model_builder_maker,
            lamda=lamda,
            gae_normalize=gae_normalize,
            gae_normalize_scope=gae_normalize_scope,
            minibatch_size=minibatch_size,
            epoch_num=epoch_num,
            value_clip=value_clip,
            **kwargs,
        )

    def _policy_reference(self, log_prob, distribution):
        return distribution, log_prob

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
