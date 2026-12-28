from copy import deepcopy

import jax
import jax.numpy as jnp

from jaxbl.core.env_protocols import EnvAdapter
from jaxbl.DDPG.metrics import critic_metrics, stochastic_actor_metrics
from jaxbl.math.losses import QuantileHuberLosses
from jaxbl.math.metrics import quantile_metrics
from jaxbl.math.policy_math import truncated_mixture
from jaxbl.SAC.sac import SAC, SACCheckpointParams

TQCCheckpointParams = SACCheckpointParams


class TQC(SAC):
    _run_name = "TQC"

    def __init__(
        self,
        env_builder: EnvAdapter,
        model_builder_maker,
        ent_coef="auto",
        n_support=25,
        delta=1.0,
        critic_num=2,
        quantile_drop=0.05,
        mixture_type="truncated",
        **kwargs,
    ):
        if critic_num < 1:
            raise ValueError("critic_num must be at least 1")

        self.n_support = n_support
        self.delta = delta
        self.critic_num = critic_num
        # Drop at least one quantile, but always leave one to bootstrap from.
        pooled_quantiles = critic_num * n_support
        self.quantile_drop = min(
            max(round(pooled_quantiles * quantile_drop), 1), pooled_quantiles - 1
        )
        if mixture_type not in ("truncated", "min"):
            raise ValueError(
                f"Invalid mixture_type '{mixture_type}', expected 'truncated' or 'min'"
            )
        self.mixture_type = mixture_type

        super().__init__(env_builder, model_builder_maker, ent_coef=ent_coef, **kwargs)

    def setup_model(self):
        model_builder = self.model_builder_maker(
            self.observation_space,
            self.action_size,
            self.n_support,
            self.policy_kwargs,
            critic_num=self.critic_num,
        )
        (
            self.actor,
            self.critic,
            self.policy_params,
            self.critic_params,
        ) = model_builder(next(self.key_seq), print_model=True)
        self.target_critic_params = deepcopy(self.critic_params)
        self.opt_policy_state = self.optimizer.init(self.policy_params)
        self.opt_critic_state = self.optimizer.init(self.critic_params)

        self._setup_entropy_coef()

    def _quantile(self) -> jax.Array:
        edges = jnp.linspace(0.0, 1.0, self.n_support + 1, dtype=jnp.float32)
        return jnp.expand_dims((edges[1:] + edges[:-1]) / 2.0, axis=(0, 1))

    def _critic_loss(
        self, critic_params, policy_params, obses, actions, targets, weights, key, diagnostics
    ):
        qnets = self.critic(critic_params, policy_params, key, obses, actions)
        logit_valid_tile = jnp.expand_dims(targets, axis=2)  # batch x support x 1
        quantile = self._quantile()
        huber0 = QuantileHuberLosses(
            logit_valid_tile,
            jnp.expand_dims(qnets[0], axis=1),
            quantile,
            self.delta,
        )
        losses = [huber0]
        critic_loss = jnp.mean(weights * huber0)
        for q in qnets[1:]:
            losses.append(
                QuantileHuberLosses(
                    logit_valid_tile,
                    jnp.expand_dims(q, axis=1),
                    quantile,
                    self.delta,
                )
            )
            critic_loss += jnp.mean(weights * losses[-1])
        if not diagnostics:
            return critic_loss, (huber0, {})
        metrics = critic_metrics(
            [jnp.mean(q, axis=-1) for q in qnets],
            jnp.mean(targets, axis=-1),
            losses,
            weights,
            huber0 if self.prioritized_replay else None,
        )
        for index, q in enumerate(qnets, start=1):
            metrics.update(quantile_metrics(q, prefix=f"loss/critic{index}"))
        return critic_loss, (huber0, metrics)

    def _actor_loss(self, policy_params, critic_params, obses, key, ent_coef, diagnostics):
        policy, log_prob, log_std = self._get_pi_log_prob(policy_params, obses, key)
        qnets_pi = self.critic(critic_params, policy_params, key, obses, policy)
        actor_loss = jnp.mean(
            ent_coef * log_prob - jnp.mean(jnp.concatenate(qnets_pi, axis=1), axis=1)
        )
        if not diagnostics:
            return actor_loss, (log_prob, {})
        return actor_loss, (
            log_prob,
            stochastic_actor_metrics(
                log_prob,
                log_std,
                jnp.mean(jnp.concatenate(qnets_pi, axis=1), axis=1),
                ent_coef,
                self.target_entropy,
            ),
        )

    def _target(
        self,
        policy_params,
        target_critic_params,
        rewards,
        nxtobses,
        not_terminateds,
        key,
        ent_coef,
    ):
        policy, log_prob, _ = self._get_pi_log_prob(policy_params, nxtobses, key)
        qnets_pi = self.critic(target_critic_params, policy_params, key, nxtobses, policy)
        if self.mixture_type == "min":
            next_q = jnp.min(jnp.stack(qnets_pi, axis=-1), axis=-1) - ent_coef * log_prob
        else:
            next_q = truncated_mixture(qnets_pi, self.quantile_drop) - ent_coef * log_prob
        return (not_terminateds * next_q * self._gamma) + rewards

    def run_name_update(self, run_name):
        run_name += f"({self.n_support:d})"
        run_name += (
            f"_truncated({self.quantile_drop:d})" if self.mixture_type == "truncated" else "_min"
        )
        return super().run_name_update(run_name)
