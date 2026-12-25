from copy import deepcopy

import jax
import jax.numpy as jnp
import optax

from jaxbl.core.env_protocols import EnvAdapter
from jaxbl.DQN.base_class import Q_Network_Family
from jaxbl.math.distributional import (
    MunchausenSpec,
    distributional_td_target,
    make_distributional_backend,
)
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.metrics import (
    array_metrics,
    categorical_metrics,
    replay_metrics,
    td_metrics,
)
from jaxbl.math.param_updates import hard_update
from jaxbl.optim import optimizer_metrics


class C51(Q_Network_Family):
    _run_name = "C51"
    supports_bulk_training = True

    def __init__(
        self,
        env_builder: EnvAdapter,
        model_builder_maker,
        categorial_bar_n=51,
        categorial_max=250,
        categorial_min=-250,
        hl_gauss: bool = False,
        **kwargs,
    ):
        # Initialize subclass-specific attributes BEFORE calling super().__init__
        # because the base class constructor may call self.setup_model(), which
        # needs these attributes to be present.
        self.categorial_bar_n = categorial_bar_n
        self.categorial_max = float(categorial_max)
        self.categorial_min = float(categorial_min)
        self.hl_gauss = hl_gauss
        if hl_gauss:
            self._run_name = "HL_GAUSS_" + self._run_name

        super().__init__(env_builder, model_builder_maker, **kwargs)

    def setup_model(self):
        self.policy_kwargs = {} if self.policy_kwargs is None else self.policy_kwargs

        model_builder = self.model_builder_maker(
            self.observation_space,
            self.action_size,
            self.dueling_model,
            self.param_noise,
            self.categorial_bar_n,
            self.policy_kwargs,
        )

        self.preproc, self.model, self.params = model_builder(next(self.key_seq), print_model=True)
        self.target_params = deepcopy(self.params)

        self.opt_state = self.optimizer.init(self.params)
        self._backend = make_distributional_backend(
            hl_gauss=self.hl_gauss,
            support_min=self.categorial_min,
            support_max=self.categorial_max,
            n_bins=self.categorial_bar_n,
        )

        # Use common JIT compilation
        self._compile_common_functions()

    def get_q(self, params, obses, key=None) -> jnp.ndarray:
        return self.model(params, key, self.preproc(params, key, obses))

    def _get_actions(self, params, obses, key=None) -> jnp.ndarray:
        return jnp.argmax(
            self._backend.action_values(self.get_q(params, convert_normalized_obs(obses), key)),
            axis=1,
            keepdims=True,
        )

    def _train_step(
        self,
        params,
        target_params,
        opt_state,
        steps,
        key,
        obses,
        actions,
        rewards,
        nxtobses,
        terminateds,
        weights=1,
        *,
        diagnostics,
    ):
        obses = convert_normalized_obs(obses)
        nxtobses = convert_normalized_obs(nxtobses)
        actions = jnp.expand_dims(actions.astype(jnp.int32), axis=2)
        not_terminateds = 1.0 - terminateds
        target_distribution, target_metrics = self._target(
            params,
            target_params,
            obses,
            actions,
            rewards,
            nxtobses,
            not_terminateds,
            key,
        )
        (loss, (centropy, distribution)), grad = jax.value_and_grad(self._loss, has_aux=True)(
            params, obses, actions, target_distribution, weights, key
        )
        updates, opt_state = self.optimizer.update(
            grad, opt_state, params=params, diagnostics=diagnostics
        )
        q_values = self._backend.action_values(distribution[:, None])[:, 0]
        target_values = self._backend.action_values(target_distribution[:, None])[:, 0]
        metrics = {}
        if diagnostics:
            metrics.update(
                {
                    **target_metrics,
                    **array_metrics(q_values, "loss/q"),
                    **array_metrics(target_values, "loss/target"),
                    **td_metrics(q_values, target_values),
                    **categorical_metrics(distribution, target_distribution, self._backend.atoms),
                    **optimizer_metrics(opt_state, "q"),
                    "loss/unweighted_loss": jnp.mean(centropy),
                }
            )
        params = optax.apply_updates(params, updates)
        target_params = hard_update(params, target_params, steps, self.target_network_update_freq)
        new_priorities = None
        if self.prioritized_replay:
            new_priorities = centropy
            if diagnostics:
                metrics.update(replay_metrics(weights, new_priorities))
        return (
            params,
            target_params,
            opt_state,
            loss,
            jnp.mean(target_values),
            new_priorities,
            metrics,
            {},
        )

    def _loss(self, params, obses, actions, target_distribution, weights, key):
        distribution = jnp.take_along_axis(self.get_q(params, obses, key), actions, axis=1)[:, 0]
        cross_entropy = -jnp.sum(target_distribution * jnp.log(distribution + 1e-6), axis=1)
        return jnp.mean(cross_entropy * weights), (cross_entropy, distribution)

    def _target(
        self,
        params,
        target_params,
        obses,
        actions,
        rewards,
        nxtobses,
        not_terminateds,
        key,
    ):
        next_dists = self.get_q(target_params, nxtobses, key)
        online_next_dists = self.get_q(params, nxtobses, key) if self.double_q else None

        if self.munchausen:
            behavior_dists = self.get_q(params if self.double_q else target_params, obses, key)
            munchausen = MunchausenSpec(
                alpha=self.munchausen_alpha, tau=self.munchausen_entropy_tau
            )
        else:
            behavior_dists = None
            munchausen = None

        return distributional_td_target(
            next_dists=next_dists,
            actions=jnp.squeeze(actions, axis=2),
            reward=rewards,
            not_terminated=not_terminateds,
            gamma=self._gamma,
            backend=self._backend,
            online_next_dists=online_next_dists,
            behavior_dists=behavior_dists,
            munchausen=munchausen,
            return_diagnostics=True,
        )
