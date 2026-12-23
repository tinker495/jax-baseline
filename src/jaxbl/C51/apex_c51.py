from copy import deepcopy

import jax
import jax.numpy as jnp
import optax

from jaxbl.APE_X.base_class import Ape_X_Family
from jaxbl.core.bulk_training import SCAN_UNROLL
from jaxbl.math.distributional import (
    CategoricalBackend,
    MunchausenSpec,
    categorical_projection,
    distributional_td_target,
)
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.param_updates import hard_update


class APE_X_C51(Ape_X_Family):
    _run_name = "Ape_X_C51"

    def __init__(
        self,
        workers,
        model_builder_maker,
        runtime,
        categorial_bar_n=51,
        categorial_max=250,
        categorial_min=-250,
        gamma=0.995,
        learning_rate=5e-5,
        buffer_size=50000,
        exploration_initial_eps=0.9,
        exploration_decay=0.7,
        batch_num=16,
        mini_batch_size=512,
        double_q=False,
        dueling_model=False,
        n_step=1,
        learning_starts=1000,
        target_network_update_freq=2000,
        gradient_steps=1,
        prioritized_replay_alpha=0.6,
        prioritized_replay_beta0=0.4,
        prioritized_replay_eps=1e-3,
        param_noise=False,
        munchausen=False,
        log_interval=200,
        log_dir=None,
        _init_setup_model=True,
        policy_kwargs=None,
        seed=None,
        optimizer_factory=None,
        compress_memory=False,
        apex_replay_factory=None,
        checkpoint_store=None,
    ):

        self.categorial_bar_n = categorial_bar_n
        self.categorial_max = categorial_max
        self.categorial_min = categorial_min

        super().__init__(
            workers,
            model_builder_maker,
            runtime=runtime,
            gamma=gamma,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            exploration_initial_eps=exploration_initial_eps,
            exploration_decay=exploration_decay,
            batch_num=batch_num,
            mini_batch_size=mini_batch_size,
            double_q=double_q,
            dueling_model=dueling_model,
            n_step=n_step,
            learning_starts=learning_starts,
            target_network_update_freq=target_network_update_freq,
            gradient_steps=gradient_steps,
            prioritized_replay_alpha=prioritized_replay_alpha,
            prioritized_replay_beta0=prioritized_replay_beta0,
            prioritized_replay_eps=prioritized_replay_eps,
            param_noise=param_noise,
            munchausen=munchausen,
            log_interval=log_interval,
            log_dir=log_dir,
            _init_setup_model=_init_setup_model,
            policy_kwargs=policy_kwargs,
            seed=seed,
            optimizer_factory=optimizer_factory,
            compress_memory=compress_memory,
            apex_replay_factory=apex_replay_factory,
            checkpoint_store=checkpoint_store,
        )

    def setup_model(self):
        self.model_builder = self.model_builder_maker(
            self.observation_space,
            self.action_size,
            self.dueling_model,
            self.param_noise,
            self.categorial_bar_n,
            self.policy_kwargs,
        )

        self.preproc, self.model, self.params = self.model_builder(
            next(self.key_seq), print_model=True
        )
        self.target_params = deepcopy(self.params)

        self.opt_state = self.optimizer.init(self.params)
        self.delta_bar = (self.categorial_max - self.categorial_min) / (self.categorial_bar_n - 1)
        self.actor_builder = self.get_actor_builder()

        self.get_q = jax.jit(self.get_q)
        self._loss = jax.jit(self._loss)
        self._target = jax.jit(self._target)

    def _categorial_bar(self) -> jax.Array:
        return jnp.expand_dims(
            jnp.linspace(self.categorial_min, self.categorial_max, self.categorial_bar_n),
            axis=0,
        )  # [1, 51]

    def get_q(self, params, obses, key=None) -> jnp.ndarray:
        return self.model(params, key, self.preproc(params, key, obses))

    def get_actor_builder(self):
        gamma = self._gamma
        categorial_bar_n = self.categorial_bar_n
        categorial_min = self.categorial_min
        categorial_max = self.categorial_max
        delta_bar = self.delta_bar

        def builder():
            def get_abs_td_error(
                model, preproc, params, obses, actions, rewards, nxtobses, terminateds, key
            ):
                categorial_bar = jnp.expand_dims(
                    jnp.linspace(categorial_min, categorial_max, categorial_bar_n),
                    axis=0,
                )
                distribution = jnp.squeeze(
                    jnp.take_along_axis(
                        model(
                            params,
                            key,
                            preproc(params, key, convert_normalized_obs(obses)),
                        ),
                        jnp.expand_dims(actions.astype(jnp.int32), axis=2),
                        axis=1,
                    )
                )

                next_q = model(params, key, preproc(params, key, convert_normalized_obs(nxtobses)))
                next_actions = jnp.expand_dims(
                    jnp.argmax(jnp.sum(next_q * categorial_bar, axis=2), axis=1),
                    axis=(1, 2),
                )
                next_distribution = jnp.squeeze(jnp.take_along_axis(next_q, next_actions, axis=1))
                # Bellman-shift the fixed support, then reuse the canonical C51
                # projection (the integer-bracket form is numerically equivalent
                # to the inlined l-=1/u+=1 form, per math/distributional.py).
                shifted_atoms = gamma * ((1.0 - terminateds) * categorial_bar) + rewards
                target_distribution = categorical_projection(
                    next_distribution,
                    shifted_atoms,
                    categorial_min,
                    categorial_max,
                    delta_bar,
                    categorial_bar_n,
                )
                loss = jnp.mean(target_distribution * (-jnp.log(distribution + 1e-5)), axis=1)
                return jnp.squeeze(loss)

            def actor(model, preproc, params, obses, key):
                categorial_bar = jnp.expand_dims(
                    jnp.linspace(categorial_min, categorial_max, categorial_bar_n),
                    axis=0,
                )
                q_values = jnp.sum(
                    model(params, key, preproc(params, key, convert_normalized_obs(obses)))
                    * categorial_bar,
                    axis=2,
                )
                return jnp.argmax(q_values, axis=1)

            return get_abs_td_error, actor

        return builder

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
        indexes=None,
    ):
        obses = convert_normalized_obs(obses)
        nxtobses = convert_normalized_obs(nxtobses)
        actions = jnp.expand_dims(actions.astype(jnp.int32), axis=2)
        not_terminateds = 1.0 - terminateds
        batch_idxes = jnp.arange(self.batch_size).reshape(-1, self.mini_batch_size)
        obses_batch = jax.tree.map(lambda value: value[batch_idxes], obses)
        actions_batch = actions[batch_idxes]
        rewards_batch = rewards[batch_idxes]
        nxtobses_batch = jax.tree.map(lambda value: value[batch_idxes], nxtobses)
        not_terminateds_batch = not_terminateds[batch_idxes]
        weights_batch = weights[batch_idxes]

        def f(carry, data):
            params, opt_state, key = carry
            obses, actions, rewards, nxtobses, not_terminateds, weights = data
            key, *subkeys = jax.random.split(key, 3)
            target_distribution = self._target(
                params,
                target_params,
                obses,
                actions,
                rewards,
                nxtobses,
                not_terminateds,
                subkeys[0],
            )
            (loss, abs_error), grad = jax.value_and_grad(self._loss, has_aux=True)(
                params, obses, actions, target_distribution, weights, subkeys[1]
            )
            updates, opt_state = self.optimizer.update(
                grad, opt_state, params=params, diagnostics=False
            )
            params = optax.apply_updates(params, updates)
            return (params, opt_state, key), (loss, target_distribution, abs_error)

        (params, opt_state, key), (loss, target_distribution, abs_error) = jax.lax.scan(
            f,
            (params, opt_state, key),
            (
                obses_batch,
                actions_batch,
                rewards_batch,
                nxtobses_batch,
                not_terminateds_batch,
                weights_batch,
            ),
            unroll=SCAN_UNROLL,
        )
        target_params = hard_update(params, target_params, steps, self.target_network_update_freq)
        new_priorities = jnp.reshape(abs_error, (-1,))
        return (
            params,
            target_params,
            opt_state,
            jnp.mean(loss),
            jnp.mean(
                jnp.sum(
                    jnp.reshape(target_distribution, (-1, self.categorial_bar_n))
                    * self._categorial_bar(),
                    axis=1,
                )
            ),
            new_priorities,
        )

    def _loss(self, params, obses, actions, target_distribution, weights, key):
        distribution = jnp.squeeze(
            jnp.take_along_axis(self.get_q(params, obses, key), actions, axis=1)
        )
        loss = jnp.mean(target_distribution * (-jnp.log(distribution + 1e-5)), axis=1)
        return jnp.mean(loss * weights), loss

    def _target(
        self, params, target_params, obses, actions, rewards, nxtobses, not_terminateds, key
    ):
        next_dists = self.get_q(target_params, nxtobses, key)
        online_next_dists = self.get_q(params, nxtobses, key) if self.double_q else None

        backend = CategoricalBackend(
            support_min=self.categorial_min,
            support_max=self.categorial_max,
            delta=self.delta_bar,
            n_bins=self.categorial_bar_n,
        )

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
            backend=backend,
            online_next_dists=online_next_dists,
            behavior_dists=behavior_dists,
            munchausen=munchausen,
        )
