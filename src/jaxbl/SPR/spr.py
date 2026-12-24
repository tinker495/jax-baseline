from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import optax

from jaxbl.core.bulk_training import SCAN_UNROLL
from jaxbl.core.replay_protocol import (
    PriorityNeed,
    SelfPredictionReplayNeed,
    require_replay_factory,
)
from jaxbl.DQN.base_class import Q_Network_Family
from jaxbl.DQN.training import QNetTrainResult
from jaxbl.math.distributional import (
    CategoricalBackend,
    MunchausenSpec,
    distributional_td_target,
)
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.metrics import (
    array_metrics,
    categorical_metrics,
    replay_metrics,
    td_metrics,
)
from jaxbl.math.param_updates import (
    filter_like_tree,
    scaled_by_reset_with_filter,
    soft_update,
    tree_random_normal_like,
)
from jaxbl.optim import optimizer_metrics


def _random_crop(key: jax.Array, image: jax.Array, crop_sizes: Sequence[int]) -> jax.Array:
    """Pure-JAX random crop matching ``dm_pix.random_crop``."""
    image_shape = image.shape
    if len(image_shape) != len(crop_sizes):
        raise ValueError(
            f"Number of image dims {len(image_shape)} and crop_sizes {len(crop_sizes)} must match"
        )
    if any(img_size < crop_size for img_size, crop_size in zip(image_shape, crop_sizes)):
        raise ValueError(f"Crop sizes {crop_sizes} exceed image shape {image_shape}")
    random_keys = jax.random.split(key, len(crop_sizes))
    slice_starts = [
        jax.random.randint(k, (), 0, img_size - crop_size + 1)
        for k, img_size, crop_size in zip(random_keys, image_shape, crop_sizes)
    ]
    return jax.lax.dynamic_slice(image, slice_starts, crop_sizes)


def scan_with_resets(body, carry, xs, resets):
    """``lax.scan`` whose body receives a static per-step ``reset`` flag.

    ``resets`` lists the host-scheduled step indexes that shrink-and-perturb. Each maximal
    run of equal flags becomes its own scan inside the same compiled call, so the periodic
    reset never reads a device predicate: a GPU conditional copies it to the host every step.
    """
    length = jax.tree.leaves(xs)[0].shape[0]
    flags = [step in resets for step in range(length)]
    starts = [step for step in range(length) if step == 0 or flags[step] != flags[step - 1]]
    outputs = []
    for start, stop in zip(starts, starts[1:] + [length]):
        run = xs if stop - start == length else jax.tree.map(lambda x: x[start:stop], xs)
        carry, ys = jax.lax.scan(partial(body, reset=flags[start]), carry, run, unroll=SCAN_UNROLL)
        outputs.append(ys)
    if len(outputs) == 1:
        return carry, outputs[0]
    return carry, jax.tree.map(lambda *ys: jnp.concatenate(ys), *outputs)


class SPR(Q_Network_Family):
    _run_name = "SPR"
    supports_bulk_training = True
    flat_bulk_batches = True
    _uses_rng = True

    def __init__(
        self,
        env_builder: Callable,
        model_builder_maker,
        off_policy_fix=False,
        spr_weight=5.0,
        scaled_by_reset=False,
        categorial_bar_n=51,
        categorial_max=250,
        categorial_min=-250,
        **kwargs,
    ):

        self.shift_size = 4
        self.prediction_depth = 5
        self.off_policy_fix = off_policy_fix
        self.scaled_by_reset = scaled_by_reset
        self.intensity_scale = 0.05
        self.spr_weight = float(spr_weight)
        self.categorial_bar_n = categorial_bar_n
        self.categorial_max = float(categorial_max)
        self.categorial_min = float(categorial_min)

        # Set SPR-specific defaults
        spr_kwargs: dict[str, Any] = {
            "exploration_fraction": 0,
            "exploration_final_eps": 0,
            "exploration_initial_eps": 0,
            "train_freq": 1,
            "double_q": True,
            "dueling_model": True,
            "n_step": 3,  # n_step 3 is better than 10 in breakout
            "prioritized_replay": True,
            "param_noise": True,
            "target_network_update_freq": 0,
            **kwargs,
        }

        super().__init__(env_builder, model_builder_maker, **spr_kwargs)

    def _gamma_steps(self) -> jax.Array:
        return jnp.power(self.gamma, jnp.arange(self.n_step, dtype=jnp.float32))

    def _value_support(self) -> jax.Array:
        return jnp.linspace(
            self.categorial_min, self.categorial_max, self.categorial_bar_n, dtype=jnp.float32
        )

    def _categorial_bar(self) -> jax.Array:
        return jnp.expand_dims(self._value_support(), axis=0)  # [1, 51]

    def _categorial_bar_3d(self) -> jax.Array:
        return jnp.expand_dims(self._value_support(), axis=(0, 1))  # [1, 1, 51]

    def get_memory_setup(self):
        replay_factory = require_replay_factory(self.replay_factory, "ReplayBufferFactory")
        priority = (
            PriorityNeed(alpha=self.prioritized_replay_alpha, eps=self.prioritized_replay_eps)
            if self.prioritized_replay
            else None
        )
        self.replay_buffer = replay_factory(
            SelfPredictionReplayNeed(
                buffer_size=self.buffer_size,
                observation_space=self.observation_space,
                action_shape_or_n=1,
                worker_size=self.worker_size,
                n_step=self.n_step if self.n_step_method else 1,
                gamma=self.gamma,
                priority=priority,
                compress_observations=self.compress_memory,
                prediction_depth=max(self.prediction_depth, self.n_step),
                memory_backend=self.memory_backend,
                device=self.memory_device,
                seed=self.seed,
            )
        )

    def setup_model(self):
        model_builder = self.model_builder_maker(
            self.observation_space,
            self.action_size,
            self.dueling_model,
            self.param_noise,
            self.categorial_bar_n,
            self.policy_kwargs,
        )
        (
            self.preproc,
            self.model,
            self.transition,
            self.projection,
            self.prediction,
            self.params,
        ) = model_builder(next(self.key_seq), print_model=True)
        self.target_params = tree_random_normal_like(next(self.key_seq), self.params)
        if self.scaled_by_reset:
            self.reset_hardsoft = filter_like_tree(
                self.params,
                "qnet",
                (lambda x, filtered: jnp.ones_like(x) if filtered else jnp.ones_like(x) * 0.2),
            )  # hard_reset for qnet and scaled_by_reset for the rest
            self.soft_reset_freq = 40000
        self.opt_state = self.optimizer.init(self.params)
        self.delta_bar = (self.categorial_max - self.categorial_min) / (self.categorial_bar_n - 1)

        # Use common JIT compilation
        self._compile_common_functions()

    def get_behavior_params(self):
        """SPR uses target_params if scaled_by_reset, otherwise params for behavior."""
        return self.target_params if self.scaled_by_reset else self.params

    def get_q(self, params, obses, key=None) -> jnp.ndarray:
        return self.model(params, key, self.preproc(params, key, obses))

    def _get_actions(self, params, obses, key=None) -> jnp.ndarray:
        return jnp.expand_dims(
            jnp.argmax(
                jnp.sum(
                    self.get_q(params, convert_normalized_obs(obses), key)
                    * self._categorial_bar_3d(),
                    axis=2,
                ),
                axis=1,
            ),
            axis=1,
        )

    @property
    def _reset_period(self):
        """Shrink-and-perturb period; plain SPR resets only with ``scaled_by_reset``."""
        return self.soft_reset_freq if self.scaled_by_reset else None

    def _scheduled_resets(self, first_update, updates):
        """Indexes, within updates numbered ``first_update...``, that shrink-and-perturb."""
        period = self._reset_period
        return tuple(
            index for index in range(updates) if period and (first_update + index) % period == 0
        )

    def _compile_common_functions(self):
        super()._compile_common_functions()
        # One call scans a whole chunk; its reset positions are part of the executable.
        self._compiled_update = jax.jit(self._update, static_argnames=("diagnostics", "resets"))
        self._compiled_action_churn = jax.jit(self._action_churn)

    def _updates_in(self, data):
        # `_train_step` scans every batch_size slice of `data` as its own update.
        return data["actions"].shape[0] // self.batch_size

    def _train_on_batch(self, data, context):
        if context.collect_diagnostics:
            # The churn probe reuses the device copy of the observations the update consumes.
            data = {**data, "obses": jax.device_put(data["obses"])}
        online_before, target_before = self.params, self.target_params
        result = QNetTrainResult.from_values(
            *self._run_update(
                self._compiled_update,
                data,
                diagnostics=context.diagnostics,
                resets=self._scheduled_resets(context.train_steps_count, self._updates_in(data)),
            )
        )
        if context.collect_diagnostics:
            result.report.metrics.update(
                self._compiled_action_churn(
                    online_before, target_before, self.params, self.target_params, data["obses"]
                )
            )
        return result

    def _train_on_bulk(self, data, contexts):
        # One call runs the whole chunk: schedule from its first update, probe on its last.
        context = replace(contexts[0], collect_diagnostics=contexts[-1].collect_diagnostics)
        result = self._train_on_batch(data, context)
        result.report.update_count = len(contexts)
        return result

    def _action_churn(self, online_before, target_before, online_after, target_after, obses):
        """Greedy-action drift across one train call, on the first 32 sampled observations."""
        first_obses = jax.tree.map(lambda value: value[:32, 0], obses)
        key = jax.random.PRNGKey(0)
        online_before, target_before, online_after, target_after = (
            self._get_actions(params, first_obses, key)
            for params in (online_before, target_before, online_after, target_after)
        )
        return {
            "loss/online_action_churn": jnp.mean(online_before != online_after),
            "loss/target_action_churn": jnp.mean(target_before != target_after),
            "loss/online_target_action_agreement": jnp.mean(online_after == target_after),
            "loss/action_churn_updates_spanned": jnp.asarray(
                next(iter(obses.values())).shape[0] // self.batch_size
            ),
        }

    def _image_augmentation(self, obs, key):
        """Random shift + intensity augmentation for B x K x H x W x C images."""

        def random_shift(obs, key):  # K x H x W x C
            obs = jnp.pad(
                obs,
                (
                    (self.shift_size, self.shift_size),
                    (self.shift_size, self.shift_size),
                    (0, 0),
                ),
                mode="constant",
            )
            obs = _random_crop(
                key,
                obs,
                (
                    obs.shape[0] - self.shift_size * 2,
                    obs.shape[1] - self.shift_size * 2,
                    obs.shape[2],
                ),
            )
            return obs

        def Intensity(obs, key):
            noise = (
                1.0 + jnp.clip(jax.random.normal(key, (1, 1, 1)), -2.0, 2.0) * self.intensity_scale
            )
            return obs * noise

        def augment(obs, key):
            subkey1, subkey2 = jax.random.split(key)
            obs_len = obs.shape[0]
            obs = jax.vmap(random_shift)(obs, jax.random.split(subkey1, obs_len))
            obs = jax.vmap(Intensity)(obs, jax.random.split(subkey2, obs_len))
            return obs

        batch_size = obs.shape[0]
        return jax.vmap(augment)(obs, jax.random.split(key, batch_size))

    def get_last_idx(self, params, obses, actions, filled, key):
        """Index of the last step in each n-step return, and the mask of steps it sums.

        With ``off_policy_fix`` the return stops before the first stored action that is not
        greedy under ``params`` and bootstraps from that step's observation, as Watkins's
        Q(lambda) does. Step 0 is the action being evaluated, so it never cuts the return.
        """
        if self.n_step == 1:
            batch_size = next(iter(obses.values())).shape[0]
            return jnp.zeros((batch_size, 1), jnp.int32), jnp.ones((batch_size, 1), jnp.bool_)
        parsed_filled = jnp.reshape(filled[:, : self.n_step], (-1, self.n_step))
        last_idxs = jnp.argmax(
            parsed_filled * jnp.arange(1, self.n_step + 1), axis=1, keepdims=True
        )
        if not self.off_policy_fix:
            return last_idxs, parsed_filled
        greedy_actions = jax.vmap(
            lambda obs: self._get_actions(params, obs, key)[:, 0], in_axes=1, out_axes=1
        )(
            jax.tree.map(lambda value: value[:, 1 : self.n_step], obses)
        )  # B x n_step - 1
        is_greedy = greedy_actions == actions[:, 1 : self.n_step, 0]
        # The number of leading greedy steps is also the index of the last step to sum.
        greedy_steps = jnp.sum(jnp.cumprod(is_greedy, axis=1), axis=1, keepdims=True)
        last_idxs = jnp.minimum(last_idxs, greedy_steps)
        return last_idxs, jnp.arange(self.n_step) <= last_idxs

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
        terminateds,
        filled,
        weights=1,
        *,
        resets,
        diagnostics,
    ):
        obses = convert_normalized_obs(obses)
        actions = actions.astype(jnp.int32)
        not_terminateds = 1.0 - terminateds
        # Only image leaves (B x K x H x W x C) are augmented; the rank is static.
        obses = jax.tree.map(
            lambda value: self._image_augmentation(value, key) if value.ndim >= 5 else value,
            obses,
        )

        batch_idxes = jnp.arange(next(iter(obses.values())).shape[0]).reshape(
            -1, self.batch_size
        )  # nbatches x batch_size
        batched_obses = jax.tree.map(lambda value: value[batch_idxes], obses)
        batched_actions = actions[batch_idxes]
        batched_rewards = rewards[batch_idxes]
        batched_not_terminateds = not_terminateds[batch_idxes]
        batched_filled = filled[batch_idxes]
        batched_weights = (
            weights[batch_idxes] if self.prioritized_replay else jnp.ones(batch_idxes.shape)
        )

        def f(updates, input, reset):
            params, target_params, opt_state, key = updates
            obses, actions, rewards, not_terminateds, filled, weights = input
            key, subkey = jax.random.split(key)
            parsed_obses = jax.tree.map(
                lambda value: jnp.reshape(value[:, 0], (-1, *value.shape[2:])), obses
            )
            last_idxs, parsed_filled = self.get_last_idx(target_params, obses, actions, filled, key)
            parsed_nxtobses = jax.tree.map(
                lambda value: jnp.reshape(
                    jnp.take_along_axis(
                        value,
                        jnp.reshape(last_idxs + 1, (-1, 1, 1, 1, 1)),
                        axis=1,
                    ),
                    (-1, *value.shape[2:]),
                ),
                obses,
            )
            parsed_actions = jnp.reshape(actions[:, 0], (-1, 1, 1))
            rewards = jnp.reshape(rewards[:, : self.n_step], (-1, self.n_step))
            gamma_steps = self._gamma_steps()
            parsed_rewards = jnp.sum(rewards * gamma_steps * parsed_filled, axis=1, keepdims=True)
            parsed_not_terminateds = jnp.take_along_axis(not_terminateds, last_idxs, axis=1)
            parsed_gamma = (
                jnp.take_along_axis(jnp.expand_dims(gamma_steps, 0), last_idxs, axis=1) * self.gamma
            )
            target_distribution, target_metrics = self._target(
                params,
                target_params,
                parsed_obses,
                parsed_actions,
                parsed_rewards,
                parsed_nxtobses,
                parsed_not_terminateds,
                parsed_gamma,
                key,
            )
            transition_obses = jax.tree.map(
                lambda value: value[:, : (self.prediction_depth + 1)], obses
            )
            transition_actions = actions[:, : self.prediction_depth]
            transition_filled = filled[:, : self.prediction_depth]
            (_, (centropy, qloss, rprloss, metrics)), grad = jax.value_and_grad(
                self._loss, has_aux=True
            )(
                params,
                target_params,
                transition_obses,
                transition_actions,
                transition_filled,
                parsed_obses,
                parsed_actions,
                target_distribution,
                weights,
                key,
                diagnostics=diagnostics,
            )
            updates, opt_state = self.optimizer.update(
                grad, opt_state, params=params, diagnostics=diagnostics
            )
            if diagnostics:
                metrics.update(target_metrics)
                metrics.update(optimizer_metrics(opt_state, "q"))
                if self.prioritized_replay:
                    metrics.update(replay_metrics(weights, centropy))
            params = optax.apply_updates(params, updates)
            target_params = soft_update(params, target_params, 0.005)
            if reset:
                # Shrink-and-perturb on a host-scheduled update (see `_reset_period`).
                params, opt_state = scaled_by_reset_with_filter(
                    params, opt_state, self.optimizer, key, True, self.reset_hardsoft
                )
            target_q = jnp.sum(
                target_distribution * self._categorial_bar(),
                axis=1,
            )
            return (params, target_params, opt_state, subkey), (
                centropy,
                qloss,
                rprloss,
                target_q,
                metrics,
            )

        (params, target_params, opt_state, _), outputs = scan_with_resets(
            f,
            (params, target_params, opt_state, key),
            (
                batched_obses,
                batched_actions,
                batched_rewards,
                batched_not_terminateds,
                batched_filled,
                batched_weights,
            ),
            resets,
        )
        centropy, qloss, rprloss, target_q, metrics = outputs
        qloss = jnp.mean(qloss)
        rprloss = jnp.mean(rprloss)
        target_q = jnp.mean(target_q)
        new_priorities = None
        if self.prioritized_replay:
            # nbatches x batch_size -> flatten
            new_priorities = jnp.hstack(centropy)
        return (
            params,
            target_params,
            opt_state,
            qloss,
            target_q,
            new_priorities,
            {**jax.tree.map(jnp.mean, metrics), "loss/rprloss": rprloss} if diagnostics else {},
            {},
        )

    def _loss(
        self,
        params,
        target_params,
        obses,
        actions,
        filled,
        parsed_obses,
        parsed_actions,
        target_distribution,
        weights,
        key,
        diagnostics,
    ):
        rprloss = self._represetation_loss(params, target_params, obses, actions, filled, key)
        distribution = jnp.take_along_axis(
            self.get_q(params, parsed_obses, key), parsed_actions, axis=1
        )[:, 0]
        centropy = -jnp.sum(target_distribution * jnp.log(distribution + 1e-6), axis=1)
        mean_centropy = jnp.mean(centropy * weights)
        total_loss = mean_centropy + self.spr_weight * rprloss
        if not diagnostics:
            return total_loss, (centropy, mean_centropy, rprloss, {})
        value_support = self._value_support()
        q_values = jnp.sum(distribution * value_support, axis=1)
        target_values = jnp.sum(target_distribution * value_support, axis=1)
        return total_loss, (
            centropy,
            mean_centropy,
            rprloss,
            {
                **array_metrics(q_values, "loss/q"),
                **array_metrics(target_values, "loss/target"),
                **td_metrics(q_values, target_values),
                **categorical_metrics(distribution, target_distribution, value_support),
                "loss/unweighted_loss": jnp.mean(centropy),
                "loss/total_loss": total_loss,
                "loss/weighted_rprloss": self.spr_weight * rprloss,
            },
        )

    def _represetation_loss(self, params, target_params, obses, actions, filled, key):
        initial_obs = jax.tree.map(lambda value: value[:, 0], obses)
        target_obs = jax.tree.map(lambda value: value[:, 1:], obses)
        initial_features = self.preproc(params, key, initial_obs)  # B x D
        target_features = jax.vmap(self.preproc, in_axes=(None, None, 1), out_axes=1)(
            target_params, key, target_obs
        )  # B x K x D
        target_projection = jax.vmap(self.projection, in_axes=(None, None, 1), out_axes=1)(
            target_params, key, target_features
        )  # B x K x D
        target_projection = target_projection / jnp.linalg.norm(
            target_projection, axis=-1, keepdims=True
        )  # normalize

        def body(current_features, action):
            action = jax.nn.one_hot(jnp.squeeze(action), self.action_size[0])
            current_features = self.transition(params, key, current_features, action)
            return current_features, current_features

        actions = jnp.swapaxes(actions, 0, 1)
        filled = jnp.swapaxes(filled, 0, 1)
        target_projection = jnp.swapaxes(target_projection, 0, 1)
        _, current_features = jax.lax.scan(
            body,
            initial_features,
            actions,
        )
        current_projection = jax.vmap(self.projection, in_axes=(None, None, 1), out_axes=1)(
            params, key, current_features
        )
        current_projection = jax.vmap(self.prediction, in_axes=(None, None, 1), out_axes=1)(
            params, key, current_projection
        )
        current_projection = current_projection / jnp.linalg.norm(
            current_projection, axis=-1, keepdims=True
        )  # normalize
        cosine_similarity = 1.0 - jnp.sum(current_projection * target_projection, axis=-1)
        return jnp.mean(cosine_similarity * filled)

    def _target(
        self,
        params,
        target_params,
        obses,
        actions,
        rewards,
        nxtobses,
        not_terminateds,
        gammas,
        key,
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
            gamma=gammas,
            backend=backend,
            online_next_dists=online_next_dists,
            behavior_dists=behavior_dists,
            munchausen=munchausen,
            return_diagnostics=True,
        )

    def run_name_update(self, run_name):
        if self.scaled_by_reset:
            run_name = "SR-" + run_name
        if self.munchausen:
            run_name = "M-" + run_name
        if self.off_policy_fix:
            n_step_str = "OF_"
            run_name = n_step_str + run_name
        return run_name
