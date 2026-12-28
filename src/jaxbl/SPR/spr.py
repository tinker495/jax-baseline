from collections.abc import Callable
from copy import deepcopy
from functools import partial
from itertools import groupby
from typing import Any

import jax
import jax.numpy as jnp
import optax

from jaxbl.core.replay_protocol import (
    PriorityNeed,
    SelfPredictionReplayNeed,
    require_replay_factory,
)
from jaxbl.core.update_schedule import SCAN_UNROLL
from jaxbl.DQN.base_class import Q_Network_Family, device_update_count
from jaxbl.DQN.training import QNetTrainResult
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
from jaxbl.math.param_updates import (
    reset_tau_tree,
    scaled_by_reset_with_filter,
    soft_update,
    tree_random_normal_like,
)
from jaxbl.optim import optimizer_metrics


def _take_step(sequence, index):
    """``sequence[b, index[b]]`` for a B x K x H x W x C sequence and B x 1 indexes."""
    return jnp.take_along_axis(sequence, jnp.reshape(index, (-1, 1, 1, 1, 1)), axis=1)[:, 0]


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
    flat_chunks = True
    _uses_rng = True
    # Share of fresh weights a reset mixes in outside the Q-head, which it fully redraws.
    _reset_share = 0.2

    def __init__(
        self,
        env_builder: Callable,
        model_builder_maker,
        spr_weight=5.0,
        scaled_by_reset=False,
        categorial_bar_n=51,
        categorial_max=250,
        categorial_min=-250,
        hl_gauss: bool = False,
        **kwargs,
    ):

        self.shift_size = 4
        self.prediction_depth = 5
        self.scaled_by_reset = scaled_by_reset
        self.intensity_scale = 0.05
        self.spr_weight = float(spr_weight)
        self.categorial_bar_n = categorial_bar_n
        self.categorial_max = float(categorial_max)
        self.categorial_min = float(categorial_min)
        self.hl_gauss = hl_gauss
        if hl_gauss:
            self._run_name = "HL_GAUSS_" + self._run_name

        # Set SPR-specific defaults
        spr_kwargs: dict[str, Any] = {
            "exploration_fraction": 0,
            "exploration_final_eps": 0,
            "exploration_initial_eps": 0,
            "train_freq": 1,
            "double_q": True,
            "dueling_model": True,
            # n_step 3 is better than 10 in breakout. HL-Gauss has not been re-tuned and keeps
            # 10; align it only with experimental confirmation.
            "n_step": 10 if hl_gauss else 3,
            "prioritized_replay": True,
            "param_noise": True,
            "target_network_update_freq": 0,
            **kwargs,
        }

        super().__init__(env_builder, model_builder_maker, **spr_kwargs)

    def get_env_setup(self):
        super().get_env_setup()
        # The latent transition is convolutional, and `_train_step` indexes and augments
        # B x K x H x W x C sequences.
        if any(len(shape) != 3 for shape in self.observation_space.values()):
            self.env.close()
            if self.eval_env is not self.env:
                self.eval_env.close()
            raise ValueError(
                f"{type(self).__name__} requires image observations of shape (H, W, C), "
                f"got observation_space={self.observation_space}"
            )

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
        self.target_params = self._initial_target_params()
        if self._resets:
            self.reset_taus = reset_tau_tree(self.params, "qnet", self._reset_share)
            self.soft_reset_freq = 40000
        self.opt_state = self.optimizer.init(self.params)
        self._backend = make_distributional_backend(
            hl_gauss=self.hl_gauss,
            support_min=self.categorial_min,
            support_max=self.categorial_max,
            n_bins=self.categorial_bar_n,
        )

        # Use common JIT compilation
        self._compile_common_functions()

    def _initial_target_params(self):
        """Random target weights; HL-Gauss SPR has always copied the online ones instead."""
        if self.hl_gauss:
            return deepcopy(self.params)
        return tree_random_normal_like(next(self.key_seq), self.params)

    @property
    def _resets(self):
        """Whether updates periodically shrink-and-perturb the parameters."""
        return self.scaled_by_reset

    def get_behavior_params(self):
        """Learners that reset act with the smoother target_params, the others with params."""
        return self.target_params if self._resets else self.params

    def get_q(self, params, obses, key=None) -> jnp.ndarray:
        return self.model(params, key, self.preproc(params, key, obses))

    def _get_actions(self, params, obses, key=None) -> jnp.ndarray:
        return self._greedy_actions(self.get_q(params, convert_normalized_obs(obses), key))

    def _greedy_actions(self, dists) -> jnp.ndarray:
        return jnp.argmax(self._backend.action_values(dists), axis=1, keepdims=True)

    @property
    def _reset_period(self):
        """Shrink-and-perturb period, or ``None`` without resets."""
        return self.soft_reset_freq if self._resets else None

    def _return_schedule(self, steps):
        """n-step length and discount of the returns at update ``steps``."""
        return self.n_step, self.gamma

    def _compile_common_functions(self):
        super()._compile_common_functions()
        # One call scans a whole chunk; its reset positions and return horizon are part of
        # the executable.
        self._compiled_update = jax.jit(
            self._update, static_argnames=("diagnostics", "resets", "horizon")
        )
        self._compiled_action_churn = jax.jit(self._action_churn)

    def _updates_in(self, data):
        # `_train_step` scans every batch_size slice of `data` as its own update.
        return data["actions"].shape[0] // self.batch_size

    def _train_chunk(self, data, contexts):
        # One call runs the whole chunk: schedule from its first update, probe on its last.
        first, last = contexts[0], contexts[-1]
        if last.collect_diagnostics:
            # The churn probe reuses the device copy of the observations the update consumes.
            data = {**data, "obses": jax.device_put(data["obses"])}
        online_before, target_before = self.params, self.target_params
        result = QNetTrainResult.from_values(
            *self._run_update(
                self._compiled_update,
                data,
                diagnostics=first.diagnostics,
                resets=tuple(index for index, context in enumerate(contexts) if context.reset),
                horizon=self._return_horizon(first.train_steps_count),
            ),
            update_count=len(contexts),
        )
        if last.collect_diagnostics:
            result.report.metrics.update(
                self._action_churn_metrics(
                    online_before, target_before, data["obses"], len(contexts)
                )
            )
        return result

    def _train_from_replay(self, contexts, run):
        if not contexts[-1].collect_diagnostics:
            return run(contexts)
        # Probe on the first minibatch of the chunk, as with a host replay.
        batch = self.replay_buffer.peek(self.batch_size, self.prioritized_replay_beta0)
        online_before, target_before = self.params, self.target_params
        result = run(contexts)
        result.report.metrics.update(
            self._action_churn_metrics(online_before, target_before, batch["obses"], len(contexts))
        )
        return result

    def _update_plan(self, contexts):
        # Every update is its own `_train_step` call here, so a reset is always on index 0. The
        # longest return of the chunk bounds all of them and keeps its updates in one program.
        horizon = max(self._return_horizon(context.train_steps_count) for context in contexts)
        return tuple(
            (
                (
                    ("diagnostics", contexts[0].diagnostics),
                    ("resets", (0,) if reset else ()),
                    ("horizon", horizon),
                ),
                len(tuple(updates)),
            )
            for reset, updates in groupby(contexts, key=lambda context: context.reset)
        )

    def _action_churn_metrics(self, online_before, target_before, obses, updates):
        return {
            **self._compiled_action_churn(
                online_before, target_before, self.params, self.target_params, obses
            ),
            "loss/action_churn_updates_spanned": device_update_count(updates),
        }

    def _stack_depth(self, name: str, value: jax.Array) -> int:
        """Number of rolling frames to stack from ``value`` along its time axis."""
        channels = self.observation_space[name][-1]
        frame_channels = value.shape[-1]
        if channels % frame_channels != 0:
            raise ValueError(
                f"Observation {name!r} has {frame_channels} channels, "
                f"which does not divide observation_space channels {channels}"
            )
        return channels // frame_channels

    def _first_stacked_obs(self, name: str, value: jax.Array) -> jax.Array:
        """Step-0 stacked observation ``(B, H, W, C)`` from stacked or rolling-frame sequences."""
        stack_frames = self._stack_depth(name, value)
        if stack_frames == 1:
            return value[:, 0]
        frames = value[:, :stack_frames]  # B x F x H x W x C_frame
        batch_size, _, height, width, _ = frames.shape
        return jnp.transpose(frames, (0, 2, 3, 1, 4)).reshape(
            (batch_size, height, width, self.observation_space[name][-1])
        )

    def _action_churn(self, online_before, target_before, online_after, target_after, obses):
        """Greedy-action drift across one train call, on the first 32 sampled observations."""
        first_obses = {
            name: self._first_stacked_obs(name, value[:32]) for name, value in obses.items()
        }
        key = jax.random.PRNGKey(0)
        online_before, target_before, online_after, target_after = (
            self._get_actions(params, first_obses, key)
            for params in (online_before, target_before, online_after, target_after)
        )
        return {
            "loss/online_action_churn": jnp.mean(online_before != online_after),
            "loss/target_action_churn": jnp.mean(target_before != target_after),
            "loss/online_target_action_agreement": jnp.mean(online_after == target_after),
        }

    def _image_augmentation(self, obs, key, *, stack_frames: int = 1, step_indexes=None):
        """Random shift + intensity augmentation for stacked or rolling-frame sequences.

        Accepts either stacked sequences ``(B, K + 1, H, W, C)`` (``stack_frames == 1``) or
        compact rolling frames ``(B, K + F, H, W, C // F)`` (``stack_frames == F``), in either
        raw ``uint8`` or float format. Unique frames are padded once per sequence, and each
        requested timestep receives an independent random shift and intensity scale shared across
        its ``F`` stacked frames.
        """
        batch_size, num_frames, height, width, frame_channels = obs.shape
        num_valid_steps = num_frames - stack_frames + 1
        if num_valid_steps < 1:
            raise ValueError(
                f"Observation sequence has {num_frames} frames, "
                f"fewer than stack_frames={stack_frames}"
            )
        if step_indexes is None:
            step_indexes = jnp.arange(num_valid_steps, dtype=jnp.int32)
            steps_in_axis = None
            num_steps = num_valid_steps
        else:
            step_indexes = jnp.asarray(step_indexes, dtype=jnp.int32)
            if step_indexes.ndim == 1:
                steps_in_axis = None
                num_steps = step_indexes.shape[0]
            elif step_indexes.ndim == 2 and step_indexes.shape[0] == batch_size:
                steps_in_axis = 0
                num_steps = step_indexes.shape[1]
            else:
                raise ValueError(
                    f"step_indexes must have shape (S,) or ({batch_size}, S), "
                    f"got {step_indexes.shape}"
                )
        out_channels = stack_frames * frame_channels
        shift = self.shift_size

        def augment_window(padded, step_idx, win_key):
            h_key, w_key, intensity_key = jax.random.split(win_key, 3)
            top = jax.random.randint(h_key, (), 0, 2 * shift + 1)
            left = jax.random.randint(w_key, (), 0, 2 * shift + 1)
            window = jax.lax.dynamic_slice(
                padded,
                (step_idx, top, left, 0),
                (stack_frames, height, width, frame_channels),
            )
            if stack_frames == 1:
                stacked = window[0]
            else:
                stacked = jnp.transpose(window, (1, 2, 0, 3)).reshape((height, width, out_channels))
            if stacked.dtype == jnp.uint8:
                stacked = stacked.astype(jnp.float32) / 255.0
            else:
                stacked = stacked.astype(jnp.float32)
            noise = (
                1.0
                + jnp.clip(jax.random.normal(intensity_key, (1, 1, 1)), -2.0, 2.0)
                * self.intensity_scale
            )
            return stacked * noise

        def augment(sample_frames, sample_steps, sample_key):
            padded = jnp.pad(
                sample_frames,
                ((0, 0), (shift, shift), (shift, shift), (0, 0)),
                mode="constant",
            )
            step_keys = jax.random.split(sample_key, num_steps)
            return jax.vmap(augment_window, in_axes=(None, 0, 0))(padded, sample_steps, step_keys)

        return jax.vmap(augment, in_axes=(0, steps_in_axis, 0))(
            obs, step_indexes, jax.random.split(key, batch_size)
        )

    def _augment_train_obses(self, obses, last_idxs, key, *, horizon):
        """Normalize and augment only the timesteps consumed by one update.

        When ``horizon <= self.prediction_depth``, ``last_idxs + 1`` always falls inside
        ``1..prediction_depth``, so tail frames past ``prediction_depth`` are skipped.
        Otherwise each sample augments ``0..prediction_depth`` plus ``last_idxs + 1`` and
        reuses the prefix augmentation whenever ``last_idxs < self.prediction_depth``.
        """
        pred_depth = self.prediction_depth
        short_horizon = horizon <= pred_depth
        if short_horizon:
            step_indexes = None
            in_prefix = None
            clamped_last_idxs = None
        else:
            batch_size = last_idxs.shape[0]
            prefix_steps = jnp.broadcast_to(
                jnp.arange(pred_depth + 1, dtype=jnp.int32), (batch_size, pred_depth + 1)
            )
            step_indexes = jnp.concatenate((prefix_steps, last_idxs.astype(jnp.int32) + 1), axis=1)
            in_prefix = jnp.reshape(last_idxs < pred_depth, (-1, 1, 1, 1))
            clamped_last_idxs = jnp.minimum(last_idxs, pred_depth - 1)

        parsed_obses = {}
        target_obses = {}
        parsed_nxtobses = {}
        for (name, value), obs_key in zip(obses.items(), jax.random.split(key, len(obses))):
            stack_frames = self._stack_depth(name, value)
            prefix_frames = pred_depth + stack_frames
            if value.shape[1] < prefix_frames:
                raise ValueError(
                    f"Observation {name!r} has {value.shape[1]} frames, "
                    f"fewer than prediction_depth + stack_frames ({prefix_frames})"
                )
            max_frames = prefix_frames if short_horizon else horizon + stack_frames
            augmented = self._image_augmentation(
                value[:, :max_frames],
                obs_key,
                stack_frames=stack_frames,
                step_indexes=step_indexes,
            )
            parsed_obses[name] = augmented[:, 0]
            target_obs = augmented[:, 1 : pred_depth + 1]
            target_obses[name] = target_obs
            if short_horizon:
                parsed_nxtobses[name] = _take_step(target_obs, last_idxs)
            else:
                parsed_nxtobses[name] = jnp.where(
                    in_prefix,
                    _take_step(target_obs, clamped_last_idxs),
                    augmented[:, pred_depth + 1],
                )
        return parsed_obses, target_obses, parsed_nxtobses

    def get_last_idx(self, filled, n_step):
        """Index of the last step in each ``n_step`` return, and the mask of steps it sums."""
        parsed_filled = jnp.where(jnp.arange(self.n_step) < n_step, filled[:, : self.n_step], 0)
        last_idxs = jnp.argmax(
            parsed_filled * jnp.arange(1, self.n_step + 1), axis=1, keepdims=True
        )
        return last_idxs, parsed_filled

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
        horizon,
        diagnostics,
    ):
        actions = actions.astype(jnp.int32)
        not_terminateds = 1.0 - terminateds

        def split_chunks(value):
            return value.reshape((-1, self.batch_size, *value.shape[1:]))

        batched_obses = jax.tree.map(split_chunks, obses)
        batched_actions = split_chunks(actions)
        batched_rewards = split_chunks(rewards)
        batched_not_terminateds = split_chunks(not_terminateds)
        batched_filled = split_chunks(filled)
        if self.prioritized_replay:
            batched_weights = split_chunks(weights)
        else:
            batched_weights = jnp.ones(batched_actions.shape[:2])
        n_step, gamma = self._return_schedule(steps)
        gamma_steps = jnp.power(gamma, jnp.arange(self.n_step, dtype=jnp.float32))

        def f(updates, input, reset):
            params, target_params, opt_state, key = updates
            obses, actions, rewards, not_terminateds, filled, weights = input
            key, aug_key, subkey = jax.random.split(key, 3)
            last_idxs, parsed_filled = self.get_last_idx(filled, n_step)
            parsed_obses, target_obses, parsed_nxtobses = self._augment_train_obses(
                obses, last_idxs, aug_key, horizon=horizon
            )
            # The target network encodes steps 1..prediction_depth once; self-prediction and
            # a bootstrap that falls inside share them.
            target_features = jax.vmap(self.preproc, in_axes=(None, None, 1), out_axes=1)(
                target_params, key, target_obses
            )  # B x prediction_depth x feature
            nxt_target_features = (
                _take_step(target_features, last_idxs)
                if horizon <= self.prediction_depth
                else self.preproc(target_params, key, parsed_nxtobses)
            )
            parsed_actions = jnp.reshape(actions[:, 0], (-1, 1, 1))
            parsed_rewards = jnp.sum(
                rewards[:, : self.n_step] * gamma_steps * parsed_filled, axis=1, keepdims=True
            )
            parsed_not_terminateds = jnp.take_along_axis(not_terminateds, last_idxs, axis=1)
            parsed_gamma = (
                jnp.take_along_axis(jnp.expand_dims(gamma_steps, 0), last_idxs, axis=1) * gamma
            )
            target_distribution, target_metrics = self._target(
                params,
                target_params,
                parsed_obses,
                parsed_actions,
                parsed_rewards,
                parsed_nxtobses,
                nxt_target_features,
                parsed_not_terminateds,
                parsed_gamma,
                key,
            )
            (_, (centropy, qloss, rprloss, metrics)), grad = jax.value_and_grad(
                self._loss, has_aux=True
            )(
                params,
                target_params,
                target_features,
                actions[:, : self.prediction_depth],
                filled[:, : self.prediction_depth],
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
                    params, opt_state, self.optimizer, key, True, self.reset_taus
                )
            target_q = self._backend.action_values(target_distribution[:, None])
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
        target_features,
        actions,
        filled,
        parsed_obses,
        parsed_actions,
        target_distribution,
        weights,
        key,
        diagnostics,
    ):
        # One online encoder pass serves the Q-head and the latent rollout.
        features = self.preproc(params, key, parsed_obses)
        rprloss = self._represetation_loss(
            params, target_params, features, target_features, actions, filled, key
        )
        distribution = jnp.take_along_axis(
            self.model(params, key, features), parsed_actions, axis=1
        )[:, 0]
        centropy = -jnp.sum(target_distribution * jnp.log(distribution + 1e-6), axis=1)
        mean_centropy = jnp.mean(centropy * weights)
        total_loss = mean_centropy + self.spr_weight * rprloss
        if not diagnostics:
            return total_loss, (centropy, mean_centropy, rprloss, {})
        atoms = self._backend.atoms
        q_values = jnp.sum(distribution * atoms, axis=1)
        target_values = jnp.sum(target_distribution * atoms, axis=1)
        return total_loss, (
            centropy,
            mean_centropy,
            rprloss,
            {
                **array_metrics(q_values, "loss/q"),
                **array_metrics(target_values, "loss/target"),
                **td_metrics(q_values, target_values),
                **categorical_metrics(distribution, target_distribution, atoms),
                "loss/unweighted_loss": jnp.mean(centropy),
                "loss/total_loss": total_loss,
                "loss/weighted_rprloss": self.spr_weight * rprloss,
            },
        )

    def _represetation_loss(
        self, params, target_params, initial_features, target_features, actions, filled, key
    ):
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
        # Unrolled in full: as a loop, its stacked residuals become copies of several MB inside
        # XLA's recorded CUDA graphs, and re-addressing those can crash in libcuda (#161).
        _, current_features = jax.lax.scan(
            body, initial_features, actions, unroll=self.prediction_depth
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
        nxt_target_features,
        not_terminateds,
        gammas,
        key,
    ):
        behavior_dists = None
        munchausen = None
        if self.munchausen:
            behavior_dists = self.get_q(params if self.double_q else target_params, obses, key)
            munchausen = MunchausenSpec(
                alpha=self.munchausen_alpha, tau=self.munchausen_entropy_tau
            )

        return distributional_td_target(
            next_dists=self.model(target_params, key, nxt_target_features),
            actions=jnp.squeeze(actions, axis=2),
            reward=rewards,
            not_terminated=not_terminateds,
            gamma=gammas,
            backend=self._backend,
            online_next_dists=self.get_q(params, nxtobses, key) if self.double_q else None,
            behavior_dists=behavior_dists,
            munchausen=munchausen,
            return_diagnostics=True,
        )

    def run_name_update(self, run_name):
        if self.scaled_by_reset:
            run_name = "SR-" + run_name
        if self.munchausen:
            run_name = "M-" + run_name
        return run_name
