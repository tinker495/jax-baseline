import math
import statistics
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager
from itertools import chain, pairwise
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jaxbl.core.checkpoint_state import ACCheckpointState
from jaxbl.core.checkpoint_store import CheckpointStore, checkpoint_store_or_default
from jaxbl.core.env_info import get_local_env_info, infer_action_meta
from jaxbl.core.env_protocols import (
    CompiledStep,
    CompiledVectorizedEnv,
    batch_observation,
    log_environment_metrics,
    vector_autoreset_mask,
)
from jaxbl.core.epoch_buffer import (
    DeviceEpochState,
    EpochBuffer,
    encode_transition_flags,
)
from jaxbl.core.eval import (
    _normalize_action_for_step,
    eval_due,
    evaluate_policy,
    record_and_test,
)
from jaxbl.core.normalization import (
    RunningMeanStd,
    apply_empirical,
    update_moments_masked,
)
from jaxbl.core.replay_protocol import select_replay_device
from jaxbl.core.rollout_frames import prepend_history, rollout_spec, split_observation
from jaxbl.core.rollout_stats import (
    DeviceEpisodeReports,
    EpisodeTracker,
    HostEpisodes,
    device_episode_step,
    with_stack_start,
)
from jaxbl.core.seeding import key_gen, set_global_seeds
from jaxbl.core.timeseries import (
    clear_invalid_rows,
    evaluate_series_values,
    extract_and_normalize,
    extract_windows,
)
from jaxbl.core.training_session import TrainingSession
from jaxbl.math.jax_utils import convert_normalized_obs, encode_shared
from jaxbl.math.policy_math import categorical_log_prob
from jaxbl.optim import OptimizerFactory, require_optimizer_factory


@jax.jit
def _sample_continuous(mu, std, key):
    return mu + std * jax.random.normal(key, mu.shape, dtype=mu.dtype)


@jax.jit
def _sample_discrete(log_probs, key):
    return jax.random.categorical(key, log_probs, axis=-1)[:, None]


def _continuous_log_prob(prob, action):
    mu, log_std = prob
    std = jnp.exp(log_std)
    return -(
        0.5 * jnp.sum(jnp.square((action - mu) / (std + 1e-7)), axis=-1, keepdims=True)
        + jnp.sum(log_std, axis=-1, keepdims=True)
        + 0.5 * math.log(2 * math.pi) * jnp.asarray(action.shape[-1], dtype=jnp.float32)
    )


@jax.jit
def _continuous_old_policy(policy, actions):
    mu, _, log_std = policy
    old_policy = (mu, jnp.broadcast_to(log_std, mu.shape))
    return _continuous_log_prob(old_policy, actions), old_policy


@jax.jit
def _device_rollout_step(
    state, transitions, rewards, terminateds, truncateds, autoreset, stack_start=None
):
    """Episode stats, live-transition count and flags for one device vector step, compiled once."""
    # Read before the episode step replaces it with the mask of the next step.
    active = ~state[2]
    transitions = transitions + jnp.sum(active, dtype=jnp.int32)
    flags = encode_transition_flags(terminateds, truncateds, active)
    if autoreset is None:
        autoreset = terminateds | truncateds
    stacked = len(state) == 4
    state, rewards, _, completed = device_episode_step(
        state[:3], rewards, terminateds, truncateds, autoreset
    )
    if stacked:
        state = with_stack_start(state, stack_start)
    return state, transitions, rewards, flags, completed


@jax.jit(donate_argnums=(0,), static_argnums=1)
def _device_rollout_advance(epoch, agent, row, episodes, transitions, result, policy):
    """Only the private epoch is disposable. Simulator arrays may be borrowed via DLPack."""
    episodes, transitions, rewards, flags, completed = _device_rollout_step(
        episodes,
        transitions,
        result.rewards,
        result.terminateds,
        result.truncateds,
        result.autoreset,
        result.stack_start,
    )
    epoch = epoch.advance(
        agent.buffer,
        row,
        rewards,
        flags,
        result.next_obs,
        episodes[3] if agent._stacked else None,
    )
    # At the cutoff there is no next policy until the update has run.
    sample = None if policy is None else agent._epoch_policy(result.next_obs, policy)
    return epoch, episodes, transitions, completed, sample


class Actor_Critic_Policy_Gradient_Family:
    _run_name = "A2C"
    _store_old_policy = False
    joint_optimization = False
    actor: Callable
    _get_actions: Callable
    _train_step: Callable[..., tuple]
    logger: AbstractContextManager

    def __init__(
        self,
        env_builder,
        model_builder_maker,
        num_workers=1,
        eval_eps=20,
        gamma=0.995,
        learning_rate=3e-4,
        batch_size=32,
        ent_coef=0.01,
        val_coef=0.25,
        use_entropy_adv_shaping=False,
        entropy_adv_shaping_kappa=2.0,
        log_interval=200,
        log_dir=None,
        _init_setup_model=True,
        policy_kwargs=None,
        seed=None,
        optimizer_factory: OptimizerFactory | None = None,
        lr_annealing=False,
        checkpoint_store: CheckpointStore | None = None,
        obs_rms_norm: bool = False,
        memory_backend: Literal["auto", "cpu", "gpu"] = "auto",
    ):
        if memory_backend not in ("auto", "cpu", "gpu"):
            raise ValueError("memory_backend must be 'auto', 'cpu', or 'gpu'")
        if use_entropy_adv_shaping and (not math.isfinite(ent_coef) or ent_coef < 0):
            raise ValueError("entropy shaping requires finite ent_coef >= 0")
        if use_entropy_adv_shaping and (
            not math.isfinite(entropy_adv_shaping_kappa) or entropy_adv_shaping_kappa <= 1
        ):
            raise ValueError("entropy shaping requires finite entropy_adv_shaping_kappa > 1")
        self.env_builder = env_builder
        self.model_builder_maker = model_builder_maker
        self.num_workers = num_workers
        self.eval_eps = eval_eps
        self.log_interval = log_interval
        self._last_log_step = 0
        self.policy_kwargs = policy_kwargs
        self.seed = 42 if seed is None else seed
        set_global_seeds(self.seed)
        self.key_seq = key_gen(self.seed)

        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.ent_coef = ent_coef
        self.val_coef = val_coef
        self.log_dir = log_dir
        self.use_entropy_adv_shaping = use_entropy_adv_shaping
        self.entropy_adv_shaping_kappa = entropy_adv_shaping_kappa
        self.optimizer_factory = require_optimizer_factory(optimizer_factory)
        self.lr_annealing = lr_annealing
        self.checkpoint_store = checkpoint_store_or_default(checkpoint_store)

        self.actor_params = None
        self.critic_params = None
        self.rollout_tracker = None
        self.optimizer = self._make_optimizer(self.learning_rate)

        self.get_env_setup()
        # Environment, its reset count and the episode state at the end of the last run.
        self._last_episodes: tuple | None = None
        # An explicit "cpu" keeps rollouts in host memory, so it rules out compiled ones.
        self._host_rollouts = memory_backend == "cpu"
        self._initial_reset: tuple[dict, dict] | None = None
        self.memory_device = None
        if memory_backend != "cpu":
            if self.env_type == "SingleEnv":
                self._initial_reset = self.env.reset()
                initial_obs = self._initial_reset[0]
            else:
                initial_obs = self.env.current_obs()
            self.memory_device = select_replay_device(initial_obs, required=memory_backend == "gpu")
        self.memory_backend: Literal["cpu", "gpu"] = (
            "gpu" if self.memory_device is not None else "cpu"
        )
        print("memory backend : ", self.memory_backend)
        self.obs_rms_norm = obs_rms_norm
        self._train_key = None  # Only minibatch learners carry a shuffle key.
        with jax.default_device(self.memory_device):
            self.obs_rms = (
                RunningMeanStd(epsilon=0.0, shapes=self.observation_space) if obs_rms_norm else None
            )
        # Control model initialization timing across children
        self._init_setup_model = _init_setup_model
        with jax.default_device(self.memory_device):
            if self._init_setup_model:
                self.setup_model()
            # Behavior-policy PRNG carry; drawn after model init so initial params are unchanged.
            self._action_key = next(self.key_seq)
        # Minibatches without a valid row since the last log download, counted on the device.
        self._no_skipped_updates = jax.device_put(np.zeros((), dtype=np.int32), self.memory_device)
        self._skipped_updates = self._no_skipped_updates
        if self._init_setup_model:
            # Updates return arrays committed to the rollout's device. Starting committed keeps
            # the first update from changing the signature of every compiled call.
            (
                self.actor_params,
                self.critic_params,
                self._optimizer_states,
                self._action_key,
                self._train_key,
                self._obs_rms_state,
            ) = jax.device_put(
                (
                    self.actor_params,
                    self.critic_params,
                    self._optimizer_states,
                    self._action_key,
                    self._train_key,
                    self._obs_rms_state,
                ),
                self.memory_device,
            )

    @property
    def _obs_rms_state(self):
        rms = self.obs_rms
        return None if rms is None else (rms.means, rms.vars, rms.count)

    @_obs_rms_state.setter
    def _obs_rms_state(self, state):
        if self.obs_rms is not None:
            self.obs_rms.means, self.obs_rms.vars, self.obs_rms.count = state

    @property
    def _obs_stats(self):
        """Statistics that acting uses until the next update, or None without normalization."""
        return None if self.obs_rms is None else self.obs_rms.stats

    @property
    def _acting_critic_params(self):
        """The critic that evaluates the acting observations for the next update.

        None with observation normalization: the update moves the statistics before it evaluates
        the rollout, so its values are not those of acting. None as well for a model without
        ``encode``: only that capability promises a critic that needs no PRNG key, and without it
        the critic would not share the CNN pass of the policy anyway.
        """
        reusable = self.obs_rms is None and hasattr(self.actor, "encode")
        return self.critic_params if reusable else None

    @property
    def _optimizer_states(self):
        # Keep the learner's two argument slots. None has no device leaves.
        if self.joint_optimization:
            return self.joint_opt_state, None
        return self.actor_opt_state, self.critic_opt_state

    @_optimizer_states.setter
    def _optimizer_states(self, states):
        if self.joint_optimization:
            self.joint_opt_state, _ = states
        else:
            self.actor_opt_state, self.critic_opt_state = states

    def _init_optimizer_states(self, init):
        if self.joint_optimization:
            self.joint_opt_state = init((self.actor_params, self.critic_params))
        else:
            self.actor_opt_state = init(self.actor_params)
            self.critic_opt_state = init(self.critic_params)

    def save_params(self, path):
        self.checkpoint_store.save(
            path,
            ACCheckpointState(
                actor_params=self.actor_params,
                critic_params=self.critic_params,
                obs_rms_state=self.obs_rms.to_state() if self.obs_rms is not None else None,
            ),
        )

    def load_params(self, path):
        state = self.checkpoint_store.restore(path)
        if not isinstance(state, ACCheckpointState):
            raise TypeError("Expected ACCheckpointState with observation-normalization state")
        obs_rms = (
            RunningMeanStd.from_state(state.obs_rms_state, device=self.memory_device)
            if state.obs_rms_state is not None
            else None
        )
        if obs_rms is not None and (
            obs_rms.means.keys() != self.observation_space.keys()
            or any(
                obs_rms.means[key].shape != tuple(shape)
                for key, shape in self.observation_space.items()
            )
        ):
            raise ValueError("Checkpoint observation statistics do not match the environment")
        self.actor_params = jax.device_put(state.actor_params, self.memory_device)
        self.critic_params = jax.device_put(state.critic_params, self.memory_device)
        self.obs_rms = obs_rms
        self.obs_rms_norm = obs_rms is not None

    def get_memory_setup(self):
        self.buffer = EpochBuffer(
            self.batch_size,
            self.observation_space,
            self.worker_size,
            [1] if self.action_type == "discrete" else self.action_size,
            memory_backend=self.memory_backend,
            memory_device=self.memory_device,
            series_spec=self._series_spec,
        )

    def get_env_setup(self):
        # Use helper to standardize environment info
        (
            self.env,
            self.eval_env,
            self.observation_space,
            self.action_size,
            self.worker_size,
            self.env_type,
            action_type,
        ) = get_local_env_info(
            self.env_builder,
            self.num_workers,
            seed=self.seed,
            include_action_type=True,
            capture_terminal_obs=False,  # Timeouts bootstrap from V(s_t).
        )

        self._series_spec = rollout_spec(
            self.observation_space, getattr(self.env, "frame_stack", None)
        )
        self._stacked = any(view.window > 1 for view in self._series_spec.values())
        self.action_type, self.conv_action = infer_action_meta(action_type)

        print("observation size : ", self.observation_space)
        print("action size : ", self.action_size)
        print("worker_size : ", self.worker_size)
        print("-------------------------------------------------")
        if self.action_type == "discrete":
            self._get_actions = self._get_actions_discrete
            self.get_logprob = self.get_logprob_discrete
            self._actor_loss = self._actor_loss_discrete
        elif self.action_type == "continuous":
            self._get_actions = self._get_actions_continuous
            self.get_logprob = self.get_logprob_continuous
            self._actor_loss = self._actor_loss_continuous

    def setup_model(self):
        pass

    def train_step(self, steps, logger_run=None, log_interval=None, batch=None):
        """Update from ``batch``, or from the rollout in ``self.buffer`` without one."""
        diagnostics = self._metrics_due(steps, logger_run, log_interval)
        if batch is None:
            batch = self.buffer.get_series()
        result = self._train_step(
            self.actor_params,
            self.critic_params,
            *self._optimizer_states,
            self._train_key,
            self._skipped_updates,
            obs_rms_state=self._obs_rms_state,
            diagnostics=diagnostics,
            **jax.device_put(batch, self.memory_device),
        )
        if self.obs_rms is not None:
            result, self._obs_rms_state = result
        *state, self._skipped_updates, metrics = result
        if self._train_key is not None:
            self._train_key = state.pop()
        self.actor_params, self.critic_params, *self._optimizer_states = state
        if diagnostics:
            self._log_train_metrics(metrics, steps, logger_run)
        return metrics["loss/critic_loss"]

    def _metrics_due(self, steps, logger_run, log_interval):
        """Host-side schedule for the static ``diagnostics`` flag of the next update.

        Only updates whose metrics are logged compute diagnostics; the others return
        just the critic loss the progress bar reads.
        """
        interval = self.log_interval if log_interval is None else log_interval
        return bool(logger_run) and steps - self._last_log_step >= interval

    def _log_train_metrics(self, metrics, steps, logger_run):
        self._last_log_step = steps
        for name, value in jax.device_get(metrics).items():
            logger_run.log_metric(name, value, steps)

    def _get_actions_discrete(self, actor_params, obses, key=None) -> jnp.ndarray:
        return jax.nn.log_softmax(self.actor(actor_params, key, convert_normalized_obs(obses)))

    def _get_actions_continuous(
        self, actor_params, obses, key=None
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        mu, log_std = self.actor(actor_params, key, convert_normalized_obs(obses))
        return mu, jnp.exp(log_std), log_std

    def _rollout_observation(self, obs):
        """Share a host observation's upload between acting and GPU rollout storage."""
        if self.memory_backend == "gpu" and not isinstance(next(iter(obs.values())), jax.Array):
            return jax.device_put(obs, self.memory_device)
        return obs

    def sample_actions(self, obs, device_env, *, evaluate=False):
        """Run the compiled behavior-action stage once for one env step.

        Returns ``(actions, step_actions, old_policy)``: unclipped actions and the
        old-policy snapshot for the rollout buffer, and the env-ready actions. With
        ``evaluate``, the values that the update can reuse follow, or None if it cannot.
        The observation enters with one ``device_put``; results leave with one
        ``device_get`` unless both buffer and env keep device arrays.
        """
        actions, step_actions, old_policy, self._action_key, *values = self._sample_actions(
            self.actor_params,
            jax.device_put(obs, self.memory_device),
            self._action_key,
            self._obs_stats,
            self._acting_critic_params if evaluate else None,
        )
        if evaluate and not values:
            values = [None]
        if self.memory_backend == "cpu":
            return jax.device_get((actions, step_actions, old_policy, *values))
        if not device_env:
            step_actions = jax.device_get(step_actions)
        return actions, step_actions, old_policy, *values

    @jax.jit(static_argnums=0)
    def _sample_actions(self, actor_params, obs, key, obs_stats=None, critic_params=None):
        """``(actions, step_actions, old_policy, key)``, and with ``critic_params`` the values.

        The values ``(W,)`` come from the image features of the policy, without another CNN pass.
        """
        key, sample_key = jax.random.split(key)
        features = encode_shared(self.actor, actor_params, None, self._model_inputs(obs, obs_stats))
        policy = self._get_actions(actor_params, features)
        if self.action_type == "discrete":
            actions = _sample_discrete(policy, sample_key)
            old_policy = (categorical_log_prob(policy, actions), policy)
            step_actions = actions
        else:
            mu, std, _ = policy
            actions = _sample_continuous(mu, std, sample_key)
            old_policy = _continuous_old_policy(policy, actions)
            step_actions = self.conv_action(actions)
        result = actions, step_actions, old_policy if self._store_old_policy else None, key
        if critic_params is None:
            return result
        return *result, self.critic(critic_params, actor_params, None, features)[..., 0]

    def _epoch_policy(self, obs, policy):
        """Keep the sampled row together until its reward arrives.

        Returning the same outputs as standalone acting also keeps the sampled
        action used by the log probability at the same floating-point precision.
        """
        actor, key, stats, critic = policy
        actions, step_actions, old_policy, key, *values = self._sample_actions(
            actor, obs, key, stats, critic
        )
        row = {"actions": actions}
        if old_policy is not None:
            row["old_policy"] = old_policy
        if values:
            (row["values"],) = values
        return row, (step_actions, key)

    @jax.jit(static_argnums=0)
    def _begin_epoch(self, obs, episode_start, policy):
        row, sample = self._epoch_policy(obs, policy)
        epoch = DeviceEpochState.start(self.buffer, obs, episode_start, row)
        return epoch, row, sample

    @staticmethod
    def _model_inputs(obses, obs_stats, valid=None):
        """Float model inputs from observations in their stored dtype, one row each.

        Centering moves the cleared rows away from 0, so rows that are not ``valid`` are cleared
        again: with a small variance they could overflow a model and turn its gradient into NaN.
        """
        inputs = convert_normalized_obs(apply_empirical(obses, obs_stats))
        if obs_stats is None or valid is None:
            return inputs
        return clear_invalid_rows(valid.reshape(-1), inputs)

    def _evaluate_rollout(
        self,
        actor_params,
        critic_params,
        key,
        obs_series,
        valid,
        obs_rms_state,
        episode_starts=None,
        acting_values=None,
    ):
        """Read a rollout with one critic pass over each stored observation.

        ``acting_values`` ``(W, T)`` are those of the steps at these parameters. They leave only
        the final bootstrap to evaluate, unless new observation statistics change every input.

        Returns the observations of the steps, flattened to one row each and still in their stored
        dtype, the worker-major values of these observations and of the entries after them, and the
        statistics that include the valid steps, which normalize everything in this update.
        """
        # The entry after the last step belongs to no step. It only serves as the final bootstrap.
        stored = jnp.pad(valid, ((0, 0), (0, 1)), constant_values=True)
        # Minibatch updates without RMS never consume the flat states below, so
        # XLA eliminates them. The critic batches directly from the compact series.
        states = obs_series
        spec = self._series_spec
        if episode_starts is not None:
            states = extract_and_normalize(
                obs_series,
                spec,
                range(valid.shape[1] + 1),
                convert_uint8=False,
                episode_starts=episode_starts,
            )
        # A reset-only row can supply a frame to a later stack after a life loss.
        # Clear invalid states only after reconstruction, before either model reads them.
        states = clear_invalid_rows(stored, states)
        obses = {name: value[:, :-1] for name, value in states.items()}
        obs_stats = None
        if obs_rms_state is not None:
            obs_rms_state = update_moments_masked(obses, valid, *obs_rms_state)
            obs_stats = obs_rms_state[:2]

        def critic(obses):
            return self.critic(
                critic_params, actor_params, key, self._model_inputs(obses, obs_stats)
            )

        obses = {key: value.reshape(-1, *value.shape[2:]) for key, value in obses.items()}
        if acting_values is not None and obs_rms_state is None:
            values = clear_invalid_rows(valid, acting_values)[..., None]
            final = extract_windows(obs_series, spec, valid.shape[1], episode_starts=episode_starts)
            next_values = jnp.concatenate((values[:, 1:], critic(final)[:, None]), axis=1)
            return obses, values, next_values, obs_rms_state

        # As float32, all pixels of a rollout would take more memory than anything else here.
        pixels = any(value.dtype == jnp.uint8 for value in obs_series.values())
        batch_size = (getattr(self, "minibatch_size", None) or 256) if pixels else None
        values, next_values = evaluate_series_values(
            critic,
            obs_series,
            spec,
            batch_size=batch_size,
            episode_starts=episode_starts,
            valid=stored,
        )
        return obses, clear_invalid_rows(valid, values), next_values, obs_rms_state

    @jax.jit(static_argnums=0)
    def _compiled_rollout(self, actor_params, obs_stats, carry, critic_params=None):
        """Act and step the environment ``batch_size`` times, with ``critic_params`` also evaluate.

        Returns the carry, the batch that ``EpochBuffer.get_series`` would return for these steps,
        and the episode rows.
        """

        def step(carry, _):
            env_state, obs, key, episode_state, transitions = carry
            batch, (step_actions, key) = self._epoch_policy(
                obs, (actor_params, key, obs_stats, critic_params)
            )
            env_state, result = self.env.compiled_step(env_state, step_actions)
            next_episodes, transitions, rewards, flags, completed = _device_rollout_step(
                episode_state,
                transitions,
                result.rewards,
                result.terminateds,
                result.truncateds,
                result.autoreset,
                self._stack_start(result.stack_start),
            )
            batch.update(rewards=rewards, flags=flags)
            # The full stack stays in the acting carry. The scan output holds only one frame.
            if self._stacked:
                batch["episode_starts"] = episode_state[3]
            batch["obs_series"], _ = split_observation(obs, self._series_spec)
            carry = env_state, result.next_obs, key, next_episodes, transitions
            return carry, (batch, completed)

        # The first acting observation already includes the F-1 frames carried across rollouts.
        _, history = split_observation(carry[1], self._series_spec, first=True)
        carry, (batch, completed) = jax.lax.scan(step, carry, None, length=self.batch_size)
        final, _ = split_observation(carry[1], self._series_spec)
        batch = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), batch)
        series = jax.tree.map(
            lambda x, end: jnp.concatenate((x, end[:, None]), axis=1), batch["obs_series"], final
        )
        batch["obs_series"] = prepend_history(jnp, series, history)
        if history:
            batch["episode_starts"] = jnp.concatenate(
                (batch["episode_starts"], carry[3][3][:, None]), axis=1
            )
        return carry, batch, completed

    def _policy_actions(self, obs):
        """Deterministic env-ready actions for evaluation and testing.

        Actions stay on device only for envs that return device observations.
        """
        actions = self._eval_actions(
            self.actor_params,
            jax.device_put(obs, self.memory_device),
            self._obs_stats,
        )
        return (
            actions if isinstance(next(iter(obs.values())), jax.Array) else jax.device_get(actions)
        )

    @jax.jit(static_argnums=0)
    def _eval_actions(self, actor_params, obs, obs_stats=None):
        policy = self._get_actions(actor_params, apply_empirical(obs, obs_stats))
        if self.action_type == "discrete":
            return jnp.argmax(policy, axis=1, keepdims=True)
        return self.conv_action(policy[0])

    def get_logprob_discrete(self, logits, action, key, out_prob=False):
        log_probs = jax.nn.log_softmax(logits)
        log_prob = categorical_log_prob(log_probs, action)
        return (log_probs, log_prob) if out_prob else log_prob

    def get_logprob_continuous(self, prob, action, key, out_prob=False):
        log_prob = _continuous_log_prob(prob, action)
        return (prob, log_prob) if out_prob else log_prob

    def _actor_loss_continuous(self):
        raise NotImplementedError

    def _actor_loss_discrete(self):
        raise NotImplementedError

    def _download_progress(self, progress, losses=()):
        """Download ``losses``, and in the same call the updates to take off ``progress``.

        The loop counts every planned minibatch, but one without a valid row makes no update.
        """
        losses, skipped = jax.device_get((tuple(losses), self._skipped_updates))
        progress.update_steps -= int(skipped)
        self._skipped_updates = self._no_skipped_updates
        return [float(loss) for loss in losses]

    def description(self, losses, eval_result=None):
        description = ""
        if eval_result is not None:
            for k, v in eval_result.items():
                description += f"{k} : {v:8.2f}, "

        description += f"loss : {statistics.fmean(losses):.3f}"

        description += self._rollout_pbar_suffix()

        return description

    def _rollout_pbar_suffix(self):
        """Pbar fragment with the rollout window-mean reward (empty until the
        first training episode completes)."""
        if self.rollout_tracker is None:
            return ""
        fragment = self.rollout_tracker.describe()
        return f", {fragment}" if fragment else ""

    def run_name_update(self, run_name):
        return run_name

    def _make_optimizer(self, learning_rate):
        return self.optimizer_factory(learning_rate)

    def _optimizer_updates_per_train_step(self):
        rollout_size = max(1, int(self.batch_size) * int(self.worker_size))
        minibatch_size = getattr(self, "minibatch_size", None)
        minibatches = (
            max(1, int(math.ceil(rollout_size / int(minibatch_size))))
            if minibatch_size is not None
            else 1
        )
        return max(1, int(getattr(self, "epoch_num", 1)) * minibatches)

    def _lr_annealing_transition_steps(self, total_timesteps):
        # Optax schedules tick per optimizer update, so translate env timesteps
        # through the current on-policy rollout/epoch/minibatch update geometry.
        rollout_size = max(1, int(self.batch_size) * int(self.worker_size))
        train_steps = max(1, int(total_timesteps) // rollout_size)
        return train_steps * self._optimizer_updates_per_train_step()

    def prepare_run(self, total_timesteps):
        if not self.lr_annealing or self.actor_params is None:
            return

        schedule = optax.linear_schedule(
            init_value=self.learning_rate,
            end_value=0.0,
            transition_steps=self._lr_annealing_transition_steps(total_timesteps),
        )
        self.optimizer = self._make_optimizer(schedule)
        # Compiled because this runs inside learn(): eager init uploads its constants implicitly.
        init = jax.jit(self.optimizer.init)
        with jax.default_device(self.memory_device):
            self._init_optimizer_states(init)

    def run_training_loop(self, ctx):
        with jax.default_device(self.memory_device):
            if self.env_type == "SingleEnv":
                self.learn_SingleEnv(ctx)
            if self.env_type == "VectorizedEnv":
                self.learn_VectorizedEnv(ctx)

    def learn(
        self,
        total_timesteps,
        callback=None,
        log_interval=1000,
        experiment_name=None,
        run_name=None,
        eval_num=100,
        logger_factory=None,
        progress_factory=None,
        record_test_fn=None,
    ):
        if experiment_name is None:
            experiment_name = self._run_name
        if run_name is None:
            run_name = self._run_name
        return TrainingSession().run(
            self,
            total_timesteps,
            callback,
            log_interval,
            experiment_name,
            run_name,
            eval_num,
            logger_factory=logger_factory,
            progress_factory=progress_factory,
            record_test_fn=record_test_fn,
        )

    def learn_SingleEnv(self, ctx):
        obs, _ = self.env.reset() if self._initial_reset is None else self._initial_reset
        self._initial_reset = None
        starts = np.ones(1, bool) if self._stacked else None
        device_env = isinstance(next(iter(obs.values())), jax.Array)
        obs = self._rollout_observation(batch_observation(obs))
        # A run that was interrupted, or ended between two updates, leaves rows behind.
        self.buffer.clear()
        self.lossque = deque(maxlen=10)
        self.rollout_tracker = EpisodeTracker(ctx.logger_run.log_metric, ctx.log_interval)
        eval_result = None
        score = 0.0
        eplen = 0
        steps = 0
        last_log_step = 0
        for steps in ctx.pbar:
            actions, step_actions, old_policy, values = self.sample_actions(
                obs, device_env, evaluate=True
            )
            next_obs, reward, terminated, truncated, _ = self.env.step(
                _normalize_action_for_step(step_actions)
            )
            ctx.progress.env_steps += 1
            log_due = steps - last_log_step >= ctx.log_interval
            log_environment_metrics(self.env, ctx.logger_run, steps, flush=log_due)
            if log_due:
                last_log_step = steps
            self.buffer.add(
                obs,
                actions,
                [reward],
                # The explicit reset below leaves no reset-only row.
                flags=encode_transition_flags(np.array([terminated]), np.array([truncated]), True),
                old_policy=old_policy,
                values=values,
                episode_start=starts,
            )
            if self._stacked:
                starts = np.array([terminated or truncated])
            score += float(reward)
            eplen += 1
            if terminated or truncated:
                next_obs, _ = self.env.reset()
            obs = self._rollout_observation(batch_observation(next_obs))

            if terminated or truncated:
                self.rollout_tracker.record(
                    steps,
                    episode_reward=score,
                    episode_length=eplen,
                    timeout=float(truncated),
                )
                score = 0.0
                eplen = 0

            if (steps + 1) % self.batch_size == 0:
                self.buffer.finish(obs, episode_start=starts)
                loss = self.train_step(
                    steps, logger_run=ctx.logger_run, log_interval=ctx.log_interval
                )
                ctx.progress.update_steps += self._optimizer_updates_per_train_step()
                self.lossque.append(loss)

            if eval_due(steps, ctx.eval_freq):
                eval_result = self.eval(ctx, steps)

            if log_due and len(self.lossque) > 0:
                losses = self._download_progress(ctx.progress, self.lossque)
                ctx.pbar.set_description(self.description(losses, eval_result))
            if log_due:
                ctx.progress.log(ctx.logger_run, steps)
        log_environment_metrics(self.env, ctx.logger_run, steps)
        self._download_progress(ctx.progress)
        ctx.progress.log(ctx.logger_run, steps)

    def _stack_start(self, mask):
        if mask is None and getattr(self.env, "stack_spans_resets", False):
            raise ValueError("An environment whose stacks span resets must supply stack_start")
        return mask

    def _resume_episodes(self):
        """Host episode state and, for frame stacks, the current start mask.

        Episodes that the last run left open go on, unless the environment was reset. Above all, a
        worker whose episode just ended still has its reset-only step ahead.
        """
        last, self._last_episodes = self._last_episodes, None
        if last is not None:
            env, reset_count, state = last
            if env is self.env and reset_count == env.reset_count:
                return state
        state = (
            np.zeros(self.worker_size, dtype=np.float64),
            np.zeros(self.worker_size, dtype=np.int32),
            np.zeros(self.worker_size, dtype=bool),
        )
        return with_stack_start(state, None) if self._stacked else state

    def _keep_episodes(self, state):
        """Let the next run continue the episodes, if the environment tells when it was reset."""
        reset_count = getattr(self.env, "reset_count", None)
        if reset_count is not None:
            self._last_episodes = self.env, reset_count, jax.device_get(state)

    def _device_episode_state(self):
        """Device state of ``device_episode_step``, and the zero of the transition count."""
        scores, *rest = self._resume_episodes()
        return jax.device_put(
            ((scores.astype(np.float32), *rest), np.zeros((), dtype=np.int32)),
            self.memory_device,
        )

    def _step_without_training(self, ctx, steps, episodes):
        """Take the steps after the last whole rollout from the host and add them to ``episodes``."""
        for step in steps:
            _, step_actions, _ = self.sample_actions(self.env.current_obs(), device_env=False)
            self.env.step(step_actions)
            _, rewards, terminateds, truncateds, infos = self.env.get_result()
            autoreset = vector_autoreset_mask(self.env, terminateds, truncateds, infos)
            active = episodes.step(
                step,
                rewards,
                terminateds,
                truncateds,
                autoreset,
                self._stack_start(infos.get("stack_start")) if self._stacked else None,
            )
            ctx.progress.env_steps += int(active.sum())
            log_environment_metrics(self.env, ctx.logger_run, step, flush=False)

    def _learn_compiled_rollouts(self, ctx):
        """``learn_VectorizedEnv`` with one compiled call for each whole rollout.

        A rollout runs at its last step, right before its update, and logs follow whole rollouts.
        Steps left over after the last whole rollout cannot train and run one by one at the end.
        """
        self.rollout_tracker = EpisodeTracker(ctx.logger_run.log_metric, ctx.log_interval)
        self.lossque = deque(maxlen=10)
        reports = DeviceEpisodeReports(
            self.rollout_tracker.record,
            self.worker_size,
            ctx.log_interval,
            self.memory_device,
            rollout_steps=self.batch_size,
        )
        episode_state, no_transitions = self._device_episode_state()
        transitions = no_transitions
        leftover_episodes = None
        rollout_size = self.batch_size * self.worker_size
        eval_result = None
        last_log_step = 0
        end = object()
        compiled_steps = False
        try:
            env_state, obs = self.env.begin_compiled_steps(self.memory_device)
            compiled_steps = True
            # Compile now what leftover steps need, not at the end of training. The result is dropped.
            # The explicit None is part of the signature that ``sample_actions`` calls it with.
            self._sample_actions(self.actor_params, obs, self._action_key, self._obs_stats, None)
            for steps, next_step in pairwise(chain(ctx.pbar, (end,))):
                train_due = (steps + self.worker_size) % rollout_size == 0
                if train_due:
                    carry = env_state, obs, self._action_key, episode_state, transitions
                    carry, batch, completed = self._compiled_rollout(
                        self.actor_params, self._obs_stats, carry, self._acting_critic_params
                    )
                    env_state, obs, self._action_key, episode_state, transitions = carry
                    first_step = steps - (self.batch_size - 1) * self.worker_size
                    reports.add(np.arange(first_step, steps + 1, self.worker_size), completed)
                    loss = self.train_step(
                        steps, logger_run=ctx.logger_run, log_interval=ctx.log_interval, batch=batch
                    )
                    # Free the frames before the next rollout allocates its own.
                    del batch
                    ctx.progress.update_steps += self._optimizer_updates_per_train_step()
                    self.lossque.append(loss)

                # Before the last step of a rollout, the policy is still the one that acts in it.
                if eval_due(steps, ctx.eval_freq):
                    eval_result = self.eval(ctx, steps)

                log_due = train_due and steps - last_log_step >= ctx.log_interval
                if log_due or next_step is end:
                    last_log_step = steps
                    # One download for the episodes and everything that the environment measured.
                    count, env_state = reports.flush((transitions, env_state))
                    ctx.progress.env_steps += int(count)
                    transitions = no_transitions
                    self.env.end_compiled_steps(env_state, obs)
                    compiled_steps = False
                    if next_step is end and not train_due:
                        leftover = range(steps - steps % rollout_size, steps + 1, self.worker_size)
                        leftover_episodes = HostEpisodes(
                            self.rollout_tracker.record, jax.device_get(episode_state)
                        )
                        self._step_without_training(ctx, leftover, leftover_episodes)
                    log_environment_metrics(self.env, ctx.logger_run, steps)
                    losses = self._download_progress(ctx.progress, self.lossque)
                    if losses:
                        ctx.pbar.set_description(self.description(losses, eval_result))
                    ctx.progress.log(ctx.logger_run, steps)
                    if next_step is not end:
                        env_state, obs = self.env.begin_compiled_steps(self.memory_device)
                        compiled_steps = True
        finally:
            # The next run continues from here, also after an interruption.
            if compiled_steps:
                self.env.end_compiled_steps(env_state, obs)
            self._keep_episodes(
                episode_state if leftover_episodes is None else leftover_episodes.state
            )

    def learn_VectorizedEnv(self, ctx):
        if (
            not self._host_rollouts
            and isinstance(self.env, CompiledVectorizedEnv)
            and self.env.supports_compiled_steps(self._action_key.device.platform)
        ):
            self._learn_compiled_rollouts(ctx)
            return
        # A run that was interrupted, or ended between two updates, leaves rows behind.
        self.buffer.clear()
        self.rollout_tracker = EpisodeTracker(ctx.logger_run.log_metric, ctx.log_interval)
        obs = self.env.current_obs()
        device_rollout = self.memory_backend == "gpu" and isinstance(
            next(iter(obs.values())), jax.Array
        )
        device_state = transitions = None
        if device_rollout:
            # Episode state and the live-transition count stay on device between log downloads.
            device_state, no_transitions = self._device_episode_state()
            transitions = no_transitions
            reports = DeviceEpisodeReports(
                self.rollout_tracker.record, self.worker_size, ctx.log_interval, self.memory_device
            )
        else:
            episodes = HostEpisodes(self.rollout_tracker.record, self._resume_episodes())

        def step_inputs(result):
            _, rewards, terminateds, truncateds, infos = result
            # The default done mask can run inside the device stage. Adapter overrides
            # may read environment-specific info that is not a JAX input.
            autoreset = None
            if not device_rollout or callable(getattr(self.env, "autoreset_mask", None)):
                autoreset = vector_autoreset_mask(self.env, terminateds, truncateds, infos)
            stack_start = self._stack_start(infos.get("stack_start")) if self._stacked else None
            return rewards, terminateds, truncateds, autoreset, stack_start

        def track_host(steps, obs, result):
            rewards, terminateds, truncateds, autoreset, stack_start = step_inputs(result)
            if isinstance(rewards, jax.Array):
                # A device simulator's step leaves the device here, in one explicit download.
                obs, rewards, terminateds, truncateds, autoreset, stack_start = jax.device_get(
                    (obs, rewards, terminateds, truncateds, autoreset, stack_start)
                )
            active = episodes.step(steps, rewards, terminateds, truncateds, autoreset, stack_start)
            ctx.progress.env_steps += int(active.sum())
            return obs, rewards, encode_transition_flags(terminateds, truncateds, active)

        def recover(steps, result):
            nonlocal device_state
            if device_rollout:
                device_state, *_ = _device_rollout_step(
                    device_state, transitions, *step_inputs(result)
                )
            else:
                track_host(steps, {}, result)

        def policy():
            return self.actor_params, self._action_key, self._obs_stats, self._acting_critic_params

        def begin(obs):
            if device_rollout:
                start = device_state[3] if self._stacked else None
                epoch, row, (step_actions, self._action_key) = self._begin_epoch(
                    obs, start, policy()
                )
                return epoch, row, step_actions
            actions, step_actions, old_policy, values = self.sample_actions(
                obs, False, evaluate=True
            )
            return None, (actions, old_policy, values), step_actions

        self.lossque = deque(maxlen=10)
        eval_result = None
        # Workers that ended an episode last step emit an autoreset dummy step
        # (action ignored, reward 0, fresh obs). On-policy rollouts have a fixed
        # per-worker length, so the dummy can't be dropped; instead flag it
        # invalid, and the learner excludes it from every loss and statistic.
        # The episode state carries this over rollout boundaries, chains it off the *real* env
        # dones, and also keeps the dummy out of the rollout episode stats.

        # Pipeline the async env between updates. At an update boundary, delay
        # the next send until train_step finishes so the new rollout cannot start
        # with an action sampled from the previous policy. Pair each step with its
        # successor so the final iteration does not leave an env result pending.
        end = object()
        first = True
        steps = 0
        last_log_step = 0
        result = None  # Received, but not part of the episodes yet.
        in_flight = False
        try:
            obs = self._rollout_observation(obs)
            epoch, pending, step_actions = begin(obs)
            for steps, next_step in pairwise(chain(ctx.pbar, (end,))):
                if first:
                    self.env.step(step_actions)
                    first = False
                in_flight = False
                result = self.env.get_result()
                log_due = steps - last_log_step >= ctx.log_interval
                log_environment_metrics(
                    self.env,
                    ctx.logger_run,
                    steps,
                    flush=log_due,
                )
                if log_due:
                    last_log_step = steps
                train_due = (steps + self.worker_size) % (self.batch_size * self.worker_size) == 0
                sample_next = not train_due and next_step is not end
                if device_rollout or train_due or sample_next:
                    action_observation = self._rollout_observation(self.env.current_obs())

                if device_rollout:
                    step = CompiledStep(action_observation, *step_inputs(result))
                    epoch, device_state, transitions, completed, sample = _device_rollout_advance(
                        epoch,
                        self,
                        pending,
                        device_state,
                        transitions,
                        step,
                        policy() if sample_next else None,
                    )
                    result = None
                    if sample_next:
                        pending, (step_actions, self._action_key) = sample
                        self.env.step(step_actions)
                        in_flight = True
                    reports.add(steps, completed)
                    if log_due or next_step is end:
                        ctx.progress.env_steps += int(reports.flush(transitions))
                        transitions = no_transitions
                else:
                    actions, old_policy, values = pending
                    if sample_next:
                        # Overlap the host buffer write with the next simulator step.
                        epoch, pending, step_actions = begin(action_observation)
                        self.env.step(step_actions)
                        in_flight = True
                    start = episodes.state[3] if self._stacked else None
                    obs, rewards, flags = track_host(steps, obs, result)
                    result = None
                    self.buffer.add(
                        obs,
                        actions,
                        rewards,
                        flags=flags,
                        old_policy=old_policy,
                        values=values,
                        episode_start=start,
                    )
                    if train_due:
                        self.buffer.finish(
                            action_observation,
                            episode_start=episodes.state[3] if self._stacked else None,
                        )

                if train_due:
                    loss = self.train_step(
                        steps,
                        logger_run=ctx.logger_run,
                        log_interval=ctx.log_interval,
                        batch=epoch.batch if device_rollout else None,
                    )
                    del epoch
                    ctx.progress.update_steps += self._optimizer_updates_per_train_step()
                    self.lossque.append(loss)
                    if next_step is not end:
                        epoch, pending, step_actions = begin(action_observation)
                        self.env.step(step_actions)
                        in_flight = True

                if next_step is not end:
                    obs = action_observation

                if eval_due(steps, ctx.eval_freq):
                    eval_result = self.eval(ctx, steps)

                if log_due and len(self.lossque) > 0:
                    losses = self._download_progress(ctx.progress, self.lossque)
                    ctx.pbar.set_description(self.description(losses, eval_result))
                if log_due:
                    ctx.progress.log(ctx.logger_run, steps)
        finally:
            # The next run continues where the environment is now, also after an interruption.
            if result is not None:
                recover(steps, result)
            if in_flight:
                recover(steps + self.worker_size, self.env.get_result())
            self._keep_episodes(device_state if device_rollout else episodes.state)
        log_environment_metrics(self.env, ctx.logger_run, steps)
        self._download_progress(ctx.progress)
        ctx.progress.log(ctx.logger_run, steps)

    def eval(self, ctx, steps):
        return evaluate_policy(
            self.eval_env,
            self.eval_eps,
            self._policy_actions,
            logger_run=ctx.logger_run,
            steps=steps,
        )

    def test(self, episode=10):
        with self.logger as logger_run:
            self.test_eval_env(logger_run, episode)

    def test_eval_env(self, logger_run, episode):
        record_test_fn = getattr(self, "record_test_fn", record_and_test)
        return record_test_fn(
            self.env_builder,
            logger_run,
            self._policy_actions,
            episode,
        )
