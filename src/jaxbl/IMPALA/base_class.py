"""Single-process IMPALA: an actor thread records the rollouts this thread learns from."""

import math
import statistics
from collections import deque
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from jaxbl.core.checkpoint_state import ACCheckpointState
from jaxbl.core.checkpoint_store import CheckpointStore, checkpoint_store_or_default
from jaxbl.core.env_info import prepare_actor_env
from jaxbl.core.env_protocols import ActorEnvAdapter
from jaxbl.core.host_acting import copy_to_host_device, host_acting_device
from jaxbl.core.rollout_frames import rollout_spec
from jaxbl.core.rollout_stats import TrainingProgress
from jaxbl.core.runtime_adapters import NoOpLogger, make_progress
from jaxbl.core.sebulba import Actor, Policy
from jaxbl.core.seeding import key_gen, set_global_seeds
from jaxbl.core.timeseries import evaluate_series_values, extract_and_normalize
from jaxbl.IMPALA.rollouts import ImpalaBatch, RolloutQueue
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.math.policy_math import categorical_log_prob
from jaxbl.math.returns import get_vtrace
from jaxbl.optim import OptimizerFactory, require_optimizer_factory


class IMPALA_Family:
    actor: Callable[..., Any]
    critic: Callable[..., Any]
    _train_step: Callable[..., tuple]
    _run_name = "IMPALA"
    _learn_log_interval = 1000

    def __init__(
        self,
        env_builder: ActorEnvAdapter,
        model_builder_maker,
        num_workers=1,
        buffer_size=0,
        gamma=0.995,
        lamda=0.95,
        learning_rate=3e-4,
        update_freq=100,
        batch_size=1024,
        sample_size=1,
        ent_coef=0.01,
        val_coef=0.25,
        use_entropy_adv_shaping=False,
        entropy_adv_shaping_kappa=2.0,
        rho_max=1.0,
        log_interval=100,
        log_dir=None,
        _init_setup_model=True,
        policy_kwargs=None,
        seed=None,
        optimizer_factory: OptimizerFactory | None = None,
        checkpoint_store: CheckpointStore | None = None,
    ):
        if use_entropy_adv_shaping and (not math.isfinite(ent_coef) or ent_coef < 0):
            raise ValueError("entropy shaping requires finite ent_coef >= 0")
        if use_entropy_adv_shaping and (
            not math.isfinite(entropy_adv_shaping_kappa) or entropy_adv_shaping_kappa <= 1
        ):
            raise ValueError("entropy shaping requires finite entropy_adv_shaping_kappa > 1")
        if 0 < buffer_size < sample_size:
            raise ValueError(
                f"buffer_size={buffer_size} never holds the sample_size={sample_size} rollouts "
                "of one update; use 0 to train on every rollout once"
            )
        self.env_builder = env_builder
        self.model_builder_maker = model_builder_maker
        self.num_workers = num_workers
        self.checkpoint_store = checkpoint_store_or_default(checkpoint_store)
        self.buffer_size = buffer_size
        self.log_interval = log_interval
        self.policy_kwargs = policy_kwargs
        self.seed = 42 if seed is None else seed
        set_global_seeds(self.seed)
        self.key_seq = key_gen(self.seed)
        self.update_freq = update_freq

        self.batch_size = batch_size
        self.sample_size = sample_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.lamda = lamda
        self.ent_coef = ent_coef
        self.val_coef = val_coef
        self.use_entropy_adv_shaping = use_entropy_adv_shaping
        self.entropy_adv_shaping_kappa = entropy_adv_shaping_kappa
        self.rho_max = rho_max
        self.cut_max = 1.0
        self.log_dir = log_dir

        self.actor_params = None
        self.critic_params = None
        self.optimizer_factory = require_optimizer_factory(optimizer_factory)
        self.optimizer = self._make_optimizer(self.learning_rate)

        self.get_env_setup()

        # Control model initialization timing across children
        self._init_setup_model = _init_setup_model
        if self._init_setup_model:
            self.setup_model()
        # Update PRNG carry; drawn after model init so initial params are unchanged.
        self._train_key = next(self.key_seq)

    def save_params(self, path):
        self.checkpoint_store.save(
            path,
            ACCheckpointState(actor_params=self.actor_params, critic_params=self.critic_params),
        )

    def load_params(self, path):
        state = self.checkpoint_store.restore(path)
        if not isinstance(state, ACCheckpointState):
            raise TypeError("Expected ACCheckpointState with separate actor and critic parameters")
        self.actor_params = jax.device_put(state.actor_params)
        self.critic_params = jax.device_put(state.critic_params)

    def _make_optimizer(self, learning_rate):
        return self.optimizer_factory(learning_rate)

    def _critic_loss(self, critic_params, actor_params, obses, targets, key):
        return jnp.mean(jnp.square(targets - self.critic(critic_params, actor_params, key, obses)))

    def get_env_setup(self):
        self.env, env_info = prepare_actor_env(self.env_builder, self.num_workers, self.seed)
        self.observation_space = env_info["observation_space"]
        # Unlike on-policy rollouts, the queue drops reset-only rows. If a stack
        # spans such a row (EnvPool episodic life), its missing frame is irrecoverable.
        stacks = (
            None
            if getattr(self.env, "stack_spans_resets", False)
            else getattr(self.env, "frame_stack", None)
        )
        self._series_spec = rollout_spec(self.observation_space, stacks)
        self._actor_episodes = None
        self.action_size = env_info["action_size"]
        self.action_type = env_info["action_type"]
        # Images keep the accelerator, which makes up for its round trip on a convolutional
        # network. None is the default device.
        has_images = any(len(shape) >= 3 for shape in self.observation_space.values())
        self._acting_device = None if has_images else host_acting_device()
        print("observation size : ", self.observation_space)
        print("action size : ", self.action_size)
        print("worker_size : ", self.num_workers)
        print("-------------------------------------------------")

        self.get_logprob = (
            self.get_logprob_discrete
            if self.action_type == "discrete"
            else self.get_logprob_continuous
        )

    def get_logprob_discrete(self, logits, action, key, out_prob=False):
        log_probs = jax.nn.log_softmax(logits)
        log_prob = categorical_log_prob(log_probs, action)
        return (log_probs, log_prob) if out_prob else log_prob

    def get_logprob_continuous(self, prob, action, key, out_prob=False):
        mu, log_std = prob
        std = jnp.exp(log_std)
        log_prob = -(
            0.5 * jnp.sum(jnp.square((action - mu) / (std + 1e-7)), axis=-1, keepdims=True)
            + jnp.sum(log_std, axis=-1, keepdims=True)
            + 0.5 * jnp.log(2 * jnp.pi) * jnp.asarray(action.shape[-1], dtype=jnp.float32)
        )
        return (prob, log_prob) if out_prob else log_prob

    def _compute_vtrace(
        self, pi_prob, mu_log_prob, rewards, terminateds, truncateds, value, next_value
    ):
        """V-trace targets and clipped-IS advantages shared by every IMPALA
        variant (A2C/PPO/TPPO/SPO). Inputs are per-worker stacked sequences."""
        rho_raw = jnp.exp(pi_prob - mu_log_prob)
        rho = jnp.minimum(rho_raw, self.rho_max)
        c_t = self.lamda * jnp.minimum(rho, self.cut_max)
        vs = jax.vmap(get_vtrace, in_axes=(0, 0, 0, 0, 0, 0, 0, None))(
            rewards, rho, c_t, terminateds, truncateds, value, next_value, self.gamma
        )
        vs_t_plus_1 = jax.vmap(
            lambda v, nv, val, t: jnp.where(t.astype(bool), val, jnp.concatenate([v[1:], nv[-1:]])),
            in_axes=(0, 0, 0, 0),
        )(vs, next_value, value, truncateds)
        bootstrap = jnp.where(terminateds.astype(bool), 0.0, vs_t_plus_1)
        adv = rewards + self.gamma * bootstrap - value
        adv = rho * adv
        return vs, rho, adv

    def setup_model(self):
        model_builder = self.model_builder_maker(
            self.observation_space, self.action_size, self.action_type, self.policy_kwargs
        )
        self.actor, self.critic, self.actor_params, self.critic_params = model_builder(
            next(self.key_seq), print_model=True
        )
        self.actor_opt_state = self.optimizer.init(self.actor_params)
        self.critic_opt_state = self.optimizer.init(self.critic_params)

        self._train_step = jax.jit(self._train_step)
        self._actor_loss = (
            jax.jit(self._actor_loss_discrete)
            if self.action_type == "discrete"
            else jax.jit(self._actor_loss_continuous)
        )

    def preprocess(
        self,
        actor_params,
        critic_params,
        key,
        obs_series,
        actions,
        mu_log_prob,
        rewards,
        terminateds,
        truncateds,
        episode_starts=None,
    ):
        """Evaluate all T + 1 states once for V-trace, retaining raw inputs for the update."""

        def value_fn(obs):
            return self.critic(critic_params, actor_params, key, convert_normalized_obs(obs))

        # XLA cannot merge two independent masked gathers. Reconstruct once so
        # both heads read the same raw states and share their convolutional encoder.
        rows, steps = actions.shape[:2]
        states = extract_and_normalize(
            obs_series,
            self._series_spec,
            range(steps + 1),
            convert_uint8=False,
            episode_starts=episode_starts,
        )
        value, next_value = evaluate_series_values(
            value_fn, states, rollout_spec(self.observation_space), episode_starts=episode_starts
        )
        flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), states)
        policy = self.actor(actor_params, key, convert_normalized_obs(flat))

        def without_cutoff(x):
            if x.shape[0] != rows * (steps + 1):  # e.g. a shared (1, A) log_std
                return x
            series = x.reshape(rows, steps + 1, *x.shape[1:])
            return series[:, :-1].reshape(rows * steps, *x.shape[1:])

        obses, policy = jax.tree.map(without_cutoff, (flat, policy))
        actions = actions.reshape(rows * steps, *actions.shape[2:])
        prob, pi_prob = self.get_logprob(policy, actions, key, out_prob=True)
        vs, rho, adv = self._compute_vtrace(
            pi_prob.reshape(value.shape),
            mu_log_prob,
            rewards,
            terminateds,
            truncateds,
            value,
            next_value,
        )
        return (
            obses,
            actions,
            vs.reshape(-1, 1),
            prob,
            pi_prob,
            rho.reshape(-1, 1),
            adv.reshape(-1, 1),
        )

    def train_step(self, batch: ImpalaBatch) -> dict[str, jax.Array]:
        """Update on one batch and return its ``loss/`` metrics, still on the device."""
        # Rollout boundary: one explicit upload per learner iteration.
        (
            self.actor_params,
            self.critic_params,
            self.actor_opt_state,
            self.critic_opt_state,
            self._train_key,
            critic_loss,
            actor_loss,
            entropy_loss,
            rho,
            targets,
        ) = self._train_step(
            self.actor_params,
            self.critic_params,
            self.actor_opt_state,
            self.critic_opt_state,
            self._train_key,
            *jax.device_put(batch),
        )
        return {
            "loss/critic_loss": critic_loss,
            "loss/actor_loss": actor_loss,
            "loss/entropy_loss": entropy_loss,
            "loss/mean_rho": rho,
            "loss/mean_target": targets,
        }

    def _sample_actions(self, actor_params, obses, key):
        """Actions of all workers with their behavior log-probability as the last column, and the
        advanced key."""
        key, sample_key = jax.random.split(key)
        output = self.actor(actor_params, None, convert_normalized_obs(obses))
        if self.action_type == "discrete":
            log_probs = jax.nn.log_softmax(output)
            actions = jax.random.categorical(sample_key, log_probs)[:, None]
            log_prob = jnp.take_along_axis(log_probs, actions, axis=1)
            return jnp.concatenate((actions, log_prob), axis=1), key
        mean, log_std = output
        noise = jax.random.normal(sample_key, mean.shape, mean.dtype)
        actions = mean + jnp.exp(log_std) * noise
        log_prob = self.get_logprob_continuous(output, actions, None)
        return jnp.concatenate((actions, log_prob), axis=1), key

    def _acting_params(self):
        """The current policy parameters, on the device that chooses the actions."""
        if self._acting_device is None:
            return self.actor_params
        return copy_to_host_device(self.actor_params, self._acting_device)

    def _make_policy(self) -> Policy:
        sample_actions = jax.jit(self._sample_actions)
        key = next(self.key_seq)
        if self._acting_device is not None:
            key = copy_to_host_device(key, self._acting_device)

        def policy(actor_params, obses, episode_starts):
            nonlocal key
            # Env boundary: one explicit upload of the observations, one download of the results.
            obses = jax.device_put(obses, self._acting_device)
            results, key = sample_actions(actor_params, obses, key)
            results = jax.device_get(results)
            return results[:, :-1], results[:, -1:]

        return policy

    def run_name_update(self, run_name):
        return run_name

    def _optimizer_updates_per_train_step(self):
        return 1

    def learn(
        self,
        total_trainstep,
        log_interval=None,
        run_name=None,
        experiment_name="experiment",
        logger_factory=None,
        progress_factory=None,
    ):
        if log_interval is None:
            log_interval = self._learn_log_interval
        run_name = self.run_name_update(self._run_name if run_name is None else run_name)
        pbar = (progress_factory or make_progress)(total_trainstep, miniters=log_interval)
        logger = (logger_factory or NoOpLogger)(run_name, experiment_name, self.log_dir, self)
        try:
            with logger as logger_run:
                self._learn(pbar, log_interval, logger_run)
                self.save_params(logger_run.get_local_path(""))
        finally:
            logger.close()

    def _learn(self, pbar, log_interval, logger_run):
        progress = TrainingProgress()
        rollouts = RolloutQueue(
            rollout_size=self.batch_size,
            num_workers=self.num_workers,
            buffer_size=self.buffer_size,
            sample_size=self.sample_size,
            observation_space=self.observation_space,
            action_shape=(1,) if self.action_type == "discrete" else tuple(self.action_size),
            seed=self.seed,
            series_spec=self._series_spec,
        )
        reset_count = getattr(self.env, "reset_count", None)
        episode_state = None
        if self._actor_episodes is not None and self._actor_episodes[0] == reset_count:
            episode_state = self._actor_episodes[1]
        actor = Actor(
            self.env,
            self._make_policy(),
            lambda step: rollouts.add(step, actor.stopping),
            progress,
            episode_state=episode_state,
        )
        # Every recorded step carries its own log-probability, so parameters may change within a
        # rollout. The first ones are the initial parameters.
        actor.publish(self._acting_params())
        completed_iterations = 0
        lossque: deque[jax.Array] = deque(maxlen=10)
        # Dispatch returns before the update runs. When the actor chooses actions on the learner's
        # accelerator, it would wait behind every update queued there. Actors that run on the CPU,
        # for vector observations or in CPU-only runs, do not need the learner to wait.
        wait_for_update = self._acting_device is None and jax.default_backend() != "cpu"
        try:
            with actor.running():
                for steps in pbar:
                    actor.raise_if_failed()
                    batch = rollouts.sample(actor.raise_if_failed)
                    if wait_for_update and lossque:
                        jax.block_until_ready(lossque[-1])
                    losses = self.train_step(batch)
                    completed_iterations = steps + 1
                    progress.update_steps += self._optimizer_updates_per_train_step()
                    lossque.append(losses["loss/critic_loss"])
                    if steps % self.update_freq == 0:
                        actor.publish(self._acting_params())
                    if steps % self.log_interval == 0:
                        self._log(logger_run, steps, jax.device_get(losses))
                    if steps % log_interval == 0:
                        self._log(logger_run, steps, actor.metrics.drain())
                        progress.log(logger_run, steps)
                        mean_loss = statistics.fmean(map(float, jax.device_get(tuple(lossque))))
                        pbar.set_description(f"loss : {mean_loss:.3f} |")
        finally:
            # The actor may have stepped beyond the last sampled rollout. Keep only
            # its two masks, after the thread has joined, including on interruption.
            if reset_count is not None:
                self._actor_episodes = reset_count, actor.episode_state
        jax.block_until_ready((self.actor_params, self.critic_params))
        self._log(logger_run, completed_iterations, actor.metrics.drain())
        progress.log(logger_run, completed_iterations)

    def _log(self, logger_run, steps, metrics):
        for key, value in metrics.items():
            logger_run.log_metric(key, float(value), steps)
