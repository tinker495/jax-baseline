"""Single-process APE-X: an actor thread fills the prioritized replay this thread learns from."""

import statistics
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from jaxbl.APE_X.exploration import worker_epsilons
from jaxbl.core.checkpoint_store import CheckpointStore, checkpoint_store_or_default
from jaxbl.core.env_info import prepare_actor_env
from jaxbl.core.env_protocols import ActorEnvAdapter, Observation
from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PriorityNeed,
    ReplayBufferFactory,
    SeriesReplay,
    require_replay_factory,
)
from jaxbl.core.rollout_stats import TrainingProgress
from jaxbl.core.runtime_adapters import NoOpLogger, make_progress
from jaxbl.core.sebulba import Actor, Policy, VectorStep
from jaxbl.core.seeding import key_gen, set_global_seeds
from jaxbl.core.timeseries import (
    LeafView,
    SeriesSpec,
    ensure_series_batch,
    extract_obs_pair,
)
from jaxbl.core.update_schedule import SCAN_UNROLL
from jaxbl.math.jax_utils import convert_normalized_obs
from jaxbl.optim import OptimizerFactory, require_optimizer_factory


class Transitions(NamedTuple):
    """What one gradient update reads: whole states, ready for the networks."""

    obses: Observation
    actions: jax.Array
    rewards: jax.Array
    nxtobses: Observation
    not_terminateds: jax.Array
    weights: jax.Array


class ApexLearner(ABC):
    """What the APE-X families share: environment, replay, update calls and the run itself."""

    _run_name: str
    # One update: `(*state, step, key, batch, series_spec) -> (*state, loss, target, priorities)`.
    _train_step: Callable[..., tuple]
    # Pytrees one update reads and returns, in `_train_step` argument order.
    _train_state: tuple
    # Learner iterations between two parameter handovers to the actor.
    _publish_freq: int

    def __init__(
        self,
        env_builder: ActorEnvAdapter,
        model_builder_maker,
        num_workers=1,
        gamma=0.995,
        learning_rate=5e-5,
        buffer_size=50000,
        exploration_initial_eps=0.9,
        exploration_decay=0.7,
        batch_num=16,
        mini_batch_size=512,
        n_step=1,
        learning_starts=1000,
        gradient_steps=1,
        prioritized_replay_alpha=0.6,
        prioritized_replay_beta0=0.4,
        prioritized_replay_eps=1e-3,
        log_interval=200,
        log_dir=None,
        _init_setup_model=True,
        policy_kwargs=None,
        seed=None,
        optimizer_factory: OptimizerFactory | None = None,
        compress_memory=False,
        replay_factory: ReplayBufferFactory | None = None,
        checkpoint_store: CheckpointStore | None = None,
    ):
        self.env_builder = env_builder
        self.model_builder_maker = model_builder_maker
        self.num_workers = num_workers
        self.replay_factory = replay_factory
        self.checkpoint_store = checkpoint_store_or_default(checkpoint_store)
        self.log_interval = log_interval
        self.policy_kwargs = policy_kwargs
        self.seed = 42 if seed is None else seed
        set_global_seeds(self.seed)
        self.key_seq = key_gen(self.seed)

        self.learning_starts = learning_starts
        self.prioritized_replay_eps = prioritized_replay_eps
        self.batch_num = batch_num
        self.mini_batch_size = mini_batch_size
        self.batch_size = batch_num * mini_batch_size
        self.prioritized_replay_alpha = prioritized_replay_alpha
        self.prioritized_replay_beta0 = prioritized_replay_beta0
        self.exploration_initial_eps = exploration_initial_eps
        self.exploration_decay = exploration_decay
        self.epsilons = worker_epsilons(exploration_initial_eps, exploration_decay, num_workers)
        self.buffer_size = buffer_size
        self.learning_rate = learning_rate
        self.gradient_steps = gradient_steps
        self.gamma = gamma
        self._gamma = gamma**n_step  # n_step gamma
        self.log_dir = log_dir
        self.n_step_method = n_step > 1
        self.n_step = n_step
        self.compress_memory = compress_memory

        self.optimizer_factory = require_optimizer_factory(optimizer_factory)
        # Updates pass ``diagnostics=False``; plain optax transforms simply ignore it.
        self.optimizer = optax.with_extra_args_support(self.optimizer_factory(learning_rate))

        self.get_env_setup()
        self.get_memory_setup()

        # Control model initialization timing across children
        self._init_setup_model = _init_setup_model
        if self._init_setup_model:
            self.setup_model()
        # Updates carry their PRNG key and count on device (see `_update`).
        self._compiled_update = jax.jit(self._update)
        self._train_key = next(self.key_seq)
        self._update_count = jnp.asarray(0, dtype=jnp.int32)

    def _metric_suffixes(self) -> list[str]:
        return [f"/eps{eps:.2f}" for eps in self.epsilons]

    def get_env_setup(self):
        self.env, env_info = prepare_actor_env(
            self.env_builder, self.num_workers, self.seed, self._metric_suffixes()
        )
        self.observation_space = env_info["observation_space"]
        self.action_size = env_info["action_size"]
        self.action_type = env_info["action_type"]
        print("observation size : ", self.observation_space)
        print("action size : ", self.action_size)
        print("worker_size : ", self.num_workers)
        print("-------------------------------------------------")

    def get_memory_setup(self):
        # The actor thread adds while the learner samples: the factory's replay is thread-safe.
        self.replay_buffer = require_replay_factory(self.replay_factory, "ReplayBufferFactory")(
            LocalReplayNeed(
                buffer_size=self.buffer_size,
                observation_space=self.observation_space,
                action_shape_or_n=1 if self.action_type == "discrete" else self.action_size,
                worker_size=self.num_workers,
                n_step=self.n_step,
                gamma=self.gamma,
                priority=PriorityNeed(
                    alpha=self.prioritized_replay_alpha, eps=self.prioritized_replay_eps
                ),
                compress_observations=self.compress_memory,
                seed=self.seed,
            )
        )
        self._series_spec = SeriesSpec.from_mapping(
            self.replay_buffer.series_spec()
            if isinstance(self.replay_buffer, SeriesReplay)
            else {key: LeafView() for key in self.observation_space}
        )

    @abstractmethod
    def setup_model(self) -> None:
        """Build the networks and the train state."""

    @abstractmethod
    def _make_policy(self) -> Policy:
        """The behavior policy of all workers, random until it is given parameters."""

    @abstractmethod
    def _acting_params(self) -> Any:
        """The part of the train state that the behavior policy reads."""

    @abstractmethod
    def save_params(self, path) -> None:
        ...

    @abstractmethod
    def load_params(self, path) -> None:
        ...

    def _row_weights(self, weights):
        """One importance weight per row; a column would broadcast against errors of ``(rows,)``."""
        weights = jnp.asarray(weights, jnp.float32)
        if weights.shape == (self.batch_size, 1):
            weights = weights[:, 0]
        if weights.shape not in ((), (1,), (self.batch_size,)):
            raise ValueError(
                f"weights must be a scalar or one per row of {self.batch_size}, got {weights.shape}"
            )
        return jnp.broadcast_to(weights, (self.batch_size,))

    def _transitions(self, batch, series_spec) -> Transitions:
        obses, nxtobses = map(
            convert_normalized_obs, extract_obs_pair(batch["obs_series"], series_spec)
        )
        return Transitions(
            obses,
            batch["actions"],
            batch["rewards"],
            nxtobses,
            1.0 - batch["terminateds"],
            batch["weights"],
        )

    def _scan_minibatches(self, update, carry, batch, series_spec):
        """Scan ``update(carry, transitions)`` over the ``batch_num`` minibatches of ``batch``.

        The batch is split in its stored dtype and each iteration converts only its own minibatch,
        so that uint8 images never exist as float32 for the whole batch at once (#173).
        """
        minibatches = jax.tree.map(
            lambda x: x.reshape(self.batch_num, self.mini_batch_size, *x.shape[1:]), batch
        )
        return jax.lax.scan(
            lambda carry, minibatch: update(carry, self._transitions(minibatch, series_spec)),
            carry,
            minibatches,
            unroll=SCAN_UNROLL,
        )

    def _update(self, state, key, count, batch, series_spec):
        """One `_train_step` with its PRNG key and update count carried on device.

        The step is the progress iteration the learner loop is on: its `gradient_steps`
        updates share it.
        """
        batch = {**batch, "weights": self._row_weights(batch.get("weights", 1.0))}
        key, subkey = jax.random.split(key)
        outputs = self._train_step(*state, count // self.gradient_steps, subkey, batch, series_spec)
        return outputs[:-3], key, count + 1, outputs[-3:]

    def _sample(self) -> dict[str, Any]:
        args = self.batch_size, self.prioritized_replay_beta0
        if isinstance(self.replay_buffer, SeriesReplay):
            return self.replay_buffer.sample_series(*args)
        return ensure_series_batch(self.replay_buffer.sample(*args), self._series_spec)

    def train_step(self, gradient_steps):
        for _ in range(gradient_steps):
            data = self._sample()
            indexes = data.pop("indexes")
            # Replay boundary: one explicit upload of the batch, one download of priorities.
            (
                self._train_state,
                self._train_key,
                self._update_count,
                (loss, target, priorities),
            ) = self._compiled_update(
                self._train_state,
                self._train_key,
                self._update_count,
                jax.device_put(data),
                self._series_spec,
            )
            self.replay_buffer.update_priorities(indexes, jax.device_get(priorities))
        return loss, target

    def run_name_update(self, run_name):
        return f"{self.n_step}Step_{run_name}" if self.n_step_method else run_name

    def learn(
        self,
        total_trainstep,
        log_interval=1000,
        run_name=None,
        experiment_name="experiment",
        logger_factory=None,
        progress_factory=None,
    ):
        run_name = self.run_name_update(self._run_name if run_name is None else run_name)
        pbar = (progress_factory or make_progress)(total_trainstep, miniters=log_interval)
        logger = (logger_factory or NoOpLogger)(run_name, experiment_name, self.log_dir, self)
        try:
            with logger as logger_run:
                logger_run.declare_multiline_layout(self.epsilons)
                self._learn(pbar, log_interval, logger_run)
                self.save_params(logger_run.get_local_path(""))
        finally:
            logger.close()

    def _store_step(self, step: VectorStep) -> None:
        self.replay_buffer.add(
            step.obs,
            step.actions,
            step.rewards,
            step.next_obs,
            step.terminateds,
            step.truncateds,
            store_mask=step.active,
        )

    def _learn(self, pbar, log_interval, logger_run):
        progress = TrainingProgress()
        actor = Actor(
            self.env, self._make_policy(), self._store_step, progress, self._metric_suffixes()
        )
        completed_iterations = 0
        lossque: deque[jax.Array] = deque(maxlen=10)
        with actor.running():
            print("Start Warmup")
            while progress.env_steps < self.learning_starts or not len(self.replay_buffer):
                actor.raise_if_failed()
                time.sleep(0.1)

            print("Start Training")
            for steps in pbar:
                actor.raise_if_failed()
                loss, target = self.train_step(self.gradient_steps)
                completed_iterations = steps + 1
                progress.update_steps += self.gradient_steps * self.batch_num
                lossque.append(loss)
                if steps % self._publish_freq == 0:
                    actor.publish(self._acting_params())
                if steps % self.log_interval == 0:
                    losses = jax.device_get({"loss/qloss": loss, "loss/targets": target})
                    self._log(logger_run, steps, {**losses, **actor.metrics.drain()})
                    progress.log(logger_run, steps)
                if steps % log_interval == 0:
                    mean_loss = statistics.fmean(map(float, jax.device_get(tuple(lossque))))
                    pbar.set_description(
                        f"buffer len : {len(self.replay_buffer)} loss : {mean_loss:.3f} |"
                    )
        jax.block_until_ready(self._train_state)
        self._log(logger_run, completed_iterations, actor.metrics.drain())
        progress.log(logger_run, completed_iterations)

    def _log(self, logger_run, steps, metrics):
        for key, value in metrics.items():
            logger_run.log_metric(key, float(value), steps)
