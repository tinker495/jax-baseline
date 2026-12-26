"""Single-process APE-X: an actor thread fills the prioritized replay this thread learns from."""

import statistics
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax
from jax.profiler import TraceAnnotation

from jaxbl.APE_X.exploration import worker_epsilons
from jaxbl.core.checkpoint_store import CheckpointStore, checkpoint_store_or_default
from jaxbl.core.env_info import prepare_actor_env
from jaxbl.core.env_protocols import ActorEnvAdapter
from jaxbl.core.performance import TrainingProgress
from jaxbl.core.profiling import ProfileWindow, Stage
from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PriorityNeed,
    ReplayBufferFactory,
    require_replay_factory,
)
from jaxbl.core.runtime_adapters import NoOpLogger, make_progress
from jaxbl.core.sebulba import Actor, Policy, VectorStep
from jaxbl.core.seeding import key_gen, set_global_seeds
from jaxbl.optim import OptimizerFactory, require_optimizer_factory


class ApexLearner(ABC):
    """What the APE-X families share: environment, replay, update calls and the run itself."""

    _run_name: str
    # One update: `(*state, step, key, **batch) -> (*state, loss, target, priorities)`.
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

    def _update(self, state, key, count, batch):
        """One `_train_step` with its PRNG key and update count carried on device.

        The step is the progress iteration the learner loop is on: its `gradient_steps`
        updates share it.
        """
        key, subkey = jax.random.split(key)
        outputs = self._train_step(*state, count // self.gradient_steps, subkey, **batch)
        return outputs[:-3], key, count + 1, outputs[-3:]

    def train_step(self, gradient_steps):
        for _ in range(gradient_steps):
            # Replay boundary: one explicit upload of the batch, one download of priorities.
            with TraceAnnotation(Stage.SAMPLE):
                data = self.replay_buffer.sample(self.batch_size, self.prioritized_replay_beta0)
                indexes = data.pop("indexes")
                data = jax.device_put(data)
            with TraceAnnotation(Stage.UPDATE):
                (
                    self._train_state,
                    self._train_key,
                    self._update_count,
                    (loss, target, priorities),
                ) = self._compiled_update(
                    self._train_state, self._train_key, self._update_count, data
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
        strict_compiles=False,
        profile: ProfileWindow | None = None,
    ):
        run_name = self.run_name_update(self._run_name if run_name is None else run_name)
        pbar = (progress_factory or make_progress)(total_trainstep, miniters=log_interval)
        logger = (logger_factory or NoOpLogger)(run_name, experiment_name, self.log_dir, self)
        try:
            with logger as logger_run, TrainingProgress(strict_compiles, profile) as progress:
                logger_run.declare_multiline_layout(self.epsilons)
                self._learn(pbar, log_interval, logger_run, progress)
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

    def _learn(self, pbar, log_interval, logger_run, progress):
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
                progress.begin_step(steps)
                actor.raise_if_failed()
                loss, target = self.train_step(self.gradient_steps)
                completed_iterations = steps + 1
                progress.update_steps += self.gradient_steps * self.batch_num
                lossque.append(loss)
                if steps % self._publish_freq == 0:
                    with TraceAnnotation(Stage.UPDATE):
                        actor.publish(self._acting_params())
                if steps % self.log_interval == 0:
                    losses = jax.device_get({"loss/qloss": loss, "loss/targets": target})
                    self._log(logger_run, steps, {**losses, **actor.metrics.drain()})
                    progress.log(logger_run, steps, warm=actor.acting.is_set())
                if steps % log_interval == 0:
                    mean_loss = statistics.fmean(map(float, jax.device_get(tuple(lossque))))
                    pbar.set_description(
                        f"buffer len : {len(self.replay_buffer)} loss : {mean_loss:.3f} |"
                    )
            progress.finish(logger_run, completed_iterations)
        self._log(logger_run, completed_iterations, actor.metrics.drain())
        progress.log(logger_run, completed_iterations)

    def _log(self, logger_run, steps, metrics):
        for key, value in metrics.items():
            logger_run.log_metric(key, float(value), steps)
