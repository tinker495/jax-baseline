"""Sebulba: an actor thread steps every worker while the calling thread learns.

The families differ in how they choose actions and in what they do with a step. Stepping the
vector environment, skipping autoreset rows, episode metrics, the parameter handover and the
life of the thread are the same for all of them and live here.
"""

import threading
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
from jax.profiler import TraceAnnotation

from jaxbl.core.env_protocols import (
    Observation,
    VectorizedEnv,
    log_environment_metrics,
    vector_autoreset_mask,
)
from jaxbl.core.performance import TrainingProgress
from jaxbl.core.profiling import Stage


@dataclass(frozen=True)
class VectorStep:
    """One step of all workers; every array has a leading worker axis.

    Rows that are not ``active`` only reset their environment and are no transition.
    ``log_probs`` is what the policy returned next to the actions.
    """

    obs: Observation
    actions: np.ndarray
    log_probs: np.ndarray | None
    rewards: np.ndarray
    next_obs: Observation
    terminateds: np.ndarray
    truncateds: np.ndarray
    active: np.ndarray

    @property
    def done(self) -> np.ndarray:
        """Rows whose episode ended with this step."""
        return np.logical_or(self.terminateds, self.truncateds) & self.active


# `(params, obs, episode_starts) -> (actions, log_probs)` on the host. `params` is None until the
# first `Actor.publish`, and `episode_starts` marks the rows whose observation begins an episode.
Policy: TypeAlias = Callable[[Any, Observation, np.ndarray], tuple[np.ndarray, np.ndarray | None]]


class RolloutMetrics:
    """Metrics of the actor thread, averaged by name until the learner thread logs them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Sum and sample count behind each name.
        self._totals = self._empty()

    @staticmethod
    def _empty() -> defaultdict[str, tuple[float, int]]:
        return defaultdict(lambda: (0.0, 0))

    def log_metric(self, key: str, value: Any, step: int | None = None) -> None:
        self.log_metric_total(key, float(value), 1)

    def log_metric_total(self, key: str, total: float, weight: int) -> None:
        """Add ``weight`` samples that sum to ``total``."""
        with self._lock:
            previous_total, previous_weight = self._totals[key]
            self._totals[key] = previous_total + total, previous_weight + weight

    def drain(self) -> dict[str, float]:
        with self._lock:
            totals, self._totals = self._totals, self._empty()
        return {key: total / weight for key, (total, weight) in totals.items()}


class Actor:
    """Acts for all workers on its own thread for as long as :meth:`running` is entered.

    ``store_step`` receives every step on the actor thread, while the workers already take the
    next one. One that waits, such as for room in a queue, has to give up once ``stopping`` is
    set; a learner that waits for the actor has to call :meth:`raise_if_failed` meanwhile.

    Episode metrics are averaged over all workers. ``metric_suffixes``, one per worker, adds the
    same metrics under each worker's own name.
    """

    def __init__(
        self,
        env: VectorizedEnv,
        policy: Policy,
        store_step: Callable[[VectorStep], None],
        progress: TrainingProgress,
        metric_suffixes: Sequence[str] | None = None,
    ):
        self._env = env
        self._policy = policy
        self._store_step = store_step
        self._progress = progress
        worker_num = env.get_info()["worker_num"]
        # The empty suffix is the overall average.
        self._metric_names = [
            tuple(dict.fromkeys(("", suffix))) for suffix in metric_suffixes or [""] * worker_num
        ]
        # Reward and length so far of every worker's episode.
        self._scores = np.zeros(worker_num, dtype=np.float64)
        self._lengths = np.zeros(worker_num, dtype=np.int64)
        self._params: Any = None
        self._rollout: Future[None]
        self.stopping = threading.Event()
        # Set once an action was chosen with published parameters, so the policy is compiled.
        self.acting = threading.Event()
        self.metrics = RolloutMetrics()

    def publish(self, params: Any) -> None:
        """Act with ``params`` from the next step on."""
        # Device arrays are immutable, so swapping the reference hands over a whole snapshot.
        # An update that donates its parameter buffers has to publish a copy instead.
        self._params = params

    @contextmanager
    def running(self) -> Iterator[None]:
        """Run the actor thread; it is joined on every way out."""
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sebulba-actor") as executor:
            self._rollout = executor.submit(self._run)
            try:
                yield
            finally:
                self.stopping.set()
        self.raise_if_failed()

    def raise_if_failed(self) -> None:
        """Raise the actor's error on the calling thread."""
        if self._rollout.done():
            self._rollout.result()

    def _run(self) -> None:
        worker_num = len(self._metric_names)
        episode_starts = np.ones(worker_num, dtype=bool)
        # Rows whose current step only resets them.
        resetting = np.zeros(worker_num, dtype=bool)
        # The latest step, not recorded yet.
        finished: VectorStep | None = None

        while not self.stopping.is_set():
            with TraceAnnotation(Stage.ACTION):
                obs = self._env.current_obs()
                params = self._params
                actions, log_probs = self._policy(params, obs, episode_starts)
            if params is not None:
                self.acting.set()
            with TraceAnnotation(Stage.ENV):
                self._env.step(actions)
            # Recorded only now, while the workers take the next step instead of waiting for this.
            if finished is not None:
                with TraceAnnotation(Stage.RECORD):
                    self._record(finished)
            with TraceAnnotation(Stage.ENV):
                next_obs, rewards, terminateds, truncateds, infos = self._env.get_result()
            finished = VectorStep(
                obs, actions, log_probs, rewards, next_obs, terminateds, truncateds, ~resetting
            )

            autoreset = vector_autoreset_mask(self._env, terminateds, truncateds, infos)
            episode_starts = resetting | (finished.done & ~autoreset)
            resetting = finished.done & autoreset
        if finished is not None:
            self._record(finished)
        log_environment_metrics(self._env, self.metrics, None)

    def _record(self, step: VectorStep) -> None:
        """Hand over one step and update the counts and episode metrics."""
        self._store_step(step)
        active, done = step.active, step.done
        self._progress.env_steps += int(active.sum())
        self._scores[active] += step.rewards[active]
        self._lengths[active] += 1
        log_environment_metrics(self._env, self.metrics, None, flush=bool(done.any()))
        for worker in np.flatnonzero(done):
            for suffix in self._metric_names[worker]:
                self.metrics.log_metric(f"rollout/episode_reward{suffix}", self._scores[worker])
                self.metrics.log_metric(f"rollout/episode_length{suffix}", self._lengths[worker])
                self.metrics.log_metric(f"rollout/timeout_rate{suffix}", step.truncateds[worker])
        self._scores[done] = 0.0
        self._lengths[done] = 0
