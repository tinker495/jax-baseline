"""Rollouts on their way from the actor thread to the learner, in host memory."""

import queue
import threading
from collections import deque
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import numpy as np

from jaxbl.core.env_protocols import Observation, ObservationSpace
from jaxbl.core.rollout_frames import frame_history, newest_frame, rollout_spec
from jaxbl.core.sebulba import VectorStep
from jaxbl.core.timeseries import SeriesSpec

# How long a waiting thread sleeps before it checks whether the other one is still there.
_POLL_SECONDS = 0.1


class ImpalaBatch(NamedTuple):
    """Consecutive transitions of one worker, or a stack of such rollouts."""

    obs_series: Observation
    actions: Any
    mu_log_prob: Any
    rewards: Any
    terminateds: Any
    truncateds: Any
    episode_starts: Any = None


class RolloutQueue:
    """Cut the steps of each worker into rollouts and hand them over, waiting on either side.

    A rollout holds ``rollout_size`` consecutive real transitions of one worker, across episode
    ends. Autoreset rows are skipped, so workers fill their rollouts at different times.

    ``buffer_size == 0`` consumes every rollout once and in order. Otherwise the learner draws from
    the latest ``buffer_size`` rollouts and waits only until it has seen ``sample_size`` of them.
    """

    def __init__(
        self,
        rollout_size: int,
        num_workers: int,
        buffer_size: int,
        sample_size: int,
        observation_space: ObservationSpace,
        action_shape: tuple[int, ...],
        seed: int,
        series_spec: SeriesSpec | None = None,
    ):
        self._rollout_size = rollout_size
        self._sample_size = sample_size
        self._queue: queue.Queue[ImpalaBatch] = queue.Queue(max(2 * num_workers, buffer_size))
        self._latest: deque[ImpalaBatch] | None = deque(maxlen=buffer_size) if buffer_size else None
        self._rng = np.random.default_rng(seed)

        def column(shape, dtype=np.float32):
            return np.zeros((num_workers, rollout_size, *shape), dtype)

        self.series_spec = series_spec or rollout_spec(observation_space)
        stacked = any(view.window > 1 for view in self.series_spec.values())

        def series(key, shape):
            depth = self.series_spec[key].window
            dtype = np.uint8 if len(shape) >= 3 else np.float32
            if depth > 1:
                shape = (*shape[:-1], shape[-1] // depth)
            return np.zeros((num_workers, rollout_size + depth, *shape), dtype)

        # The unfinished rollout of every worker, and how many transitions it has.
        self._open = ImpalaBatch(
            obs_series={k: series(k, shape) for k, shape in observation_space.items()},
            episode_starts=np.empty((num_workers, rollout_size + 1), bool) if stacked else None,
            actions=column(action_shape),
            mu_log_prob=column((1,)),
            rewards=column((1,)),
            terminateds=column((1,)),
            truncateds=column((1,)),
        )
        self._lengths = np.zeros(num_workers, dtype=np.int64)

    def add(self, step: VectorStep, stopping: threading.Event) -> None:
        """Store one vector step; wait for room to pass on finished rollouts until ``stopping``."""
        workers = np.flatnonzero(step.active)
        slots = workers, self._lengths[workers]

        def write(column, values):
            column[slots] = np.reshape(values[workers], (len(workers), *column.shape[2:]))

        opened = self._open
        for column, values in (
            (opened.actions, step.actions),
            (opened.mu_log_prob, step.log_probs),
            (opened.rewards, step.rewards),
            (opened.terminateds, step.terminateds),
            (opened.truncateds, step.truncateds),
        ):
            write(column, values)
        for key, series in opened.obs_series.items():
            depth = self.series_spec[key].window
            if depth == 1:
                write(series, step.obs[key])
                continue
            first = workers[slots[1] == 0]
            if first.size:
                series[first, : depth - 1] = frame_history(step.obs[key][first], depth)
            series[workers, slots[1] + depth - 1] = newest_frame(step.obs[key], depth)[workers]
        if opened.episode_starts is not None:
            if step.episode_start is None or step.next_episode_start is None:
                raise ValueError("Stacked rollouts require the actor's episode-start masks")
            opened.episode_starts[slots] = step.episode_start[workers]
        self._lengths[workers] += 1

        for worker in np.flatnonzero(self._lengths == self._rollout_size):
            # Interior successors come from the next active step. Only the cutoff needs s_T.
            for key, series in self._open.obs_series.items():
                frame = newest_frame(step.next_obs[key], self.series_spec[key].window)
                series[worker, -1] = np.reshape(frame[worker], series.shape[2:])
            if opened.episode_starts is not None:
                # A terminal NEXT_STEP cutoff still has its old stack. A SAME_STEP
                # reset has already supplied the next episode's first frame.
                opened.episode_starts[worker, -1] = step.next_episode_start[worker]
            # The copy leaves the open columns free for the worker's next rollout.
            self._put(jax.tree.map(lambda column: column[worker].copy(), self._open), stopping)
            self._lengths[worker] = 0

    def sample(self, raise_if_failed: Callable[[], None]) -> ImpalaBatch:
        """Stack the rollouts of one update; ``raise_if_failed`` runs while waiting for them.

        The arrays are new on every call: ``jax.device_put`` may keep using their memory.
        """
        if self._latest is None:
            rollouts = [self._get(raise_if_failed) for _ in range(self._sample_size)]
        else:
            while len(self._latest) < self._sample_size:
                self._latest.append(self._get(raise_if_failed))
            # Only this thread takes rollouts out, so this many are there without waiting.
            for _ in range(self._queue.qsize()):
                self._latest.append(self._queue.get_nowait())
            drawn = self._rng.choice(len(self._latest), self._sample_size, replace=False)
            rollouts = [self._latest[index] for index in drawn]
        return jax.tree.map(lambda *columns: np.stack(columns), *rollouts)

    def _put(self, rollout: ImpalaBatch, stopping: threading.Event) -> None:
        while not stopping.is_set():
            try:
                return self._queue.put(rollout, timeout=_POLL_SECONDS)
            except queue.Full:
                continue

    def _get(self, raise_if_failed: Callable[[], None]) -> ImpalaBatch:
        while True:
            try:
                return self._queue.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                raise_if_failed()
