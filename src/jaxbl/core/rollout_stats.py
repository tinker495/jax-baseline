"""Rollout episode statistics for the local off-policy / on-policy families.

The :class:`EpisodeTracker` owns the ``rollout/`` measurement namespace for the
local training families. Where ``eval`` produces one aggregated point
per ``eval_freq``, rollout episodes finish at irregular and (vectorized)
parallel times, so completed episodes are pushed into a fixed window and the
window mean is logged periodically.

The tracker writes algorithm-level episode statistics; environment adapters
write their own measurements. It reuses the shared
:func:`jaxbl.core.eval.log_measurement` tag-writer. Actor threads
average their episodes in :class:`jaxbl.core.sebulba.RolloutMetrics` instead.
"""

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from itertools import islice
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from jaxbl.core.eval import log_measurement
from jaxbl.core.runtime_adapters import MetricLogger


@dataclass
class TrainingProgress:
    """Performed training transitions and minibatch update rounds for one run.

    Update rounds count a joint actor/critic minibatch once. Time includes
    evaluation within the training session; evaluation transitions are excluded.
    """

    env_steps: int = 0
    update_steps: int = 0
    started_at: float = field(default_factory=perf_counter)

    def log(self, logger: MetricLogger | None, steps: int) -> None:
        if logger is None:
            return
        logger.log_metric("progress/env_steps", self.env_steps, steps)
        logger.log_metric("progress/update_steps", self.update_steps, steps)
        logger.log_metric("time/elapsed_seconds", perf_counter() - self.started_at, steps)


@jax.jit
def device_episode_step(state, rewards, terminateds, truncateds, autoreset):
    """Accumulate one vector step without transferring episode state to the host.

    State is ``(scores, lengths, prev_done)``. Completed rows retain worker order:
    ``(done, score, length, timeout)``.
    """
    scores, lengths, prev_done = state
    active = ~prev_done
    done = (terminateds | truncateds) & active
    scores = scores + jnp.where(active, rewards, 0)
    lengths = lengths + active.astype(lengths.dtype)
    completed = jnp.stack((done, scores, lengths, truncateds), axis=-1)
    return (
        (
            jnp.where(done, 0, scores),
            jnp.where(done, 0, lengths),
            done & autoreset,
        ),
        jnp.where(prev_done, 0, rewards),
        terminateds | prev_done,
        completed,
    )


def with_stack_start(state, stack_start):
    """Attach the mask of the resulting observation to the episode carry.

    A NEXT_STEP terminal still has a pending reset. An adapter can supply the
    exact mask when some resets preserve history (EnvPool life loss).
    """
    if stack_start is None:
        _, lengths, pending = state
        stack_start = (lengths == 0) & ~pending
    return (*state, stack_start)


class HostEpisodes:
    """Host counterpart of :func:`device_episode_step` that records the completed episodes.

    ``state`` holds scores, lengths, prev_done and optionally a frame-stack start mask.
    """

    def __init__(self, record, state):
        """``record`` is :meth:`EpisodeTracker.record`."""
        self._record = record
        scores, lengths, prev_done, *starts = state
        self.state = (
            np.array(scores, dtype=np.float64),
            np.array(lengths, dtype=np.int32),
            np.array(prev_done, dtype=bool),
            *starts,
        )

    def step(self, steps, rewards, terminateds, truncateds, autoreset, stack_start=None):
        """Accumulate one vector step; return the workers whose transition was real."""
        scores, lengths, prev_done, *starts = self.state
        active = ~prev_done
        done = np.logical_or(terminateds, truncateds) & active
        scores[active] += rewards[active]
        lengths[active] += 1
        for idx in np.where(done)[0]:
            self._record(
                steps,
                episode_reward=float(scores[idx]),
                episode_length=int(lengths[idx]),
                timeout=float(truncateds[idx]),
            )
            scores[idx] = 0.0
            lengths[idx] = 0
        self.state = scores, lengths, done & autoreset
        if starts:
            self.state = with_stack_start(self.state, stack_start)
        return active


@jax.jit
def _stack_report_block(rows):
    return jnp.stack(rows)


class DeviceEpisodeReports:
    """Episode rows of :func:`device_episode_step`, kept on the device between downloads.

    A download stacks them in blocks of one length, padded with rows without a completed episode.
    The number of steps since the last download varies, and stacking just those rows would
    compile a new program for every length.
    """

    def __init__(self, record, worker_size, log_interval, device, rollout_steps=None):
        """``record`` is :meth:`EpisodeTracker.record`.

        With ``rollout_steps``, each :meth:`add` takes the rows of that many steps, stacked.
        """
        self._record = record
        # One block holds the steps of a log interval, unless that would waste device memory.
        self._block = math.ceil(min(256, log_interval // worker_size + 2) / (rollout_steps or 1))
        shape = (worker_size, 4) if rollout_steps is None else (rollout_steps, worker_size, 4)
        self._padding = jax.device_put(np.zeros(shape, dtype=np.float32), device)
        self._steps = []
        self._rows = []

    def add(self, steps, completed):
        self._steps.append(steps)
        self._rows.append(completed)

    def flush(self, extra=None):
        """Record the pending episodes; ``extra`` arrays join the download and are returned."""
        padded = self._rows + [self._padding] * (-len(self._rows) % self._block)
        blocks, extra = jax.device_get(
            (
                [
                    _stack_report_block(padded[start : start + self._block])
                    for start in range(0, len(padded), self._block)
                ],
                extra,
            )
        )
        steps = iter(np.ravel(self._steps).tolist())
        for block in blocks:
            rows = block.reshape(-1, *block.shape[-2:])
            row_steps = list(islice(steps, len(rows)))
            for time_idx, worker_idx in np.argwhere(rows[..., 0]):
                _, reward, length, timeout = rows[time_idx, worker_idx]
                self._record(
                    row_steps[time_idx],
                    episode_reward=float(reward),
                    episode_length=int(length),
                    timeout=float(timeout),
                )
        self._steps.clear()
        self._rows.clear()
        return extra


class EpisodeTracker:
    """Windowed mean of behavior-policy training episodes, logged under ``rollout/``.

    Completed episodes are pushed via :meth:`record`; the window mean is logged
    at most once per ``log_interval`` env steps (throttled on the episode-end
    boundary, so an empty window is never logged). ``K=10`` matches the loss
    ``deque`` convention, trading smoothness for responsiveness.

    The ``log_metric`` callable is bound to the active run and the training
    session releases the tracker before that run's logger leaves scope.
    """

    def __init__(self, log_metric, log_interval, window=10):
        self._log_metric = log_metric
        self._log_interval = log_interval
        self._reward = deque(maxlen=window)
        self._length = deque(maxlen=window)
        self._timeout = deque(maxlen=window)
        self._last_log_step = 0

    def record(self, steps, *, episode_reward, episode_length, timeout):
        """Push one completed episode and flush the window if due.

        ``timeout`` is the per-episode truncation flag (0/1) whose window mean
        is the truncation rate.
        """
        self._reward.append(float(episode_reward))
        self._length.append(float(episode_length))
        self._timeout.append(float(timeout))
        if steps - self._last_log_step >= self._log_interval:
            self._flush(steps)
            self._last_log_step = steps

    def _flush(self, steps):
        if not self._reward:
            return
        log_measurement(
            self._log_metric,
            "rollout",
            steps,
            episode_reward=statistics.fmean(self._reward),
            episode_length=statistics.fmean(self._length),
            timeout_rate=statistics.fmean(self._timeout),
        )

    def describe(self):
        """Short pbar fragment with the window-mean reward, or '' when empty."""
        if not self._reward:
            return ""
        return f"rollout_rew : {statistics.fmean(self._reward):8.2f}"
