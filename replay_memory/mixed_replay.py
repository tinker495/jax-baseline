"""RLPD sampling (Ball et al., 2023) over independent online and frozen replays."""

from dataclasses import replace
from heapq import heappop, heappush
from typing import TYPE_CHECKING, Any, NamedTuple

import ferrb
import jax
import jax.numpy as jnp
import numpy as np

from jaxbl.core.offline_data import OfflineDataset
from jaxbl.core.replay_protocol import LocalReplayNeed

if TYPE_CHECKING:
    from replay_memory.flashbax_buffer import FlashbaxReplayBuffer


def _split_batch(batch_size: int, offline_ratio: float) -> tuple[int, int]:
    if not 0 <= offline_ratio <= 1:
        raise ValueError("offline_ratio must be between 0 and 1")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if offline_ratio == 0:
        return batch_size, 0
    if offline_ratio == 1:
        return 0, batch_size
    if batch_size < 2:
        raise ValueError("Mixed replay requires a batch_size of at least 2")
    offline = max(1, min(batch_size - 1, round(batch_size * offline_ratio)))
    return batch_size - offline, offline


class _MixedReplayBuffer:
    def __init__(self, online, offline, dataset: OfflineDataset, need: LocalReplayNeed):
        self.online, self.offline = online, offline
        self.offline_ratio = need.offline_ratio
        self._unit_batch_size = need.batch_size
        self.prioritized = need.priority is not None
        self._dataset: OfflineDataset | None = dataset

    def seed_normalizers(self, reward_normalizer, obs_rms=None):
        """Consume the host dataset once, before the first online transition."""
        dataset, self._dataset = self._dataset, None
        if dataset is None:
            raise ValueError("Offline statistics have already been seeded")
        if reward_normalizer is not None:
            reward_normalizer.seed_returns(dataset.discounted_returns(reward_normalizer.gamma))
        if obs_rms is not None:
            obs_rms.update(dataset.obses)

    def __len__(self):
        return len(self.offline if self.offline_ratio == 1 else self.online)

    def add(self, obs_t, action, reward, nxtobs_t, terminated, truncated=False, store_mask=None):
        self.online.add(obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask)

    def series_spec(self, *, sequence_length=None):
        spec = self.online.series_spec(sequence_length=sequence_length)
        if spec != self.offline.series_spec(sequence_length=sequence_length):
            raise ValueError("Online and offline replay series layouts differ")
        return spec

    def update_priorities(self, indexes, priorities):
        if not self.prioritized:
            raise ValueError("Priority updates require prioritized replay")
        indexes = np.asarray(indexes).reshape(-1)
        priorities = np.asarray(priorities).reshape(-1)
        if indexes.size != priorities.size:
            raise ValueError("Priority indexes and values must have matching sizes")
        mask = indexes >= 0
        if mask.any():
            self.online.update_priorities(indexes[mask].astype(self._index_dtype), priorities[mask])


class HostMixedReplayBuffer(_MixedReplayBuffer):
    """Draw one chunk from each ferrb replay, then mix *within* its learner batches."""

    _index_dtype = np.uint64

    def __init__(
        self,
        online: ferrb.ReplayBuffer,
        offline: ferrb.ReplayBuffer,
        dataset: OfflineDataset,
        need: LocalReplayNeed,
    ):
        super().__init__(online, offline, dataset, need)
        for episode in dataset.split_episodes():
            for i in range(episode.start, episode.stop):
                row = slice(i, i + 1)
                offline.add(
                    {k: v[row] for k, v in dataset.obses.items()},
                    dataset.actions[row],
                    dataset.rewards[row],
                    {k: v[row] for k, v in dataset.nxtobses.items()},
                    dataset.terminateds[row],
                    dataset.truncateds[row],
                )
        if len(offline) != len(dataset):
            raise ValueError("Offline replay did not retain every transition")

    def sample_series(self, batch_size, beta=0.4, *, sequence_length=None, uniform=False):
        unit = self._unit_batch_size
        if not batch_size or unit is None or batch_size % unit:
            unit = batch_size
        n_on, n_off = _split_batch(unit, self.offline_ratio)
        chunks = batch_size // unit
        if not n_off:
            return self.online.sample_series(
                batch_size, beta, sequence_length=sequence_length, uniform=uniform
            )
        offline = self.offline.sample_series(
            chunks * n_off, sequence_length=sequence_length, uniform=True
        )
        if n_on:
            online = self.online.sample_series(
                chunks * n_on, beta, sequence_length=sequence_length, uniform=uniform
            )
            if "indexes" in online:
                # ferrb uses uint64 handles. The mixed host batch needs a signed -1 sentinel.
                online["indexes"] = online["indexes"].view(np.int64)
        if self.prioritized and not uniform:
            offline["weights"] = np.ones(
                chunks * n_off, online["weights"].dtype if n_on else np.float32
            )
            offline["indexes"] = np.full(chunks * n_off, -1, np.int64)
        if not n_on:
            return offline

        def mix(a, b):
            shape = a.shape[1:]
            rows = (a.reshape(chunks, n_on, *shape), b.reshape(chunks, n_off, *shape))
            return np.concatenate(rows, axis=1).reshape(batch_size, *shape)

        return jax.tree.map(mix, online, offline)


def _worker_rows(episodes: list[slice], workers: int) -> np.ndarray:
    """Greedily balance whole episodes. Negative rows mark inactive lane tails."""
    lanes = [(0, i) for i in range(workers)]
    placements = []
    for episode in sorted(episodes, key=lambda s: s.start - s.stop):
        start, lane = heappop(lanes)
        stop = start + episode.stop - episode.start
        placements.append((episode, lane, slice(start, stop)))
        heappush(lanes, (stop, lane))
    rows = np.full((max(lanes)[0], workers), -1, np.int64)
    for episode, lane, times in placements:
        rows[times, lane] = np.arange(episode.start, episode.stop)
    return rows


def _device_offline(online: "FlashbaxReplayBuffer", dataset: OfflineDataset, need: LocalReplayNeed):
    from replay_memory.flashbax_buffer import FlashbaxReplayBuffer

    episodes = dataset.split_episodes()
    # Bound padding even when one episode dominates. Keep compressed frame streams in
    # input order: a new life can continue the preceding life's final stack.
    if need.compress_observations:
        rows = np.arange(len(dataset))[:, None]
    else:
        longest = max(s.stop - s.start for s in episodes)
        rows = _worker_rows(episodes, min(64, len(dataset) // longest))
    # Flashbax makes a start live only after a full lookahead. Inactive steps finish
    # every window without adding samples or changing terminal observations.
    offline = FlashbaxReplayBuffer(
        replace(
            need,
            buffer_size=rows.size,
            worker_size=rows.shape[1],
            priority=None,
            device=online.device,
            offline_data=None,
            offline_ratio=0.0,
        ),
        min_terminal_slots=len(episodes),
    )
    rows = np.pad(rows, ((0, online.depth), (0, 0)), constant_values=-1)
    # Gather time-major blocks directly instead of staging individual Python steps.
    batch = {
        "obses": dataset.obses,
        "nxtobses": dataset.nxtobses,
        "actions": dataset.actions,
        "rewards": dataset.rewards,
        "terminateds": dataset.terminateds,
    }
    state, pending = offline.state, offline._pending
    size = offline._staging_steps
    for start in range(0, len(rows), size):
        block = rows[start : start + size]
        inputs = (jax.tree.map(lambda a: a[block], batch), dataset.truncateds[block], block >= 0)
        state, pending = offline._add_compiled(
            state, pending, *jax.device_put(inputs, online.device)
        )
    offline.state, offline._pending = state, pending
    if len(offline) != len(dataset):
        raise ValueError("Offline replay did not retain every transition")
    return offline


class _MixedDeviceState(NamedTuple):
    online: Any
    offline: Any


class DeviceMixedReplayBuffer(_MixedReplayBuffer):
    """Carry both states explicitly through donated learner and rollout calls."""

    _index_dtype = np.int32

    def __init__(
        self, online: "FlashbaxReplayBuffer", dataset: OfflineDataset, need: LocalReplayNeed
    ):
        super().__init__(online, _device_offline(online, dataset, need), dataset, need)
        self.device = online.device
        self._sample_series_compiled = jax.jit(
            self._sample_series,
            static_argnames=("batch_size", "beta", "sequence_length", "uniform"),
        )

    @property
    def state(self):
        return _MixedDeviceState(self.online.state, self.offline.state)

    @state.setter
    def state(self, value):
        self.online.state, self.offline.state = value

    @property
    def _key(self):
        return self.online._key

    @_key.setter
    def _key(self, value):
        self.online._key = value

    @property
    def _pending(self):
        return self.online._pending

    @_pending.setter
    def _pending(self, value):
        self.online._pending = value

    def flush(self):
        self.online.flush()

    def prepare_add(self, obs, action, rewards, next_obs, terminated, truncated):
        return self.online.prepare_add(obs, action, rewards, next_obs, terminated, truncated)

    def _add(self, state, pending, batch, truncated, active):
        online, pending = self.online._add(state.online, pending, batch, truncated, active)
        return _MixedDeviceState(online, state.offline), pending

    def require_sampleable(self, beta):
        if self.offline_ratio < 1:
            self.online.require_sampleable(beta)
        if self.offline_ratio > 0:
            self.offline.require_sampleable(0.0)

    def _sample_series(self, state, key, batch_size, beta, *, sequence_length=None, uniform=False):
        n_on, n_off = _split_batch(batch_size, self.offline_ratio)
        key, key_on, key_off = jax.random.split(key, 3)
        if n_on:
            _, online = self.online._sample_series(
                state.online, key_on, n_on, beta, sequence_length=sequence_length, uniform=uniform
            )
            if not n_off:
                return key, online
        _, offline = self.offline._sample_series(
            state.offline, key_off, n_off, 0.0, sequence_length=sequence_length, uniform=True
        )
        if self.prioritized and not uniform:
            offline["weights"] = jnp.ones(n_off, online["weights"].dtype if n_on else jnp.float32)
            offline["indexes"] = jnp.full(n_off, -1, online["indexes"].dtype if n_on else jnp.int32)
        if not n_on:
            return key, offline
        return key, jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=0), online, offline)

    def sample_series(self, batch_size, beta=0.4, *, sequence_length=None, uniform=False):
        self.require_sampleable(beta)
        self._key, batch = self._sample_series_compiled(
            self.state,
            self._key,
            batch_size,
            beta,
            sequence_length=sequence_length,
            uniform=uniform,
        )
        return batch

    def _update_priorities(self, state, indexes, priorities):
        online = self.online._update_priorities(state.online, indexes, priorities)
        return _MixedDeviceState(online, state.offline)

    def update_priorities(self, indexes, priorities):
        # Flashbax masks negative rows inside its compiled update. Keep device inputs there.
        if isinstance(indexes, jax.Array) or isinstance(priorities, jax.Array):
            self.online.update_priorities(indexes, priorities)
        else:
            super().update_priorities(indexes, priorities)
