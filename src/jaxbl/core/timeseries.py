"""Observations as a time series that stores every entry once.

Replays and rollouts emit ``obs_series``, a flat dict of ``(rows, length, *entry)`` arrays in their
stored dtype, together with a static :class:`SeriesSpec`. The state at position ``p`` of a row is
the ``window`` consecutive entries from ``p`` on, joined oldest first along the last axis. A window
of one is the entry itself.

The functions here read states out of a series inside a compiled update. They keep the stored
dtype, so an update can carry compact ``uint8`` pixels through its scans and convert only the
minibatch in use.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np

from jaxbl.core.env_protocols import Observation
from jaxbl.math.jax_utils import convert_normalized_obs

# A static position shared by all rows, several of them, or an array: one position for all rows
# ``()``, one per row ``(rows,)`` or several per row ``(rows, K)``.
Positions: TypeAlias = int | Sequence[int] | jax.Array


@jax.tree_util.register_static
@dataclass(frozen=True, slots=True)
class LeafView:
    """How to read the states of one observation key.

    ``next_offset`` is the distance from a transition's state to its successor. It is ``None`` for
    sequences, whose states are read by position.
    """

    window: int = 1
    next_offset: int | None = 1

    def __post_init__(self):
        # Exact ints: a bool, float or array would compare fine and fail later, inside a trace.
        if type(self.window) is not int or self.window < 1:
            raise ValueError(f"window must be an int of at least 1, got {self.window!r}")
        if self.next_offset is not None and (
            type(self.next_offset) is not int or self.next_offset < 1
        ):
            raise ValueError(
                f"next_offset must be None or an int of at least 1, got {self.next_offset!r}"
            )


@jax.tree_util.register_static
@dataclass(frozen=True, slots=True)
class SeriesSpec(Mapping[str, LeafView]):
    """Immutable, hashable mapping from observation keys to their views, sorted by key."""

    views: tuple[tuple[str, LeafView], ...]

    def __post_init__(self):
        views = tuple((key, view) for key, view in self.views)
        if not all(isinstance(key, str) and isinstance(view, LeafView) for key, view in views):
            raise TypeError("SeriesSpec maps str to LeafView; see SeriesSpec.from_mapping")
        if len(dict(views)) != len(views):
            raise ValueError("SeriesSpec keys must be unique")
        object.__setattr__(self, "views", tuple(sorted(views, key=lambda item: item[0])))

    @classmethod
    def from_mapping(cls, views: Mapping[str, LeafView | tuple[int, int | None]]) -> SeriesSpec:
        """Accept the plain ``(window, next_offset)`` tuples of ``SeriesReplay.series_spec``."""
        return cls(
            tuple(
                (key, view if isinstance(view, LeafView) else LeafView(*view))
                for key, view in views.items()
            )
        )

    def __getitem__(self, key: str) -> LeafView:
        return dict(self.views)[key]

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self.views)

    def __len__(self) -> int:
        return len(self.views)


def _join_window(entries, axis):
    """Merge the window at ``axis`` into the last axis, oldest entry first."""
    if entries.ndim == axis + 1:  # scalar entries: the window already is the last axis
        return entries
    entries = jnp.moveaxis(entries, axis, -2)
    return entries.reshape(*entries.shape[:-2], entries.shape[-2] * entries.shape[-1])


def _row_indexes(positions, rows):
    """``positions`` as int32 ``(rows,)`` or ``(rows, K)``.

    Positions may arrive as ``uint8``, which would wrap around when the window is added.
    """
    if isinstance(positions, (int, Sequence)):
        positions = np.asarray(positions, np.int32)
        return jnp.broadcast_to(positions, (rows, *positions.shape))
    positions = jnp.asarray(positions, jnp.int32)
    return jnp.broadcast_to(positions, (rows,)) if positions.ndim == 0 else positions


def clear_invalid_rows(valid, rollout):
    """Zero the rows of ``rollout`` that are not ``valid``, before a model or a loss reads them.

    A masked loss alone does not keep them out of its gradient: the zero cotangent of a row still
    multiplies the derivatives at its values, and ``0 * NaN`` is NaN.
    """

    def clear(value):
        mask = valid.reshape(valid.shape + (1,) * (value.ndim - valid.ndim))
        return jnp.where(mask, value, jnp.zeros_like(value))

    return jax.tree.map(clear, rollout)


def _window_floor(episode_starts, window):
    """First readable entry per state, preserving prefix history before any reset."""
    own_entry = jnp.arange(episode_starts.shape[1], dtype=jnp.int32) + window - 1
    return jax.lax.cummax(jnp.where(episode_starts, own_entry, 0), axis=1)


def rollout_minibatches(flat, series, spec, episode_starts):
    """Return the epoch shuffle and the per-minibatch observation reader.

    Whole states keep the flat gather before the scan. For frame stacks shuffle
    only indices. Compute episode boundaries once, then gather just the selected
    row and window for each sample inside the scan. Clear invalid samples after
    stacking, as already done for the flat inputs during preprocessing.
    """
    if episode_starts is None or all(v.window == 1 for v in spec.values()):
        return (
            lambda indices: jax.tree.map(lambda x: x[indices], flat),
            lambda batch, valid=None: batch,
        )

    return lambda indices: indices, _rollout_reader(
        series, spec, episode_starts, episode_starts.shape[1] - 1
    )


def _rollout_reader(series, spec, episode_starts, steps):
    """Read flat worker-major indices over steps per worker, optionally including the cutoff."""
    series = jax.tree.map(jnp.asarray, series)
    depths = {view.window for view in spec.values() if view.window > 1}
    floors = {depth: _window_floor(episode_starts, depth) for depth in depths}

    def read(indices, valid=None):
        rows, times = jnp.divmod(indices, steps)
        result = {}
        for name, leaf in series.items():
            depth = spec[name].window
            if depth == 1:
                result[name] = leaf[rows, times]
            else:
                first = floors[depth][rows, times]
                entries = jnp.maximum(times[:, None] + jnp.arange(depth), first[:, None])
                result[name] = _join_window(leaf[rows[:, None], entries], axis=1)
        return result if valid is None else clear_invalid_rows(valid.reshape(-1), result)

    return read


def _extract_leaf(leaf, window, positions, filled=None, episode_starts=None):
    if isinstance(positions, (int, Sequence)):
        first, last = (
            (positions, positions)
            if isinstance(positions, int)
            else (min(positions), max(positions))
        )
        if filled is not None:
            last = min(last, filled.shape[1])  # the clamp below reaches no further
        # A gather would clamp these silently.
        if first < 0 or last + window > leaf.shape[1]:
            raise ValueError(
                f"positions {first}..{last} with window {window} exceed a series of length "
                f"{leaf.shape[1]}"
            )
    if window == 1:
        episode_starts = None  # a single entry never reaches into the previous episode
    if filled is None and episode_starts is None:
        if isinstance(positions, int):
            if window == 1:
                return jax.lax.index_in_dim(leaf, positions, axis=1, keepdims=False)
            entries = jax.lax.slice_in_dim(leaf, positions, positions + window, axis=1)
            return _join_window(entries, axis=1)
        if window == 1 and isinstance(positions, range) and positions.step == 1:
            return jax.lax.slice_in_dim(leaf, positions.start, positions.stop, axis=1)

    rows = leaf.shape[0]
    indexes = _row_indexes(positions, rows)
    if filled is not None:
        last_state = jnp.sum(filled, axis=1, dtype=jnp.int32)
        indexes = jnp.minimum(indexes, last_state.reshape(rows, *(1,) * (indexes.ndim - 1)))
    entries = indexes
    if window > 1:
        entries = indexes[..., None] + jnp.arange(window, dtype=jnp.int32)
        if episode_starts is not None:
            first_entry = _window_floor(episode_starts, window)
            first_entry = jnp.take_along_axis(first_entry, indexes.reshape(rows, -1), axis=1)
            entries = jnp.maximum(entries, first_entry.reshape(*indexes.shape, 1))
    values = jax.vmap(lambda row, index: jnp.take(row, index, axis=0, mode="clip"))(leaf, entries)
    return values if window == 1 else _join_window(values, axis=indexes.ndim)


def extract_windows(
    series: Observation,
    spec: SeriesSpec,
    positions: Positions,
    *,
    filled: jax.Array | None = None,
    episode_starts: jax.Array | None = None,
) -> Observation:
    """States at ``positions``, in the stored dtype.

    An int gives ``(rows, *state)`` and, without masks, compiles to a slice. A list, tuple or range
    of ints gives ``(rows, K, *state)``. Arrays index each row by itself: ``(rows,)`` gives
    ``(rows, *state)`` and ``(rows, K)`` gives ``(rows, K, *state)``.

    Args:
        filled: bool ``(rows, K)``, the steps before the end of a sequence. Positions past the end
            read the last state, the one that the last filled step led to.
        episode_starts: bool ``(rows, T + 1)`` for a rollout whose windowed leaves hold ``window - 1``
            entries of history before step 0. Windows do not reach past the start of their episode
            and repeat its first entry instead. An episode that started before the rollout reads
            the history as it is, so the producer has to pad that one.
    """
    return {
        key: _extract_leaf(leaf, spec[key].window, positions, filled, episode_starts)
        for key, leaf in series.items()
    }


def extract_obs_pair(series: Observation, spec: SeriesSpec) -> tuple[Observation, Observation]:
    """``(obses, nxtobses)`` of a transition batch, both by slicing."""
    sequences = [key for key in series if spec[key].next_offset is None]
    if sequences:
        raise ValueError(f"{sequences} belong to sequences: they have no next_offset")
    nxtobses = {
        key: _extract_leaf(leaf, spec[key].window, spec[key].next_offset)
        for key, leaf in series.items()
    }
    return extract_windows(series, spec, 0), nxtobses


def extract_and_normalize(
    series: Observation,
    spec: SeriesSpec,
    positions: Positions,
    *,
    obs_apply: Callable[[Observation, Any], Observation] | None = None,
    obs_stats: Any = None,
    convert_uint8: bool = True,
    filled: jax.Array | None = None,
    episode_starts: jax.Array | None = None,
) -> Observation:
    """Model inputs at ``positions``: whole states, as float32 unless ``convert_uint8`` is off.

    ``obs_apply(obses, obs_stats)`` runs last. It sees pixels in [0, 1] after the conversion, so
    statistics of raw pixels need ``convert_uint8=False``.
    """
    obses = extract_windows(series, spec, positions, filled=filled, episode_starts=episode_starts)
    if convert_uint8:
        obses = convert_normalized_obs(obses)
    return obses if obs_apply is None else obs_apply(obses, obs_stats)


def extract_and_augment(
    series: Observation,
    spec: SeriesSpec,
    positions: Positions,
    key: jax.Array,
    augment_fn: Callable[[jax.Array, Observation], Observation],
    *,
    convert_uint8: bool = True,
    filled: jax.Array | None = None,
) -> Observation:
    """``augment_fn(key, obses)`` of the states at ``positions`` and of no others."""
    obses = extract_and_normalize(
        series, spec, positions, convert_uint8=convert_uint8, filled=filled
    )
    return augment_fn(key, obses)


def _map_batches(fn, xs, batch_size):
    """``fn(xs)`` one batch of rows after the other.

    ``lax.map`` has a ``batch_size`` of its own, but it calls ``fn`` with single rows under ``vmap``.
    """
    rows = len(jax.tree.leaves(xs)[0])
    if batch_size is None or batch_size >= rows:
        return fn(xs)
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    batches, rest = divmod(rows, batch_size)
    batched = jax.tree.map(
        lambda x: x[: rows - rest].reshape(batches, batch_size, *x.shape[1:]), xs
    )
    values = jax.lax.map(fn, batched)
    values = values.reshape(-1, *values.shape[2:])
    if rest:
        values = jnp.concatenate((values, fn(jax.tree.map(lambda x: x[rows - rest :], xs))))
    return values


def evaluate_series_values(
    value_fn: Callable[[Observation], jax.Array],
    series: Observation,
    spec: SeriesSpec,
    *,
    episode_starts: jax.Array | None = None,
    batch_size: int | None = None,
    valid: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Values of the ``T`` states of a rollout and of their successors, from one critic pass.

    ``value_fn`` maps a batch of raw states ``(N, *state)`` to ``(N, ...)``. It closes over the
    parameters and the normalization of the critic. With ``batch_size``, it reads the states in
    batches of that many, the last of which may be smaller, so only one batch of ``uint8`` pixels
    is float32 at a time. If supplied, the (rows, T + 1) valid mask clears whole states after
    stacking, preserving frames a later valid observation may need.
    """
    lengths = {leaf.shape[1] - spec[key].window + 1 for key, leaf in series.items()}
    if len(lengths) != 1:
        raise ValueError(f"Observation keys hold different numbers of states: {sorted(lengths)}")
    states = lengths.pop()
    if (
        episode_starts is not None
        and batch_size is not None
        and batch_size < episode_starts.size
        and any(v.window > 1 for v in spec.values())
    ):
        read = _rollout_reader(series, spec, episode_starts, states)

        def evaluate(indices):
            mask = None if valid is None else valid.reshape(-1)[indices]
            return value_fn(read(indices, mask))

        values = _map_batches(evaluate, jnp.arange(episode_starts.size), batch_size)
    else:
        obses = extract_windows(series, spec, range(states), episode_starts=episode_starts)
        if valid is not None:
            obses = clear_invalid_rows(valid, obses)
        obses = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), obses)
        values = _map_batches(value_fn, obses, batch_size)
    values = values.reshape(-1, states, *values.shape[1:])
    return values[:, :-1], values[:, 1:]


def pack_endpoints(obses: Observation, nxtobses: Observation) -> Observation:
    """Series of whole states and their successors, to be read with ``LeafView(1, 1)``.

    NumPy arrays stay on the host.
    """
    return {
        key: (np if isinstance(value, np.ndarray) else jnp).stack((value, nxtobses[key]), axis=1)
        for key, value in obses.items()
    }


def ensure_series_batch(data: dict[str, Any], spec: SeriesSpec) -> dict[str, Any]:
    """``data`` with its observations as ``obs_series``.

    Accepts batches that have it already, ``(obses, nxtobses)`` transitions, and sequences that
    hold all their states in ``obses``. The last two consist of whole states, so ``spec`` must read
    them with a window of one.
    """
    if "obs_series" in data:
        return data
    transitions = "nxtobses" in data
    view = LeafView(1, 1 if transitions else None)
    if any(spec[key] != view for key in data["obses"]):
        raise ValueError(f"A batch of whole states must be read with {view}, got {spec}")
    batch = {name: value for name, value in data.items() if name not in ("obses", "nxtobses")}
    batch["obs_series"] = (
        pack_endpoints(data["obses"], data["nxtobses"]) if transitions else data["obses"]
    )
    return batch
