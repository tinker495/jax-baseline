"""Build the replay storage that an algorithm declares through its replay need.

``ferrb`` holds every host-resident replay and speaks the core's replay protocols itself, except
that an adapter adds ``SeriesReplay`` to v0.2.0.
GPU-resident replay stays with Flashbax.
"""

from typing import Any

import ferrb

from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    SelfPredictionReplayNeed,
)
from jaxbl.core.timeseries import SeriesSpec, ensure_series_batch


class _SequenceReplay(ferrb.ReplayBuffer):
    """Self-prediction learners expect ``sample`` to return sequences of a fixed length."""

    sequence_length: int

    def __new__(cls, *, sequence_length: int, **options):
        # Only episode ends may cut a sequence, hence the horizon.
        replay = super().__new__(cls, **options, horizon=sequence_length)
        replay.sequence_length = sequence_length
        return replay

    def sample(self, batch_size, beta=0.4, *, uniform=False):
        return self.sample_sequences(batch_size, self.sequence_length, beta, uniform=uniform)


class _FerrbV02SeriesAdapter:
    """``SeriesReplay`` on top of ferrb v0.2.0, which only samples whole states.

    Frame stacks arrive rebuilt, so every key has a window of one. Everything else is the wrapped
    replay's. To be deleted once ferrb v0.3.0 is required (#218).
    """

    def __init__(self, replay: ferrb.ReplayBuffer, observation_space: dict[str, Any]):
        self._replay = replay
        self._observation_keys = tuple(observation_space)

    def __getattr__(self, name):
        return getattr(self._replay, name)

    # ``isinstance`` checks against the replay protocols do not see what ``__getattr__`` forwards.
    def __len__(self):
        return len(self._replay)

    def add(self, *args, **kwargs):
        return self._replay.add(*args, **kwargs)

    def sample(self, *args, **kwargs):
        return self._replay.sample(*args, **kwargs)

    def update_priorities(self, *args, **kwargs):
        return self._replay.update_priorities(*args, **kwargs)

    def series_spec(self, *, sequence_length=None):
        next_offset = 1 if sequence_length is None else None
        return {key: (1, next_offset) for key in self._observation_keys}

    def sample_series(self, batch_size, beta=0.4, *, sequence_length=None, uniform=False):
        if sequence_length is None:
            # Not ``self._replay.sample``, which returns sequences for ``_SequenceReplay``.
            batch = ferrb.ReplayBuffer.sample(self._replay, batch_size, beta, uniform=uniform)
        else:
            batch = self._replay.sample_sequences(
                batch_size, sequence_length, beta, uniform=uniform
            )
        spec = SeriesSpec.from_mapping(self.series_spec(sequence_length=sequence_length))
        return ensure_series_batch(batch, spec)


def _with_series(replay: ferrb.ReplayBuffer, need: LocalReplayNeed) -> Any:
    """The replay itself if its ferrb samples series, else an adapter that adds them."""
    if hasattr(replay, "sample_series"):
        return replay
    return _FerrbV02SeriesAdapter(replay, need.observation_space)


def _host_storage(need: LocalReplayNeed) -> dict[str, Any]:
    action = need.action_shape_or_n
    # Without alpha, ferrb samples uniformly and rejects every other priority option.
    priority = (
        {} if need.priority is None else {"alpha": need.priority.alpha, "eps": need.priority.eps}
    )
    return {
        "capacity": need.buffer_size,
        "observation_space": {key: tuple(shape) for key, shape in need.observation_space.items()},
        "action_shape": (action,) if isinstance(action, int) else tuple(action),
        "worker_size": need.worker_size,
        "compress_observations": need.compress_observations,
        "n_frames": need.n_frames,
        "seed": need.seed,
        **priority,
    }


def make_replay_buffer(need: LocalReplayNeed) -> ReplayBuffer:
    """Create the replay of a single-process learner on its resolved memory backend."""
    if need.memory_backend not in ("cpu", "gpu"):
        raise ValueError("Replay memory_backend must be resolved to 'cpu' or 'gpu'")
    sequences = isinstance(need, SelfPredictionReplayNeed)
    if sequences and need.worker_size != 1:
        raise ValueError(
            f"Self-prediction replay supports one worker, got worker_size={need.worker_size}"
        )
    if need.memory_backend == "gpu":
        if need.compress_observations:
            raise ValueError("GPU replay does not support frame-stack compression")
        if need.device is not None and need.device.platform != "gpu":
            raise ValueError("GPU replay requires a GPU storage device")
        from replay_memory.flashbax_buffer import FlashbaxReplayBuffer

        return FlashbaxReplayBuffer(need)

    options = _host_storage(need)
    if not sequences:
        replay = ferrb.ReplayBuffer(**options, n_step=need.n_step, gamma=need.gamma)
    else:
        replay = _SequenceReplay(**options, sequence_length=need.prediction_depth)
    return _with_series(replay, need)


def make_apex_replay(need: LocalReplayNeed) -> PrioritizedReplayBuffer:
    """Create the replay that an APE-X actor thread fills while the learner samples it."""
    if need.priority is None:
        raise ValueError("APE-X replay requires priorities")
    replay = ferrb.ReplayBuffer(**_host_storage(need), n_step=need.n_step, gamma=need.gamma)
    return _with_series(replay, need)
