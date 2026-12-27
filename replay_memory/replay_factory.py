"""Build the replay storage that an algorithm declares through its replay need.

``ferrb`` holds every host-resident replay and speaks the core's replay protocols itself.
GPU-resident replay stays with Flashbax.
"""

from typing import Any

import ferrb
import numpy as np

from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    SelfPredictionReplayNeed,
)


def _pack_rolling_frames(stacked: np.ndarray, n_frames: int) -> np.ndarray:
    """Pack ``(B, K + 1, H, W, C * F)`` rolling stacks into ``(B, K + F, H, W, C)`` frames."""
    batch_size, _, height, width, channels = stacked.shape
    frame_channels = channels // n_frames
    first = stacked[:, 0].reshape(batch_size, height, width, n_frames, frame_channels)
    first = np.transpose(first, (0, 3, 1, 2, 4))
    rest = stacked[:, 1:, :, :, -frame_channels:]
    return np.concatenate((first, rest), axis=1)


class _SequenceReplay(ferrb.ReplayBuffer):
    """Self-prediction learners expect ``sample`` to return sequences of a fixed length."""

    sequence_length: int
    _compact_keys: tuple[str, ...]
    _n_frames: int
    _native_unstacked: bool

    def __new__(cls, *, sequence_length: int, **options):
        # Only episode ends may cut a sequence, hence the horizon.
        replay = super().__new__(cls, **options, horizon=sequence_length)
        replay.sequence_length = sequence_length
        n_frames = int(options.get("n_frames", 4))
        compress = bool(options.get("compress_observations", False)) and n_frames > 1
        replay._n_frames = n_frames
        replay._compact_keys = (
            tuple(key for key, shape in options["observation_space"].items() if len(shape) >= 3)
            if compress
            else ()
        )
        replay._native_unstacked = bool(replay._compact_keys)
        return replay

    def sample(self, batch_size, beta=0.4, *, uniform=False):
        if self._native_unstacked:
            try:
                return self.sample_sequences(
                    batch_size,
                    self.sequence_length,
                    beta,
                    uniform=uniform,
                    stack_frames=False,
                )
            except TypeError:
                # Older ferrb builds without ``stack_frames=False`` return stacked sequences.
                self._native_unstacked = False
        batch = self.sample_sequences(batch_size, self.sequence_length, beta, uniform=uniform)
        if not self._compact_keys:
            return batch
        obses = dict(batch["obses"])
        for key in self._compact_keys:
            obses[key] = _pack_rolling_frames(obses[key], self._n_frames)
        return {**batch, "obses": obses}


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
        if need.compress_observations and not sequences:
            raise ValueError("GPU replay supports frame-stack compression only for sequence replay")
        if need.device is not None and need.device.platform != "gpu":
            raise ValueError("GPU replay requires a GPU storage device")
        from replay_memory.flashbax_buffer import FlashbaxReplayBuffer

        return FlashbaxReplayBuffer(need)

    options = _host_storage(need)
    if not sequences:
        return ferrb.ReplayBuffer(**options, n_step=need.n_step, gamma=need.gamma)
    return _SequenceReplay(**options, sequence_length=need.prediction_depth)


def make_apex_replay(need: LocalReplayNeed) -> PrioritizedReplayBuffer:
    """Create the replay that an APE-X actor thread fills while the learner samples it."""
    if need.priority is None:
        raise ValueError("APE-X replay requires priorities")
    return ferrb.ReplayBuffer(**_host_storage(need), n_step=need.n_step, gamma=need.gamma)
