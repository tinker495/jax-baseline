"""Build the replay storage that an algorithm declares through its replay need.

``ferrb`` holds every host-resident replay and speaks the core's replay protocols itself.
GPU-resident replay stays with Flashbax.
"""

from typing import Any

import ferrb
import jax

from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    SelfPredictionReplayNeed,
)


class _TransitionReplay(ferrb.ReplayBuffer):
    """Simulators may step on the device. One explicit transfer then copies the step to the host."""

    def add(self, obs_t, action, reward, nxtobs_t, terminated, truncated=False, store_mask=None):
        step: tuple[Any, ...] = (obs_t, action, reward, nxtobs_t, terminated, truncated)
        if isinstance(reward, jax.Array):
            step = jax.device_get(step)
        super().add(*step, store_mask)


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
        return _TransitionReplay(**options, n_step=need.n_step, gamma=need.gamma)
    if need.priority is not None:
        # SPR and BBF divide importance weights by the largest one of the batch.
        options["is_weight_mode"] = "batch_max"
    return _SequenceReplay(**options, sequence_length=need.prediction_depth)


def make_apex_replay(need: LocalReplayNeed) -> PrioritizedReplayBuffer:
    """Create the replay that an APE-X actor thread fills while the learner samples it."""
    if need.priority is None:
        raise ValueError("APE-X replay requires priorities")
    return ferrb.ReplayBuffer(**_host_storage(need), n_step=need.n_step, gamma=need.gamma)
