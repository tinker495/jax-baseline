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
from replay_memory.impala_buffers import EpochBuffer


class _DeviceSteps:
    """Simulators may step on the device. One explicit transfer then copies the step to the host."""

    def add(self, obs_t, action, reward, nxtobs_t, terminated, truncated=False, store_mask=None):
        step = (obs_t, action, reward, nxtobs_t, terminated, truncated)
        if isinstance(reward, jax.Array):
            step = jax.device_get(step)
        super().add(*step, store_mask)


class _TransitionReplay(_DeviceSteps, ferrb.ReplayBuffer):
    pass


class _PrioritizedTransitionReplay(_DeviceSteps, ferrb.PrioritizedReplayBuffer):
    pass


def _host_storage(need: LocalReplayNeed) -> dict[str, Any]:
    action = need.action_shape_or_n
    return {
        "capacity": need.buffer_size,
        "observation_space": {key: tuple(shape) for key, shape in need.observation_space.items()},
        "action_shape": (action,) if isinstance(action, int) else tuple(action),
        "worker_size": need.worker_size,
        "compress_observations": need.compress_observations,
        "n_frames": need.n_frames,
        "seed": need.seed,
    }


def make_replay_buffer(need: LocalReplayNeed) -> ReplayBuffer:
    """Create the replay of a single-process learner on its resolved memory backend."""
    if need.memory_backend not in ("cpu", "gpu"):
        raise ValueError("Replay memory_backend must be resolved to 'cpu' or 'gpu'")
    sequences = isinstance(need, SelfPredictionReplayNeed)
    if sequences and (need.compress_observations or need.worker_size != 1):
        raise ValueError(
            "Self-prediction replay supports one worker and uncompressed observations, got "
            f"worker_size={need.worker_size}, compress_observations={need.compress_observations}"
        )
    if need.memory_backend == "gpu":
        if need.compress_observations:
            raise ValueError("GPU replay does not support frame-stack compression")
        if need.device is not None and need.device.platform != "gpu":
            raise ValueError("GPU replay requires a GPU storage device")
        from replay_memory.flashbax_buffer import FlashbaxReplayBuffer

        return FlashbaxReplayBuffer(need)

    options = _host_storage(need)
    if sequences:
        options["sequence_length"] = need.prediction_depth
        if need.priority is None:
            return ferrb.SequenceReplayBuffer(**options)
        # SPR and BBF divide importance weights by the largest one of the batch.
        return ferrb.PrioritizedSequenceReplayBuffer(
            **options,
            alpha=need.priority.alpha,
            eps=need.priority.eps,
            is_weight_mode="batch_max",
        )
    options |= {"n_step": need.n_step, "gamma": need.gamma}
    if need.priority is None:
        return _TransitionReplay(**options)
    return _PrioritizedTransitionReplay(**options, alpha=need.priority.alpha, eps=need.priority.eps)


def make_apex_replay(need: LocalReplayNeed) -> PrioritizedReplayBuffer:
    """Create the replay that an APE-X actor thread fills while the learner samples it."""
    if need.priority is None:
        raise ValueError("APE-X replay requires priorities")
    return ferrb.ConcurrentPrioritizedReplayBuffer(
        **_host_storage(need),
        n_step=need.n_step,
        gamma=need.gamma,
        alpha=need.priority.alpha,
        eps=need.priority.eps,
    )


def make_impala_worker_buffer(local_size: int, *, env_dict: dict) -> EpochBuffer:
    """Create the rollout buffer of one IMPALA worker, which also keeps ``log_prob``."""
    return EpochBuffer(local_size, env_dict)
