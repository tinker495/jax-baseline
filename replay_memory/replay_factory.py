"""Build the replay storage that an algorithm declares through its replay need.

Host replay uses ferrb and device replay uses Flashbax. Both sample series natively.
"""

from typing import Any

import ferrb

from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    SelfPredictionReplayNeed,
)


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
    if sequences and need.memory_backend == "cpu" and need.worker_size != 1:
        raise ValueError(
            f"Self-prediction replay supports one worker, got worker_size={need.worker_size}"
        )
    if need.memory_backend == "gpu":
        if need.device is not None and need.device.platform != "gpu":
            raise ValueError("GPU replay requires a GPU storage device")
        from replay_memory.flashbax_buffer import FlashbaxReplayBuffer

        return FlashbaxReplayBuffer(need)

    options = _host_storage(need)
    if sequences:
        # Only episode ends may cut a prediction sequence.
        return ferrb.ReplayBuffer(**options, horizon=need.prediction_depth)
    return ferrb.ReplayBuffer(**options, n_step=need.n_step, gamma=need.gamma)


def make_apex_replay(need: LocalReplayNeed) -> PrioritizedReplayBuffer:
    """Create the replay that an APE-X actor thread fills while the learner samples it."""
    if need.priority is None:
        raise ValueError("APE-X replay requires priorities")
    return ferrb.ReplayBuffer(**_host_storage(need), n_step=need.n_step, gamma=need.gamma)
