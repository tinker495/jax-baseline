"""Core-owned replay factory protocols.

Concrete replay storage lives in adapter packages such as :mod:`replay_memory`.
Algorithm-family code depends on these minimal callable seams instead of naming
a storage backend.
"""

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import jax

from jaxbl.core.env_protocols import Observation


def select_replay_device(observations: Observation, *, required: bool) -> jax.Device | None:
    """Follow a single GPU observation device, or require an available GPU."""
    devices: set[jax.Device] = set()
    for value in observations.values():
        if not isinstance(value, jax.Array):
            devices.clear()
            break
        devices.update(value.devices())
    if len(devices) == 1:
        device = devices.pop()
        if device.platform == "gpu":
            return device
    if not required:
        return None
    try:
        return jax.devices("gpu")[0]
    except (RuntimeError, IndexError) as error:
        raise ValueError("memory_backend='gpu' requires a JAX GPU device") from error


@dataclass(frozen=True)
class PriorityNeed:
    alpha: float
    eps: float


@runtime_checkable
class ReplayWriter(Protocol):
    def add(
        self,
        obs_t,
        action,
        reward,
        nxtobs_t,
        terminated,
        truncated=False,
        store_mask=None,
    ) -> None:
        ...


@runtime_checkable
class ReplayBuffer(ReplayWriter, Protocol):
    def __len__(self) -> int:
        ...

    def sample(self, batch_size: int, *args: Any, **kwargs: Any) -> dict[str, Any]:
        ...


@runtime_checkable
class PrioritizedReplayBuffer(ReplayBuffer, Protocol):
    def update_priorities(self, indexes: Any, priorities: Any) -> None:
        ...


@runtime_checkable
class SeriesReplay(Protocol):
    """Replay that returns observations as the series of :mod:`jaxbl.core.timeseries`.

    Without ``sequence_length`` both methods describe transitions, with it sequences of that many
    steps.
    """

    def series_spec(
        self, *, sequence_length: int | None = None
    ) -> dict[str, tuple[int, int | None]]:
        """``(window, next_offset)`` per observation key; see ``SeriesSpec.from_mapping``."""
        ...

    def sample_series(
        self,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> dict[str, Any]:
        """A batch with ``obs_series`` in place of ``obses`` and ``nxtobses``.

        Sequences add ``filled``, the steps before their end.
        """
        ...


@runtime_checkable
class DeviceReplayBuffer(ReplayBuffer, Protocol):
    """Device-resident replay supporting fused compiled add/sample/priority steps.

    ``add`` may hold host transitions back to insert several at once. Reading ``state`` or
    calling ``flush`` inserts them, so batching never changes what a reader sees.
    """

    state: Any
    _key: Any
    _pending: Any

    def flush(self) -> None:
        ...

    def require_sampleable(self, beta: float) -> None:
        ...

    def peek(self, batch_size: int, beta: float = 0.4) -> dict[str, Any]:
        ...

    def prepare_add(
        self, obs: Any, action: Any, rewards: Any, next_obs: Any, terminated: Any, truncated: Any
    ) -> Any:
        ...

    def _add(self, state: Any, pending: Any, batch: Any, truncated: Any, active: Any) -> Any:
        ...

    def _sample(self, state: Any, key: Any, batch_size: int, beta: float) -> Any:
        ...

    def _update_priorities(self, state: Any, indexes: Any, priorities: Any) -> Any:
        ...


@runtime_checkable
class DeviceSeriesReplay(DeviceReplayBuffer, SeriesReplay, Protocol):
    """A device replay that can draw series inside a compiled learner update."""

    def _sample_series(
        self,
        state: Any,
        key: jax.Array,
        batch_size: int,
        beta: float,
        *,
        sequence_length: int | None = None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        ...


@dataclass(frozen=True, kw_only=True)
class LocalReplayNeed:
    buffer_size: int
    observation_space: Any
    action_shape_or_n: Any
    worker_size: int = 1
    n_step: int = 1
    gamma: float = 0.99
    priority: PriorityNeed | None = None
    compress_observations: bool = False
    n_frames: int = 4
    memory_backend: Literal["cpu", "gpu"] = "cpu"
    device: jax.Device | None = None
    seed: int = 0


@dataclass(frozen=True, kw_only=True)
class SelfPredictionReplayNeed(LocalReplayNeed):
    prediction_depth: int


class ReplayBufferFactory(Protocol):
    def __call__(self, need: LocalReplayNeed) -> Any:
        ...


def require_replay_factory(factory: Any, role: str) -> Any:
    """Return ``factory`` or fail fast when composition omitted the adapter."""
    if factory is None:
        raise ValueError(
            f"{role} is required. Supply a concrete replay factory from the "
            "experiments/replay_memory adapter composition layer."
        )
    return factory
