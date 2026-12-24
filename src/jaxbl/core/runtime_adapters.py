"""Core runtime adapter protocols and no-op defaults.

Direct core callers that do not inject experiments adapters get no TensorBoard,
no tqdm progress display, and no video recording. The repository's user-facing
experiment runners inject concrete implementations from ``experiments``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class MetricLogger(Protocol):
    """Scalar sink shared by environment adapters and experiment loggers."""

    def log_metric(self, key: str, value: Any, step: int | None = None) -> None:
        ...


@runtime_checkable
class MetricTotalLogger(MetricLogger, Protocol):
    """Sink that keeps averaging, so it takes each mean as its sum and sample count."""

    def log_metric_total(self, key: str, total: float, weight: int) -> None:
        ...


@runtime_checkable
class LoggerRun(MetricLogger, Protocol):
    """The stable contract the Algorithm Core logs through inside a run.

    Every backend implements the whole surface. ``log_histogram`` and
    ``declare_multiline_layout`` degrade to no-ops on backends that do not
    support them, so call sites never feature-test the logger or reach for a
    backend-specific writer.
    """

    def log_param(self, hparam_dict: dict) -> None:
        ...

    def log_histogram(self, key: str, value: Any, step: int | None = None) -> None:
        ...

    def declare_multiline_layout(self, eps: Iterable[float]) -> None:
        """Declare the per-epsilon rollout multiline layout (TensorBoard custom
        scalars). Backends without a custom-layout concept no-op."""
        ...

    def get_local_path(self, path: str) -> str:
        ...


class NoOpLoggerRun:
    """Protocol-safe ``LoggerRun`` used when no experiment adapter is injected."""

    def __init__(self, local_dir: str | None):
        self.local_dir = local_dir or "."

    def log_param(self, hparam_dict: dict) -> None:
        return None

    def log_metric(self, key: str, value: Any, step: int | None = None) -> None:
        return None

    def log_histogram(self, key: str, value: Any, step: int | None = None) -> None:
        return None

    def declare_multiline_layout(self, eps: Iterable[Any]) -> None:
        return None

    def get_local_path(self, path: str) -> str:
        return os.path.join(self.local_dir, path)


class NoOpLogger:
    """Protocol-safe logger used when no experiment adapter is injected."""

    def __init__(
        self, run_name: str, experiment_name: str, local_dir: str | None, agent: Any | None
    ):
        self.run = NoOpLoggerRun(local_dir)

    def log_hparams(self, agent_or_hparams: Any) -> None:
        return None

    def __enter__(self) -> NoOpLoggerRun:
        return self.run

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        return False

    def close(self) -> None:
        return None


class NoOpProgress:
    def __init__(self, *args: Any, **kwargs: Any):
        self._range = range(*args)

    def __iter__(self) -> Iterator[int]:
        return iter(self._range)

    def set_description(self, desc: str) -> None:
        return None


def make_progress(*args: Any, **_kwargs: Any) -> NoOpProgress:
    """Core progress factory; experiments injects tqdm for user-facing runs."""

    return NoOpProgress(*args)
