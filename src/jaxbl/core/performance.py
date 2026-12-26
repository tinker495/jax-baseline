"""Progress of one training run, its steady-state performance and what JAX compiled.

A run starts slowly: it fills the replay, trains for the first time and compiles every stage on
its first call. Throughput is therefore measured from the end of that warmup to the end of
training. The measurement waits for the device only at those two moments, never per step or update.
"""

import warnings
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter

import jax

from jaxbl.core.runtime_adapters import MetricLogger

# Emitted once per missed jit cache. A hit in the persistent compilation cache emits it too.
_BACKEND_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"
_COMPILE_EVENTS = {
    "/jax/core/compile/jaxpr_trace_duration",
    "/jax/core/compile/jaxpr_to_mlir_module_duration",
    _BACKEND_COMPILE_EVENT,
}

_scheduled: ContextVar[bool] = ContextVar("scheduled_compile", default=False)


@contextmanager
def scheduled_compile(scheduled: bool = True) -> Generator[None, None, None]:
    """Mark a call that compiles because the training schedule switches to a new static variant.

    Use it only for variants that are each compiled once, such as a periodic parameter reset.
    They still count as steady-state compiles, but ``strict_compiles`` accepts them.
    """
    token = _scheduled.set(scheduled)
    try:
        yield
    finally:
        _scheduled.reset(token)


class SteadyStateCompileError(RuntimeError):
    """JAX compiled a function in the steady state of a ``strict_compiles`` run."""


@dataclass
class _Compiles:
    functions: Counter[str] = field(default_factory=Counter)
    # Tracing and lowering included; compiles of two threads add up.
    seconds: float = 0.0

    def __str__(self) -> str:
        count = self.functions.total()
        return f"{count} compile{'' if count == 1 else 's'} ({self.seconds:.2f} s)"


@dataclass(frozen=True)
class _Mark:
    """Totals of the run at one moment with no work pending on the device."""

    time: float
    env_steps: int
    update_steps: int


class TrainingProgress:
    """Performed training transitions and minibatch update rounds for one run.

    Update rounds count a joint actor/critic minibatch once. Time includes evaluation within the
    training session; evaluation transitions are excluded.

    Enter it for the duration of the run. The steady state starts at the end of the first whole
    log interval that begins after an update and contains another one: by then the updates with
    and without logged diagnostics, evaluation and the logging itself have been compiled. It
    lasts until :meth:`finish`. With ``strict_compiles``, a compile in the steady state raises
    :class:`SteadyStateCompileError` in the calling thread.
    """

    def __init__(self, strict_compiles: bool = False):
        self.env_steps = 0
        self.update_steps = 0
        self.started_at = perf_counter()
        self._strict_compiles = strict_compiles
        self._explain_cache_misses = jax.config.values["jax_explain_cache_misses"]
        # Update rounds at the last log boundary.
        self._logged_updates = 0
        self._steady_start: _Mark | None = None
        # The actor thread compiles as well.
        self._lock = Lock()
        self._warmup_compiles = _Compiles()
        # Those of the current phase; None once the steady state has ended.
        self._compiles: _Compiles | None = self._warmup_compiles

    def __enter__(self) -> "TrainingProgress":
        jax.monitoring.register_event_duration_secs_listener(self._on_compile)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        jax.monitoring.unregister_event_duration_listener(self._on_compile)
        jax.config.update("jax_explain_cache_misses", self._explain_cache_misses)

    def log(self, logger: MetricLogger | None, steps: int, *, warm: bool = True) -> None:
        """Log the totals at a log boundary, where the warmup may end.

        ``warm=False`` extends the warmup while another thread still has to compile.
        """
        if logger is not None:
            logger.log_metric("progress/env_steps", self.env_steps, steps)
            logger.log_metric("progress/update_steps", self.update_steps, steps)
            logger.log_metric("time/elapsed_seconds", perf_counter() - self.started_at, steps)
        if self._steady_start is None and warm and 0 < self._logged_updates < self.update_steps:
            self._steady_start = self._mark()
            with self._lock:
                self._compiles = _Compiles()
            if self._strict_compiles:
                jax.config.update("jax_explain_cache_misses", True)
        self._logged_updates = self.update_steps

    def finish(self, logger: MetricLogger, steps: int) -> None:
        """End the steady state, then print its summary and log it under ``performance/``."""
        end = self._mark()
        with self._lock:
            compiles, self._compiles = self._compiles, None
        jax.config.update("jax_explain_cache_misses", self._explain_cache_misses)

        start = self._steady_start
        metrics: dict[str, float] = {}
        print("Performance")
        if start is None or compiles is None or end.update_steps == start.update_steps:
            print(
                f"  steady state : not reached in {end.time - self.started_at:.2f} s; "
                "it starts after the first whole log interval with updates"
            )
            if self._strict_compiles:
                warnings.warn(
                    "strict_compiles checked nothing: the run ended before its steady state",
                    stacklevel=2,
                )
        else:
            seconds = end.time - start.time
            metrics = {
                "warmup_seconds": start.time - self.started_at,
                "warmup_compiles": self._warmup_compiles.functions.total(),
                "warmup_compile_seconds": self._warmup_compiles.seconds,
                "steady_state_seconds": seconds,
                "env_steps_per_second": (end.env_steps - start.env_steps) / seconds,
                "updates_per_second": (end.update_steps - start.update_steps) / seconds,
                "steady_state_compiles": compiles.functions.total(),
                "steady_state_compile_seconds": compiles.seconds,
            }
            names = ", ".join(
                f"{name} x{count}" for name, count in compiles.functions.most_common()
            )
            print(
                f"  warmup       : {metrics['warmup_seconds']:.2f} s, {self._warmup_compiles}\n"
                f"  steady state : {seconds:.2f} s, "
                f"{metrics['env_steps_per_second']:.1f} env steps/s, "
                f"{metrics['updates_per_second']:.1f} updates/s, "
                f"{compiles}{f': {names}' if names else ''}"
            )
        # The backends of CPUs keep no memory statistics.
        device = jax.local_devices()[0]
        memory = device.memory_stats()
        if memory is not None:
            metrics["peak_memory_bytes"] = memory["peak_bytes_in_use"]
            metrics["memory_limit_bytes"] = memory["bytes_limit"]
            print(
                f"  peak memory  : {memory['peak_bytes_in_use'] / 2**20:.1f} MiB "
                f"of {memory['bytes_limit'] / 2**20:.1f} MiB on {device.device_kind}"
            )
        for name, value in metrics.items():
            logger.log_metric(f"performance/{name}", value, steps)

    def _mark(self) -> _Mark:
        jax.block_until_ready(jax.live_arrays())
        return _Mark(perf_counter(), self.env_steps, self.update_steps)

    def _on_compile(self, event: str, duration_secs: float, **metadata: str | int) -> None:
        if event not in _COMPILE_EVENTS:
            return
        with self._lock:
            compiles = self._compiles
            if compiles is None:
                return
            compiles.seconds += duration_secs
            if event != _BACKEND_COMPILE_EVENT:
                return
            function = str(metadata["fun_name"])
            compiles.functions[function] += 1
        if self._strict_compiles and compiles is not self._warmup_compiles and not _scheduled.get():
            raise SteadyStateCompileError(
                f"{function} was compiled after warmup, at {self.env_steps} environment steps "
                f"and {self.update_steps} updates. JAX logged the reason above as a tracing cache "
                "miss; if there is none, an argument moved to another device or sharding"
            )
