"""The profiled window of a training run: its stage annotations, capture and summary.

The rollout loops and learners mark every :class:`Stage` with ``jax.profiler.TraceAnnotation``,
which costs a fraction of a microsecond while no trace is recorded. :class:`ProfileCapture`
records one window of a run and :func:`summarize` reduces the trace to a :class:`ProfileSummary`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import jax
from jax.profiler import ProfileData, TraceAnnotation


class Stage(StrEnum):
    """Names of the spans that split the time of a training thread. They never nest."""

    # Observation to environment action, transfers included.
    ACTION = "step.action"
    # Stepping and resetting the environments, and waiting for them.
    ENV = "step.env"
    # Storing the transition. The Sebulba actor also waits here for room in the rollout queue.
    RECORD = "step.record"
    # Drawing the training batch and uploading it. IMPALA also waits here for rollouts.
    SAMPLE = "train.sample"
    # The update, the write-back of replay priorities and the parameter handover to a Sebulba
    # actor. A device replay samples in here.
    UPDATE = "train.update"
    # A whole periodic evaluation.
    EVAL = "eval"
    # Downloading the episode statistics that a device rollout keeps on the device.
    METRICS = "rollout.metrics"


@dataclass(frozen=True)
class ProfileWindow:
    """Which steps to trace, counted like the step argument of the run.

    The window opens at the first iteration at or past ``start`` and closes at the first later
    one at or past ``end``, so it always holds whole iterations.
    """

    start: int
    end: int
    # Where to keep the trace, relative to the run directory of the logger. None discards it.
    directory: str | None = None


# Spans the traced window on the thread that trains.
_WINDOW = "profile.window"
# Event names of jaxlib 0.12.2, the same on CPUs and GPUs: one event for each execution of a
# compiled function, and one for each JAX array that the host reads, including the wait for it.
_DISPATCH = "CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice"
_HOST_READ = "np.asarray(jax.Array)"


class ProfileCapture:
    """Records the trace of one :class:`ProfileWindow`; it opens at most once."""

    def __init__(self, window: ProfileWindow):
        self.window = window
        self.data: ProfileData | None = None
        # The profiler session and the annotation that spans the window, while it is open.
        self._recording: tuple[jax.profiler.ProfileSession, TraceAnnotation] | None = None

    @property
    def running(self) -> bool:
        return self._recording is not None

    def due(self, steps: int) -> bool:
        """Whether the window opens or closes before the iteration at ``steps``."""
        if self.running:
            return steps >= self.window.end
        return self.data is None and steps >= self.window.start

    def start(self) -> None:
        options = jax.profiler.ProfileOptions()
        # The default records every Python call, which slows the host loop down many times over.
        options.python_tracer_level = 0
        # Annotations and dispatches, without the allocator events of the default level.
        options.host_tracer_level = 1
        session = jax.profiler.ProfileSession(profiler_options=options).start()
        # An annotation that is created before the session starts is never recorded.
        annotation = TraceAnnotation(_WINDOW)
        annotation.__enter__()
        self._recording = session, annotation

    def stop(self) -> None:
        if self._recording is None:
            raise RuntimeError("The profiled window is not open")
        session, annotation = self._recording
        self._recording = None
        annotation.__exit__(None, None, None)
        self.data = session.stop()

    def export(self, directory: str) -> Path:
        """Write the finished trace for XProf and return the path of its ``.xplane.pb`` file."""
        if self.data is None:
            raise RuntimeError("The profiled window is not finished")
        # Unique, since the runs of a sweep may share the directory.
        session_id = f"{time.strftime('%Y_%m_%d_%H_%M_%S')}_{os.getpid()}"
        jax.profiler.export_profile_data(self.data, directory, session_id=session_id)
        session = Path(directory, "plugins", "profile", session_id)
        return next(session.glob("*.xplane.pb")).resolve()


@dataclass(frozen=True)
class SpanTotal:
    count: int = 0
    seconds: float = 0.0


@dataclass(frozen=True)
class TransferTotal:
    """Copies in one direction. ``seconds`` is the time of the copies on the device."""

    count: int = 0
    seconds: float = 0.0
    bytes: int = 0


@dataclass(frozen=True)
class DeviceProfile:
    """What the GPU did in the window, from every context of the process."""

    # H2D, D2H and D2D, and other kinds if there were any.
    transfers: dict[str, TransferTotal]
    kernel_launches: int
    # Time with at least one running kernel; overlapping kernels count once.
    kernel_seconds: float


@dataclass(frozen=True)
class ProfileSummary:
    """Totals of one profiled window."""

    seconds: float
    env_steps: int
    update_steps: int
    # Executions of compiled functions, including those of a policy that acts on the CPU.
    dispatches: int
    # JAX arrays read by the host and the time its threads were blocked in those reads.
    host_reads: SpanTotal
    # JAX platform that trained.
    backend: str
    # None: the trace has no GPU events, as on the CPU backend.
    device: DeviceProfile | None
    # Stages of the thread that trains, and of the Sebulba actor thread if there is one.
    stages: dict[Stage, SpanTotal]
    actor_stages: dict[Stage, SpanTotal]

    def __str__(self) -> str:
        lines = [
            f"window       : {self.seconds:.3f} s, {self.env_steps} env steps, "
            f"{self.update_steps} updates"
        ]
        device = self.device
        if device is None:
            reason = (
                "no GPU metrics on the CPU backend"
                if self.backend == "cpu"
                else "the trace has no device events; check that CUPTI can access the GPU"
            )
            lines.append(f"GPU          : {reason}")
        else:
            lines += [
                f"{f'{kind} copies':<13}: {self._density(total.count)}, "
                f"{total.bytes / 2**20:.2f} MiB, {total.seconds * 1e3:.2f} ms"
                for kind, total in device.transfers.items()
            ]
            busy = device.kernel_seconds / self.seconds
            lines += [
                f"GPU active   : {busy:.1%} of the window, idle {1 - busy:.1%}",
                f"GPU kernels  : {self._density(device.kernel_launches)}",
            ]
        lines += [
            f"dispatches   : {self._density(self.dispatches)}",
            f"host reads   : {self._density(self.host_reads.count)}, "
            f"blocked {self.host_reads.seconds * 1e3:.2f} ms",
            f"stages       : {self._shares(self.stages)}",
        ]
        if self.actor_stages:
            lines.append(f"actor thread : {self._shares(self.actor_stages)}")
        return "\n".join(f"  {line}" for line in lines)

    def _density(self, count: int) -> str:
        ratios = [
            f"{count / steps:.2f}/{unit}"
            for steps, unit in ((self.env_steps, "env step"), (self.update_steps, "update"))
            if steps
        ]
        return f"{count} ({', '.join(ratios)})" if ratios else str(count)

    def _shares(self, stages: dict[Stage, SpanTotal]) -> str:
        shares = {stage: total.seconds / self.seconds for stage, total in stages.items()}
        named = [f"{stage} {share:.1%}" for stage, share in shares.items()]
        return ", ".join([*named, f"other {max(0.0, 1 - sum(shares.values())):.1%}"])


def summarize(data: ProfileData, env_steps: int, update_steps: int) -> ProfileSummary:
    """Reduce the trace of a :class:`ProfileCapture`; the counts are those of its window."""
    # One line for each thread; the names of the lines do not tell the threads apart.
    threads = [
        [(event.name, event.start_ns, event.end_ns) for event in line.events]
        for plane in data.planes
        if plane.name == "/host:CPU"
        for line in plane.lines
    ]
    [(training_thread, start, end)] = [
        (index, start, end)
        for index, events in enumerate(threads)
        for name, start, end in events
        if name == _WINDOW
    ]

    dispatches = 0
    reads = []
    stages: dict[Stage, SpanTotal] = {}
    actor_stages: dict[Stage, SpanTotal] = {}
    for index, events in enumerate(threads):
        spans: dict[Stage, list[tuple[float, float]]] = {stage: [] for stage in Stage}
        for name, event_start, event_end in events:
            if not start <= event_start < end:
                continue
            span = event_start, min(event_end, end)
            if name == _DISPATCH:
                dispatches += 1
            elif name == _HOST_READ:
                reads.append(span)
            elif name in spans:
                spans[Stage(name)].append(span)
        totals = stages if index == training_thread else actor_stages
        totals.update({stage: _total(found) for stage, found in spans.items() if found})

    return ProfileSummary(
        seconds=(end - start) / 1e9,
        env_steps=env_steps,
        update_steps=update_steps,
        dispatches=dispatches,
        host_reads=_total(reads),
        backend=jax.default_backend(),
        device=_device_profile(data, start, end),
        stages=stages,
        actor_stages=actor_stages,
    )


def _device_profile(data: ProfileData, start: float, end: float) -> DeviceProfile | None:
    copies: dict[str, list[tuple[float, float]]] = {"H2D": [], "D2H": [], "D2D": []}
    copied = dict.fromkeys(copies, 0)
    kernels = []
    for plane in data.planes:
        # A machine with a GPU has this plane on the CPU backend too, without any lines.
        if not plane.name.startswith("/device:GPU:"):
            continue
        for line in plane.lines:
            for event in line.events:
                if not start <= event.start_ns < end:
                    continue
                span = event.start_ns, min(event.end_ns, end)
                stats = dict(event.stats)
                if "kernel_details" in stats:
                    kernels.append(span)
                elif "memcpy_details" in stats:
                    # Such as "kind_src:pinned kind_dst:device size:84 dest:0 async:1".
                    details = dict(item.split(":") for item in stats["memcpy_details"].split())
                    kind = event.name.removeprefix("Memcpy")
                    copies.setdefault(kind, []).append(span)
                    copied[kind] = copied.get(kind, 0) + int(details["size"])
    if not kernels and not any(copies.values()):
        return None
    return DeviceProfile(
        transfers={
            kind: TransferTotal(len(spans), _total(spans).seconds, copied[kind])
            for kind, spans in copies.items()
        },
        kernel_launches=len(kernels),
        kernel_seconds=_covered_seconds(kernels),
    )


def _total(spans: list[tuple[float, float]]) -> SpanTotal:
    return SpanTotal(len(spans), sum(end - start for start, end in spans) / 1e9)


def _covered_seconds(spans: Iterable[tuple[float, float]]) -> float:
    """Length of the union of the spans, which are in nanoseconds."""
    covered = 0.0
    last_end = float("-inf")
    for start, end in sorted(spans):
        covered += max(0.0, end - max(start, last_end))
        last_end = max(last_end, end)
    return covered / 1e9
