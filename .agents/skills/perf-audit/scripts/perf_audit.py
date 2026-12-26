"""Audit the performance of one training run without touching the training code.

Runs a runner of ``experiments/cli`` unchanged and reports its steady-state throughput, peak
device memory and compiles. Options add a check for implicit transfers, the call sites of the
explicit ones and a profiled window of the training loop. From the repository root:

    uv run python .agents/skills/perf-audit/scripts/perf_audit.py qnet --algo DQN \
        --env CartPole-v1 --steps 5000 --learning_starts 1000 --log_interval 500 \
        --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles

Options that are not listed under ``--help`` go to the runner.

The audit attaches through seams that exist without it: the progress bar that the runners inject
marks the iterations, ``TrainingProgress`` counts the steps and marks the log boundaries, and
``jax.monitoring`` reports the compiles. The policy that an ``Actor`` receives shows when its thread
is warm. The audit waits for the device only at the ends of the steady state and of the profiled
window.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
import warnings
from argparse import ArgumentParser, ArgumentTypeError
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any

_THIS_FILE = Path(__file__).resolve()
ROOT = _THIS_FILE.parents[4]
sys.path.insert(0, str(ROOT))

# isort: off
# First: it sets the XLA flags and the persistent compilation cache of the runners as environment
# variables, which JAX reads when it is imported. ``_run`` already imports JAX.
from experiments.cli import _common  # noqa: E402, F401
from experiments.cli import _run  # noqa: E402
import jax  # noqa: E402
import jaxlib  # noqa: E402
from jax.profiler import ProfileData, TraceAnnotation  # noqa: E402
from jaxbl.A2C.base_class import Actor_Critic_Policy_Gradient_Family  # noqa: E402
from jaxbl.core.rollout_stats import DeviceEpisodeReports, TrainingProgress  # noqa: E402
from jaxbl.core.sebulba import Actor  # noqa: E402

# isort: on

RUNNERS = ("qnet", "dpg", "pg", "impala", "apex_qnet", "apex_dpg")
# Raised whenever a key of the report of ``--json`` changes its meaning or disappears.
JSON_SCHEMA_VERSION = 1

# Updating the aggregate also overwrites every direction, so it has to be restored first.
_TRANSFER_GUARDS = (
    "jax_transfer_guard",
    "jax_transfer_guard_host_to_device",
    "jax_transfer_guard_device_to_device",
    "jax_transfer_guard_device_to_host",
)

# Emitted once per missed jit cache. A hit in the persistent compilation cache emits it too.
_BACKEND_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"
_COMPILE_EVENTS = {
    "/jax/core/compile/jaxpr_trace_duration",
    "/jax/core/compile/jaxpr_to_mlir_module_duration",
    _BACKEND_COMPILE_EVENT,
}
_CACHE_HIT_EVENT = "/jax/compilation_cache/cache_hits"

# Spans the profiled window on the thread that trains.
_WINDOW = "perf_audit.window"
# Event names of jaxlib 0.12.2, the same on CPUs and GPUs: one event for each execution of a
# compiled function, one for each JAX array that the host reads, including the wait for it, and
# one for each call of a jitted function from Python.
_DISPATCH = "CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice"
_HOST_READ = "np.asarray(jax.Array)"
_JIT_CALL = "PjitFunction("
_TOP = 8

Span = tuple[float, float]


# --- Trace summary ------------------------------------------------------------------------------


@dataclass
class Spans:
    """Events of one kind: how many started in the window, and when they ran inside it."""

    count: int = 0
    bytes: int = 0
    clipped: list[Span] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return sum(end - start for start, end in self.clipped) / 1e9

    @property
    def covered_seconds(self) -> float:
        """Time with at least one of the events; events that overlap count once."""
        covered = 0.0
        last_end = float("-inf")
        for start, end in sorted(self.clipped):
            covered += max(0.0, end - max(start, last_end))
            last_end = max(last_end, end)
        return covered / 1e9


@dataclass(frozen=True)
class TraceSummary:
    """Totals of one profiled window."""

    seconds: float
    dispatches: Spans
    host_reads: Spans
    # Memory copies on the GPU by direction, and its kernels.
    copies: dict[str, Spans]
    kernels: Spans
    # Calls of each jitted function from Python, and the device operations of its module.
    jit_calls: dict[str, Spans]
    modules: dict[str, Spans]
    # Other events of the threads that call JAX. They nest, so their times overlap.
    host_operations: dict[str, Spans]

    def report(self) -> dict[str, Any]:
        """The totals under the keys of the JSON report."""
        gpu = None
        if self.kernels.count or any(copy.count for copy in self.copies.values()):
            gpu = {
                "copies": {
                    kind: {"count": copy.count, "bytes": copy.bytes, "seconds": copy.seconds}
                    for kind, copy in self.copies.items()
                },
                "active_fraction": self.kernels.covered_seconds / self.seconds,
                "kernels": self.kernels.count,
            }
        functions = [
            {
                "function": name,
                "device_seconds": self.modules.get(name, Spans()).covered_seconds,
                "calls": self.jit_calls.get(name, Spans()).count,
                "host_seconds": self.jit_calls.get(name, Spans()).seconds,
            }
            for name in self.modules.keys() | self.jit_calls.keys()
        ]
        operations = [
            {"operation": name, "count": spans.count, "seconds": spans.covered_seconds}
            for name, spans in self.host_operations.items()
        ]
        return {
            "seconds": self.seconds,
            "gpu": gpu,
            "dispatches": self.dispatches.count,
            "host_reads": {
                "count": self.host_reads.count,
                "blocked_seconds": self.host_reads.seconds,
            },
            "top_functions": sorted(
                functions, key=lambda item: (-item["device_seconds"], item["function"])
            )[:_TOP],
            "top_host_operations": sorted(
                operations, key=lambda item: (-item["seconds"], item["operation"])
            )[:_TOP],
        }


def summarize(data: ProfileData) -> TraceSummary:
    """Reduce a trace to its window.

    An event counts if it starts in the window. Its time counts as far as it overlaps the window,
    so an event that crosses the start adds time without adding to the count.
    """
    # Raised inside jaxlib when the statistics of an event are read.
    warnings.filterwarnings("ignore", "builtin type event_stats", DeprecationWarning)
    host = [
        list(line.events)
        for plane in data.planes
        if plane.name == "/host:CPU"
        for line in plane.lines
    ]
    # A machine with a GPU has such a plane on the CPU backend too, without any lines.
    device = [
        event
        for plane in data.planes
        if plane.name.startswith("/device:GPU:")
        for line in plane.lines
        for event in line.events
    ]
    [(start, end)] = [
        (event.start_ns, event.end_ns)
        for events in host
        for event in events
        if event.name == _WINDOW
    ]

    def add(spans: Spans, event, size: int = 0) -> None:
        if start <= event.start_ns < end:
            spans.count += 1
            spans.bytes += size
        clipped = max(event.start_ns, start), min(event.end_ns, end)
        if clipped[0] < clipped[1]:
            spans.clipped.append(clipped)

    dispatches, host_reads, kernels = Spans(), Spans(), Spans()
    copies = {kind: Spans() for kind in ("H2D", "D2H", "D2D")}
    jit_calls: dict[str, Spans] = defaultdict(Spans)
    modules: dict[str, Spans] = defaultdict(Spans)
    operations: dict[str, Spans] = defaultdict(Spans)

    for event in device:
        stats = dict(event.stats)
        if "kernel_details" in stats:
            add(kernels, event)
            if "hlo_module" in stats:
                add(modules[_function(stats["hlo_module"])], event)
        elif "memcpy_details" in stats:
            # Such as "kind_src:pinned kind_dst:device size:84 dest:0 async:1".
            details = dict(item.split(":") for item in stats["memcpy_details"].split())
            kind = event.name.removeprefix("Memcpy")
            add(copies.setdefault(kind, Spans()), event, int(details["size"]))

    for events in host:
        calls_jax = any(
            event.name.startswith(_JIT_CALL) or event.name in (_DISPATCH, _HOST_READ)
            for event in events
        )
        # The end of the last call of each function: a call can nest an event of the same name.
        last_call: dict[str, float] = {}
        for event in sorted(events, key=lambda event: (event.start_ns, -event.end_ns)):
            name = event.name
            if event.end_ns < start or event.start_ns >= end or name == _WINDOW:
                continue
            if name.startswith(_JIT_CALL):
                function = name.removeprefix(_JIT_CALL).removesuffix(")")
                if event.start_ns >= last_call.get(function, start - 1):
                    add(jit_calls[function], event)
                    last_call[function] = event.end_ns
            elif name == _DISPATCH:
                add(dispatches, event)
            elif name == _HOST_READ:
                add(host_reads, event)
            elif calls_jax:
                add(operations[name], event)
            elif "hlo_module" in (stats := dict(event.stats)):
                # The CPU backend runs the operations of a module on threads of its own.
                add(modules[_function(stats["hlo_module"])], event)

    return TraceSummary(
        seconds=(end - start) / 1e9,
        dispatches=dispatches,
        host_reads=host_reads,
        copies=copies,
        kernels=kernels,
        jit_calls=jit_calls,
        modules=modules,
        host_operations=operations,
    )


def _function(module: str) -> str:
    return module.removeprefix("jit_")


# --- Call sites of explicit transfers -----------------------------------------------------------


@dataclass(frozen=True)
class Transfers:
    calls: int = 0
    # Arrays that moved. A call that transfers a pytree makes one copy for each of them.
    arrays: int = 0
    bytes: int = 0


# By call site and direction.
TransferSites = dict[tuple[str, str], Transfers]


class TransferTracer:
    """Counts the arrays that ``jax.device_put`` and ``jax.device_get`` move, by call site.

    The device is JAX's default backend: H2D and D2H cross its border, D2D stays on it, and
    ``host`` moves between NumPy and the CPU backend beside an accelerator. On the CPU backend,
    H2D and D2H are the transfers that the run would make on an accelerator. Arrays that already
    are where they should go do not count.
    """

    def __init__(self) -> None:
        # The actor thread transfers as well.
        self._lock = threading.Lock()
        self._sites: TransferSites = {}

    def snapshot(self) -> TransferSites:
        with self._lock:
            return dict(self._sites)

    @contextmanager
    def installed(self) -> Iterator[None]:
        device_put, device_get = jax.device_put, jax.device_get

        def traced_device_put(x, *args, **kwargs):
            # Before the call, which may donate the buffers.
            sources = [_devices(leaf) for leaf in jax.tree.leaves(x)]
            result = device_put(x, *args, **kwargs)
            leaves = jax.tree.leaves(result)
            if not any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
                self._record(
                    (source, _devices(leaf), leaf.nbytes)
                    for source, leaf in zip(sources, leaves, strict=True)
                )
            return result

        def traced_device_get(x):
            self._record(
                (_devices(leaf), None, leaf.nbytes)
                for leaf in jax.tree.leaves(x)
                if isinstance(leaf, jax.Array)
            )
            return device_get(x)

        jax.device_put, jax.device_get = traced_device_put, traced_device_get
        try:
            yield
        finally:
            jax.device_put, jax.device_get = device_put, device_get

    def _record(self, moves: Iterable[tuple[set | None, set | None, int]]) -> None:
        """Add one call; ``moves`` has the source, the target and the size of every array."""
        found: dict[str, list[int]] = defaultdict(list)
        for source, target, size in moves:
            if source != target:
                found[_direction(source, target)].append(size)
        if not found:
            return
        site = _call_site()
        with self._lock:
            for direction, sizes in found.items():
                total = self._sites.get((site, direction), Transfers())
                self._sites[site, direction] = Transfers(
                    total.calls + 1, total.arrays + len(sizes), total.bytes + sum(sizes)
                )


def _devices(leaf) -> set | None:
    """Devices of a JAX array; None for a value in host memory."""
    if isinstance(leaf, jax.Array) and not isinstance(leaf, jax.core.Tracer):
        return leaf.devices()
    return None


def _direction(source: set | None, target: set | None) -> str:
    backend = jax.default_backend()
    from_device, to_device = (
        devices is not None and any(device.platform == backend for device in devices)
        for devices in (source, target)
    )
    if from_device:
        return "D2D" if to_device else "D2H"
    return "H2D" if to_device else "host"


def _call_site() -> str:
    """The innermost line of this repository that led to the transfer."""
    frame = sys._getframe(1)
    while frame is not None:
        path = Path(frame.f_code.co_filename)
        if path.is_relative_to(ROOT) and "site-packages" not in path.parts and path != _THIS_FILE:
            return f"{path.relative_to(ROOT)}:{frame.f_lineno}"
        frame = frame.f_back
    return "outside the repository"


# --- Audit of the running training loop ---------------------------------------------------------


@dataclass(frozen=True)
class CompileEvent:
    name: str
    function: str
    seconds: float
    # Totals of the run when it happened.
    env_steps: int
    update_steps: int


@dataclass(frozen=True)
class Mark:
    """Totals of the run at one moment."""

    time: float
    env_steps: int
    update_steps: int
    # Steps of the progress bar whose iterations the loop has completed.
    loop_steps: int
    compile_events: int
    transfers: TransferSites


@dataclass(frozen=True)
class Options:
    strict_transfers: bool
    strict_compiles: bool
    trace_transfers: bool
    window: tuple[int, int] | None
    profile_dir: Path


class Audit:
    """Measures one run. The steady state lasts from a log boundary to the end of the loop.

    It starts at the end of the first whole log interval that begins after an update and contains
    another one: by then the updates with and without logged diagnostics, periodic evaluation and
    the logging itself have been compiled. The profiled window does not count towards it.
    """

    def __init__(self, options: Options):
        self._options = options
        self._explain_cache_misses = jax.config.values["jax_explain_cache_misses"]
        # The actor thread compiles as well; appending to a list is atomic.
        self._compile_events: list[CompileEvent] = []
        self._tracer = TransferTracer() if options.trace_transfers else None

        self._progress: TrainingProgress | None = None
        # Steps of one iteration, and those of all iterations that the loop has asked for.
        self._stride = 0
        self._requested_steps = 0
        self._completed_steps = 0
        # The vectorized on-policy loop asks for the next iteration before it runs the current one.
        self._looks_ahead = False
        self._loop_ended = False
        # False while the policy of an actor thread has yet to act with published parameters.
        self._actor_warm = True
        # The on-policy loop of a device simulator counts its env steps on the device and adds
        # them to TrainingProgress only when it logs.
        self._counts_on_device = False

        self._logged_updates = 0
        self._begin: Mark | None = None
        self._steady_start: Mark | None = None
        self._end: Mark | None = None
        self._memory: dict[str, int] | None = None

        # The profiler session and the annotation of the window, while it is open.
        self._recording: tuple[jax.profiler.ProfileSession, TraceAnnotation] | None = None
        # Totals before the profiler starts, at both ends of the window and after it stops. An
        # actor thread keeps stepping while the profiler starts and stops.
        self._window_marks: list[Mark] = []
        self._trace: ProfileData | None = None

    def install(self) -> None:
        """Attach to the seams of the runners, for the rest of the process."""
        jax.monitoring.register_event_duration_secs_listener(self._on_compile)
        jax.monitoring.register_event_listener(self._on_event)

        build_agent = _run._build_agent
        make_progress = _run.make_progress
        create_progress = TrainingProgress.__init__
        log = TrainingProgress.log
        flush_reports = DeviceEpisodeReports.flush
        create_actor = Actor.__init__
        learn_on_policy = Actor_Critic_Policy_Gradient_Family.learn_VectorizedEnv

        def audited_build_agent(*args, **kwargs):
            parsed_args, env_builder, agent = build_agent(*args, **kwargs)
            learn = type(agent).learn

            def audited_learn(agent, *args, **kwargs):
                with self._guarded_transfers(), self._traced_transfers():
                    return learn(agent, *args, **kwargs)

            type(agent).learn = audited_learn
            return parsed_args, env_builder, agent

        def audited_make_progress(*args, **kwargs):
            self._stride = range(*args).step
            return AuditedBar(make_progress(*args, **kwargs), self)

        def audited_create_progress(progress, *args, **kwargs):
            create_progress(progress, *args, **kwargs)
            if self._progress is not None:
                raise RuntimeError("The run created a second TrainingProgress")
            self._progress = progress
            self._begin = self._mark()

        def audited_log(progress, logger, steps):
            if self._loop_ended:
                self._finish()
            log(progress, logger, steps)
            self._on_log_boundary()

        def audited_flush_reports(reports, extra=None):
            # ``extra`` is the count of env steps on the device.
            self._counts_on_device |= extra is not None
            return flush_reports(reports, extra)

        def audited_learn_on_policy(agent, ctx):
            self._looks_ahead = True
            learn_on_policy(agent, ctx)

        def audited_create_actor(actor, env, policy, *args, **kwargs):
            self._actor_warm = False

            def audited_policy(params, obs, episode_starts):
                result = policy(params, obs, episode_starts)
                if params is not None:
                    self._actor_warm = True
                return result

            create_actor(actor, env, audited_policy, *args, **kwargs)

        _run._build_agent = audited_build_agent
        _run.make_progress = audited_make_progress
        TrainingProgress.__init__ = audited_create_progress
        TrainingProgress.log = audited_log
        DeviceEpisodeReports.flush = audited_flush_reports
        Actor.__init__ = audited_create_actor
        Actor_Critic_Policy_Gradient_Family.learn_VectorizedEnv = audited_learn_on_policy

    @contextmanager
    def _guarded_transfers(self) -> Iterator[None]:
        """Make implicit transfers between host and device raise."""
        if not self._options.strict_transfers:
            yield
            return
        if jax.default_backend() == "cpu":
            warnings.warn(
                "--strict_transfers on the CPU backend catches implicit host-to-device transfers "
                "only. Implicit device-to-host reads such as float(x) and np.asarray(x) do not "
                "raise, because CPU arrays already are in host memory; check them on a GPU.",
                stacklevel=4,
            )
        # `jax.transfer_guard` only covers the calling thread, and actor threads need the check too.
        previous = {name: jax.config.values[name] for name in _TRANSFER_GUARDS}
        jax.config.update("jax_transfer_guard", "disallow")
        try:
            yield
        finally:
            for name, level in previous.items():
                jax.config.update(name, level)

    @contextmanager
    def _traced_transfers(self) -> Iterator[None]:
        if self._tracer is None:
            yield
            return
        with self._tracer.installed():
            yield

    # Events of the run, in the order in which they occur.

    def on_iteration(self, step: int) -> None:
        """The loop asks for the iteration at ``step``, counted like ``--steps``."""
        self._requested_steps = step + self._stride
        self._before_body(step - self._stride if self._looks_ahead else step)

    def on_loop_end(self) -> None:
        """The loop asked for an iteration after the last one."""
        self._loop_ended = True
        if self._looks_ahead:
            # The last body still has to run; ``_finish`` follows it.
            self._before_body(self._requested_steps - self._stride)
        else:
            self._complete_loop()

    def _before_body(self, step: int) -> None:
        """The loop is about to run the body at ``step`` and has completed every earlier one.

        ``step`` is negative when the loop looks ahead and asks for its first iteration.
        """
        self._completed_steps = max(0, step)
        if self._options.window is None:
            return
        start, end = self._options.window
        if self._recording is not None:
            if step >= end:
                self._close_window()
        elif self._trace is None and step >= start:
            self._open_window()

    def _complete_loop(self) -> None:
        self._completed_steps = self._requested_steps
        if self._recording is not None:
            self._close_window()

    def _on_log_boundary(self) -> None:
        updates = self._run_progress.update_steps
        if (
            self._steady_start is None
            and self._end is None
            and self._recording is None
            and self._actor_warm
            and 0 < self._logged_updates < updates
        ):
            jax.block_until_ready(jax.live_arrays())
            self._steady_start = self._mark()
            if self._options.strict_compiles:
                jax.config.update("jax_explain_cache_misses", True)
        self._logged_updates = updates

    def _finish(self) -> None:
        """The training loop is over; a final evaluation or test may follow."""
        if self._end is not None:
            return
        self._complete_loop()
        jax.block_until_ready(jax.live_arrays())
        self._end = self._mark()
        jax.config.update("jax_explain_cache_misses", self._explain_cache_misses)
        # None on CPUs.
        self._memory = jax.local_devices()[0].memory_stats()

    def _open_window(self) -> None:
        jax.block_until_ready(jax.live_arrays())
        before = self._mark()
        options = jax.profiler.ProfileOptions()
        # The default records every Python call, which slows the host loop down many times over.
        options.python_tracer_level = 0
        # JAX calls and dispatches, without the allocator events of the default level.
        options.host_tracer_level = 1
        session = jax.profiler.ProfileSession(profiler_options=options).start()
        # An annotation that is created before the session starts is never recorded.
        annotation = TraceAnnotation(_WINDOW)
        annotation.__enter__()
        self._recording = session, annotation
        self._window_marks = [before, self._mark()]

    def _close_window(self) -> None:
        if self._recording is None:
            raise RuntimeError("The profiled window is not open")
        session, annotation = self._recording
        # The window includes the work that its iterations left pending on the device.
        jax.block_until_ready(jax.live_arrays())
        annotation.__exit__(None, None, None)
        self._window_marks.append(self._mark())
        self._trace = session.stop()
        self._recording = None
        self._window_marks.append(self._mark())

    def _on_compile(self, event: str, duration_secs: float, **metadata: str | int) -> None:
        if event in _COMPILE_EVENTS:
            self._add_compile_event(event, str(metadata["fun_name"]), duration_secs)

    def _on_event(self, event: str, **metadata: str | int) -> None:
        if event == _CACHE_HIT_EVENT:
            self._add_compile_event(event, "", 0.0)

    def _add_compile_event(self, event: str, function: str, seconds: float) -> None:
        progress = self._progress
        env_steps, updates = (
            (0, 0) if progress is None else (progress.env_steps, progress.update_steps)
        )
        self._compile_events.append(CompileEvent(event, function, seconds, env_steps, updates))

    @property
    def _run_progress(self) -> TrainingProgress:
        if self._progress is None:
            raise RuntimeError("The run has not created its TrainingProgress")
        return self._progress

    def _mark(self) -> Mark:
        progress = self._run_progress
        return Mark(
            time.perf_counter(),
            progress.env_steps,
            progress.update_steps,
            self._completed_steps,
            len(self._compile_events),
            {} if self._tracer is None else self._tracer.snapshot(),
        )

    # Report

    def _env_steps(self, start: Mark, end: Mark) -> int:
        """Real transitions between two marks around the profiled window, without autoreset rows.

        A loop that counts on the device is behind there, so its iterations count instead. Its
        simulators reset within the step, so each iteration is a transition of every worker.
        """
        if self._counts_on_device:
            return end.loop_steps - start.loop_steps
        return end.env_steps - start.env_steps

    def report(self) -> tuple[dict[str, Any], list[str]]:
        """The results under the keys of the JSON report, and why the audit fails, if it does."""
        begin, start, end = self._begin, self._steady_start, self._end
        if begin is None or end is None:
            raise RuntimeError("The run ended without a training loop")
        failures = []
        steady = self._steady_state(begin, start, end)
        if self._options.strict_compiles:
            if steady is None:
                failures.append("--strict_compiles checked nothing: no steady state")
            elif steady["compiles"]["count"]:
                names = ", ".join(item["function"] for item in steady["compiles"]["functions"])
                failures.append(f"--strict_compiles: compiled after warmup: {names}")
        if self._options.window is not None and self._trace is None:
            failures.append("--profile_steps: training ended before the window")
        memory = None
        if self._memory is not None:
            memory = {
                "peak_bytes": self._memory["peak_bytes_in_use"],
                "limit_bytes": self._memory["bytes_limit"],
            }
        results = {
            "loop_seconds": end.time - begin.time,
            "steady_state": steady,
            "memory": memory,
            "profile": self._profile(),
            "explicit_transfers": self._explicit_transfers(begin, start, end),
        }
        return results, failures

    def _steady_state(self, begin: Mark, start: Mark | None, end: Mark) -> dict[str, Any] | None:
        if start is None or end.update_steps == start.update_steps:
            return None
        seconds = end.time - start.time
        env_steps = end.env_steps - start.env_steps
        updates = end.update_steps - start.update_steps
        if self._trace is not None and self._window_marks[0].time >= start.time:
            before, _, _, after = self._window_marks
            seconds -= after.time - before.time
            env_steps -= self._env_steps(before, after)
            updates -= after.update_steps - before.update_steps
        # Without an update, the profiled window took up the whole steady state.
        measured = updates > 0
        return {
            "warmup_seconds": start.time - begin.time,
            "warmup_compiles": self._compiles(begin, start),
            "seconds": seconds,
            "env_steps": env_steps,
            "update_steps": updates,
            "env_steps_per_second": env_steps / seconds if measured else None,
            "updates_per_second": updates / seconds if measured else None,
            "compiles": self._compiles(start, end),
        }

    def _compiles(self, start: Mark, end: Mark) -> dict[str, Any]:
        """Compiles between two marks. Their time includes tracing and loading from the cache."""
        events = self._compile_events[start.compile_events : end.compile_events]
        compiled = [event for event in events if event.name == _BACKEND_COMPILE_EVENT]
        first = {event.function: event for event in reversed(compiled)}
        return {
            "count": len(compiled),
            "cache_hits": sum(event.name == _CACHE_HIT_EVENT for event in events),
            "seconds": sum(event.seconds for event in events),
            "functions": [
                {
                    "function": function,
                    "count": count,
                    "first_env_steps": first[function].env_steps,
                    "first_update_steps": first[function].update_steps,
                }
                for function, count in Counter(event.function for event in compiled).most_common()
            ],
        }

    def _profile(self) -> dict[str, Any] | None:
        """Summarize the profiled window and export its trace."""
        if self._options.window is None or self._trace is None:
            return None
        _, opened, closed, _ = self._window_marks
        _, end = self._options.window
        # Unique, since several audits may share the directory.
        session_id = f"{time.strftime('%Y_%m_%d_%H_%M_%S')}_{os.getpid()}"
        directory = self._options.profile_dir
        jax.profiler.export_profile_data(self._trace, directory, session_id=session_id)
        [path] = Path(directory, "plugins", "profile", session_id).glob("*.xplane.pb")
        return {
            "requested_steps": list(self._options.window),
            "cut_short": closed.loop_steps < end,
            "env_steps": self._env_steps(opened, closed),
            "update_steps": closed.update_steps - opened.update_steps,
            "compiles": self._compiles(opened, closed),
            **summarize(self._trace).report(),
            "trace": str(path),
        }

    def _explicit_transfers(
        self, begin: Mark, start: Mark | None, end: Mark
    ) -> dict[str, Any] | None:
        """Call sites in the profiled window, else in the steady state, else in the whole loop."""
        if self._tracer is None:
            return None
        if self._trace is not None:
            scope, (_, first, last, _) = "profiled window", self._window_marks
            env_steps = self._env_steps(first, last)
        else:
            scope, first, last = (
                ("whole training loop", begin, end)
                if start is None or end.update_steps == start.update_steps
                else ("steady state", start, end)
            )
            env_steps = last.env_steps - first.env_steps
        sites = []
        for (site, direction), total in last.transfers.items():
            earlier = first.transfers.get((site, direction), Transfers())
            if total.calls > earlier.calls:
                sites.append(
                    {
                        "site": site,
                        "direction": direction,
                        "calls": total.calls - earlier.calls,
                        "arrays": total.arrays - earlier.arrays,
                        "bytes": total.bytes - earlier.bytes,
                    }
                )
        return {
            "scope": scope,
            "env_steps": env_steps,
            "update_steps": last.update_steps - first.update_steps,
            "sites": sorted(sites, key=lambda item: (-item["bytes"], item["site"])),
        }


class AuditedBar:
    """The progress bar of a run that tells the audit about every iteration."""

    def __init__(self, bar, audit: Audit):
        self._bar = bar
        self._audit = audit

    def __iter__(self) -> Iterator[int]:
        for step in self._bar:
            self._audit.on_iteration(step)
            yield step
        self._audit.on_loop_end()

    def set_description(self, description: str) -> None:
        self._bar.set_description(description)


# --- Printed report -----------------------------------------------------------------------------


def print_report(results: dict[str, Any]) -> None:
    print("\nPerformance")
    steady = results["steady_state"]
    if steady is None:
        print(
            f"  steady state : not reached in {results['loop_seconds']:.2f} s; it starts after "
            "the first whole log interval with updates, outside the profiled window"
        )
    else:
        print(
            f"  warmup       : {steady['warmup_seconds']:.2f} s, "
            f"{_describe_compiles(steady['warmup_compiles'])}"
        )
        if steady["updates_per_second"] is None:
            print("  steady state : only the profiled window, which is slower; train longer")
        else:
            print(
                f"  steady state : {steady['seconds']:.2f} s, "
                f"{steady['env_steps_per_second']:.1f} env steps/s, "
                f"{steady['updates_per_second']:.1f} updates/s, "
                f"{_describe_compiles(steady['compiles'])}"
            )
        for item in steady["compiles"]["functions"]:
            print(
                f"    compiled after warmup: {item['function']} x{item['count']}, first at "
                f"{item['first_env_steps']} env steps and {item['first_update_steps']} updates"
            )
    memory = results["memory"]
    if memory is None:
        print("  peak memory  : not reported by this backend")
    else:
        print(
            f"  peak memory  : {memory['peak_bytes'] / 2**20:.1f} MiB "
            f"of {memory['limit_bytes'] / 2**20:.1f} MiB on {jax.local_devices()[0].device_kind}"
        )
    if results["profile"] is not None:
        _print_profile(results["profile"])
    if results["explicit_transfers"] is not None:
        _print_transfers(results["explicit_transfers"])


def _print_profile(profile: dict[str, Any]) -> None:
    start, end = profile["requested_steps"]
    gpu, reads = profile["gpu"], profile["host_reads"]
    print(f"\nProfile of steps {start}:{end}")
    print(
        f"  window       : {profile['seconds']:.3f} s, {profile['env_steps']} env steps, "
        f"{profile['update_steps']} updates"
    )
    if gpu is not None:
        for kind, copy in gpu["copies"].items():
            print(
                f"  {f'{kind} copies':<13}: {_density(copy['count'], profile)}, "
                f"{copy['bytes'] / 2**20:.2f} MiB, {copy['seconds'] * 1e3:.2f} ms"
            )
        busy = gpu["active_fraction"]
        print(f"  GPU active   : {busy:.1%} of the window, idle {1 - busy:.1%}")
        print(f"  GPU kernels  : {_density(gpu['kernels'], profile)}")
    elif jax.default_backend() == "cpu":
        print("  GPU          : the CPU backend has no copies, kernels or duty cycle to report")
    else:
        print("  GPU          : no events in the trace; check that CUPTI can access the GPU")
    print(f"  dispatches   : {_density(profile['dispatches'], profile)}")
    print(
        f"  host reads   : {_density(reads['count'], profile)}, "
        f"blocked {reads['blocked_seconds'] * 1e3:.2f} ms"
    )
    print("  top compiled functions (device time, calls from Python, host time in the calls)")
    for item in profile["top_functions"]:
        print(
            f"    {item['device_seconds'] * 1e3:9.2f} ms {item['calls']:7d} "
            f"{item['host_seconds'] * 1e3:9.2f} ms  {item['function']}"
        )
    print("  top host operations of the threads that call JAX (time, count; they nest)")
    for item in profile["top_host_operations"]:
        print(f"    {item['seconds'] * 1e3:9.2f} ms {item['count']:7d}  {item['operation']}")
    if profile["compiles"]["count"]:
        print(f"  not warm     : {_describe_compiles(profile['compiles'])} inside; start it later")
    if profile["cut_short"]:
        print(f"  cut short    : training ended before step {end}")
    print(f"  trace        : {profile['trace']}")


def _print_transfers(transfers: dict[str, Any]) -> None:
    print(
        f"\nExplicit transfers in the {transfers['scope']}: "
        f"{transfers['env_steps']} env steps, {transfers['update_steps']} updates"
    )
    print(f"  {'':4} {'calls':>8} {'arrays':>9} {'KiB':>12}  call site")
    for item in transfers["sites"]:
        print(
            f"  {item['direction']:4} {item['calls']:8d} {item['arrays']:9d} "
            f"{item['bytes'] / 2**10:12.1f}  {item['site']}"
        )


def _density(count: int, totals: dict[str, Any]) -> str:
    ratios = [
        f"{count / totals[key]:.2f}/{unit}"
        for key, unit in (("env_steps", "env step"), ("update_steps", "update"))
        if totals[key]
    ]
    return f"{count} ({', '.join(ratios)})" if ratios else str(count)


def _describe_compiles(compiles: dict[str, Any]) -> str:
    count, hits = compiles["count"], compiles["cache_hits"]
    cached = f", {hits} from the cache" if hits else ""
    return f"{count} compile{'' if count == 1 else 's'} ({compiles['seconds']:.2f} s{cached})"


# --- Command line -------------------------------------------------------------------------------


def parse_window(text: str) -> tuple[int, int]:
    start, separator, end = text.partition(":")
    if not (separator and start.isdecimal() and end.isdecimal() and int(start) < int(end)):
        raise ArgumentTypeError(f"expected START:END with START < END, got {text!r}")
    return int(start), int(end)


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(
        prog="perf_audit.py",
        allow_abbrev=False,
        description="Audit the performance of a training run. All other options go to the runner.",
    )
    parser.add_argument("runner", choices=RUNNERS)
    parser.add_argument(
        "--strict_transfers",
        action="store_true",
        help="fail on any implicit transfer between host and device during training",
    )
    parser.add_argument(
        "--strict_compiles",
        action="store_true",
        help="exit with 1 if anything is compiled after warmup, and log why JAX missed its cache",
    )
    parser.add_argument(
        "--trace_transfers",
        action="store_true",
        help="list the call sites of jax.device_put and jax.device_get with their direction, "
        "calls and bytes, in the profiled window or else the steady state; slows every call down",
    )
    parser.add_argument(
        "--profile_steps",
        type=parse_window,
        metavar="START:END",
        help="trace this part of the training loop, counted like --steps: env steps for qnet, "
        "dpg and pg, learner iterations for impala and apex_*",
    )
    parser.add_argument(
        "--profile_dir",
        type=Path,
        default=Path("runs", "perf_audit"),
        help="where to write the .xplane.pb trace (default %(default)s)",
    )
    parser.add_argument(
        "--json", type=Path, metavar="PATH", help="also write the report to this JSON file"
    )
    args, runner_argv = parser.parse_known_args(argv)

    run: Callable[[list[str]], int] = import_module(f"experiments.cli.{args.runner}").main
    audit = Audit(
        Options(
            strict_transfers=args.strict_transfers,
            strict_compiles=args.strict_compiles,
            trace_transfers=args.trace_transfers,
            window=args.profile_steps,
            profile_dir=args.profile_dir,
        )
    )
    audit.install()
    run(runner_argv)
    results, failures = audit.report()
    print_report(results)
    for failure in failures:
        print(f"FAILED {failure}", file=sys.stderr)
    if args.json is not None:
        report = {
            "schema_version": JSON_SCHEMA_VERSION,
            "runner": args.runner,
            "runner_args": runner_argv,
            "strict_transfers": args.strict_transfers,
            "strict_compiles": args.strict_compiles,
            "environment": {
                "backend": jax.default_backend(),
                "device": jax.local_devices()[0].device_kind,
                "jax": jax.__version__,
                "jaxlib": jaxlib.__version__,
                "python": platform.python_version(),
            },
            "failures": failures,
            **results,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"\nJSON report    : {args.json}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
