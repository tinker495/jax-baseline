"""Audit the performance of one training run without touching the training code.

Runs a runner of ``experiments/cli`` unchanged and reports its steady-state throughput, peak
device memory and compiles, and optionally a profiled window of its training loop. From the
repository root:

    uv run python .agents/skills/perf-audit/scripts/perf_audit.py qnet --algo DQN \
        --env CartPole-v1 --steps 5000 --learning_starts 1000 --log_interval 500 \
        --logger none --eval_num 0 --skip_test --strict_compiles --profile_steps 3000:3100

Options that are not listed under ``--help`` go to the runner.

The audit attaches through seams that exist without it: the progress bar that the runners inject
marks the iterations, ``TrainingProgress`` counts the steps and marks the log boundaries, and
``jax.monitoring`` reports the compiles. The policy that an ``Actor`` receives shows when its thread
is warm. The audit waits for the device only at the ends of the steady state and of the profiled
window.
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from argparse import ArgumentParser, ArgumentTypeError
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

# isort: off
# Sets the XLA flags and the compilation cache of the runners, which JAX reads on import.
from experiments.cli import _run  # noqa: E402
import jax  # noqa: E402
from jax.profiler import ProfileData, TraceAnnotation  # noqa: E402
from jaxbl.core.performance import TrainingProgress  # noqa: E402
from jaxbl.core.sebulba import Actor  # noqa: E402

# isort: on

# Runners whose ``--steps`` counts env steps, and those where it counts learner iterations while
# an actor thread steps the environments.
LOCAL_RUNNERS = ("qnet", "dpg", "pg")
SEBULBA_RUNNERS = ("impala", "apex_qnet", "apex_dpg")

# Emitted once per missed jit cache. A hit in the persistent compilation cache emits it too.
_BACKEND_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"
_COMPILE_EVENTS = {
    "/jax/core/compile/jaxpr_trace_duration",
    "/jax/core/compile/jaxpr_to_mlir_module_duration",
    _BACKEND_COMPILE_EVENT,
}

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


def print_summary(trace: TraceSummary, env_steps: int, update_steps: int) -> None:
    def density(count: int) -> str:
        ratios = [
            f"{count / steps:.2f}/{unit}"
            for steps, unit in ((env_steps, "env step"), (update_steps, "update"))
            if steps
        ]
        return f"{count} ({', '.join(ratios)})" if ratios else str(count)

    print(f"  window       : {trace.seconds:.3f} s, {env_steps} env steps, {update_steps} updates")
    if trace.kernels.count or any(copy.count for copy in trace.copies.values()):
        for kind, copy in trace.copies.items():
            print(
                f"  {f'{kind} copies':<13}: {density(copy.count)}, "
                f"{copy.bytes / 2**20:.2f} MiB, {copy.seconds * 1e3:.2f} ms"
            )
        busy = trace.kernels.covered_seconds / trace.seconds
        print(f"  GPU active   : {busy:.1%} of the window, idle {1 - busy:.1%}")
        print(f"  GPU kernels  : {density(trace.kernels.count)}")
    elif jax.default_backend() == "cpu":
        print("  GPU          : the CPU backend has no copies, kernels or duty cycle to report")
    else:
        print("  GPU          : no events in the trace; check that CUPTI can access the GPU")
    print(f"  dispatches   : {density(trace.dispatches.count)}")
    print(
        f"  host reads   : {density(trace.host_reads.count)}, "
        f"blocked {trace.host_reads.seconds * 1e3:.2f} ms"
    )

    print("  top compiled functions (device time, calls from Python, host time in the calls)")
    device_seconds = {name: ops.covered_seconds for name, ops in trace.modules.items()}
    functions = sorted(
        device_seconds.keys() | trace.jit_calls.keys(),
        key=lambda name: (-device_seconds.get(name, 0.0), name),
    )
    for name in functions[:_TOP]:
        calls = trace.jit_calls.get(name, Spans())
        print(
            f"    {device_seconds.get(name, 0.0) * 1e3:9.2f} ms {calls.count:7d} "
            f"{calls.seconds * 1e3:9.2f} ms  {name}"
        )
    print("  top host operations of the threads that call JAX (time, count; they nest)")
    for name, spans in sorted(
        trace.host_operations.items(), key=lambda item: -item[1].covered_seconds
    )[:_TOP]:
        print(f"    {spans.covered_seconds * 1e3:9.2f} ms {spans.count:7d}  {name}")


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
    # Env steps by the count of loop iterations. Unlike ``env_steps``, which a loop that keeps its
    # statistics on the device updates only when it logs, it is right between two log boundaries;
    # it includes the rows that only reset an environment.
    loop_env_steps: int
    compile_events: int


class Audit:
    """Measures one run. The steady state lasts from a log boundary to the end of the loop.

    It starts at the end of the first whole log interval that begins after an update and contains
    another one: by then the updates with and without logged diagnostics, periodic evaluation and
    the logging itself have been compiled. The profiled window does not count towards it.
    """

    def __init__(self, strict_compiles: bool, window: tuple[int, int] | None, local: bool):
        self._strict_compiles = strict_compiles
        self._window = window
        self._local = local
        self._explain_cache_misses = jax.config.values["jax_explain_cache_misses"]
        # The actor thread compiles as well; appending to a list is atomic.
        self._compile_events: list[CompileEvent] = []

        self._progress: TrainingProgress | None = None
        self._stride = 0
        self._iterations = 0
        self._loop_ended = False
        # False while the policy of an actor thread has yet to act with published parameters.
        self._actor_warm = True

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
        self._excluded_marks: tuple[Mark, Mark] | None = None
        self._trace: ProfileData | None = None
        self._window_cut_short = False

    def install(self) -> None:
        """Attach to the seams of the runners, for the rest of the process."""
        jax.monitoring.register_event_duration_secs_listener(self._on_compile)

        make_progress = _run.make_progress
        create_progress = TrainingProgress.__init__
        log = TrainingProgress.log
        create_actor = Actor.__init__

        def audited_make_progress(*args, **kwargs):
            self._stride = range(*args).step
            return AuditedBar(make_progress(*args, **kwargs), self)

        def audited_create_progress(progress, *args, **kwargs):
            create_progress(progress, *args, **kwargs)
            if self._progress is not None:
                raise RuntimeError("The run created a second TrainingProgress")
            self._progress = progress
            self._begin = self._mark()

        def audited_log(progress, logger, steps, **kwargs):
            if self._loop_ended:
                self._finish()
            log(progress, logger, steps, **kwargs)
            self._on_log_boundary()

        def audited_create_actor(actor, env, policy, *args, **kwargs):
            self._actor_warm = False

            def audited_policy(params, obs, episode_starts):
                result = policy(params, obs, episode_starts)
                if params is not None:
                    self._actor_warm = True
                return result

            create_actor(actor, env, audited_policy, *args, **kwargs)

        _run.make_progress = audited_make_progress
        TrainingProgress.__init__ = audited_create_progress
        TrainingProgress.log = audited_log
        Actor.__init__ = audited_create_actor

    # Events of the run, in the order in which they occur.

    def on_iteration(self, step: int) -> None:
        """The loop is about to take the iteration at ``step``, counted like ``--steps``.

        The vectorized on-policy loop asks for each iteration one ahead of time, so its window
        holds as many iterations as requested but begins and ends one earlier.
        """
        if self._window is not None:
            start, end = self._window
            if self._recording is not None:
                if step >= end:
                    self._close_window()
            elif self._trace is None and step >= start:
                self._open_window()
        self._iterations += 1

    def on_loop_end(self) -> None:
        if self._recording is not None:
            self._close_window()
            self._window_cut_short = True
        self._loop_ended = True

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
            if self._strict_compiles:
                jax.config.update("jax_explain_cache_misses", True)
        self._logged_updates = updates

    def _finish(self) -> None:
        """The training loop is over; a final evaluation or test may follow."""
        if self._end is not None:
            return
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
        if self._steady_start is not None:
            self._excluded_marks = self._window_marks[0], self._mark()

    def _on_compile(self, event: str, duration_secs: float, **metadata: str | int) -> None:
        if event in _COMPILE_EVENTS:
            progress = self._progress
            self._compile_events.append(
                CompileEvent(
                    event,
                    str(metadata["fun_name"]),
                    duration_secs,
                    0 if progress is None else progress.env_steps,
                    0 if progress is None else progress.update_steps,
                )
            )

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
            self._iterations * self._stride if self._local else progress.env_steps,
            len(self._compile_events),
        )

    # Report

    def report(self, profile_dir: Path) -> list[str]:
        """Print the results and return why the audit fails, if it does."""
        failures = self._report_steady_state()
        if self._window is not None:
            failures += self._report_window(profile_dir)
        return failures

    def _report_steady_state(self) -> list[str]:
        begin, start, end = self._begin, self._steady_start, self._end
        if begin is None or end is None:
            raise RuntimeError("The run ended without a training loop")
        print("\nPerformance")
        failures = []
        if start is None or end.update_steps == start.update_steps:
            print(
                f"  steady state : not reached in {end.time - begin.time:.2f} s; it starts after "
                "the first whole log interval with updates, outside the profiled window"
            )
            if self._strict_compiles:
                failures.append("--strict_compiles checked nothing: no steady state")
        else:
            seconds = end.time - start.time
            env_steps = end.env_steps - start.env_steps
            updates = end.update_steps - start.update_steps
            if self._excluded_marks is not None:
                before, after = self._excluded_marks
                seconds -= after.time - before.time
                env_steps -= after.loop_env_steps - before.loop_env_steps
                updates -= after.update_steps - before.update_steps
            warmup = self._compile_events[begin.compile_events : start.compile_events]
            steady = self._compile_events[start.compile_events : end.compile_events]
            print(f"  warmup       : {start.time - begin.time:.2f} s, {_describe_compiles(warmup)}")
            if updates:
                print(
                    f"  steady state : {seconds:.2f} s, {env_steps / seconds:.1f} env steps/s, "
                    f"{updates / seconds:.1f} updates/s, {_describe_compiles(steady)}"
                )
            else:
                print("  steady state : only the profiled window, which is slower; train longer")
            compiled = [event for event in steady if event.name == _BACKEND_COMPILE_EVENT]
            for function, count in Counter(event.function for event in compiled).most_common():
                first = next(event for event in compiled if event.function == function)
                print(
                    f"    compiled after warmup: {function} x{count}, first at "
                    f"{first.env_steps} env steps and {first.update_steps} updates"
                )
            if compiled and self._strict_compiles:
                names = ", ".join(dict.fromkeys(event.function for event in compiled))
                failures.append(f"--strict_compiles: compiled after warmup: {names}")
        if self._memory is None:
            print("  peak memory  : not reported by this backend")
        else:
            print(
                f"  peak memory  : {self._memory['peak_bytes_in_use'] / 2**20:.1f} MiB "
                f"of {self._memory['bytes_limit'] / 2**20:.1f} MiB "
                f"on {jax.local_devices()[0].device_kind}"
            )
        return failures

    def _report_window(self, profile_dir: Path) -> list[str]:
        if self._window is None or self._trace is None:
            return ["--profile_steps: training ended before the window"]
        start, end = self._window
        print(f"\nProfile of steps {start}:{end}")
        _, opened, closed = self._window_marks
        print_summary(
            summarize(self._trace),
            closed.loop_env_steps - opened.loop_env_steps,
            closed.update_steps - opened.update_steps,
        )
        compiles = self._compile_events[opened.compile_events : closed.compile_events]
        if compiles:
            print(f"  not warm     : {_describe_compiles(compiles)} inside; start it later")
        if self._window_cut_short:
            print(f"  cut short    : training ended before step {end}")
        # Unique, since several audits may share the directory.
        session_id = f"{time.strftime('%Y_%m_%d_%H_%M_%S')}_{os.getpid()}"
        jax.profiler.export_profile_data(self._trace, profile_dir, session_id=session_id)
        [path] = Path(profile_dir, "plugins", "profile", session_id).glob("*.xplane.pb")
        print(f"  trace        : {path}")
        return []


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


def _describe_compiles(events: Iterable[CompileEvent]) -> str:
    """Number of compiles and their time, which includes tracing and loading from the cache."""
    events = list(events)
    count = sum(event.name == _BACKEND_COMPILE_EVENT for event in events)
    seconds = sum(event.seconds for event in events)
    return f"{count} compile{'' if count == 1 else 's'} ({seconds:.2f} s)"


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
    parser.add_argument("runner", choices=(*LOCAL_RUNNERS, *SEBULBA_RUNNERS))
    parser.add_argument(
        "--strict_compiles",
        action="store_true",
        help="exit with 1 if anything is compiled after warmup, and log why JAX missed its cache",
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
    args, runner_argv = parser.parse_known_args(argv)

    run: Callable[[list[str]], int] = import_module(f"experiments.cli.{args.runner}").main
    audit = Audit(args.strict_compiles, args.profile_steps, args.runner in LOCAL_RUNNERS)
    audit.install()
    run(runner_argv)
    failures = audit.report(args.profile_dir)
    for failure in failures:
        print(f"FAILED {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
