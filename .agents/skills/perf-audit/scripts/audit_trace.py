"""Read what the performance audit needs from a profiler trace and from compiled programs.

``perf_audit.py`` summarizes the window that it has just recorded, and ``compare_audits.py`` reads
the ``.xplane.pb`` file of an earlier audit again. Neither needs a device here: importing this
module does not start a JAX backend.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from audit_diagnostics import learner_function
from jax.profiler import ProfileData
from jaxlib._hlo import HloModule, HloPrintOptions

# Spans the profiled window on the thread that trains.
WINDOW = "perf_audit.window"
# Event names of jaxlib 0.12.2, the same on CPUs and GPUs: one event for each execution of a
# compiled function, one for each JAX array that the host reads, including the wait for it, and
# one for each call of a jitted function from Python.
_DISPATCH = "CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice"
_HOST_READ = "np.asarray(jax.Array)"
_JIT_CALL = "PjitFunction("
# The plane whose event metadata holds the HLO of every compiled program.
_PROGRAMS = "/host:metadata"
TOP = 8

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

    def overlap_seconds(self, other: Spans) -> float:
        """Time with at least one event of each."""
        either = Spans(clipped=self.clipped + other.clipped)
        return self.covered_seconds + other.covered_seconds - either.covered_seconds


@dataclass(frozen=True)
class TraceSummary:
    """Totals of one profiled window."""

    seconds: float
    dispatches: Spans
    host_reads: Spans
    # Memory copies on the GPU by direction, and its kernels.
    copies: dict[str, Spans]
    kernels: Spans
    # Kernels that no compiled function of JAX launched, such as those of a simulator.
    other_kernels: Spans
    # Calls of each jitted function from Python, and the device operations of its module.
    jit_calls: dict[str, Spans]
    modules: dict[str, Spans]
    # The GPU part of the modules: all kernels, matrix products alone, and D2D copies.
    module_kernels: dict[str, Spans]
    module_gemms: dict[str, Spans]
    module_d2d: dict[str, Spans]
    # Other events of the threads that call JAX. They nest, so their times overlap.
    host_operations: dict[str, Spans]

    def report(self, update_steps: int) -> dict[str, Any]:
        """The totals under the keys of the JSON report, for a window with this many updates."""
        has_gpu = self.kernels.count or any(copy.count for copy in self.copies.values())
        functions = []
        for name in self.modules.keys() | self.jit_calls.keys():
            calls = self.jit_calls.get(name, Spans())
            d2d = self.module_d2d.get(name, Spans())
            functions.append(
                {
                    "function": name,
                    "device_seconds": self.modules.get(name, Spans()).covered_seconds,
                    "calls": calls.count,
                    "host_seconds": calls.seconds,
                    "kernels": self.module_kernels.get(name, Spans()).count if has_gpu else None,
                    "d2d_copies": d2d.count if has_gpu else None,
                    "d2d_bytes": d2d.bytes if has_gpu else None,
                }
            )
        functions.sort(key=lambda item: (-item["device_seconds"], item["function"]))
        gpu = None
        if has_gpu:
            gpu = {
                "copies": {
                    kind: {"count": copy.count, "bytes": copy.bytes, "seconds": copy.seconds}
                    for kind, copy in self.copies.items()
                },
                "active_fraction": self.kernels.covered_seconds / self.seconds,
                "kernels": self.kernels.count,
                "timeline": self._timeline(learner_function(functions, update_steps)),
            }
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
            # The diagnostics need all of them; the printed table shows the first few.
            "functions": functions,
            "top_functions": functions[:TOP],
            "top_host_operations": sorted(
                operations, key=lambda item: (-item["seconds"], item["operation"])
            )[:TOP],
        }

    def _timeline(self, learner: str | None) -> dict[str, Any]:
        """Who keeps the GPU busy. Kernels that overlap within a row count once."""
        update = Spans() if learner is None else self.module_kernels[learner]
        compiled = Spans(
            clipped=[
                span
                for name, spans in self.module_kernels.items()
                if name != learner
                for span in spans.clipped
            ]
        )
        gemms = self.module_gemms.get(learner, Spans()).covered_seconds
        overlap = update.overlap_seconds(self.other_kernels)
        total = update.covered_seconds
        return {
            "learner_function": learner,
            "learner_hlo_ms": total * 1e3,
            "other_hlo_ms": compiled.covered_seconds * 1e3,
            "non_hlo_ms": self.other_kernels.covered_seconds * 1e3,
            "overlap_ms": overlap * 1e3,
            "exposed_learner_ms": (total - overlap) * 1e3,
            "gemm_ms": gemms * 1e3,
            "gemm_share_of_learner": gemms / total if total else None,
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
        if event.name == WINDOW
    ]

    def add(spans: Spans, event, size: int = 0) -> None:
        if start <= event.start_ns < end:
            spans.count += 1
            spans.bytes += size
        clipped = max(event.start_ns, start), min(event.end_ns, end)
        if clipped[0] < clipped[1]:
            spans.clipped.append(clipped)

    dispatches, host_reads, kernels, other_kernels = Spans(), Spans(), Spans(), Spans()
    copies = {kind: Spans() for kind in ("H2D", "D2H", "D2D")}
    jit_calls: dict[str, Spans] = defaultdict(Spans)
    modules: dict[str, Spans] = defaultdict(Spans)
    module_kernels: dict[str, Spans] = defaultdict(Spans)
    module_gemms: dict[str, Spans] = defaultdict(Spans)
    module_d2d: dict[str, Spans] = defaultdict(Spans)
    operations: dict[str, Spans] = defaultdict(Spans)

    for event in device:
        stats = dict(event.stats)
        function = _function(stats["hlo_module"]) if "hlo_module" in stats else None
        if "kernel_details" in stats:
            add(kernels, event)
            if function is None:
                add(other_kernels, event)
                continue
            add(modules[function], event)
            add(module_kernels[function], event)
            if _is_gemm(event.name):
                add(module_gemms[function], event)
        elif "memcpy_details" in stats:
            # Such as "kind_src:pinned kind_dst:device size:84 dest:0 async:1".
            details = dict(item.split(":") for item in stats["memcpy_details"].split())
            kind = event.name.removeprefix("Memcpy")
            add(copies.setdefault(kind, Spans()), event, int(details["size"]))
            if kind == "D2D" and function is not None:
                add(module_d2d[function], event, int(details["size"]))

    for events in host:
        calls_jax = any(
            event.name.startswith(_JIT_CALL) or event.name in (_DISPATCH, _HOST_READ)
            for event in events
        )
        # The end of the last call of each function: a call can nest an event of the same name.
        last_call: dict[str, float] = {}
        for event in sorted(events, key=lambda event: (event.start_ns, -event.end_ns)):
            name = event.name
            if event.end_ns < start or event.start_ns >= end or name == WINDOW:
                continue
            if name.startswith(_JIT_CALL):
                function = name.removeprefix(_JIT_CALL).removesuffix(")")
                if event.start_ns >= last_call.get(function, float("-inf")):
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
        other_kernels=other_kernels,
        jit_calls=jit_calls,
        modules=modules,
        module_kernels=module_kernels,
        module_gemms=module_gemms,
        module_d2d=module_d2d,
        host_operations=operations,
    )


def _function(module: str) -> str:
    return module.removeprefix("jit_")


def _is_gemm(kernel: str) -> bool:
    """A matrix product of XLA or cuBLAS. cuDNN names its convolutions after GEMMs as well."""
    kernel = kernel.lower()
    # cuBLASLt runs a product with a vector as gemvx.
    return (
        ("gemm" in kernel or "gemvx" in kernel)
        and "implicit" not in kernel
        and "cudnn" not in kernel
    )


# --- Precision of compiled matrix products ------------------------------------------------------

_FLOAT = re.compile(r"b?f\d\w*")
_LEVELS = ("default", "high", "highest")
UNKNOWN = "unknown"

# HLO text with the shapes of the operands: "dot(f32[8,4]{1,0} %a, f32[4,2]{1,0} %b), ...". XLA:GPU
# turns some products into calls of cuBLAS or cuBLASLt with the same operands.
_HLO_DOT = re.compile(r"\sdot\(")
_CUBLAS = re.compile(r'custom_call_target="__cublas\$(?:gemm|lt\$matmul)')
_HLO_OPERANDS = re.compile(
    r"\s(?:dot|convolution|custom-call)\((\w+)\[[^\]]*\](?:\{[^}]*\})? [^\s,]+, (\w+)\["
)
# Convolutions have the same form, and a GPU runs them as calls of cuDNN.
_HLO_CONVOLUTION = re.compile(r"\sconvolution\(")
_CUDNN = re.compile(r'custom_call_target="__cudnn\$conv')
_STABLEHLO_CONVOLUTION = re.compile(r"\bstablehlo\.convolution\b")
# StableHLO: "stablehlo.dot_general %a, %b, ... : (tensor<8x4xf32>, tensor<4x2xf32>) -> ...".
_STABLEHLO_DOT = re.compile(r'\bstablehlo\.dot(?:_general)?["\s]')
_STABLEHLO_OPERANDS = re.compile(r": \(tensor<([^>]*)>+, tensor<([^>]*)>")

# {high,high} of an HLO dot, ["HIGH","HIGH"] of a cuBLAS configuration, and [HIGH, HIGH] or
# [#stablehlo<precision HIGH>, ...] of StableHLO.
_PRECISION = re.compile(
    r'(?:operand_precision"?|\bprecision(?:_config)?) ?[=:] ?[\[{]([^\]}]*)[\]}]'
)
_HAS_PRECISION = re.compile(r"operand_precision|\bprecision(?:_config)? ?=")
_LEVEL = re.compile(r'"?(?:#stablehlo<precision )?(\w+)>?"?')
# dot_bf16_bf16_f32, "ALG_DOT_BF16_BF16_F32", and the three types of StableHLO.
_ALGORITHM = re.compile(r'\balgorithm"? ?[=:] ?(?:"?(\w+)|[^<,]*<([^>]*)>)')
_HAS_ALGORITHM = re.compile(r'\balgorithm"? ?[=:]')
_ALGORITHM_TYPE = re.compile(r"(?:lhs_precision|rhs_precision|accumulation)_type = (\w+)")


class Matmul(NamedTuple):
    """What decides the precision of a matrix product. ``unknown`` is what the parser cannot read."""

    lhs_dtype: str
    rhs_dtype: str
    # One level for both operands, or "lhs/rhs".
    operand_precision: str
    # An explicit algorithm overrides the types of the operands; None is the usual case.
    algorithm: str | None


def matmul_operands(text: str) -> Counter[Matmul]:
    """Count the floating-point matrix products in the text of an HLO or a StableHLO module."""
    found: Counter[Matmul] = Counter()
    for line in text.splitlines():
        cublas = _CUBLAS.search(line) is not None
        if cublas or _HLO_DOT.search(line):
            dtypes = _hlo_dtypes(line)
        elif _STABLEHLO_DOT.search(line):
            dtypes = _stablehlo_dtypes(line)
        else:
            continue
        if _floating(dtypes):
            found[Matmul(*dtypes, _operand_precision(line, cublas), _algorithm(line))] += 1
    return found


def convolution_operands(text: str) -> Counter[tuple[str, str]]:
    """Count the floating-point convolutions in the same texts by the dtypes of their operands."""
    found: Counter[tuple[str, str]] = Counter()
    for line in text.splitlines():
        if _CUDNN.search(line) or _HLO_CONVOLUTION.search(line):
            dtypes = _hlo_dtypes(line)
        elif _STABLEHLO_CONVOLUTION.search(line):
            dtypes = _stablehlo_dtypes(line)
        else:
            continue
        if _floating(dtypes):
            found[dtypes] += 1
    return found


def _hlo_dtypes(line: str) -> tuple[str, str]:
    operands = _HLO_OPERANDS.search(line)
    return (operands[1], operands[2]) if operands else (UNKNOWN, UNKNOWN)


def _stablehlo_dtypes(line: str) -> tuple[str, str]:
    operands = _STABLEHLO_OPERANDS.search(line)
    if operands is None:
        return UNKNOWN, UNKNOWN
    # The type comes after the sizes and before an encoding, as in "8x?x4xf32, #layout".
    lhs, rhs = (item.split(",")[0].split("x")[-1] for item in operands.groups())
    return lhs, rhs


def _floating(dtypes: tuple[str, str]) -> bool:
    return UNKNOWN in dtypes or any(_FLOAT.fullmatch(dtype) for dtype in dtypes)


def _operand_precision(line: str, cublas: bool) -> str:
    attribute = _PRECISION.search(line)
    if attribute is None:
        # HLO omits the default and StableHLO may; a configuration of cuBLAS always has it.
        return UNKNOWN if cublas or _HAS_PRECISION.search(line) else "default"
    levels = [_LEVEL.fullmatch(item.strip()) for item in attribute[1].split(",")]
    names = [UNKNOWN if level is None else level[1].lower() for level in levels]
    if len(names) != 2 or any(name not in _LEVELS for name in names):
        return UNKNOWN
    return names[0] if names[0] == names[1] else "/".join(names)


def _algorithm(line: str) -> str | None:
    attribute = _ALGORITHM.search(line)
    if attribute is None:
        return UNKNOWN if _HAS_ALGORITHM.search(line) else None
    name, types = attribute.groups()
    if name is not None:
        name = name.lower().removeprefix("alg_")
        return None if name == "unset" else name
    names = _ALGORITHM_TYPE.findall(types)
    return "_".join(("dot", *names)) if len(names) == 3 else UNKNOWN


def compiled_matmuls(modules: Iterable[HloModule]) -> list[dict[str, Any]]:
    """The matrix products of compiled modules, under the keys of the JSON report."""
    return [
        {"function": function, **product._asdict(), "count": count}
        for function, product, count in _count_operands(modules, matmul_operands)
    ]


def compiled_convolutions(modules: Iterable[HloModule]) -> list[dict[str, Any]]:
    """The convolutions of compiled modules, under the keys of the JSON report."""
    return [
        {"function": function, "lhs_dtype": lhs, "rhs_dtype": rhs, "count": count}
        for function, (lhs, rhs), count in _count_operands(modules, convolution_operands)
    ]


def _count_operands(
    modules: Iterable[HloModule], count: Callable[[str], Counter]
) -> Iterator[tuple[str, Any, int]]:
    options = HloPrintOptions()
    options.print_operand_shape = True
    options.print_metadata = False
    found: dict[str, Counter] = defaultdict(Counter)
    for module in modules:
        found[_function(module.name)] += count(module.to_string(options))
    for function, operations in sorted(found.items()):
        for operation, number in operations.most_common():
            yield function, operation, number


def traced_modules(path: Path) -> Iterator[HloModule]:
    """The compiled modules that a trace file holds.

    ``ProfileData`` does not expose the metadata of events, so this walks the protobuf messages
    XSpace.planes (1), XPlane.name (2) and .event_metadata (4), a map with its value in 2,
    XEventMetadata.stats (5), XStat.bytes_value (6) and HloProto.hlo_module (1).
    """
    for plane in _messages(memoryview(path.read_bytes()), 1):
        if [bytes(name) for name in _messages(plane, 2)] != [_PROGRAMS.encode()]:
            continue
        for entry in _messages(plane, 4):
            for metadata in _messages(entry, 2):
                for stat in _messages(metadata, 5):
                    for program in _messages(stat, 6):
                        for module in _messages(program, 1):
                            yield HloModule.from_serialized_hlo_module_proto(bytes(module))


def _messages(message: memoryview, wanted: int) -> Iterator[memoryview]:
    """The length-delimited fields with this number in a serialized protobuf message."""
    position = 0

    def varint() -> int:
        nonlocal position
        value = shift = 0
        while True:
            byte = message[position]
            position += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value
            shift += 7

    while position < len(message):
        key = varint()
        number, wire_type = key >> 3, key & 7
        if wire_type == 0:
            varint()
        elif wire_type == 1:
            position += 8
        elif wire_type == 5:
            position += 4
        elif wire_type == 2:
            size = varint()
            if position + size > len(message):
                raise ValueError("Truncated protobuf message")
            if number == wanted:
                yield message[position : position + size]
            position += size
        else:
            raise ValueError(f"Unexpected protobuf wire type {wire_type}")
