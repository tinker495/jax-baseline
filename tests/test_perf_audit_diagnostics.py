"""Contract of the diagnostics of the performance audit, on CPU and without a profiled run.

Author: ksjung (tinker495)
Why: issues #167 to #171 were found by reading traces by hand. The performance audit now has to find
these patterns by itself, and must stay silent on runs without them.
What: each test names the issue or the documented definition that it specifies. The expected values
come from traces and reports written here with round numbers, whose results can be computed by hand,
and from the counts that the issues state. None comes from the output of the audit.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from jax.profiler import ProfileData
from jaxlib import _hlo

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents" / "skills" / "perf-audit" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import audit_trace  # noqa: E402
import compare_audits  # noqa: E402
from audit_diagnostics import CODES, annotate, diagnose, observation_bytes  # noqa: E402

MIB = 2**20
UPDATE = "_planned_updates"


# --- Synthetic traces ---------------------------------------------------------------------------


def _event(names: dict, stats: dict, name: str, start_ms: float, end_ms: float, **values: str):
    fields = "".join(
        f" stats {{ metadata_id: {stats.setdefault(key, len(stats) + 1)} str_value: '{value}' }}"
        for key, value in values.items()
    )
    return (
        f"events {{ metadata_id: {names.setdefault(name, len(names) + 1)} "
        f"offset_ps: {round(start_ms * 1e9)} duration_ps: {round((end_ms - start_ms) * 1e9)}"
        f"{fields} }}"
    )


def _plane(name: str, events: list[tuple], threads: list[list[tuple]] = ()) -> str:
    names: dict[str, int] = {}
    stats: dict[str, int] = {}
    # A line of its own for each event, since events may overlap, and one for each thread. Offsets
    # are not negative, so time 0 of the tests is 100 ms into the trace.
    lines = "".join(
        f"lines {{ id: {number} "
        + " ".join(
            _event(names, stats, event[0], 100 + event[1], 100 + event[2], **event[3])
            for event in line
        )
        + " }"
        for number, line in enumerate((*([event] for event in events), *threads))
    )
    metadata = "".join(
        f"{kind} {{ key: {number} value {{ id: {number} name: '{text}' }} }}"
        for kind, table in (("event_metadata", names), ("stat_metadata", stats))
        for text, number in table.items()
    )
    return f"planes {{ name: '{name}' {lines} {metadata} }}"


def kernel(name: str, start: float, end: float, module: str | None = None) -> tuple:
    stats = {"kernel_details": "regs:0"}
    return name, start, end, stats if module is None else stats | {"hlo_module": f"jit_{module}"}


def copy(kind: str, size: int, module: str | None = None, start: float = 1) -> tuple:
    stats = {"memcpy_details": f"kind_src:device kind_dst:device size:{size} dest:0 async:1"}
    if module is not None:
        stats["hlo_module"] = f"jit_{module}"
    return f"Memcpy{kind}", start, start + 0.001, stats


def call(function: str, start: float, end: float) -> tuple:
    return f"PjitFunction({function})", start, end, {}


def trace_proto(device: list[tuple], host: list[tuple] = (), window: float = 100) -> bytes:
    """A trace whose window lasts from 0 to ``window`` ms."""
    text = _plane("/device:GPU:0", device) + _plane(
        "/host:CPU", [("perf_audit.window", 0, window, {}), *host]
    )
    return ProfileData.text_proto_to_serialized_xspace(text)


def summary(
    device: list[tuple], host: list[tuple] = (), window: float = 100, updates: int = 1
) -> dict:
    data = ProfileData.from_serialized_xspace(trace_proto(device, host, window))
    return audit_trace.summarize(data).report(updates)


# --- GPU timeline (#170) ------------------------------------------------------------------------


def test_timeline_separates_the_learner_from_a_simulator_that_overlaps_it():
    """#170 asks how much of the update a simulator hides, counting overlaps within a row once."""
    timeline = summary(
        [
            # The learner covers 10 to 40 and 50 to 60: 40 ms, although its kernels add up to 45.
            kernel("gemm_fusion_dot_1", 10, 25, UPDATE),
            kernel("loop_fusion_1", 20, 40, UPDATE),
            kernel("gemm_fusion_dot_2", 50, 60, UPDATE),
            # The simulator covers 30 to 55: 25 ms, of which 30 to 40 and 50 to 55 beside it.
            kernel("physics", 30, 50),
            kernel("physics", 45, 55),
            kernel("policy", 70, 73, "_get_actions"),
        ]
    )["gpu"]["timeline"]

    assert timeline.pop("learner_function") == UPDATE
    assert timeline == pytest.approx(
        {
            "learner_hlo_ms": 40,
            "other_hlo_ms": 3,
            "non_hlo_ms": 25,
            "overlap_ms": 15,
            "exposed_learner_ms": 25,
            "gemm_ms": 25,
            "gemm_share_of_learner": 25 / 40,
        }
    )


def test_gpu_active_still_counts_every_kernel_once():
    """The audit documents it as the share of the window with at least one running kernel."""
    gpu = summary([kernel("a", 10, 30, UPDATE), kernel("b", 20, 40), kernel("c", 90, 120, UPDATE)])[
        "gpu"
    ]

    # 10 to 40, and 90 to the end of the window at 100.
    assert gpu["active_fraction"] == pytest.approx(0.4)
    assert gpu["kernels"] == 3


def test_timeline_without_a_learner():
    """A window can lie before the first update."""
    timeline = summary([kernel("physics", 10, 30)])["gpu"]["timeline"]

    assert timeline["learner_function"] is None
    assert timeline["non_hlo_ms"] == pytest.approx(20)
    assert timeline["learner_hlo_ms"] == timeline["overlap_ms"] == 0
    assert timeline["gemm_share_of_learner"] is None


@pytest.mark.parametrize(
    ("name", "expected_ms"),
    [
        ("gemm_fusion_dot_general_12", 10),
        ("ampere_sgemm_128x64_tn", 10),
        ("sm80_xmma_fprop_implicit_gemm_indexed_f32", 0),
        ("internal::gemvx::kernel<int, int, float>", 10),
        ("void implicit_convolve_sgemm<float>", 0),
        ("loop_multiply_fusion", 0),
    ],
)
def test_gemm_time_excludes_convolutions(name, expected_ms):
    """cuDNN names kernels of convolutions after GEMMs, but #170 is about matrix products."""
    timeline = summary([kernel(name, 10, 20, UPDATE)])["gpu"]["timeline"]

    assert timeline["gemm_ms"] == pytest.approx(expected_ms)


def test_d2d_copies_belong_to_the_function_that_made_them():
    """#167 is about copies of the update; a simulator makes many of its own."""
    report = summary(
        [
            kernel("fusion", 10, 20, UPDATE),
            copy("D2D", 100, UPDATE),
            copy("D2D", 200, UPDATE),
            copy("D2D", 5000),
            copy("H2D", 7, UPDATE),
        ]
    )

    assert report["gpu"]["copies"]["D2D"]["count"] == 3
    [function] = report["functions"]
    assert (function["kernels"], function["d2d_copies"], function["d2d_bytes"]) == (1, 2, 300)


def test_no_function_is_left_out_of_the_report():
    """#168: ``_prepare_batch`` costs the device almost nothing, so eight others can hide it."""
    device = [kernel("k", 10 * i, 10 * i + 5, f"_busy_{i}") for i in range(9)]
    report = summary(device, [call("_prepare_batch", 10, 60)])

    [slow] = [item for item in report["functions"] if item["function"] == "_prepare_batch"]
    assert slow["host_seconds"] == pytest.approx(0.05)
    assert slow["calls"] == 1
    assert len(report["functions"]) == 10
    # What is printed keeps its meaning: the eight with the most device time.
    assert report["top_functions"] == report["functions"][:8]


def test_a_call_that_crosses_the_start_of_the_window():
    """The audit documents that time counts as far as it overlaps, and events that start inside."""
    # A line is a thread. The outer call of f nests another one, which is the same work.
    thread = [call("f", -10, 20), call("f", 5, 15), call("f", 30, 40), call("f", -30, -20)]
    host = _plane("/host:CPU", [("perf_audit.window", 0, 100, {})], [thread])
    data = ProfileData.from_serialized_xspace(ProfileData.text_proto_to_serialized_xspace(host))

    [function] = audit_trace.summarize(data).report(1)["functions"]

    # 0 to 20, and 30 to 40.
    assert function["host_seconds"] == pytest.approx(0.030)
    assert function["calls"] == 1


@pytest.mark.parametrize(
    ("updates", "function"),
    [
        # Whatever runs before the first update does not update.
        (0, "_record_device_step"),
        # A warmup acts at random, and an evaluation without exploration.
        (1, "_uniform_actions"),
        (1, "_eval_actions"),
    ],
)
def test_work_that_is_not_an_update_is_not_the_learner(updates, function):
    timeline = summary([kernel("fusion", 10, 30, function)], updates=updates)["gpu"]["timeline"]

    assert timeline["learner_function"] is None
    assert timeline["learner_hlo_ms"] == 0
    assert timeline["other_hlo_ms"] == pytest.approx(20)


# --- Precision of compiled matrix products (#170) -----------------------------------------------

HLO = """HloModule jit__planned_updates, entry_computation_layout={(f32[2,3]{1,0}, f32[3,4]{1,0})->f32[2,4]{1,0}}

ENTRY main {
  a = f32[2,3]{1,0} parameter(0)
  b = f32[3,4]{1,0} parameter(1)
  first = f32[2,4]{1,0} dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  second = f32[2,4]{1,0} dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}, operand_precision={high,high}
  c = bf16[2,3]{1,0} convert(a)
  d = bf16[3,4]{1,0} convert(b)
  third = bf16[2,4]{1,0} dot(c, d), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  wide = f32[2,4]{1,0} convert(third)
  e = s32[2,3]{1,0} convert(a)
  f = s32[3,4]{1,0} convert(b)
  whole = s32[2,4]{1,0} dot(e, f), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  sum = f32[2,4]{1,0} add(first, second)
  ROOT result = f32[2,4]{1,0} add(sum, wide)
}
"""


def _products(modules) -> dict:
    return {
        tuple(item[key] for key in ("function", "lhs_dtype", "rhs_dtype", "operand_precision")): (
            item["count"]
        )
        for item in audit_trace.compiled_matmuls(modules)
    }


def test_precision_of_compiled_products():
    """Operand types and precision decide what runs; integer products have neither."""
    assert _products([_hlo.hlo_module_from_text(HLO)] * 2) == {
        (UPDATE, "f32", "f32", "default"): 2,
        (UPDATE, "f32", "f32", "high"): 2,
        (UPDATE, "bf16", "bf16", "default"): 2,
    }


def hlo_dot(lhs: str, rhs: str, attributes: str = "") -> str:
    return (
        f"  ROOT %dot.1 = f32[2,4]{{1,0}} dot({lhs}[2,3]{{1,0}} %a, {rhs}[3,4]{{1,0}} %b), "
        f"lhs_contracting_dims={{1}}, rhs_contracting_dims={{0}}{attributes}"
    )


def cublas(target: str, configuration: str, lhs: str = "f32", rhs: str = "f32") -> str:
    """The form of XLA:GPU, with the other "algorithm" keys of a real configuration."""
    return (
        f"  %custom-call.1 = (f32[2,4]{{1,0}}, s8[64]{{0}}) custom-call({lhs}[2,3]{{1,0}} %a, "
        f'{rhs}[3,4]{{1,0}} %b), custom_call_target="{target}", backend_config='
        '{"gemm_backend_config":{"algorithm_proto":{"cublaslt":{"algo_id":21}},'
        f'{configuration}"selected_algorithm":"0"}}}}'
    )


def configuration(lhs: str, rhs: str, algorithm: str = "ALG_UNSET") -> str:
    return (
        f'"precision_config":{{"algorithm":"{algorithm}",'
        f'"operand_precision":["{lhs}","{rhs}"]}},'
    )


def stablehlo_dot(lhs: str, rhs: str, attributes: str) -> str:
    return (
        f"    %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0]{attributes} : "
        f"(tensor<2x3x{lhs}>, tensor<3x4x{rhs}>) -> tensor<2x4xf32>"
    )


ALGORITHM = (
    ", precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, "
    "rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, "
    "rhs_component_count = 1, num_primitive_operations = 1, "
    "allow_imprecise_accumulation = false>"
)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # HLO, which omits the default.
        (hlo_dot("f32", "f32"), ("f32", "f32", "default", None)),
        (hlo_dot("f32", "bf16"), ("f32", "bf16", "default", None)),
        (
            hlo_dot("f32", "f32", ", operand_precision={high,default}"),
            ("f32", "f32", "high/default", None),
        ),
        (
            hlo_dot("f32", "f32", ", algorithm=dot_bf16_bf16_f32"),
            ("f32", "f32", "default", "dot_bf16_bf16_f32"),
        ),
        # cuBLAS and cuBLASLt.
        (
            cublas("__cublas$gemm", configuration("DEFAULT", "DEFAULT")),
            ("f32", "f32", "default", None),
        ),
        (
            cublas("__cublas$lt$matmul", configuration("DEFAULT", "DEFAULT")),
            ("f32", "f32", "default", None),
        ),
        (
            cublas("__cublas$lt$matmul", configuration("HIGHEST", "HIGHEST"), "f32", "bf16"),
            ("f32", "bf16", "highest", None),
        ),
        (
            cublas(
                "__cublas$lt$matmul", configuration("DEFAULT", "DEFAULT", "ALG_DOT_TF32_TF32_F32")
            ),
            ("f32", "f32", "default", "dot_tf32_tf32_f32"),
        ),
        # StableHLO, in the short and in the generic form.
        (
            stablehlo_dot("f32", "f32", ", precision = [DEFAULT, DEFAULT]"),
            ("f32", "f32", "default", None),
        ),
        (
            stablehlo_dot("f32", "bf16", ", precision = [HIGH, HIGH]"),
            ("f32", "bf16", "high", None),
        ),
        (stablehlo_dot("f32", "f32", ALGORITHM), ("f32", "f32", "default", "dot_bf16_bf16_f32")),
        (
            "%2 = stablehlo.dot %0, %1 : (tensor<2x3xf32>, tensor<3xbf16>) -> tensor<2xf32>",
            ("f32", "bf16", "default", None),
        ),
        (
            '%2 = "stablehlo.dot_general"(%0, %1) <{precision_config = [#stablehlo<precision '
            "HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<?x3xf32>, tensor<3x4xf32>) -> "
            "tensor<?x4xf32>",
            ("f32", "f32", "highest", None),
        ),
        # What the parser does not know must not pass for the default.
        (
            hlo_dot("f32", "f32", ", operand_precision={packed_nibble,default}"),
            ("f32", "f32", "unknown", None),
        ),
        (cublas("__cublas$lt$matmul", ""), ("f32", "f32", "unknown", None)),
        (
            stablehlo_dot("f32", "f32", ", precision = LOWEST"),
            ("f32", "f32", "unknown", None),
        ),
        (
            stablehlo_dot("f32", "f32", ", algorithm = <storage = f32>"),
            ("f32", "f32", "default", "unknown"),
        ),
        ("  %dot.1 = f32[2,4]{1,0} dot(%a, %b)", ("unknown", "unknown", "default", None)),
    ],
)
def test_forms_of_a_matrix_product(line, expected):
    """#170 depends on both operands and on an explicit precision or algorithm.

    The forms follow the documentation of HLO and StableHLO and the traces of the saved runs.
    """
    assert audit_trace.matmul_operands(line) == {expected: 1}


@pytest.mark.parametrize(
    "line",
    [
        hlo_dot("s32", "s32"),
        stablehlo_dot("i32", "i32", ""),
        '  %x = f32[2]{0} custom-call(f32[2]{0} %a), custom_call_target="cusolver_geqrf_ffi"',
        "  %dot.7 = f32[2]{0} fusion(f32[2]{0} %a), kind=kLoop, calls=%fused",
        "    %3 = stablehlo.add %1, %2 : tensor<2x4xf32>",
    ],
)
def test_other_operations_are_not_matrix_products_in_floating_point(line):
    assert not audit_trace.matmul_operands(line)


def test_stablehlo_that_jax_writes():
    """The precision of a real program, as its author wrote it."""

    def products(x):
        reduced = x.astype(jnp.bfloat16)
        return (
            jax.lax.dot(x, x),
            jax.lax.dot(x, x, precision="tensorfloat32"),
            jax.lax.dot(reduced, reduced),
            jax.lax.dot(x, x, precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32),
        )

    text = jax.jit(products).lower(jnp.ones((3, 3), jnp.float32)).as_text()

    assert audit_trace.matmul_operands(text) == {
        ("f32", "f32", "default", None): 1,
        ("f32", "f32", "high", None): 1,
        ("bf16", "bf16", "default", None): 1,
        ("f32", "f32", "default", "dot_bf16_bf16_f32"): 1,
    }


def _field(number: int, payload: bytes) -> bytes:
    """A length-delimited protobuf field, after the encoding in the protobuf documentation."""
    size, length = len(payload), b""
    while size >= 0x80:
        length += bytes([size & 0x7F | 0x80])
        size >>= 7
    return bytes([number << 3 | 2]) + length + bytes([size]) + payload


def _with_program(trace: bytes, hlo: str) -> bytes:
    module = _hlo.hlo_module_from_text(hlo).as_serialized_hlo_module_proto()
    # XStat.metadata_id = 1 comes first, as a varint field to skip.
    stat = b"\x08\x01" + _field(6, _field(1, module))
    entry = b"\x08\x01" + _field(2, _field(5, stat))
    return trace + _field(1, _field(2, b"/host:metadata") + _field(4, entry))


def test_programs_are_read_from_a_trace_file(tmp_path):
    path = tmp_path / "host.xplane.pb"
    path.write_bytes(_with_program(trace_proto([kernel("a", 1, 2)]), HLO))

    [module] = audit_trace.traced_modules(path)

    assert module.name == "jit__planned_updates"
    assert _products([module])[UPDATE, "bf16", "bf16", "default"] == 1


# --- Reports ------------------------------------------------------------------------------------


def function(name: str, calls: int, device_ms: float, host_ms: float, kernels: int, d2d: int = 0):
    return {
        "function": name,
        "calls": calls,
        "device_seconds": device_ms / 1e3,
        "host_seconds": host_ms / 1e3,
        "kernels": kernels,
        "d2d_copies": d2d,
        "d2d_bytes": d2d * 1000,
    }


def site(name: str, direction: str, calls: int, arrays: int, size: int) -> dict:
    return {"site": name, "direction": direction, "calls": calls, "arrays": arrays, "bytes": size}


def steady_state(warmup: float, compiling: float, functions: dict[str, float] | None = None):
    """100 steps/s after ``warmup`` seconds. Without ``functions``, as older audits wrote it."""
    names = ["jit(_train_step)"] if functions is None else functions
    compiles = [{"function": name, "count": 1} for name in names]
    if functions is not None:
        for item in compiles:
            item["seconds"] = functions[item["function"]]
    return {
        "warmup_seconds": warmup,
        "warmup_compiles": {
            "count": len(compiles),
            "cache_hits": 0,
            "seconds": compiling,
            "functions": compiles,
        },
        "env_steps_per_second": 100.0,
        "updates_per_second": 100.0,
    }


def make_report(
    *functions: dict,
    sites: list[dict] = (),
    runner: str = "dpg",
    env_steps: int = 1000,
    updates: int = 1000,
    dispatches: int = 1000,
    active: float = 0.8,
    blocked: float = 0.0,
    h2d_bytes: int = 0,
    d2d: int = 0,
    observation: int = 100,
) -> dict:
    """A window of one second. Without other arguments, a fused update keeps the GPU busy."""
    functions = functions or (function(UPDATE, 1000, 800, 100, 1000),)

    def copies(count: int, size: int) -> dict:
        return {"count": count, "bytes": size, "seconds": 0.0}

    return {
        "schema_version": 1,
        "runner": runner,
        "runner_args": ["--algo", "X", "--seed", "0"],
        "strict_transfers": False,
        "strict_compiles": False,
        "environment": {"backend": "gpu", "device": "A"},
        "failures": [],
        "env_info": {"observation_space": {"obs": [25]}, "observation_bytes": observation},
        "loop_seconds": 10.0,
        "steady_state": steady_state(warmup=10, compiling=2),
        "memory": {"peak_bytes": MIB, "limit_bytes": 2 * MIB},
        "profile": {
            "seconds": 1.0,
            "env_steps": env_steps,
            "update_steps": updates,
            "gpu": {
                "copies": {
                    "H2D": copies(1000, h2d_bytes),
                    "D2H": copies(0, 0),
                    "D2D": copies(d2d, d2d),
                },
                "active_fraction": active,
                "kernels": sum(item["kernels"] for item in functions),
            },
            "dispatches": dispatches,
            "host_reads": {"count": 500, "blocked_seconds": blocked},
            "functions": list(functions),
            "top_functions": list(functions),
            "trace": "gone.xplane.pb",
        },
        "explicit_transfers": {
            "scope": "profiled window",
            "env_steps": env_steps,
            "update_steps": updates,
            "sites": list(sites),
        },
        "matmul_precision": None,
    }


def as_older(report: dict) -> dict:
    """What the audit wrote before the diagnostics: no table of all functions, no attribution."""
    profile = report["profile"]
    del profile["functions"]
    # It kept the eight functions with the most device time.
    kept = sorted(profile["top_functions"], key=lambda item: -item["device_seconds"])[:8]
    known = ("function", "calls", "device_seconds", "host_seconds")
    profile["top_functions"] = [{key: item[key] for key in known} for item in kept]
    return report


def codes(report: dict) -> set[str]:
    return {finding["code"] for finding in diagnose(report)[0]}


def subjects(report: dict, code: str) -> list[str]:
    [finding] = [item for item in diagnose(report)[0] if item["code"] == code]
    return finding["subjects"]


def test_a_fused_update_that_keeps_the_gpu_busy_has_no_findings():
    findings, not_checked = diagnose(make_report())

    assert findings == []
    assert not_checked.keys() == {"matmul_precision_noop"}


def test_rates_per_env_step_and_per_update():
    """Four env steps for each update make every rate per update four times that per env step."""
    report = make_report(
        sites=[site("a.py:1", "H2D", 50, 100, 1000), site("b.py:2", "H2D", 50, 50, 500)],
        env_steps=400,
        updates=100,
        h2d_bytes=8000,
        blocked=0.2,
    )
    annotate(report)

    profile, transfers = report["profile"], report["explicit_transfers"]
    assert profile["per_update"]["h2d_copies"] == 10
    assert profile["per_update"]["h2d_bytes"] == 80
    assert profile["per_env_step"]["h2d_bytes"] == 20
    assert profile["per_update"]["dispatches"] == 10
    assert profile["per_update"]["kernels"] == 10
    assert profile["per_update"]["host_reads"] == 5
    assert profile["per_update"]["host_blocked_ms"] == pytest.approx(2)
    assert transfers["sites"][0]["per_update"] == {"calls": 0.5, "arrays": 1, "bytes": 10}
    assert transfers["per_update"]["h2d_arrays"] == 1.5
    assert transfers["per_env_step"]["h2d_bytes"] == 3.75


def test_a_window_without_updates_has_no_rate_per_update_and_checks_no_update():
    report = make_report(updates=0)
    annotate(report)

    assert report["profile"]["per_update"] is None
    assert report["profile"]["per_env_step"]["dispatches"] == 1
    assert report["diagnostics"] == []
    assert "high_d2d_per_update" in report["diagnostics_not_checked"]


# Detectors, each with the pattern of its issue and with what must not trigger it.

ACTING_COPY = "src/jaxbl/core/host_acting.py:28"


@pytest.mark.parametrize(
    ("direction", "calls", "arrays_per_call", "bytes_per_call", "found"),
    [
        # #167: FlashSAC downloads 30 arrays and 1.29 MB for every update, TD3 6 and 288 KB.
        ("D2H", 1000, 30, 1_285_640, True),
        ("D2H", 1000, 6, 287_768, True),
        # The remedy of #167: once for each actor update, which runs for every second update.
        ("D2H", 500, 30, 1_285_640, False),
        # Once for every 32 updates.
        ("D2H", 31, 30, 1_285_640, False),
        # The priorities of a replay, and the few numbers of an on-policy step.
        ("D2H", 1000, 1, 1_000_000, False),
        ("D2H", 1000, 5, 100, False),
        # A sampled batch goes the other way.
        ("H2D", 1000, 5, 1_579_008, False),
    ],
)
def test_repeated_param_d2h(direction, calls, arrays_per_call, bytes_per_call, found):
    transfer = site(ACTING_COPY, direction, calls, calls * arrays_per_call, calls * bytes_per_call)
    report = make_report(sites=[transfer])

    assert ("repeated_param_d2h" in codes(report)) == found
    if found:
        assert subjects(report, "repeated_param_d2h") == [ACTING_COPY]


@pytest.mark.parametrize(
    ("learner_copies", "other_copies", "found"),
    [
        # #167: TD3 makes about 27 copies in each update, FlashSAC 54.
        (27, 0, True),
        (54, 0, True),
        # A few loop carries, even when a simulator makes many copies in the same window.
        (8, 0, False),
        (8, 200, False),
    ],
)
def test_high_d2d_per_update(learner_copies, other_copies, found):
    report = make_report(
        function(UPDATE, 1000, 800, 100, 1000, d2d=1000 * learner_copies),
        function("_record_device_step", 100, 1, 1, 100, d2d=1000 * other_copies),
        d2d=1000 * (learner_copies + other_copies),
    )

    assert ("high_d2d_per_update" in codes(report)) == found


def test_high_d2d_is_not_judged_by_copies_of_unknown_origin():
    """A report from before the attribution holds only the total, simulator included."""
    report = as_older(make_report(d2d=100_000))

    findings, not_checked = diagnose(report)

    assert findings == []
    assert "high_d2d_per_update" in not_checked


@pytest.mark.parametrize(
    ("learner_calls", "other", "other_calls", "found"),
    [
        # #168: a call to prepare the batch, or to normalize, beside every update.
        (1000, "_prepare_batch", 1000, True),
        (1000, "_scan_record_rows", 1000, True),
        # Acting belongs to the env step. It cannot move into the update.
        (1000, "_get_actions", 1000, False),
        # One preparation for 32 updates that run in one call.
        (31, "_prepare_batch", 31, False),
        # Bookkeeping for each env step beside an on-policy learner with 1 call for all updates.
        (1, "_observe_empirical", 4000, False),
        # A report block at the log interval.
        (1000, "_stack_report_block", 1, False),
    ],
)
def test_multi_dispatch_per_update(learner_calls, other, other_calls, found):
    report = make_report(
        function(UPDATE, learner_calls, 800, 100, 1000), function(other, other_calls, 1, 1, 1)
    )

    assert ("multi_dispatch_per_update" in codes(report)) == found
    if found:
        [finding] = [f for f in diagnose(report)[0] if f["code"] == "multi_dispatch_per_update"]
        assert finding["subjects"] == [other]
        assert finding["evidence"]["calls_per_update"] == 2


@pytest.mark.parametrize(
    ("name", "calls", "host_ms", "kernels_per_call", "found"),
    [
        # #168: a scan padded to 512 rows launches 518 of the 774 kernels of each update.
        ("_scan_record_rows", 1000, 10, 518, True),
        # The same scan once for every 32 updates: about 6% of the kernels.
        ("_scan_record_rows", 31, 10, 518, False),
        # A quarter of the window of one second on the host.
        ("_prepare_batch", 1000, 250, 0, True),
        ("_prepare_batch", 1000, 50, 0, False),
        # The policy is not auxiliary.
        ("_get_actions", 1000, 250, 518, False),
    ],
)
def test_auxiliary_host_heavy_fn(name, calls, host_ms, kernels_per_call, found):
    report = make_report(
        function(UPDATE, 1000, 800, 400, 256_000),
        function(name, calls, 100, host_ms, calls * kernels_per_call),
    )

    assert ("auxiliary_host_heavy_fn" in codes(report)) == found


def test_kernels_that_were_not_counted_do_not_make_a_function_light():
    """#168's padded scan shows in its kernels alone, which older reports lack."""
    scan = function("_scan_record_rows", 1000, 100, 10, 518_000)
    report = make_report(function(UPDATE, 1000, 800, 100, 256_000), scan)
    assert subjects(report, "auxiliary_host_heavy_fn") == ["_scan_record_rows"]

    findings, not_checked = diagnose(as_older(report))

    assert "auxiliary_host_heavy_fn" not in {item["code"] for item in findings}
    assert "auxiliary_host_heavy_fn" in not_checked


def test_host_time_alone_can_make_a_function_heavy():
    """A quarter of the window on the host is enough evidence without the kernels."""
    slow = function("_prepare_batch", 1000, 1, 250, 0)
    report = as_older(make_report(function(UPDATE, 1000, 800, 100, 1000), slow))

    assert subjects(report, "auxiliary_host_heavy_fn") == ["_prepare_batch"]


def many_functions() -> list[dict]:
    """#168's ``_prepare_batch`` behind the update and eight others with more device time."""
    others = [function(f"_other_{i}", 1, 10 + i, 1, 1) for i in range(8)]
    slow = function("_prepare_batch", 1000, 0.1, 250, 0)
    return [function(UPDATE, 1000, 800, 100, 1000), *others, slow]


def test_many_functions_do_not_hide_a_small_one():
    report = make_report(*many_functions())

    assert subjects(report, "multi_dispatch_per_update") == ["_prepare_batch"]
    assert subjects(report, "auxiliary_host_heavy_fn") == ["_prepare_batch"]


def test_a_truncated_table_does_not_prove_that_nothing_was_there():
    findings, not_checked = diagnose(as_older(make_report(*many_functions())))

    assert findings == []
    assert {"multi_dispatch_per_update", "auxiliary_host_heavy_fn"} <= not_checked.keys()


def test_a_truncated_table_with_kernels_proves_as_little():
    """The first reports with diagnostics counted kernels, but still kept only the top functions."""
    report = make_report(*many_functions())
    del report["profile"]["functions"]
    del report["profile"]["top_functions"][8:]

    findings, not_checked = diagnose(report)

    assert findings == []
    assert {"multi_dispatch_per_update", "auxiliary_host_heavy_fn"} <= not_checked.keys()


@pytest.mark.parametrize("name", ["_eval_actions", "_uniform_actions"])
def test_acting_is_neither_learner_nor_auxiliary(name):
    """An evaluation or a random warmup can take more device time than the updates beside it."""
    report = make_report(
        function(name, 1000, 500, 300, 200_000), function(UPDATE, 1000, 100, 50, 1000, d2d=54_000)
    )

    assert codes(report) == {"high_d2d_per_update"}
    assert subjects(report, "high_d2d_per_update") == [UPDATE]


def test_a_window_without_updates_has_no_learner_to_compare_with():
    """Work before the first update is not auxiliary to one, however heavy."""
    report = make_report(
        function("_record_device_step", 1000, 500, 100, 1000),
        function("_scan_record_rows", 1000, 100, 300, 518_000),
        updates=0,
    )

    findings, not_checked = diagnose(report)

    assert findings == []
    assert {
        "high_d2d_per_update",
        "multi_dispatch_per_update",
        "auxiliary_host_heavy_fn",
    } <= not_checked.keys()


FRAMES = 84 * 84 * 4


@pytest.mark.parametrize(
    ("runner", "observation", "uploads", "found"),
    [
        # #169: acting uploads each observation, and the update uploads it again with its successor.
        ("pg", FRAMES, 3, True),
        ("impala", FRAMES, 3, True),
        # Once, plus the last observation of a rollout.
        ("pg", FRAMES, 1.05, False),
        # A replay on the host uploads the batches that it samples.
        ("dpg", FRAMES, 100, False),
        # A few floats: the number of calls costs time, not the size.
        ("pg", 68, 5, False),
    ],
)
def test_redundant_h2d_observations(runner, observation, uploads, found):
    report = make_report(
        runner=runner, observation=observation, h2d_bytes=round(1000 * observation * uploads)
    )

    assert ("redundant_h2d_observations" in codes(report)) == found


@pytest.mark.parametrize(("second_bytes", "found"), [(28_901_376, True), (557_056, False)])
def test_redundant_h2d_observations_without_env_info(second_bytes, found):
    """Two large uploads give it away in reports from before ``env_info``. Bytes as in #169."""
    sites = [
        site("surrogate_base.py:118", "H2D", 1, 8, 57_833_472),
        site("base_class.py:311", "H2D", 32, 32, second_bytes),
    ]
    report = make_report(runner="pg", sites=sites, h2d_bytes=57_833_472 + second_bytes)
    del report["env_info"]

    findings, not_checked = diagnose(report)

    assert ("redundant_h2d_observations" in {item["code"] for item in findings}) == found
    # One large upload may still be three times its observations.
    assert ("redundant_h2d_observations" in not_checked) != found


def test_observation_size():
    """The adapters give images as uint8 and vectors as float32."""
    assert observation_bytes({"pixels": [84, 84, 4], "state": [17]}) == 84 * 84 * 4 + 17 * 4


@pytest.mark.parametrize(
    ("active", "blocked", "dispatches", "found"),
    [
        # #167: TD3 keeps the GPU 5.5% busy, with 3 dispatches for each update.
        (0.055, 0.062, 3000, True),
        # #169: PPO on EnvPool blocks the host for 12.7% of the time.
        (0.19, 0.127, 1000, True),
        # Busy enough, however many calls it takes.
        (0.55, 0.2, 5000, False),
        # The GPU is idle, but because of a slow environment, not of JAX.
        (0.1, 0.01, 1000, False),
    ],
)
def test_host_bound_low_gpu_duty(active, blocked, dispatches, found):
    report = make_report(active=active, blocked=blocked, dispatches=dispatches)

    assert ("host_bound_low_gpu_duty" in codes(report)) == found


PLAIN = hlo_dot("f32", "f32")
UNREADABLE = hlo_dot("f32", "f32", ", operand_precision={packed_nibble,default}")


@pytest.mark.parametrize(
    ("requested", "lines", "verdict"),
    [
        # #170: --matmul_precision bfloat16 leaves all 13 products as they are without it.
        ("bfloat16", [PLAIN] * 13, "found"),
        ("tensorfloat32", [PLAIN], "found"),
        (
            "bfloat16",
            [cublas("__cublas$lt$matmul", configuration("DEFAULT", "DEFAULT"))],
            "found",
        ),
        ("bfloat16", [stablehlo_dot("f32", "f32", ", precision = [DEFAULT, DEFAULT]")], "found"),
        # The layers compute in bfloat16; the f32 rest is, for example, a distribution head.
        ("bfloat16", [hlo_dot("bf16", "bf16"), PLAIN], "absent"),
        # One reduced operand is enough, on either side.
        ("bfloat16", [hlo_dot("f32", "bf16")], "absent"),
        ("bfloat16", [hlo_dot("bf16", "f32")], "absent"),
        # So is an algorithm with float32 operands.
        ("bfloat16", [stablehlo_dot("f32", "f32", ALGORITHM)], "absent"),
        ("tensorfloat32", [hlo_dot("f32", "f32", ", operand_precision={high,high}")], "absent"),
        # A form that the parser does not know could be a reduced one.
        ("bfloat16", [PLAIN, UNREADABLE], "not checked"),
        ("bfloat16", [hlo_dot("f32", "bf16"), UNREADABLE], "absent"),
        # Nothing reduced was asked for, so there is nothing that could have had no effect.
        (
            "float32",
            [hlo_dot("f32", "f32", ", operand_precision={highest,highest}")],
            "not checked",
        ),
        (None, [PLAIN], "not checked"),
    ],
)
def test_matmul_precision_noop(requested, lines, verdict):
    products = audit_trace.matmul_operands("\n".join(lines))
    report = make_report()
    report["matmul_precision"] = {
        "requested": requested,
        "compiled": [
            {"function": UPDATE, **product._asdict(), "count": count}
            for product, count in products.items()
        ],
    }

    findings, not_checked = diagnose(report)

    assert [item["evidence"]["matmuls"] for item in findings] == (
        [len(lines)] if verdict == "found" else []
    )
    assert ("matmul_precision_noop" in not_checked) == (verdict == "not checked")


@pytest.mark.parametrize(
    ("warmup", "compiling", "functions", "found"),
    [
        # #171: cold and cached runs of PPO on HalfCheetah, and a cold one on MJLab G1.
        (65.209, 59.461, None, True),
        (9.31, 3.338, None, False),
        (49.464, 46.050, None, True),
        # Compiling is all of the warmup, but short.
        (5, 4.9, {"jit(_train_step)": 4.9}, False),
        # Long in total, but spread over functions and small beside filling the replay.
        (100, 18, {"jit(_update)": 9, "jit(_get_actions)": 9}, False),
        # One function above 10 s, however long the warmup is.
        (100, 21, {"jit(_update)": 20, "jit(_get_actions)": 1}, True),
    ],
)
def test_excessive_warmup_compile(warmup, compiling, functions, found):
    report = make_report()
    report["steady_state"] = steady_state(warmup, compiling, functions)

    assert ("excessive_warmup_compile" in codes(report)) == found


@pytest.mark.parametrize(
    ("warmup", "compiling", "verdict"),
    [
        # Cold CrossQ, #171's rule for one function: 35.88 s, but of which function?
        (55.90, 35.88, "not checked"),
        # The rule for the share of the warmup needs no functions.
        (65.209, 59.461, "found"),
        # All functions together stay below the limit for one.
        (9.31, 3.338, "absent"),
    ],
)
def test_warmup_compile_without_the_time_of_each_function(warmup, compiling, verdict):
    report = make_report()
    report["steady_state"] = steady_state(warmup, compiling)

    findings, not_checked = diagnose(report)

    assert bool(findings) == (verdict == "found")
    assert ("excessive_warmup_compile" in not_checked) == (verdict == "not checked")


def test_warmup_compile_time_by_function():
    """#171 asks which function compiles for how long, and how much of the warmup that is."""
    report = make_report()
    report["steady_state"] = steady_state(40, 30, {"jit(small)": 5, "jit(_train_step)": 25})
    annotate(report)

    steady = report["steady_state"]
    assert steady["warmup_compile_seconds"] == 30
    assert steady["warmup_compile_fraction"] == 0.75
    assert steady["max_compile_seconds"] == 25
    assert [item["function"] for item in steady["top_compile_functions"]] == [
        "jit(_train_step)",
        "jit(small)",
    ]
    assert subjects(report, "excessive_warmup_compile") == ["jit(_train_step)"]


def test_what_was_not_measured_is_listed_and_not_taken_for_clean():
    report = make_report()
    report["steady_state"] = report["profile"] = report["explicit_transfers"] = None

    findings, not_checked = diagnose(report)

    assert findings == []
    # Off-policy, so there is no rollout whose observations could be uploaded twice.
    assert not_checked.keys() == {
        "repeated_param_d2h",
        "high_d2d_per_update",
        "multi_dispatch_per_update",
        "auxiliary_host_heavy_fn",
        "host_bound_low_gpu_duty",
        "matmul_precision_noop",
        "excessive_warmup_compile",
    }


# --- compare_audits.py --------------------------------------------------------------------------


def before_and_after() -> tuple[dict, dict]:
    """The change that #167 and #168 ask for: 3 calls for each update become 1, twice as fast."""
    download = site(ACTING_COPY, "D2H", 1000, 30_000, 1_285_640_000)
    before = make_report(
        function(UPDATE, 1000, 200, 100, 1000),
        function("_prepare_batch", 1000, 1, 10, 0),
        sites=[download],
        dispatches=3000,
        active=0.2,
    )
    after = make_report()
    after["steady_state"] |= {"env_steps_per_second": 200.0, "updates_per_second": 200.0}
    return before, after


def write(path: Path, report: dict) -> Path:
    path.write_text(json.dumps(report))
    return path


def test_diff_tells_resolved_from_regressed(tmp_path):
    before, after = (
        compare_audits.load(write(tmp_path / f"{name}.json", report))
        for name, report in zip(("before", "after"), before_and_after(), strict=True)
    )
    solved = ["repeated_param_d2h", "multi_dispatch_per_update", "host_bound_low_gpu_duty"]

    forward, backward = compare_audits.compare(before, after), compare_audits.compare(after, before)

    assert forward["resolved"] == backward["regressed"] == solved
    assert forward["regressed"] == backward["resolved"] == forward["unknown"] == []
    rows = {row["metric"]: row for row in forward["metrics"]}
    assert rows["env steps/s"]["change"] == pytest.approx(1.0)
    assert (rows["dispatches/update"]["before"], rows["dispatches/update"]["after"]) == (3, 1)
    assert forward["conditions"] == []


def test_diff_does_not_call_a_finding_resolved_that_it_could_not_check(tmp_path):
    before, after = before_and_after()
    after["profile"] = None
    after["runner_args"] = ["--algo", "X", "--seed", "1"]
    annotate(before)
    annotate(after)

    diff = compare_audits.compare(before, after)

    assert diff["resolved"] == ["repeated_param_d2h"]
    assert diff["unknown"] == ["multi_dispatch_per_update", "host_bound_low_gpu_duty"]
    assert diff["conditions"] == ["--seed: 0 -> 1"]


def test_diff_does_not_resolve_what_an_older_report_could_not_measure():
    """The same run, once with the time and kernels of each function and once without."""
    functions = (
        function(UPDATE, 1000, 800, 100, 256_000),
        function("_scan_record_rows", 100, 100, 10, 518_000),
    )
    before, after = make_report(*functions), as_older(make_report(*functions))
    before["steady_state"] = steady_state(55.90, 35.88, {"jit(_update)": 35.88})
    after["steady_state"] = steady_state(55.90, 35.88)
    annotate(before)
    annotate(after)
    lost = ["auxiliary_host_heavy_fn", "excessive_warmup_compile"]

    forward, backward = compare_audits.compare(before, after), compare_audits.compare(after, before)

    assert forward["unknown"] == backward["unknown"] == lost
    assert forward["resolved"] == backward["regressed"] == []


def test_diff_prints_a_markdown_table(tmp_path, capsys):
    paths = [
        str(write(tmp_path / f"{name}.json", report))
        for name, report in zip(("before", "after"), before_and_after(), strict=True)
    ]

    assert compare_audits.main(["diff", *paths, "--markdown"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["| Metric | Before | After | Change |", "| --- | ---: | ---: | ---: |"]
    assert "| env steps/s | 100.0 | 200.0 | +100.0% |" in lines
    assert "- Regressed: none" in lines


def test_diagnose_completes_an_older_report_from_its_trace(tmp_path, capsys):
    """Reports from before the diagnostics lack the timeline, attribution and precision."""
    trace = tmp_path / "host.xplane.pb"
    device = [kernel("gemm_fusion_dot", 10, 90, UPDATE)]
    device += [copy("D2D", 1000, UPDATE, start) for start in range(1, 41)]
    plain = HLO.replace(", operand_precision={high,high}", "").replace("bf16", "f32")
    trace.write_bytes(_with_program(trace_proto(device, [call(UPDATE, 5, 6)]), plain))
    report = make_report(env_steps=1, updates=1)
    report["runner_args"] = ["--algo", "X", "--matmul_precision=bfloat16"]
    report["profile"]["trace"] = str(trace)
    del report["env_info"], report["matmul_precision"]

    path = write(tmp_path / "old.json", as_older(report))
    assert compare_audits.main(["diagnose", str(path), "--json"]) == 0

    found = json.loads(capsys.readouterr().out)["diagnostics"]
    assert [item["code"] for item in found] == ["high_d2d_per_update", "matmul_precision_noop"]
    assert found[0]["evidence"]["copies_per_update"] == 40
    assert found[1]["evidence"]["matmuls"] == 3


@pytest.mark.parametrize("damage", ["garbage", "empty", "cut off", "directory"])
def test_a_damaged_trace_does_not_cost_the_saved_numbers(tmp_path, capsys, damage):
    """The trace is a supplement: without it, the report is as good as with a deleted one."""
    trace = tmp_path / "host.xplane.pb"
    whole = _with_program(trace_proto([kernel("gemm", 10, 90, UPDATE)]), HLO)
    content = {"garbage": b"not a trace" * 50, "empty": b"", "cut off": whole[:-20]}
    if damage == "directory":
        trace.mkdir()
    else:
        trace.write_bytes(content[damage])
    report = as_older(make_report(active=0.1, blocked=0.2))
    report["runner_args"] += ["--matmul_precision", "bfloat16"]
    report["profile"]["trace"] = str(trace)
    path = str(write(tmp_path / "old.json", report))

    assert compare_audits.main(["diagnose", path, "--json"]) == 0

    output = capsys.readouterr()
    result = json.loads(output.out)
    assert [item["code"] for item in result["diagnostics"]] == ["host_bound_low_gpu_duty"]
    assert "matmul_precision_noop" in result["diagnostics_not_checked"]
    # A path that is no file counts as deleted.
    assert ("warning: cannot read the profile" in output.err) == (damage != "directory")
    assert compare_audits.main(["diff", path, path]) == 0


def test_programs_of_a_trace_that_was_cut_off_are_not_taken_for_all(tmp_path):
    """Missing products could be the reduced ones (#170)."""
    path = tmp_path / "host.xplane.pb"
    path.write_bytes(_with_program(trace_proto([kernel("a", 1, 2)]), HLO)[:-20])

    with pytest.raises(ValueError, match="Truncated"):
        list(audit_trace.traced_modules(path))


def test_diff_shows_explicit_transfers_without_a_profile(tmp_path, capsys):
    """--trace_transfers needs no profile, so its regressions must show without one."""
    paths = []
    for name, size in (("before", MIB), ("after", 2 * MIB)):
        report = make_report(
            sites=[site("a.py:1", "D2H", 1000, 2000, 1000 * size)], env_steps=4000, updates=1000
        )
        report["profile"] = None
        paths.append(str(write(tmp_path / f"{name}.json", report)))

    assert compare_audits.main(["diff", *paths, "--markdown"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert "| explicit D2H KiB/update | 1,024.0 | 2,048.0 | +100.0% |" in lines
    assert "| explicit D2H KiB/env step | 256.0 | 512.0 | +100.0% |" in lines
    assert "| explicit D2H arrays/update | 2.000 | 2.000 | +0.0% |" in lines
    # Copies of the GPU were not measured.
    assert not any(line.startswith("| D2H") for line in lines)


def test_diff_tells_that_explicit_transfers_cover_different_parts_of_the_run():
    """A whole loop includes the warmup, which transfers differently."""
    before, after = make_report(), make_report()
    after["explicit_transfers"]["scope"] = "whole training loop"
    annotate(before)
    annotate(after)

    assert compare_audits.compare(before, after)["conditions"] == [
        "explicit_transfers.scope: profiled window -> whole training loop"
    ]


def test_another_schema_is_refused(tmp_path):
    report = make_report() | {"schema_version": 2}

    with pytest.raises(ValueError, match="schema"):
        compare_audits.load(write(tmp_path / "new.json", report))


# --- perf_audit.py ------------------------------------------------------------------------------


def test_audit_of_a_real_run(tmp_path):
    """The seams of the runners, the compiled programs and the report fit together.

    Whether the option has an effect is up to the models (#170), so it is not specified here.
    """
    path = tmp_path / "dqn.json"
    options = (
        "qnet --algo DQN --env CartPole-v1 --steps 600 --learning_starts 100 --batch 32 "
        "--log_interval 100 --logger none --eval_num 0 --skip_test --strict_transfers "
        "--strict_compiles --check_precision --matmul_precision bfloat16"
    ).split()
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "perf_audit.py"), *options, "--json", str(path)],
        cwd=ROOT,
        env=os.environ | {"JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
        timeout=300,
    )

    # Findings never fail a run.
    assert result.returncode == 0, result.stderr
    report = json.loads(path.read_text())
    assert report["failures"] == []
    assert report["schema_version"] == 1
    # CartPole observes four numbers.
    assert list(report["env_info"]["observation_space"].values()) == [[4]]
    assert report["env_info"]["observation_bytes"] == 16

    precision = report["matmul_precision"]
    assert precision["requested"] == "bfloat16"
    assert precision["compiled"]
    for product in precision["compiled"]:
        assert product["count"] > 0
        assert {product["lhs_dtype"], product["rhs_dtype"]} <= {"f32", "bf16", "f16"}
        assert product["operand_precision"] in ("default", "high", "highest")

    for finding in report["diagnostics"]:
        assert finding.keys() == {"code", "issue", "message", "subjects", "evidence"}
    found = {finding["code"] for finding in report["diagnostics"]}
    assert found | report["diagnostics_not_checked"].keys() <= set(CODES)
    assert not found & report["diagnostics_not_checked"].keys()

    # The functions compile one after the other, so their times add up to the total.
    steady = report["steady_state"]
    by_function = [item["seconds"] for item in steady["warmup_compiles"]["functions"]]
    assert min(by_function) > 0
    assert sum(by_function) == pytest.approx(steady["warmup_compile_seconds"], rel=0.05)
