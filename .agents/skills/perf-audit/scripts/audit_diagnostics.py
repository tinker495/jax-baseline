"""Find known transfer, dispatch and precision problems in a finished audit report.

Everything here reads the JSON report after the run, so a finding costs the training loop nothing.
A finding is a hint where to look, not a failure: it never changes the exit code of the audit.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import prod
from typing import Any

# Raised whenever a key of the report of ``perf_audit.py --json`` changes its meaning or disappears.
JSON_SCHEMA_VERSION = 1

# --- Thresholds ---------------------------------------------------------------------------------

# Something that runs for (almost) every update. A delayed actor update runs for every other one.
_EACH_UPDATE = 0.75
# A parameter tree has many arrays and some size, unlike actions, priorities or metrics.
_TREE_ARRAYS = 4
_TREE_BYTES = 64 * 2**10
# XLA copies a few carries of its loops, which is far less than a whole parameter tree.
_D2D_PER_UPDATE = 16
_HOST_HEAVY = 0.10
_KERNELS_PER_CALL = 100
_KERNEL_SHARE = 0.25
_OBSERVATION_RATIO = 1.5
_SECOND_UPLOAD = 0.25
# Below this, the cost of an upload is its call, not its size.
_BYTES_PER_ENV_STEP = 2**10
_COMPILE_SECONDS = 10.0
_COMPILE_SHARE = 0.75
_LOW_DUTY = 0.35
_BLOCKED = 0.05
_DISPATCHES_PER_UPDATE = 2

# Compiled functions that choose actions. They run for each env step, not for each update.
_ACTING = frozenset(
    (
        "_uniform_actions",
        "_eval_actions",
        "_get_actions",
        "_get_eval_actions",
        "_sample_actions",
        "_begin_epoch",
        "_device_rollout_advance",
        "_behavior_step",
        "_greedy_step",
        "act",
    )
)
# A replay on the host has to upload every batch that it samples; an on-policy rollout goes once.
_ON_POLICY = ("pg", "impala")
# Operand types, precision and algorithm of a product that no option or dtype has changed.
_PLAIN_PRODUCT = ("f32", "f32", "default", None)
_REDUCED_PRECISION = ("bfloat16", "tensorfloat32")
_BF16 = "bf16"
_TOP_COMPILES = 8
# Audits from before ``profile.functions`` kept only this many, by device time.
_OLD_TOP_FUNCTIONS = 8


class NotMeasured(Exception):
    """The report lacks what a detector needs."""


# --- Options of the runner ----------------------------------------------------------------------


def runner_options(runner_args: list[str]) -> dict[str, str]:
    """The options of a run and their values. As in argparse, the last one of a name counts."""
    options: dict[str, str] = {}
    name = ""
    for argument in runner_args:
        if argument.startswith("--"):
            name, separator, value = argument.partition("=")
            options[name] = value if separator else "set"
        else:
            earlier = options.get(name, "set")
            options[name] = argument if earlier == "set" else f"{earlier} {argument}"
    return options


def reduced_compute_dtype(runner_args: list[str]) -> bool:
    """Whether the hidden layers were asked to compute in bfloat16."""
    return runner_options(runner_args).get("--compute_dtype") == "bfloat16"


# --- Rates --------------------------------------------------------------------------------------


def annotate(report: dict[str, Any]) -> None:
    """Add the rates and the findings to a report of ``perf_audit.py``."""
    steady, profile, transfers = (
        report[part] for part in ("steady_state", "profile", "explicit_transfers")
    )
    if steady is not None:
        steady.update(_warmup_compiles(steady))
    if profile is not None:
        totals = _profile_totals(profile)
        profile.update(_rates(totals, profile))
    if transfers is not None:
        for site in transfers["sites"]:
            totals = {key: site[key] for key in ("calls", "arrays", "bytes")}
            site.update(_rates(totals, transfers))
        transfers.update(_rates(_direction_totals(transfers["sites"]), transfers))
    report["diagnostics"], report["diagnostics_not_checked"] = diagnose(report)


def _warmup_compiles(steady: dict[str, Any]) -> dict[str, Any]:
    """What compiling costs before the steady state. All variants of a function count together."""
    warmup = steady["warmup_compiles"]
    seconds = warmup["seconds"]
    # Reports from before the time of each function have only the total.
    functions = [
        {key: item[key] for key in ("function", "count", "seconds")}
        for item in warmup["functions"]
        if "seconds" in item
    ]
    top = sorted(functions, key=lambda item: (-item["seconds"], item["function"]))[:_TOP_COMPILES]
    return {
        "warmup_compile_seconds": seconds,
        "warmup_compile_fraction": seconds / steady["warmup_seconds"],
        "max_compile_seconds": top[0]["seconds"] if top else None,
        "top_compile_functions": top,
    }


def _rates(totals: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {
            key: None if total is None else total / scope[steps] for key, total in totals.items()
        }
        if scope[steps]
        else None
        for name, steps in (("per_env_step", "env_steps"), ("per_update", "update_steps"))
    }


def _profile_totals(profile: dict[str, Any]) -> dict[str, Any]:
    gpu, reads = profile["gpu"], profile["host_reads"]
    totals: dict[str, Any] = {}
    for kind in ("H2D", "D2H", "D2D"):
        copies = None if gpu is None else gpu["copies"][kind]
        for name, key in (("copies", "count"), ("bytes", "bytes")):
            totals[f"{kind.lower()}_{name}"] = None if copies is None else copies[key]
    return totals | {
        "kernels": None if gpu is None else gpu["kernels"],
        "dispatches": profile["dispatches"],
        "host_reads": reads["count"],
        "host_blocked_ms": reads["blocked_seconds"] * 1e3,
    }


def _direction_totals(sites: list[dict[str, Any]]) -> dict[str, int]:
    return {
        f"{kind.lower()}_{key}": sum(site[key] for site in sites if site["direction"] == kind)
        for kind in ("H2D", "D2H", "D2D")
        for key in ("arrays", "bytes")
    }


def observation_bytes(space: dict[str, list[int]]) -> int:
    """Size of one raw observation: images are uint8, everything else is float32."""
    return sum(prod(shape) * (1 if len(shape) >= 3 else 4) for shape in space.values())


def learner_function(functions: Iterable[dict[str, Any]], update_steps: int) -> str | None:
    """The compiled function that updates the parameters: the one that takes the most device time.

    On a GPU, only functions with kernels count; a policy may act on the CPU beside it. A window
    without updates has no learner, whatever else runs in it.
    """
    if not update_steps:
        return None
    candidates = [
        item
        for item in functions
        if item["function"] not in _ACTING
        and item["device_seconds"] > 0
        and item.get("kernels") != 0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item["device_seconds"])["function"]


# --- Detectors ----------------------------------------------------------------------------------

# Each one returns the evidence, or None if the pattern is absent. ``subjects`` in the evidence
# names the functions or call sites to look at.
Evidence = dict[str, Any]


def _repeated_param_d2h(report: dict[str, Any]) -> Evidence | None:
    transfers = _measured(report["explicit_transfers"], "needs --trace_transfers")
    updates = _updates(transfers)
    sites = [
        site
        for site in transfers["sites"]
        if site["direction"] == "D2H"
        and site["calls"] / updates >= _EACH_UPDATE
        and site["arrays"] / site["calls"] >= _TREE_ARRAYS
        and site["bytes"] / site["calls"] >= _TREE_BYTES
    ]
    if not sites:
        return None
    return {
        "subjects": [site["site"] for site in sites],
        "calls_per_update": sum(site["calls"] for site in sites) / updates,
        "arrays_per_update": sum(site["arrays"] for site in sites) / updates,
        "bytes_per_update": sum(site["bytes"] for site in sites) / updates,
    }


def _high_d2d_per_update(report: dict[str, Any]) -> Evidence | None:
    profile = _gpu_profile(report)
    updates = _updates(profile)
    learner = _learner(profile)
    if learner.get("d2d_copies") is None:
        raise NotMeasured("needs the trace to tell the learner's D2D copies from a simulator's")
    copies = learner["d2d_copies"] / updates
    if copies < _D2D_PER_UPDATE:
        return None
    return {
        "subjects": [learner["function"]],
        "copies_per_update": copies,
        "bytes_per_update": learner["d2d_bytes"] / updates,
    }


def _multi_dispatch_per_update(report: dict[str, Any]) -> Evidence | None:
    profile = _measured(report["profile"], "needs --profile_steps")
    updates = _updates(profile)
    learner = _learner(profile)
    # A learner that scans several updates in one call leaves only calls for each env step.
    if learner["calls"] / updates < _EACH_UPDATE:
        return None
    others = [
        item for item in _auxiliary(profile, learner) if item["calls"] / updates >= _EACH_UPDATE
    ]
    if not others:
        _require_all_functions(profile)
        return None
    return {
        "subjects": [item["function"] for item in others],
        "learner_function": learner["function"],
        "calls_per_update": sum(item["calls"] for item in (learner, *others)) / updates,
        "host_ms_per_update": sum(item["host_seconds"] for item in others) * 1e3 / updates,
    }


def _auxiliary_host_heavy_fn(report: dict[str, Any]) -> Evidence | None:
    profile = _measured(report["profile"], "needs --profile_steps")
    total_kernels = profile["gpu"]["kernels"] if profile["gpu"] is not None else 0
    heavy = []
    others = _auxiliary(profile, _learner(profile))
    for item in others:
        kernels, calls = item.get("kernels") or 0, item["calls"]
        if item["host_seconds"] >= _HOST_HEAVY * profile["seconds"] or (
            calls
            and kernels / calls >= _KERNELS_PER_CALL
            and kernels >= _KERNEL_SHARE * total_kernels
        ):
            heavy.append(
                {
                    "function": item["function"],
                    "host_share_of_window": item["host_seconds"] / profile["seconds"],
                    "kernels_per_call": kernels / calls if calls and kernels else None,
                    "share_of_kernels": kernels / total_kernels if kernels else None,
                }
            )
    if not heavy:
        _require_all_functions(profile)
        if any(item.get("kernels") is None for item in others):
            raise NotMeasured("needs a GPU trace to count the kernels of each function")
        return None
    return {"subjects": [item["function"] for item in heavy], "functions": heavy}


def _redundant_h2d_observations(report: dict[str, Any]) -> Evidence | None:
    if report["runner"] not in _ON_POLICY:
        return None
    profile, transfers = report["profile"], report["explicit_transfers"]
    if transfers is None and (profile is None or profile["gpu"] is None):
        raise NotMeasured("needs --trace_transfers, or --profile_steps on a GPU")
    sites = [] if transfers is None else transfers["sites"]
    uploads = [site for site in sites if site["direction"] == "H2D"]
    if profile is not None and profile["gpu"] is not None:
        scope, uploaded = profile, profile["gpu"]["copies"]["H2D"]["bytes"]
    else:
        scope, uploaded = transfers, sum(site["bytes"] for site in uploads)
    if not scope["env_steps"]:
        raise NotMeasured("no env step in the measured part")
    per_step = uploaded / scope["env_steps"]
    if per_step < _BYTES_PER_ENV_STEP:
        return None
    largest = max((site["bytes"] for site in uploads), default=0)
    main = [site["site"] for site in uploads if site["bytes"] >= _SECOND_UPLOAD * largest]
    # Reports from before ``env_info`` leave only the call sites to judge by.
    env_info = report.get("env_info")
    expected = None if env_info is None else env_info["observation_bytes"]
    if expected is None and transfers is None:
        raise NotMeasured("needs env_info or --trace_transfers")
    if expected is None:
        if len(main) < 2:
            raise NotMeasured("needs env_info to judge a single upload by its size")
    elif per_step <= _OBSERVATION_RATIO * expected:
        return None
    return {
        "subjects": main,
        "bytes_per_env_step": per_step,
        "observation_bytes": expected,
        "ratio": None if expected is None else per_step / expected,
    }


def _host_bound_low_gpu_duty(report: dict[str, Any]) -> Evidence | None:
    profile = _gpu_profile(report)
    active = profile["gpu"]["active_fraction"]
    blocked = profile["host_reads"]["blocked_seconds"] / profile["seconds"]
    dispatches = profile["dispatches"] / _updates(profile)
    if active >= _LOW_DUTY or (blocked < _BLOCKED and dispatches < _DISPATCHES_PER_UPDATE):
        return None
    return {
        "subjects": [],
        "gpu_active_fraction": active,
        "host_blocked_fraction": blocked,
        "dispatches_per_update": dispatches,
    }


def _matmul_precision_noop(report: dict[str, Any]) -> Evidence | None:
    options = " or ".join(_REDUCED_PRECISION)
    need = f"needs --compute_dtype bfloat16, or --matmul_precision {options}"
    precision = _measured(report.get("matmul_precision"), need)
    if reduced_compute_dtype(report["runner_args"]):
        return _compute_dtype_noop(precision)
    if precision["requested"] not in _REDUCED_PRECISION:
        raise NotMeasured(need)
    products = precision["compiled"]
    if not products:
        raise NotMeasured("found no compiled matrix product")
    forms = [
        (item["lhs_dtype"], item["rhs_dtype"], item["operand_precision"], item["algorithm"])
        for item in products
    ]
    if any(form != _PLAIN_PRODUCT and "unknown" not in form for form in forms):
        return None
    if any("unknown" in form for form in forms):
        raise NotMeasured("cannot read the precision of some compiled matrix products")
    return {
        "subjects": sorted({item["function"] for item in products}),
        "option": "--matmul_precision",
        "requested": precision["requested"],
        "matmuls": sum(item["count"] for item in products),
    }


def _compute_dtype_noop(precision: dict[str, Any]) -> Evidence | None:
    """Only this option changes the dtype of operands, whatever --matmul_precision does beside it.

    It also applies to convolutions, which can be the only hidden layers of a model.
    """
    products, convolutions = precision["compiled"], precision.get("convolutions", [])
    operations = [*products, *convolutions]
    if not operations:
        raise NotMeasured("found no compiled matrix product or convolution")
    dtypes = {item[key] for item in operations for key in ("lhs_dtype", "rhs_dtype")}
    if _BF16 in dtypes:
        return None
    if "unknown" in dtypes:
        raise NotMeasured("cannot read the dtype of some compiled products or convolutions")
    return {
        "subjects": sorted({item["function"] for item in operations}),
        "option": "--compute_dtype",
        "requested": "bfloat16",
        "matmuls": sum(item["count"] for item in products),
        "convolutions": sum(item["count"] for item in convolutions),
    }


def _excessive_warmup_compile(report: dict[str, Any]) -> Evidence | None:
    steady = _measured(report["steady_state"], "needs a steady state; train longer")
    compiles = _warmup_compiles(steady)
    seconds, fraction = compiles["warmup_compile_seconds"], compiles["warmup_compile_fraction"]
    functions = steady["warmup_compiles"]["functions"]
    slow = [item for item in functions if item.get("seconds", 0) > _COMPILE_SECONDS]
    if seconds <= _COMPILE_SECONDS:
        # No single function can take longer than all of them.
        return None
    if not slow and fraction <= _COMPILE_SHARE:
        if any("seconds" not in item for item in functions):
            raise NotMeasured("needs the compile time of each function, which old reports lack")
        return None
    return {
        "subjects": [item["function"] for item in slow],
        "warmup_compile_seconds": seconds,
        "warmup_compile_fraction": fraction,
        "max_compile_seconds": compiles["max_compile_seconds"],
        "cache_hits": steady["warmup_compiles"]["cache_hits"],
    }


# Code, the issue that describes the pattern, what it means, and its detector.
_DETECTORS = (
    (
        "repeated_param_d2h",
        "#167",
        "The host downloads a tree of parameter size for every update. Refresh its copy only when "
        "the parameters that act have changed.",
        _repeated_param_d2h,
    ),
    (
        "high_d2d_per_update",
        "#167",
        "The compiled update copies many arrays on the device, as when it returns a second copy of "
        "the parameters or cannot reuse its input buffers.",
        _high_d2d_per_update,
    ),
    (
        "multi_dispatch_per_update",
        "#168",
        "Each update takes several calls of compiled functions. Fuse the preparation and the "
        "statistics into the update.",
        _multi_dispatch_per_update,
    ),
    (
        "auxiliary_host_heavy_fn",
        "#168",
        "A compiled function beside the update holds the host up or launches a large part of all "
        "kernels, such as a scan padded far beyond its rows.",
        _auxiliary_host_heavy_fn,
    ),
    (
        "redundant_h2d_observations",
        "#169",
        "The rollout uploads more than its observations. Keep what acting has uploaded on the "
        "device for the update.",
        _redundant_h2d_observations,
    ),
    (
        "host_bound_low_gpu_duty",
        "#167, #169",
        "The GPU is mostly idle while the host reads arrays or dispatches small calls.",
        _host_bound_low_gpu_duty,
    ),
    (
        "matmul_precision_noop",
        "#170",
        "The requested precision has not reached any compiled product. --matmul_precision "
        "leaves float32 operands as they are; --compute_dtype bfloat16 sets the dtype of the hidden "
        "layers, unless the backend computes them in float32, as CPUs may.",
        _matmul_precision_noop,
    ),
    (
        "excessive_warmup_compile",
        "#171",
        "Compiling takes most of the warmup, or very long for one function. Look for programs that "
        "are far larger than their algorithm, such as nested scans that both unroll.",
        _excessive_warmup_compile,
    ),
)
CODES = tuple(code for code, *_ in _DETECTORS)


def diagnose(report: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The findings, and why the other detectors that found nothing could not look."""
    findings, not_checked = [], {}
    for code, issue, message, detect in _DETECTORS:
        try:
            evidence = detect(report)
        except NotMeasured as reason:
            not_checked[code] = str(reason)
            continue
        if evidence is not None:
            subjects = evidence.pop("subjects")
            findings.append(
                {
                    "code": code,
                    "issue": issue,
                    "message": message,
                    "subjects": subjects,
                    "evidence": evidence,
                }
            )
    return findings, not_checked


def _measured(part: dict[str, Any] | None, need: str) -> dict[str, Any]:
    if part is None:
        raise NotMeasured(need)
    return part


def _gpu_profile(report: dict[str, Any]) -> dict[str, Any]:
    profile = _measured(report["profile"], "needs --profile_steps")
    _measured(profile["gpu"], "needs a GPU")
    return profile


def _updates(scope: dict[str, Any]) -> int:
    if not scope["update_steps"]:
        raise NotMeasured("no update in the measured part")
    return scope["update_steps"]


def _functions(profile: dict[str, Any]) -> list[dict[str, Any]]:
    return profile.get("functions", profile["top_functions"])


def _require_all_functions(profile: dict[str, Any]) -> None:
    """Absence can only be told from the whole table."""
    if "functions" not in profile and len(profile["top_functions"]) >= _OLD_TOP_FUNCTIONS:
        raise NotMeasured("needs all compiled functions, but the report has only the top ones")


def _learner(profile: dict[str, Any]) -> dict[str, Any]:
    name = learner_function(_functions(profile), _updates(profile))
    if name is None:
        raise NotMeasured("found no compiled update in the profile")
    [learner] = [item for item in _functions(profile) if item["function"] == name]
    return learner


def _auxiliary(profile: dict[str, Any], learner: dict[str, Any]) -> list[dict[str, Any]]:
    """The compiled functions that neither update the parameters nor choose actions."""
    return [
        item
        for item in _functions(profile)
        if item["function"] not in _ACTING and item["function"] != learner["function"]
    ]


# --- Printed findings ---------------------------------------------------------------------------


def print_diagnostics(report: dict[str, Any]) -> None:
    findings, not_checked = report["diagnostics"], report["diagnostics_not_checked"]
    print(f"\nDiagnostics: {len(findings) or 'no'} finding{'' if len(findings) == 1 else 's'}")
    for finding in findings:
        print(f"  {finding['code']} ({finding['issue']})")
        print(f"    {finding['message']}")
        if finding["subjects"]:
            print(f"    at: {', '.join(finding['subjects'])}")
        for key, value in finding["evidence"].items():
            if isinstance(value, float):
                print(f"    {key}: {value:.4g}")
            elif isinstance(value, (int, str)):
                print(f"    {key}: {value}")
    for reason in dict.fromkeys(not_checked.values()):
        codes = ", ".join(code for code, other in not_checked.items() if other == reason)
        print(f"  not checked: {codes} ({reason})")


def print_timeline(timeline: dict[str, Any], updates: int) -> None:
    learner = timeline["learner_function"]
    print("  GPU timeline (overlapping kernels of a row count once)")
    if learner is not None:
        each = f" ({timeline['learner_hlo_ms'] / updates:.3f}/update)" if updates else ""
        share = timeline["gemm_share_of_learner"]
        print(f"    {timeline['learner_hlo_ms']:9.2f} ms{each}  learner {learner}")
        print(f"    {timeline['gemm_ms']:9.2f} ms  matrix products in it, {share:.1%}")
        print(f"    {timeline['exposed_learner_ms']:9.2f} ms  learner alone")
        print(f"    {timeline['overlap_ms']:9.2f} ms  learner beside kernels outside JAX")
    print(f"    {timeline['non_hlo_ms']:9.2f} ms  kernels outside JAX, such as a simulator")
    print(f"    {timeline['other_hlo_ms']:9.2f} ms  other compiled functions")
