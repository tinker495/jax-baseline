"""Diagnose a saved performance audit, or compare two of them, without running anything.

    uv run python .agents/skills/perf-audit/scripts/compare_audits.py diagnose profile.json
    uv run python .agents/skills/perf-audit/scripts/compare_audits.py diff before.json after.json

Both read the reports of ``perf_audit.py --json``. A report from before the diagnostics lacks some
of their input; it is read again from its ``.xplane.pb`` trace if that still exists.
"""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from audit_diagnostics import (
    JSON_SCHEMA_VERSION,
    annotate,
    print_diagnostics,
    print_timeline,
)
from audit_trace import compiled_matmuls, summarize, traced_modules
from jax.profiler import ProfileData


def load(path: Path) -> dict[str, Any]:
    """Read a report, complete it from its trace where it can be, and diagnose it again."""
    report = json.loads(path.read_text())
    if report.get("schema_version") != JSON_SCHEMA_VERSION:
        raise ValueError(
            f"{path} is not a report of perf_audit.py with schema {JSON_SCHEMA_VERSION}"
        )
    profile = report["profile"]
    trace = None if profile is None else Path(profile["trace"])
    if trace is not None and trace.is_file():
        if "functions" not in profile:
            summary = _recover(
                "profile",
                trace,
                lambda: summarize(ProfileData.from_file(str(trace))).report(
                    profile["update_steps"]
                ),
            )
            profile.update(summary or {})
        requested = _options(report["runner_args"]).get("--matmul_precision")
        if report.get("matmul_precision") is None and requested is not None:
            products = _recover(
                "matrix products", trace, lambda: compiled_matmuls(traced_modules(trace))
            )
            if products is not None:
                report["matmul_precision"] = {"requested": requested, "compiled": products}
    annotate(report)
    return report


def _recover(what: str, trace: Path, read: Callable[[], Any]) -> Any:
    """What ``read`` finds in a trace, or None with a warning: the saved numbers still count."""
    try:
        return read()
    # What the file system, jaxlib and the parser raise on a file that is damaged or cut off.
    except (OSError, RuntimeError, ValueError, LookupError) as error:
        print(f"warning: cannot read the {what} from {trace}: {error}", file=sys.stderr)
        return None


def _options(runner_args: list[str]) -> dict[str, str]:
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


# --- diff ---------------------------------------------------------------------------------------

# Label, unit scale and path in the report. Rates make windows of different lengths comparable.
_METRICS = (
    ("env steps/s", 1, ("steady_state", "env_steps_per_second")),
    ("updates/s", 1, ("steady_state", "updates_per_second")),
    ("warmup compile, s", 1, ("steady_state", "warmup_compile_seconds")),
    ("warmup compile, % of warmup", 0.01, ("steady_state", "warmup_compile_fraction")),
    ("slowest function to compile, s", 1, ("steady_state", "max_compile_seconds")),
    ("peak memory, MiB", 2**20, ("memory", "peak_bytes")),
    ("GPU active, %", 0.01, ("profile", "gpu", "active_fraction")),
    *(
        (f"{kind} {what}/{unit}", scale, ("profile", rate, f"{kind.lower()}_{key}"))
        for kind in ("H2D", "D2H", "D2D")
        for what, scale, key in (("copies", 1, "copies"), ("KiB", 2**10, "bytes"))
        for unit, rate in (("env step", "per_env_step"), ("update", "per_update"))
    ),
    # Arrays that calls of device_put and device_get move, not copies that a GPU made.
    *(
        (
            f"explicit {kind} {what}/{unit}",
            scale,
            ("explicit_transfers", rate, f"{kind.lower()}_{key}"),
        )
        for kind in ("H2D", "D2H", "D2D")
        for what, scale, key in (("arrays", 1, "arrays"), ("KiB", 2**10, "bytes"))
        for unit, rate in (("env step", "per_env_step"), ("update", "per_update"))
    ),
    ("kernels/update", 1, ("profile", "per_update", "kernels")),
    ("dispatches/update", 1, ("profile", "per_update", "dispatches")),
    ("host reads/update", 1, ("profile", "per_update", "host_reads")),
    ("host blocked ms/update", 1, ("profile", "per_update", "host_blocked_ms")),
)
_TIMELINE = (
    ("learner ms/update", "learner_hlo_ms"),
    ("learner alone ms/update", "exposed_learner_ms"),
    ("learner beside others ms/update", "overlap_ms"),
    ("matrix products ms/update", "gemm_ms"),
    ("kernels outside JAX ms/update", "non_hlo_ms"),
)


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare two loaded reports.

    A finding counts as resolved only if the other report could look for it.
    """
    metrics = []
    for label, scale, path in _METRICS:
        old, new = (_value(report, path) for report in (before, after))
        metrics.append((label, None if old is None else old / scale, _scaled(new, scale)))
    for label, key in _TIMELINE:
        metrics.append((label, *(_timeline_per_update(report, key) for report in (before, after))))
    metrics.append(
        (
            "matrix products, % of learner",
            *(
                _scaled(
                    _value(report, ("profile", "gpu", "timeline", "gemm_share_of_learner")), 0.01
                )
                for report in (before, after)
            ),
        )
    )
    found_before, found_after = (
        {item["code"]: item for item in report["diagnostics"]} for report in (before, after)
    )
    not_before, not_after = (report["diagnostics_not_checked"] for report in (before, after))
    return {
        "conditions": _differing_conditions(before, after),
        "metrics": [
            {"metric": label, "before": old, "after": new, "change": _change(old, new)}
            for label, old, new in metrics
            if old is not None or new is not None
        ],
        "resolved": [code for code in found_before if code not in found_after | not_after],
        "regressed": [code for code in found_after if code not in found_before | not_before],
        "persisting": [code for code in found_before if code in found_after],
        # Found in one report, but the other lacks the measurement to tell.
        "unknown": [
            code
            for code in found_before | found_after
            if (code in found_before and code in not_after)
            or (code in found_after and code in not_before)
        ],
    }


def _value(report: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = report
    for key in path:
        if value is None:
            return None
        value = value.get(key)
    return value


def _scaled(value: float | None, scale: float) -> float | None:
    return None if value is None else value / scale


def _timeline_per_update(report: dict[str, Any], key: str) -> float | None:
    value = _value(report, ("profile", "gpu", "timeline", key))
    updates = _value(report, ("profile", "update_steps"))
    return value / updates if value is not None and updates else None


def _change(old: float | None, new: float | None) -> float | None:
    return new / old - 1 if old and new is not None else None


def _differing_conditions(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """What else changed between the runs, so that a difference may not come from the code."""
    pairs = [
        (key, before[key], after[key]) for key in ("runner", "strict_transfers", "strict_compiles")
    ]
    options = [_options(report["runner_args"]) for report in (before, after)]
    pairs += [(key, *(each.get(key) for each in options)) for key in options[0] | options[1]]
    pairs += [
        (f"environment.{key}", before["environment"].get(key), after["environment"].get(key))
        for key in before["environment"] | after["environment"]
    ]
    # Tracing transfers slows down every call.
    pairs.append(
        ("trace_transfers", *(r["explicit_transfers"] is not None for r in (before, after)))
    )
    scopes = [_value(report, ("explicit_transfers", "scope")) for report in (before, after)]
    if None not in scopes:
        pairs.append(("explicit_transfers.scope", *scopes))
    return [f"{key}: {old} -> {new}" for key, old, new in pairs if old != new]


def print_diff(diff: dict[str, Any], markdown: bool) -> None:
    rows = [("Metric", "Before", "After", "Change")]
    for item in diff["metrics"]:
        change = item["change"]
        rows.append(
            (
                item["metric"],
                _number(item["before"]),
                _number(item["after"]),
                "-" if change is None else f"{change:+.1%}",
            )
        )
    if markdown:
        rows.insert(1, ("---", "---:", "---:", "---:"))
        for row in rows:
            print(f"| {' | '.join(row)} |")
    else:
        widths = [max(len(row[column]) for row in rows) for column in range(4)]
        for name, *numbers in rows:
            cells = (f"{text:>{width}}" for text, width in zip(numbers, widths[1:], strict=True))
            print(f"{name:<{widths[0]}}  {'  '.join(cells)}")
    print()
    code_format = "`{}`" if markdown else "{}"
    for title, key in (
        ("Resolved", "resolved"),
        ("Regressed", "regressed"),
        ("Still present", "persisting"),
        ("Not comparable, one report lacks the measurement", "unknown"),
    ):
        codes = ", ".join(code_format.format(code) for code in diff[key]) or "none"
        print(f"{'- ' if markdown else ''}{title}: {codes}")
    for condition in diff["conditions"]:
        print(f"{'- ' if markdown else ''}Different conditions: {condition}")


def _number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.1f}" if abs(value) >= 100 else f"{value:.3f}"


# --- Command line -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(prog="compare_audits.py", description=__doc__.partition("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("diagnose", help="print the findings of one report")
    single.add_argument("report", type=Path)
    single.add_argument("--json", action="store_true", help="print them as JSON")
    pair = commands.add_parser("diff", help="compare throughput, transfers and findings")
    pair.add_argument("before", type=Path)
    pair.add_argument("after", type=Path)
    pair.add_argument("--markdown", action="store_true", help="print a table for a pull request")
    args = parser.parse_args(argv)

    if args.command == "diff":
        print_diff(compare(load(args.before), load(args.after)), args.markdown)
        return 0
    report = load(args.report)
    if args.json:
        keys = ("diagnostics", "diagnostics_not_checked")
        json.dump({key: report[key] for key in keys}, sys.stdout, indent=2)
        print()
        return 0
    print(f"{args.report}: {report['runner']} {' '.join(report['runner_args'])}")
    timeline = _value(report, ("profile", "gpu", "timeline"))
    if timeline is not None:
        print_timeline(timeline, report["profile"]["update_steps"])
    print_diagnostics(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
