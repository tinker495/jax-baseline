---
name: perf-audit
description: Measure the training performance of any runner from outside, without changing training code. Reports steady-state throughput and peak device memory, fails on implicit transfers and late compiles, lists the call sites of explicit transfers, summarizes a profiled window (H2D/D2H/D2D copies, GPU duty cycle and timeline, kernels, dispatches, host reads), detects known bottlenecks, checks the precision of compiled matrix products, and writes a JSON report that can be diagnosed again or compared offline. Use when checking a hot-path change against AGENTS.md, comparing throughput before and after a change, hunting late recompiles, or finding where a training loop transfers data or what it waits for.
---

# Performance audit

`scripts/perf_audit.py` runs a CLI runner (`qnet`, `dpg`, `pg`, `impala`, `apex_qnet`, `apex_dpg`) with its usual options and measures it through hooks that it installs at run time. The runners themselves have only functional options (`--logger none`, `--eval_num 0`, `--skip_test`); every audit option belongs to this script.

**Never add measurement code to `src/jaxbl/` or to a training loop.** If the audit lacks something, extend the script. Never commit traces, logs, or reports either; the default output directory `runs/` is ignored by Git.

## Run

From the repository root. Options that the audit does not know go to the runner.

Throughput, implicit transfers, and compiles:

```bash
uv run python .agents/skills/perf-audit/scripts/perf_audit.py dpg --algo SAC --env Pendulum-v1 --steps 5000 --learning_starts 1000 --log_interval 500 --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles
```

The same run with a profiled window, the call sites of its transfers, and a JSON report:

```bash
uv run python .agents/skills/perf-audit/scripts/perf_audit.py dpg --algo SAC --env Pendulum-v1 --steps 5000 --learning_starts 1000 --log_interval 500 --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles --trace_transfers --profile_steps 4000:4100 --json runs/perf_audit/sac.json
```

A runner with an actor thread, which has no evaluation or test to turn off:

```bash
uv run python .agents/skills/perf-audit/scripts/perf_audit.py impala --algo PPO --env CartPole-v1 --worker 2 --batch 32 --sample_size 8 --steps 200 --logger none --strict_transfers --strict_compiles --profile_steps 100:120
```

| Option                      | Effect                                                                                                                                                                                                                                     |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--strict_transfers`        | Fails on an implicit transfer inside `agent.learn`, with a traceback to it.                                                                                                                                                                |
| `--strict_compiles`         | Exits with 1 if anything is compiled after warmup, or if the run ends before warmup does. Names the functions, and JAX logs why each one missed its cache.                                                                                 |
| `--trace_transfers`         | Lists every line that calls `jax.device_put` or `jax.device_get`. Its scope is the profiled window, else the steady state, else the whole loop.                                                                                            |
| `--check_precision`         | After training, lists the operand types and precision of the compiled matrix products, and the operand types of the convolutions. Always on with the runner's `--matmul_precision` and `--compute_dtype bfloat16`.                         |
| `--profile_steps START:END` | Traces this part of the loop, counted like `--steps`: env steps for `qnet`, `dpg`, and `pg`, learner iterations for `impala` and `apex_*`. Compiled EnvPool rollouts run at once, so the window then covers every rollout that it touches. |
| `--profile_dir DIR`         | Where the `.xplane.pb` trace goes (default `runs/perf_audit`). XProf can open the directory.                                                                                                                                               |
| `--json PATH`               | Also writes the report as JSON.                                                                                                                                                                                                            |

## Get numbers you can compare

- **Keep the run long enough.** The steady state starts after the first whole log interval with updates and ends with the training loop. `--log_interval` sets the interval for `qnet`, `dpg`, and `pg`; it is 200 learner iterations for `apex_*` and 10 for `impala`.
- **Turn off what you do not measure** with `--logger none --eval_num 0 --skip_test`. Periodic evaluations count as training time.
- **Run each setup twice and use the second run.** Peak memory includes the scratch buffers of XLA's GPU compiler. The second run loads the programs from the persistent compilation cache instead of compiling them, and the warmup line says how many. JAX caches only programs that took at least a second to compile.
- **Compare under identical conditions**: same device, options, and seed, and nothing else on the device.
- **Do not read throughput from the profiled window.** Tracing slows it down, so the steady state excludes it. `--trace_transfers` slows down every transfer call, so leave it out when you compare throughput.
- **Use the target accelerator for transfers.** The CPU backend reports dispatches, host reads, and compiles, but has no transfers, kernels, or duty cycle, and `--strict_transfers` misses implicit reads there.

## Read the results

| Metric                      | Meaning                                                                                                        | What to look for                                                                                                                                     |
| --------------------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `steady state`              | Env steps and updates per second between two device synchronizations                                           | The number to compare before and after a change                                                                                                      |
| `compiled after warmup`     | Functions whose cache missed late, with their first occurrence                                                 | A shape, static argument, weak type, or device placement that changes between calls                                                                  |
| `H2D`, `D2H`, `D2D copies`  | Actual copies on the GPU, explicit and implicit, with bytes and time                                           | One bundled H2D per batch or observation, and D2H only for actions, priorities, and logs. Copies per step should not grow with the number of arrays. |
| `GPU active`                | Share of the window with at least one running kernel; overlapping streams count once                           | A low share means that the GPU waits for the host                                                                                                    |
| `GPU timeline`              | GPU time of the update, of the matrix products in it, and of kernels outside JAX, such as those of a simulator | What a faster update can gain: at most `learner alone`, since the rest runs beside the simulator                                                     |
| `GPU kernels`, `dispatches` | Kernel launches, and executions of compiled functions                                                          | About one dispatch per computation stage. Small functions such as `add` in the list below are eager operations.                                      |
| `host reads`                | JAX arrays that the host reads, and the time it is blocked in them                                             | Reads that are not at the environment, replay, or logging boundary                                                                                   |
| `top compiled functions`    | Device time of the functions that lead in it, their calls, and the host time in the calls                      | Where the time goes                                                                                                                                  |
| `top host operations`       | Inclusive time of JAX's own operations on the threads that call it                                             | Transfer and argument handling that rivals the device time                                                                                           |

An event counts if it starts inside the window; its time counts as far as it overlaps the window. Env steps are real transitions, without the rows that only reset an environment. XLA turns command buffers off while profiling, so kernels are counted one by one.

### Explicit transfers

The table of `--trace_transfers` has one row for each line of this repository and direction:

- **Directions:** `H2D` and `D2H` go to and from JAX's default backend, `D2D` stays on it, and `host` moves between NumPy and the CPU backend beside an accelerator. On the CPU backend, `H2D` and `D2H` show what the run would transfer on an accelerator.
- **Calls and arrays:** a call that takes a pytree is one call, but makes a copy for each array. Arrays that already are on their target do not count.
- **Not listed:** implicit transfers, which `--strict_transfers` finds, and copies inside compiled functions, which only the profile shows. If the profile has more copies than the table has arrays, look there.

### Diagnostics

The report ends with the known problems that its numbers show. They are computed from the finished report, so they cost the training loop nothing. A finding is a hint where to look: it never adds to `failures` or changes the exit code. The thresholds are at the top of `scripts/audit_diagnostics.py`.

| Code                         | Pattern                                                                     | Found when                                                                                                                                                                                                                                                                       | Needs                                              |
| ---------------------------- | --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `repeated_param_d2h`         | The host downloads the parameters for every update (#167)                   | A call site makes at least 0.75 D2H calls per update, each with at least 4 arrays and 64 KiB                                                                                                                                                                                     | `--trace_transfers`                                |
| `high_d2d_per_update`        | The update returns copies of what it already holds (#167)                   | The learner makes at least 16 D2D copies per update; those of a simulator do not count                                                                                                                                                                                           | `--profile_steps`, GPU                             |
| `multi_dispatch_per_update`  | Preparation or statistics run in calls of their own (#168)                  | The learner and another function that does not act are each called at least 0.75 times per update                                                                                                                                                                                | `--profile_steps`                                  |
| `auxiliary_host_heavy_fn`    | A side function holds the host up or is padded far beyond its rows (#168)   | It takes 10% of the window on the host, or launches at least 100 kernels per call and 25% of all kernels                                                                                                                                                                         | `--profile_steps`                                  |
| `redundant_h2d_observations` | A rollout is uploaded more than once (#169)                                 | `pg` and `impala` only: at least 1 KiB per env step, and more than 1.5 times the raw observation                                                                                                                                                                                 | `--profile_steps` on a GPU, or `--trace_transfers` |
| `host_bound_low_gpu_duty`    | The GPU waits for the host (#167, #169)                                     | GPU active below 35%, with the host blocked in reads for 5% of the window or at least 2 dispatches per update                                                                                                                                                                    | `--profile_steps`, GPU                             |
| `matmul_precision_noop`      | `--matmul_precision` or `--compute_dtype` has no effect (#170)              | `--compute_dtype bfloat16` was requested, but no compiled product or convolution has a `bf16` operand. Without it: `--matmul_precision` `bfloat16` or `tensorfloat32` was requested, but every product has two `f32` operands at the default precision and no explicit algorithm | `--compute_dtype` or `--matmul_precision`          |
| `excessive_warmup_compile`   | Compiling dominates the start, as with nested scans that both unroll (#171) | Compiling takes more than 10 s and 75% of the warmup, or more than 10 s for one function, all its variants together                                                                                                                                                              | A steady state                                     |

- **`not checked` is not `clean`.** A detector that finds nothing, but lacks a part of its input, is listed with what it needs. Older reports lack the compile time and the kernels of each function. If a trace is at hand, `compare_audits.py` takes the kernels from it.
- **The learner** is the compiled function with the most device time that does not choose actions; a window without updates has none. The timeline names it; if it is not the update, do not trust the detectors that use it.
- **Off-policy runs with a host replay** upload every sampled batch. That is expected, so `redundant_h2d_observations` skips them.
- **`excessive_warmup_compile` needs a cold cache.** Programs that the persistent compilation cache holds take almost no time, so a cached run looks clean, and `cache_hits` tells. Judge a fix by two cold runs.
- **A new anti-pattern** gets a detector in `audit_diagnostics.py`, a row here, and a test with a positive and a negative case in `tests/test_perf_audit_diagnostics.py`.

### JSON report

`--json` writes the printed numbers with full precision, times in seconds and sizes in bytes. Only names that end in `_ms` are in milliseconds. A part that was not measured is `null`, and so is a rate per update without updates.

| Key                                                                                                                 | Content                                                                                                                                                                                                                                                                                                                                 |
| ------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`                                                                                                    | Raised when a key changes its meaning or disappears                                                                                                                                                                                                                                                                                     |
| `runner`, `runner_args`, `strict_transfers`, `strict_compiles`                                                      | What ran                                                                                                                                                                                                                                                                                                                                |
| `environment`                                                                                                       | Backend, device, and the versions of JAX, jaxlib, and Python                                                                                                                                                                                                                                                                            |
| `failures`                                                                                                          | Why the audit exits with 1; empty if it passes                                                                                                                                                                                                                                                                                          |
| `loop_seconds`, `steady_state`, `memory`                                                                            | Warmup and steady-state time, throughput, compiles, and peak device memory                                                                                                                                                                                                                                                              |
| `steady_state.warmup_compile_seconds`, `.warmup_compile_fraction`, `.max_compile_seconds`, `.top_compile_functions` | Compile time during the warmup, its share, and the functions that take longest, with tracing and lowering                                                                                                                                                                                                                               |
| `env_info`                                                                                                          | `observation_space`, the shapes for one env, and `observation_bytes`, with images as uint8 and the rest as float32                                                                                                                                                                                                                      |
| `profile`                                                                                                           | Copies per direction, GPU duty cycle, kernels, dispatches, host reads, top functions and host operations, and the trace path                                                                                                                                                                                                            |
| `profile.per_env_step`, `profile.per_update`                                                                        | Copies and bytes per direction, kernels, dispatches, host reads, and blocked host time, as rates                                                                                                                                                                                                                                        |
| `profile.gpu.timeline`                                                                                              | `learner_function`, `learner_hlo_ms`, `other_hlo_ms`, `non_hlo_ms`, `overlap_ms` (learner beside non-HLO kernels), `exposed_learner_ms` (the rest of the learner), `gemm_ms`, and `gemm_share_of_learner`, for the whole window                                                                                                         |
| `profile.functions`                                                                                                 | Every compiled function with its device time, calls, host time, and, on a GPU, `kernels`, `d2d_copies`, and `d2d_bytes`. `profile.top_functions` is the start of this list.                                                                                                                                                             |
| `explicit_transfers`                                                                                                | The scope with its env steps and updates, and the call sites, with rates for each site and direction                                                                                                                                                                                                                                    |
| `matmul_precision`                                                                                                  | The requested `--matmul_precision` (`--compute_dtype` is in `runner_args`), and the compiled matrix products (XLA dots, cuBLAS, and cuBLASLt) by `function`, `lhs_dtype`, `rhs_dtype`, `operand_precision`, and explicit `algorithm`, and the `convolutions` by `function` and operand dtypes; `unknown` is what the parser cannot read |
| `diagnostics`                                                                                                       | Findings with `code`, `issue`, `message`, `subjects` (functions or call sites), and `evidence`                                                                                                                                                                                                                                          |
| `diagnostics_not_checked`                                                                                           | What each detector without a verdict needs                                                                                                                                                                                                                                                                                              |

A run that raises, such as on an implicit transfer, writes no report.

## Diagnose and compare saved reports

`scripts/compare_audits.py` reads JSON reports, needs no accelerator, and runs nothing. It completes a report from before the diagnostics from its `.xplane.pb` trace, if that is still where the report says; relative paths start at the working directory. A trace that it cannot read costs a warning, and the report is diagnosed without it.

```bash
uv run python .agents/skills/perf-audit/scripts/compare_audits.py diagnose runs/perf_audit/sac.json
uv run python .agents/skills/perf-audit/scripts/compare_audits.py diff runs/perf_audit/before.json runs/perf_audit/after.json --markdown
```

- `diagnose` prints the GPU timeline and the findings; `--json` prints the findings for other tools.
- `diff` shows the change of throughput, memory, transfers, GPU timeline, and dispatches, and which findings are resolved, regressed, or still present. `--markdown` prints it for a pull request.
- Rows that start with `explicit` count the arrays of `--trace_transfers`, also without a profile; the other transfer rows count the copies that the GPU made.
- A finding that the other report could not check is listed as not comparable, not as resolved. Options and environments that differ are listed too.

For throughput, compare two clean runs. For transfers and findings, compare two profiled ones.

## Check the hot-path rules of AGENTS.md

1. `--strict_transfers` passes on the target accelerator: no implicit transfer.
1. `--strict_compiles` passes. A scheduled parameter reset (`--scaled_by_reset`, BBF) and a change of BBF's return horizon compile a new variant; that is expected, so read the list instead of failing the run.
1. A profiled window past warmup shows no eager operations among the compiled functions, and each remaining copy has a reason. `--trace_transfers` gives its place and count.
1. The diagnostics report nothing new. `compare_audits.py diff` shows what the change resolved and what it brought back.
1. Throughput did not drop. Fewer copies or dispatches alone do not prove an improvement.

Report the command, device, window, and both sets of numbers in the pull request, not the files.

## Limits

The parser relies on the profiler API and the event names of the JAX version in `uv.lock`. After a JAX upgrade, check that a profiled run still reports dispatches and, on a GPU, copies and kernels, and that `--check_precision` still lists matrix products.
