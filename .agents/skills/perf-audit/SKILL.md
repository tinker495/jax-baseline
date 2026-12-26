---
name: perf-audit
description: Measure the training performance of any runner from outside, without changing training code. Reports steady-state throughput and peak device memory, fails on implicit transfers and late compiles, lists the call sites of explicit transfers, summarizes a profiled window (H2D/D2H/D2D copies, GPU duty cycle, kernels, dispatches, host reads), and writes a JSON report. Use when checking a hot-path change against AGENTS.md, comparing throughput before and after a change, hunting late recompiles, or finding where a training loop transfers data or what it waits for.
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

| Option                      | Effect                                                                                                                                                     |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--strict_transfers`        | Fails on an implicit transfer inside `agent.learn`, with a traceback to it.                                                                                |
| `--strict_compiles`         | Exits with 1 if anything is compiled after warmup, or if the run ends before warmup does. Names the functions, and JAX logs why each one missed its cache. |
| `--trace_transfers`         | Lists every line that calls `jax.device_put` or `jax.device_get`. Its scope is the profiled window, else the steady state, else the whole loop.            |
| `--profile_steps START:END` | Traces this part of the loop, counted like `--steps`: env steps for `qnet`, `dpg`, and `pg`, learner iterations for `impala` and `apex_*`.                 |
| `--profile_dir DIR`         | Where the `.xplane.pb` trace goes (default `runs/perf_audit`). XProf can open the directory.                                                               |
| `--json PATH`               | Also writes the report as JSON.                                                                                                                            |

## Get numbers you can compare

- **Keep the run long enough.** The steady state starts after the first whole log interval with updates and ends with the training loop. `--log_interval` sets the interval for `qnet`, `dpg`, and `pg`; it is 200 learner iterations for `apex_*` and 10 for `impala`.
- **Turn off what you do not measure** with `--logger none --eval_num 0 --skip_test`. Periodic evaluations count as training time.
- **Run each setup twice and use the second run.** Peak memory includes the scratch buffers of XLA's GPU compiler. The second run loads the programs from the persistent compilation cache instead of compiling them, and the warmup line says how many. JAX caches only programs that took at least a second to compile.
- **Compare under identical conditions**: same device, options, and seed, and nothing else on the device.
- **Do not read throughput from the profiled window.** Tracing slows it down, so the steady state excludes it. `--trace_transfers` slows down every transfer call, so leave it out when you compare throughput.
- **Use the target accelerator for transfers.** The CPU backend reports dispatches, host reads, and compiles, but has no transfers, kernels, or duty cycle, and `--strict_transfers` misses implicit reads there.

## Read the results

| Metric                      | Meaning                                                                              | What to look for                                                                                                                                     |
| --------------------------- | ------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `steady state`              | Env steps and updates per second between two device synchronizations                 | The number to compare before and after a change                                                                                                      |
| `compiled after warmup`     | Functions whose cache missed late, with their first occurrence                       | A shape, static argument, weak type, or device placement that changes between calls                                                                  |
| `H2D`, `D2H`, `D2D copies`  | Actual copies on the GPU, explicit and implicit, with bytes and time                 | One bundled H2D per batch or observation, and D2H only for actions, priorities, and logs. Copies per step should not grow with the number of arrays. |
| `GPU active`                | Share of the window with at least one running kernel; overlapping streams count once | A low share means that the GPU waits for the host                                                                                                    |
| `GPU kernels`, `dispatches` | Kernel launches, and executions of compiled functions                                | About one dispatch per computation stage. Small functions such as `add` in the list below are eager operations.                                      |
| `host reads`                | JAX arrays that the host reads, and the time it is blocked in them                   | Reads that are not at the environment, replay, or logging boundary                                                                                   |
| `top compiled functions`    | Device time of each function, its calls, and the host time spent in the calls        | Where the device time goes                                                                                                                           |
| `top host operations`       | Inclusive time of JAX's own operations on the threads that call it                   | Transfer and argument handling that rivals the device time                                                                                           |

An event counts if it starts inside the window; its time counts as far as it overlaps the window. Env steps are real transitions, without the rows that only reset an environment. XLA turns command buffers off while profiling, so kernels are counted one by one.

### Explicit transfers

The table of `--trace_transfers` has one row for each line of this repository and direction:

- **Directions:** `H2D` and `D2H` go to and from JAX's default backend, `D2D` stays on it, and `host` moves between NumPy and the CPU backend beside an accelerator. On the CPU backend, `H2D` and `D2H` show what the run would transfer on an accelerator.
- **Calls and arrays:** a call that takes a pytree is one call, but makes a copy for each array. Arrays that already are on their target do not count.
- **Not listed:** implicit transfers, which `--strict_transfers` finds, and copies inside compiled functions, which only the profile shows. If the profile has more copies than the table has arrays, look there.

### JSON report

`--json` writes the printed numbers with full precision, times in seconds and sizes in bytes. A part that was not measured is `null`.

| Key                                                            | Content                                                                                                                      |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`                                               | Raised when a key changes its meaning or disappears                                                                          |
| `runner`, `runner_args`, `strict_transfers`, `strict_compiles` | What ran                                                                                                                     |
| `environment`                                                  | Backend, device, and the versions of JAX, jaxlib, and Python                                                                 |
| `failures`                                                     | Why the audit exits with 1; empty if it passes                                                                               |
| `loop_seconds`, `steady_state`, `memory`                       | Warmup and steady-state time, throughput, compiles, and peak device memory                                                   |
| `profile`                                                      | Copies per direction, GPU duty cycle, kernels, dispatches, host reads, top functions and host operations, and the trace path |
| `explicit_transfers`                                           | The scope with its env steps and updates, and the call sites                                                                 |

A run that raises, such as on an implicit transfer, writes no report.

## Check the hot-path rules of AGENTS.md

1. `--strict_transfers` passes on the target accelerator: no implicit transfer.
1. `--strict_compiles` passes. SPR and BBF compile a new variant at a scheduled reset or horizon change; that is expected, so read the list instead of failing the run. Checkpointed training (`--use_checkpointing`, TD7) can compile when the length of its training pulse changes.
1. A profiled window past warmup shows no eager operations among the compiled functions, and each remaining copy has a reason. `--trace_transfers` gives its place and count.
1. Throughput did not drop. Fewer copies or dispatches alone do not prove an improvement.

Report the command, device, window, and both sets of numbers in the pull request, not the files.

## Limits

The parser relies on the profiler API and the event names of the JAX version in `uv.lock`. After a JAX upgrade, check that a profiled run still reports dispatches and, on a GPU, copies and kernels.
