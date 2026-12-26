---
name: perf-audit
description: Measure the training performance of any runner from outside, without changing training code. Reports steady-state throughput, peak device memory, and compiles after warmup, and summarizes a profiled window (H2D/D2H/D2D transfers, GPU duty cycle, kernels, dispatches, host reads). Use when checking a hot-path change against AGENTS.md, comparing throughput before and after a change, hunting late recompiles, or finding what a training loop waits for.
---

# Performance audit

`scripts/perf_audit.py` runs a CLI runner (`qnet`, `dpg`, `pg`, `impala`, `apex_qnet`, `apex_dpg`) with its usual options and measures it through hooks that it installs at run time.

**Never add measurement code to `src/jaxbl/` or to a training loop.** If the audit lacks something, extend the script. Never commit traces, logs, or reports either; the default output directory `runs/` is ignored by Git.

## Run

From the repository root. Options that the audit does not know go to the runner.

Throughput and compiles:

```bash
uv run python .agents/skills/perf-audit/scripts/perf_audit.py dpg --algo SAC --env Pendulum-v1 --steps 5000 --learning_starts 1000 --log_interval 500 --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles
```

The same run with a profiled window:

```bash
uv run python .agents/skills/perf-audit/scripts/perf_audit.py dpg --algo SAC --env Pendulum-v1 --steps 5000 --learning_starts 1000 --log_interval 500 --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles --profile_steps 4000:4100
```

A runner with an actor thread, which has no evaluation or test to turn off:

```bash
uv run python .agents/skills/perf-audit/scripts/perf_audit.py impala --algo PPO --env CartPole-v1 --worker 2 --batch 32 --sample_size 8 --steps 200 --logger none --strict_transfers --strict_compiles --profile_steps 100:120
```

| Option                      | Effect                                                                                                                                                     |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--strict_compiles`         | Exits with 1 if anything is compiled after warmup, or if the run ends before warmup does. Names the functions, and JAX logs why each one missed its cache. |
| `--profile_steps START:END` | Traces this part of the loop, counted like `--steps`: env steps for `qnet`, `dpg`, and `pg`, learner iterations for `impala` and `apex_*`.                 |
| `--profile_dir DIR`         | Where the `.xplane.pb` trace goes (default `runs/perf_audit`). XProf can open the directory.                                                               |

## Get numbers you can compare

- **Keep the run long enough.** The steady state starts after the first whole log interval with updates and ends with the training loop. `--log_interval` sets the interval for `qnet`, `dpg`, and `pg`; it is 200 learner iterations for `apex_*` and 10 for `impala`.
- **Turn off what you do not measure** with `--logger none --eval_num 0 --skip_test`. Periodic evaluations count as training time.
- **Run each setup twice and use the second run.** Peak memory includes the scratch buffers of XLA's GPU compiler. The second run loads the programs from the persistent compilation cache instead.
- **Compare under identical conditions**: same device, options, and seed, and nothing else on the device.
- **Do not read throughput from the profiled window.** Tracing slows it down, so the steady state excludes it.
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

An event counts if it starts inside the window; its time counts as far as it overlaps the window. Env steps of a profiled `qnet`, `dpg`, or `pg` window include the rows that only reset an environment. XLA turns command buffers off while profiling, so kernels are counted one by one.

## Check the hot-path rules of AGENTS.md

1. `--strict_transfers` passes on the target accelerator: no implicit transfer.
1. `--strict_compiles` passes. SPR and BBF compile a new variant at a scheduled reset or horizon change; that is expected, so read the list instead of failing the run. Checkpointed training (`--use_checkpointing`, TD7) can compile when the length of its training pulse changes.
1. A profiled window past warmup shows no eager operations among the compiled functions, and each remaining copy has a reason.
1. Throughput did not drop. Fewer copies or dispatches alone do not prove an improvement.

Report the command, device, window, and both sets of numbers in the pull request, not the files.

## Limits

The parser relies on the profiler API and the event names of the JAX version in `uv.lock`. After a JAX upgrade, check that a profiled run still reports dispatches and, on a GPU, copies and kernels.
