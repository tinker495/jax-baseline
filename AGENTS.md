# Repository Guidelines

These rules apply to every contributor, human or agent.

## Core Principles

This project uses JAX JIT to accelerate the repeated work of the training pipeline. Leave no eager numerical computation in the training hot path, and treat CPU↔GPU communication and synchronization as the primary bottleneck to minimize. These principles apply regardless of algorithm, model, environment, or data storage backend.

- **Scope**: Everything repeated per env step or per update: data preparation and conversion, inference and sampling, state and statistics updates, parameter updates, and metric computation and reduction. Run diagnostics that training does not need only at the interval where they are needed.
- **Compilation boundary**: Put each logical computation stage, from input preprocessing to output postprocessing, inside one JIT function, so that an iteration makes a single compiled call per stage. Looping in Python over individual device-array operations, or chaining calls to small compiled functions, is not a substitute. The repeated cost of dispatch, kernel launches, and synchronization is also an optimization target.
- **Data and state**: Pass JIT arguments as device arrays or as static values fixed at compile time. Keep state that changes every iteration, such as PRNG state, running statistics, and counters, as a device carry and update it inside JIT. Do not return to host scalars or NumPy in the middle of a computation, and do not treat the data storage backend as an exception that permits eager computation.
- **Transfer boundary**: Separate internal computation from one-time work (initialization, first compilation), environment I/O, periodic logging, and checkpoint or file I/O. Bundle required inputs into a pytree at the boundary and pass them with one `jax.device_put`; bundle and download only the results needed outside. Collect logging outputs with one `jax.device_get` at the `log_interval` boundary. Remove unnecessary round trips, scalar extraction, and forced synchronization between internal computation stages.
- **Quantitative transfer measurement**: Over a fixed span of iterations that excludes compilation and warmup, measure the actual number of CPU→GPU (H2D) and GPU→CPU (D2H) transfers, both in total and per iteration, separately for each direction. Also record the bytes transferred and the time spent on transfers and synchronization. Distinguish env steps from updates, and state the run conditions, the measured span, and where and why each transfer occurs. Include both explicit and implicit transfers, and do not equate the number of API calls with the number of actual memory transfers.
- **Minimization criteria**: Keep data and intermediate results on the device that consumes them, and bundle required transfers at the boundary. Compare per-direction transfer counts, bytes, synchronization cost, and overall throughput before and after a change under identical run conditions. For each transfer that must remain, record its location, why it is needed, and its count. Do not change training semantics to reduce transfers, and do not let the instrumentation itself add repeated device synchronization.
- **Verification**: Check the hot path for implicit transfers with `jax.transfer_guard("disallow")`, which `--strict_transfers` of the [performance audit](.agents/skills/perf-audit/SKILL.md) applies to a whole training run. This check alone does not cover explicit transfers or eager operations between device arrays, so also inspect actual transfers, synchronization, dispatch, and kernel execution in a profiler trace, and pair that with throughput measurements. Do not declare an optimization complete just because the guard passes or the number of API calls drops.

## Training Code Simplicity and Purity

Training and algorithm code (`src/jaxbl/`, `experiments/`) stays simple, minimal, and purely functional. A reader should see the algorithm, not the tooling that measures it.

- **Core contents**: `src/jaxbl/` holds only RL algorithms, core training loops, math, and minimal progress and episode bookkeeping (`TrainingProgress`, `DeviceEpisodeReports`).
- **No instrumentation in training code**: Do not add profiling wrappers, `jax.profiler` trace annotations, compile-count monitors, audit-exemption hooks such as `scheduled_compile`, or bottleneck classifiers to `src/jaxbl/` or to a training loop, not even behind an option that is off by default.
- **CLI options**: Runners offer only functional controls, such as `--logger none`, `--eval_num 0`, and `--skip_test`. They have no audit or guard options.
- **External measurement**: All auditing lives in [`.agents/skills/perf-audit/`](.agents/skills/perf-audit/SKILL.md), which attaches to an unmodified run: steady-state throughput, implicit transfers (`--strict_transfers`), late compiles (`--strict_compiles`), call sites of explicit transfers (`--trace_transfers`), XSpace profiles (`--profile_steps`), and a JSON report (`--json`). If a measurement needs a new hook, extend the audit script, not the training code.

## Design and Planning

- **Unify by default**: Prefer one shared contract, layout, and mathematical rule across every algorithm family, environment backend, and memory device. Keep a special case only when an underlying semantic or hardware invariant requires it, and document why.
- **Prototype on an experimental branch, then distill into clean `main` PRs**: For exploratory, speculative, or multi-feature work (such as capabilities driven by an external project or research benchmark), build and validate a working prototype on an experimental branch (for example, `exp/<topic>`) off `origin/main` first, and open a GitHub triage issue cataloging each candidate capability, its touched files, and its caveats. Keep `main` free of bundled or speculative changes: once a capability proves durable value, distill it onto its own single-purpose branch off `origin/main` with focused tests, performance audit measurements, and documentation, and land it through an independent PR.
- **Record designs in GitHub issues, not repository Markdown**: Capture multi-PR designs and architectural plans as one canonical backlog epic issue linked to a structured chain of per-PR child issues, rather than committing standalone design or plan `.md` files to the repository.

## Code Review Rules

These rules are shared by human and AI reviewers. Mechanical checks such as formatting and linting belong to automated tooling, so reviews do not cover them.

A review may suggest changing or deleting tests, or ask that tests be migrated together with the code. Such a suggestion is a review judgment and does not authorize anyone to change existing tests. Authorization follows [Test Ownership and Protection Policy](#test-ownership-and-protection-policy).

### Review Language and Terminology

- Write review comments and findings in English. Keep code identifiers and architecture terms in their original form.

### Propose Bold Architectural Changes

- Do not stop at minimal fixes to the changed lines. When a change exposes a structural problem (duplicated ownership of a concept, shotgun surgery, a wrapper that only delegates, eroded stage boundaries), propose a deeper structural change as an explicit alternative: moving, merging, or deleting modules, or reassigning ownership.
- The criterion is minimum context, not minimum change. Prefer directions that reduce the number of concepts a maintainer has to know (deep modules: a narrow interface over a deep implementation), and value diffs that solve a problem by deleting code over diffs that add to it.
- Flag speculative generality as a deletion candidate on sight: single-implementation interfaces, configuration nobody sets, hand-rolled reimplementations of the standard library.
- Back each structural proposal with the actual cost the current structure causes, and present proposals in order of severity.

## Test Ownership and Protection Policy

### Principle

Tests are executable product specifications owned by the maintainers, not by-products of the implementation. Whoever implements a change does not decide, in that same change, what counts as a correct product.

Protection has two tiers:

1. **Existing tests and verification assets are protected.** A task such as "implement a feature", "fix a bug", "refactor", or "make the tests pass" does not authorize changing them or the acceptance criteria.
1. **New tests may be added** alongside a new feature or bug fix, under the conditions below.

### Protected Assets

Every existing test in the repository, and every existing asset that decides whether the product is acceptable, is protected regardless of its path or name:

- Test code, assertions, test cases, and parameters.
- Expected values, fixtures, snapshots, golden data, and reference results.
- Independent verifiers and oracles, evaluation data, acceptance thresholds, and tolerances.
- Settings for test collection, execution, and exclusion, and the verification steps of CI.

Relabeling an existing test as an "internal unit test", "regression test", or "test improvement" does not remove its protection.

### Adding New Tests

New unit, property, and regression tests may accompany the feature or bug fix they cover, provided that each one:

- names its author, meaning the contributor accountable for it, and explains in a comment why the test was added and what behavior it specifies;
- derives its expected results from a requirement, a specification, a reference, or an independent calculation, not from the current output of the implementation;
- leaves existing product specifications intact, neither weakening nor altering them to make an implementation pass; and
- goes through pull request review. Once merged, it is an existing test and is protected.

### Allowed

- Reading and running existing tests and verification assets to analyze requirements and the causes of failures.
- Changing the product implementation to satisfy the requirements.
- Adding new tests under the conditions above.
- Writing temporary reproduction code, exploration scripts, and observation logs for debugging.
- Proposing changes to existing tests, counterexamples, and ambiguities in the specification to the maintainers as text.

Keep temporary verification code in a scratch space outside the test directories. Do not commit it or register it in CI. Its success does not count as maintainer approval or as meeting the acceptance criteria.

### Prohibited

- Modifying, deleting, moving, or automatically regenerating existing tests without explicit maintainer approval.
- Treating the current output of the implementation as ground truth to set expected values or overwrite snapshots.
- Weakening assertions, widening tolerances, removing cases, marking tests as skip or xfail, changing fixtures, or bypassing verification steps to make tests pass.
- Detecting the test environment or specific test inputs to hardcode answers, or making tests pass by hiding failures, violations, or omissions.
- Relaxing this policy or its protective settings for convenience.

### Test Failures and Specification Conflicts

When a test fails, first look for a defect in the product implementation. A failure alone does not mean the test is wrong. Conversely, the existence of a test alone does not prove that it is a correct specification approved by the maintainers.

If a test conflicts with a requirement, or there is not enough evidence to settle the expected behavior, do not change the test and do not lock incorrect behavior into the implementation. Report the conflicting requirements, the reproducing input, the actual result, and the decision needed from the maintainers. Hold back only the changes that depend on that decision.

### Completion Report

Report these separately:

- the tests that were actually run, with their scope and results;
- verification that could not be run; and
- remaining failures and items that need a maintainer decision.
