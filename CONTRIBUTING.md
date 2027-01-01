# Contributing to Jax-Baseline

Contributions are welcome. [AGENTS.md](AGENTS.md) holds the engineering, review, and test rules for every contributor, human or agent. Read it before changing code. Changes to experiment YAML files also follow [experiments/configs/AGENTS.md](experiments/configs/AGENTS.md).

## Development Setup

You need [uv](https://docs.astral.sh/uv/), Python 3.12 or later, and a [Rust toolchain](https://rustup.rs/) 1.93 or later to build `ferrb`. From the repository root:

```bash
uv sync --group atari --group box2d --group mujoco --group other
uv run pre-commit install
```

The [README](README.md#installation) explains the dependency groups and GPU support.

## Before You Open a Pull Request

1. Run the formatting and lint hooks:

   ```bash
   uv run pre-commit run --all-files
   ```

1. Check that the pure-JAX core still runs without any external environment or network library:

   ```bash
   uv run python examples/minimal_pure_jax_sac.py
   ```

1. Run the runner your change affects through the [performance audit](.agents/skills/perf-audit/SKILL.md). `--strict_transfers` fails on implicit transfers between host and device:

   ```bash
   uv run python .agents/skills/perf-audit/scripts/perf_audit.py dpg --algo SAC --env Pendulum-v1 --steps 300 --learning_starts 100 --batch 32 --strict_transfers
   ```

1. If you changed a sweep or its options, check it with `--dry-run`:

   ```bash
   uv run python -m experiments.cli.exp experiments/configs/<category>/<name>.yaml --dry-run
   ```

[CI](.github/workflows/ci.yml) runs on every pull request and on pushes to `main`. It covers the lint hooks, the imports of `src/jaxbl/`, relative Markdown links, `uv.lock`, a dry run of every sweep, and short CPU training runs through the performance audit with `--strict_transfers`. It does not check learning performance, GPU runs, or the optional dependency groups, and it does not run the tests in `tests/`. Describe in the pull request what you ran beyond CI and what you saw.

## Design Constraints

- `src/jaxbl/` imports only the standard library, `jax`, `numpy`, and `optax`. Environments, networks, replay storage, and loggers stay outside and reach the core through its protocols.
- The training hot path stays compiled, and transfers between host and device stay at the boundaries. Support performance claims with the measurements that AGENTS.md describes.
- Training code and the runners carry no performance instrumentation or audit options. Audit them from outside with [`.agents/skills/perf-audit/`](.agents/skills/perf-audit/SKILL.md).

## Tests

- Existing tests, expected values, tolerances, and verification settings are protected. Do not change, remove, or skip them to make an implementation pass.
- You may add new tests alongside a feature or a bug fix. Each test names its author, explains why it exists, and derives its expected results from something other than the current output.
- If you think an existing test is wrong, describe the conflict in an issue or pull request and leave the decision to a maintainer.

The full policy is in [AGENTS.md](AGENTS.md#test-ownership-and-protection-policy).

## Pull Requests

- Keep each pull request to one purpose, and open an issue for unrelated defects you find on the way.
- For exploratory or multi-feature work, prototype on an experimental branch (for example, `exp/<topic>`) off `main` and file a triage issue first; distill only validated capabilities into standalone, single-purpose PRs off `main` (see [AGENTS.md](AGENTS.md#design-and-planning)).
- Explain the problem, the change, and how the behavior differs before and after. Include commands a reviewer can copy and the results you observed.
- State what you did not verify and which failures remain.
- For performance changes, report the run conditions, throughput, and per-direction transfer counts before and after.
- Update the documentation affected by the change. English documents are canonical. If you cannot update the Korean mirror under [`docs/ko/`](docs/ko/README.md), say so in the pull request.
- Reviews are in English, and every change needs a maintainer's approval.

Contributions are released under the [MIT License](LICENSE).
