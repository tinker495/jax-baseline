# Experiment Configuration Rules

These rules apply to `experiments/configs/` and all of its subdirectories, in addition to the [repository guidelines](../../AGENTS.md). For the layout of the configs and how to run them, see [README.md](README.md).

## Defaults That Maximize Training Efficiency

Design training YAML files to maximize training efficiency for their algorithm and environment while preserving the purpose of the experiment, training quality, and reproducibility. Within what the runner supports, make active use of sufficiently long log intervals, update chunking, checkpointing, and keeping data on the device. This applies to new configs and to changes to existing ones.

- **Log interval**: Set `log_interval` explicitly. Check the worker count and the step unit of the runner, and leave enough distance between logs that diagnostics, host transfers, and I/O do not happen on every env step or update. For vector rollouts in the regular `dpg` and `qnet` runners, the unit is transitions summed over all workers: with `worker: 1024`, `log_interval: 102400` means every 100 vector steps. Do not leave a debugging frequency as the training default.
- **Training schedule and update chunking**: Tune `train_freq` and `gradient_steps` together so that a pulse has several updates; they decide when and how often training happens. `max_updates_per_chunk` only limits how many of these updates one compiled call holds. Check the update ratio, the actor and target update periods, and the memory limit, and evaluate how grouping collection and training delays updates of the behavior policy. Only the `dpg` and `qnet` runners have these options.
- **Checkpointing**: Where TD7-style checkpointing is supported, consider the path that groups collection and training with `use_checkpointing: true` first. Keep in mind that this feature controls behavior-policy snapshots and the training schedule. When a config uses neither checkpointing nor several updates per pulse, state the reason in a YAML comment, such as an algorithm constraint, a comparison condition, or a measurement.
- **Backends and overhead**: Choose environment and replay backends that reduce unnecessary CPU↔GPU round trips. Run evaluation, model saving, and diagnostics only as often as the experiment needs. Never silently change the number of updates, the training budget, or the meaning of evaluation to raise throughput. State intended changes in a comment and verify their effect on training performance as well.
- **Resolved values**: Use supported options only, and check the final values after `base` and the variant overrides are merged. Copying values from another environment is not a substitute for optimization. Record the periods and units that drive performance concisely in YAML comments, together with the basis for each chosen value or the assumption that still needs measurement.

## Verification and Records

- From the repository root, check options, values, and model paths with `uv run python -m experiments.cli.exp experiments/configs/<category>/<name>.yaml --dry-run`. Passing `--dry-run` does not verify throughput or training performance.
- Measure performance changes with the same environment, worker count, and update budget. Record these separately: throughput excluding compilation and warmup; total time including startup, evaluation, and saving; and the learning curve with the time to reach the target performance.
- Keep verification commands, run conditions, diffs, and results in `runs/`, which Git ignores. Do not present unmeasured values as optimal. Ownership of tests and acceptance criteria follows the root [AGENTS.md](../../AGENTS.md); this document grants no additional permission to change them.
