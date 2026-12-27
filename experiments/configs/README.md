# Experiment Configurations

[English](README.md) | [한국어](../../docs/ko/configs.md)

Configs are grouped by experiment target and benchmark. File names distinguish the algorithm, the environment, and the parallel setup.

In each YAML file, `category` is the topic of the experiment and matches the folder name. `runner` selects the CLI to run. The same PPO runs as regular training with `runner: pg`, or in Sebulba style with `runner: impala`, where an actor thread keeps collecting data while the learner trains.

```yaml
category: atari_100k
runner: qnet
base:
  env: BreakoutNoFrameskip-v4
  steps: 1e5
  model: ../models/mlp_512x1_relu.json
variants:
  - algo: DQN
```

`exp` prints the topic, such as `category: atari_100k`, before the commands it runs. Logs go to `runs/<category>/` by default; a Go1 PG run, for example, is saved under `runs/mjlab/PG/`. Set `JAXBL_LOG_DIR` to replace `runs`. A path given in the YAML or with `--set logdir=...` takes precedence. The Aim experiment and the W&B project also use `category`, so algorithms in the same category can be compared together. Local folder names such as `PG` follow `experiment_name`. When a runner is started directly, without a sweep, the Aim and W&B group names use `experiment_name` as well.

| Folder                               | Experiments                                              | Representative configs                                                                                                                  |
| ------------------------------------ | -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| [atari_100k/](atari_100k/)           | Atari 100K sample efficiency                             | [Breakout DQN family](atari_100k/dqn_breakout100k.yaml), [Asterix DQN family](atari_100k/dqn_asterix100k.yaml)                          |
| [atari/](atari/)                     | General Atari, APE-X, and IMPALA                         | [Breakout DQN](atari/dqn_breakout.yaml), [Breakout PG](atari/pg_breakout.yaml), [Space Invaders APE-X](atari/apex_spaceinvaders.yaml)   |
| [mjlab/](mjlab/README.md)            | Cartpole, locomotion, and robot arm experiments in mjlab | [Recommended settings and sources](mjlab/README.md), [Go1 rough PPO](mjlab/pg_mjlab_go1_rough.yaml), [YAM PPO](mjlab/pg_mjlab_yam.yaml) |
| [isaaclab/](isaaclab/README.md)      | FlashSAC's G1 benchmark task in Isaac Lab                | [FlashSAC G1](isaaclab/flashsac_isaaclab_g1.yaml)                                                                                       |
| [mujoco/](mujoco/)                   | Continuous control with Humanoid and Walker2d            | [Humanoid DPG](mujoco/dpg_humanoid.yaml), [Walker2d APE-X](mujoco/apex_dpg_walker2d.yaml), [Humanoid XQC](mujoco/xqc_humanoid.yaml)     |
| [box2d/](box2d/)                     | LunarLander and BipedalWalker                            | [LunarLander PG](box2d/pg_lunarlander.yaml), [BipedalWalker IMPALA](box2d/impala_bipedal.yaml)                                          |
| [classic_control/](classic_control/) | Classic control environments                             | [Acrobot DQN](classic_control/dqn_acrobot.yaml)                                                                                         |
| [models/](models/)                   | Network JSON files shared by the experiments             | [Model schema](models/README.md)                                                                                                        |

`atari_100k/` holds configs that target 100,000 environment interactions. The meaning of `steps` depends on the runner family, so do not classify a config by that value alone. In `atari/impala_breakout_ppo.yaml`, for example, `steps: 1e5` is the number of learner iterations.

## Designing YAML for Training Efficiency

Design the training YAML files in this directory as **defaults that maximize training efficiency on the supported execution paths while preserving the purpose of the experiment and the training quality**. Use sufficiently long log intervals, update chunking, and checkpointing to reduce the repeated cost of dispatch, CPU↔GPU synchronization, and file I/O. Apply the following criteria when you add a config or change an existing one.

- **Log interval**: Set `log_interval` explicitly and match it to the worker count and the step unit of the runner family. For vector rollouts in the regular `dpg` and `qnet` runners, the unit is transitions summed over all workers. In mjlab, for example, `worker: 1024` with `log_interval: 102400` logs every 100 vector steps, while a small default such as `1000` would log on every vector step. Choose an interval that keeps the resolution you need without running detailed diagnostics and host transfers every time. Use a run-time override for short debugging intervals.
- **Training schedule**: In the `dpg` and `qnet` runners, `train_freq`, `gradient_steps`, the worker count, and checkpointing decide when training happens and how many updates run. Design them together, so that a pulse has several updates. Check the number of updates per environment interaction, the actor and target update periods, and the memory limit. Even at the same update ratio, grouping the training changes when the behavior policy is updated. So do not simply group as much as possible; decide it from throughput, memory, and training performance. `apex_dpg` and `apex_qnet` take `gradient_steps` but not `train_freq` or `max_updates_per_chunk`: it sets the update calls per learner iteration, and each is its own compiled call.
- **Update chunking**: `max_updates_per_chunk` (default 32) limits how many of the scheduled updates one compiled call holds. It changes neither the schedule nor the number of updates. It cannot split an update group, the `gradient_steps` × max(1, `worker` // `train_freq`) updates that always run together: with a smaller value, every chunk is one group. To bound memory below that, change the schedule. A larger value saves dispatches and costs compile time, and on a CPU replay more memory per upload and older PER priorities.
- **Replay batching**: This has no option. A CPU replay samples the minibatches of a whole chunk for one upload. A GPU replay draws one minibatch per update inside the compiled call, and takes the transitions of a CPU environment in blocks, always before the next read of the replay. Neither delays training.
- **Checkpointing**: For `dpg` and `qnet` configs that support it, consider `use_checkpointing: true` first, which groups collection by episode with training pulses. Checkpointing here means TD7-style behavior-policy snapshots and their training schedule. It is separate from how often model files are saved. Because it affects the timing of training and the behavior policy, choose it to fit the algorithm, the environment, and the conditions of the comparison. If it has to be disabled, state the reason in a YAML comment.
- **Transfer and evaluation cost**: Choose backends that keep the environment and the replay on the device that consumes them wherever possible. Set `eval_num`, `eval_eps`, and the frequency of saving and diagnostics to the level the experiment needs. Record time saved by changing the training or evaluation budget, or the meaning of evaluation, separately from execution optimizations.
- **Measurement basis**: Distinguish throughput excluding compilation and warmup from total time including startup, evaluation, and saving, and compare with the same environment, worker count, and update budget. Also check the learning curve and the time to reach the target performance. Do not apply the best value from one environment to every YAML file.

The current [FlashSAC G1 config](mjlab/flashsac_mjlab_g1.yaml) for mjlab uses a sufficiently long log interval, GPU replay, and two updates per vector step. The [MuJoCo FlashSAC config](mujoco/flashsac_humanoid.yaml) collects 32 steps and then runs 32 updates in one chunk, and its comments state the resulting policy delay. These values are examples for those experiments and are not guaranteed to be optimal for every environment.

### Renamed option

`max_bulk_updates_per_pulse` is now `max_updates_per_chunk`, in YAML files, on the command line, and as a constructor argument. The value and the default keep their meaning, so rename the key and leave the number. The old name is not accepted: the runner stops with `unrecognized arguments`.

Check the final arguments, including the inherited `base` and the variant overrides, with `--dry-run`. Keep records of throughput and training performance in `runs/`, which Git ignores. [AGENTS.md](AGENTS.md) lists the rules to follow when writing or changing configs.

## Running and Recording

Run from the repository root. `--dry-run` checks the commands and the model definitions without starting training.

```bash
uv run python -m experiments.cli.exp experiments/configs/atari_100k/dqn_breakout100k.yaml --dry-run
uv run python -m experiments.cli.exp experiments/configs/atari/dqn_breakout.yaml
```

The environments need dependency groups; see [Installation](../../README.md#installation). For mjlab, follow the [mjlab guide](mjlab/README.md), and for Isaac Lab, the [Isaac Lab guide](isaaclab/README.md).

`model`, `actor_model`, and `critic_model` paths are resolved relative to the YAML file. From any experiment folder, refer to the shared models as `../models/<name>.json`. The same rule applies when you replace a model with `--set`:

```bash
uv run python -m experiments.cli.exp experiments/configs/atari/dqn_breakout.yaml --dry-run --set model=../models/mlp_512x2_relu.json
```

`run.json` in each run folder stores:

- the arguments after defaults and overrides, and the actual model JSON;
- the backends and seeds of the training and evaluation environments, and the evaluation rules;
- the Git hash and the uncommitted diff, the installed packages and `uv.lock`, and the JAX devices;
- for sweeps, the original YAML and the number of the active variant.

The format is the same for TensorBoard, Aim, and W&B. If the record cannot be saved, training does not start. In an installation without a Git repository or a lockfile, the record states that this information is missing.

In regular `qnet`, `dpg`, and `pg` runs, `eval_eps` sets the number of episodes per evaluation (20 by default). `eval_num` is the target number of periodic evaluations over the whole training run, and a final evaluation runs separately when training ends normally. `eval_num: 0` runs neither. The `rollout/` metrics of the Sebulba families (`impala` and `apex_*`) come from the behavior policy during training. Do not read them as a separate evaluation of a frozen policy.

| Metric                  | Meaning                                                                                                                                                                                      |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `progress/env_steps`    | Actual training transitions, excluding evaluation and the dummy rows of automatic resets                                                                                                     |
| `progress/update_steps` | Minibatch updates performed. Actor and critic updates on the same minibatch count once.                                                                                                      |
| `time/elapsed_seconds`  | Time since training started. It includes evaluation during training and shutdown of the actor thread, and excludes environment creation, model initialization, and checkpoint serialization. |

The step axis of existing plots is unchanged. The `steps` budget of the regular families counts vector worker slots and can include dummy rows. The budget of the Sebulba families counts learner iterations. To compare families, use whichever metric above fits the purpose.

`--dry-run` checks option names, values, algorithm and model backend combinations, and model JSON for all active variants. Every runner also rejects options that the selected algorithm does not use, even at their default value, so put algorithm-specific options in the variants instead of `base`. If there is an error, it fails before running any variant or exporting models. It does not create environments or allocate devices, so installed environments, observation and action spaces, and GPU availability are checked only when the experiment runs.
