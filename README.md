# Jax-Baseline

[English](README.md) | [한국어](docs/ko/README.md)

Jax-Baseline is a collection of reinforcement learning algorithms written in JAX. It has two parts:

- **`jaxbl`** is the installable algorithm core. It is pure JAX, works with any neural network library, and depends only on `jax`, `numpy`, and `optax`.
- **The reference implementation** around it provides environments, Flax and Haiku models, replay storage, loggers, and command-line runners. It is used from a checkout of this repository.

## Features

- Value-based, actor-critic, and deterministic/stochastic policy gradient algorithms behind one set of command-line runners.
- Training steps compiled with JAX's Just-In-Time (JIT) compilation, with transfers between host and device kept explicit. The [performance audit](.agents/skills/perf-audit/SKILL.md) checks this in CI.
- APE-X and IMPALA in a single process, without Ray.
- CPU replay in Rust and GPU replay in JAX.

## Architecture

| Path                                                    | Contents                                                                                     | In the `jaxbl` wheel |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------- | -------------------- |
| [`src/jaxbl/`](src/jaxbl/)                              | Algorithms, math, and the protocols for environments, replay, loggers, and checkpoint stores | Yes                  |
| [`env_builder/`](env_builder/)                          | Gymnasium, EnvPool, mjlab, and Isaac Lab adapters                                            | No                   |
| [`model_builder/`](model_builder/)                      | Flax and Haiku networks, configured by JSON files                                            | No                   |
| [`replay_memory/`](replay_memory/)                      | Replay storage behind the core's protocols                                                   | No                   |
| [`experiments/cli/`](experiments/cli/)                  | Runners for training, YAML sweeps, and dashboards                                            | No                   |
| [`experiments/configs/`](experiments/configs/README.md) | Predefined sweeps and network definitions                                                    | No                   |
| [`examples/`](examples/)                                | Core-only example without external environment or network libraries                          | No                   |

- **Core:** the algorithms receive environments, networks, optimizers, replay, and loggers from the caller. [`examples/minimal_pure_jax_sac.py`](examples/minimal_pure_jax_sac.py) trains `jaxbl.SAC` with a hand-written environment, raw JAX networks, and a NumPy replay buffer.
- **Replay:** [`ferrb`](https://github.com/tinker495/ferrb), written in Rust, holds every replay buffer in CPU memory. [Flashbax](https://github.com/instadeepai/flashbax) holds replay in GPU memory. The local `qnet` and `dpg` runners choose with `--memory_backend {auto,cpu,gpu}`; `auto` follows the device of the environment's observations.
- **Sebulba APE-X and IMPALA:** one actor thread steps all workers and selects their actions with a single compiled call, while the main thread learns. Everything runs in one process. When IMPALA learns on a GPU, it selects actions on the CPU unless the observations are images, because a small network finishes there before a GPU round trip would.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12 or later. Clone the repository and run every command from its root.

### Core only

```bash
python -m pip install .
```

This installs `jaxbl` with `jax`, `numpy`, and `optax>=0.2.5`, and nothing from the reference implementation. In a uv environment, `uv sync --no-default-groups` does the same.

### Reference runners

`uv sync` installs the core together with the `dev` and `reference` dependency groups into `.venv`. `ferrb` is built from source at this step, which requires a [Rust toolchain](https://rustup.rs/) 1.93 or later. These default groups are enough to train on the Gymnasium classic control environments, such as `CartPole-v1` and `Pendulum-v1`, including with APE-X and IMPALA.

Other environments and optional features need additional groups. To add Box2D, Atari, and MuJoCo environments and record the test video:

```bash
uv sync --group atari --group box2d --group mujoco --group other
```

| Group           | Needed for                                                          |
| --------------- | ------------------------------------------------------------------- |
| `atari`         | Atari environments                                                  |
| `box2d`         | Box2D environments, and rendering classic control in the test video |
| `mujoco`        | Gymnasium MuJoCo environments                                       |
| `other`         | The test video that `qnet`, `dpg`, and `pg` record after training   |
| `envpool`       | `--env_backend envpool`                                             |
| `mjlab`         | `--env_backend mjlab`; requires Python below 3.14                   |
| `haiku`         | `--model_lib haiku`                                                 |
| `wandb`, `aim`  | `--logger wandb`, `--logger aim`                                    |
| `dashboard`     | The TensorBoard viewer                                              |
| `all-reference` | All of the above except `mjlab`, plus JAX with CUDA 12              |

- **Test video:** `qnet`, `dpg`, and `pg` record the final test. If a package needed for recording is missing, they print a warning with the install command before training and run the test without video.
- **NVIDIA GPU:** add either `--extra cuda12` or `--extra cuda13`; they conflict with each other. `all-reference` already installs CUDA 12 and conflicts with `cuda13`. These are the only extras; everything else is a dependency group.
- **mjlab:** it conflicts with `other` and `all-reference`. Follow the [mjlab guide](experiments/configs/mjlab/README.md).
- **Isaac Lab:** it needs its own virtual environment instead of a dependency group. Follow the [Isaac Lab guide](experiments/configs/isaaclab/README.md).
- **Atari ROMs:** accept the license through AutoROM before the first Atari run:

```bash
uv run --group atari AutoROM --accept-license
```

## Quick start

Train the core-only example:

```bash
uv run python examples/minimal_pure_jax_sac.py
```

Train DQN on CartPole, which finishes in under a minute on a CPU:

```bash
uv run python -m experiments.cli.qnet --algo DQN --env CartPole-v1 --steps 10000 --eval_num 2 --eval_eps 5
```

Train IMPALA PPO on Sebulba:

```bash
uv run python -m experiments.cli.impala --algo PPO --env CartPole-v1 --worker 2 --batch 32 --sample_size 8 --steps 200
```

## Run experiments

Each algorithm family has its own runner. Add `--help` to list its options.

| Runner                                | Algorithms                                      | `--steps` counts   |
| ------------------------------------- | ----------------------------------------------- | ------------------ |
| `python -m experiments.cli.qnet`      | DQN, C51, QRDQN, IQN, FQF, SPR, BBF             | Env transitions    |
| `python -m experiments.cli.dpg`       | DDPG, TD3, SAC, TQC, TD7, CrossQ, XQC, FlashSAC | Env transitions    |
| `python -m experiments.cli.pg`        | A2C, PPO, TPPO, SPO                             | Env transitions    |
| `python -m experiments.cli.apex_qnet` | APE-X DQN, C51, QRDQN, IQN                      | Learner iterations |
| `python -m experiments.cli.apex_dpg`  | APE-X DDPG, TD3                                 | Learner iterations |
| `python -m experiments.cli.impala`    | IMPALA A2C, PPO, TPPO, SPO                      | Learner iterations |

Predefined sweeps are grouped by benchmark and environment in [`experiments/configs/`](experiments/configs/README.md). Preview a sweep with `--dry-run`, and drop the flag to train:

```bash
uv run python -m experiments.cli.exp experiments/configs/atari/dqn_breakout.yaml --dry-run
```

To run Q-Net on Atari directly, with DQN or with C51, QRDQN, IQN, or FQF as `--algo`:

```bash
uv run python -m experiments.cli.qnet --algo DQN --env BreakoutNoFrameskip-v4 \
  --learning_rate 0.0002 --steps 5e5 --batch 32 --train_freq 1 --target_update 1000 \
  --model experiments/configs/models/mlp_512x1_relu.json \
  --final_eps 0.01 --learning_starts 20000 --gamma 0.995
```

Logs go to `runs/` in TensorBoard format by default. To view them:

```bash
uv run --group dashboard python -m experiments.cli.dashboard
```

[`.env.example`](.env.example) lists the settings for the logger and the log directory.

### Mix offline and online replay

Every local `dpg` and `qnet` algorithm supports RLPD minibatch mixing on CPU and GPU. Supplying `--offline_data` draws half of each minibatch from a fixed dataset by default. The online replay alone receives new transitions and priority updates.

```bash
uv run python -m experiments.cli.dpg --algo FlashSAC --env Pendulum-v1 \
  --n_step 3 --offline_data data/pendulum.npz --offline_ratio 0.5
```

Use the same keys, `offline_data` and `offline_ratio`, under `base` or a variant in a sweep. Relative paths are checked beside the YAML file first, then in the working directory. A ratio of `1` allows `learning_starts: 0` and samples only offline transitions. The environment still runs. For a mixed batch, allow the online replay to fill its first complete window and use a batch size of at least two.

Provide one `.npz` file or a directory of `.npz` shards. Store transitions in episode order with a common leading dimension `N`.

- Use `obs` and `next_obs` for a single observation. For multiple inputs, use `obs__<key>` and `next_obs__<key>`, or the replay names directly, such as `actor_obs`, `next_actor_obs`, `critic_obs` and `next_critic_obs`.
- Store `actions` in the same coordinates as the online replay, with one action per row. Use a scalar per row for discrete actions.
- Supply `rewards`, `terminated` and optional `truncated` as vectors of length `N`. Include the true final observation before reset. The loader reads shards in filename order and treats an unmarked last row in each shard as a truncation.

### Warm-start and critic warmup (DPG)

All eight local `dpg` algorithms (`DDPG`, `TD3`, `SAC`, `FlashSAC`, `CrossQ`, `XQC`, `TQC`, `TD7`) support checkpoint warm-starting and initial actor freezing:

- `--init_params DIR`: restores full model and normalizer state from `DIR` (or `DIR/params`) and resets gradient-step counters so fine-tuning starts a fresh schedule.
- `--init_actor_params DIR`: restores only actor parameters (and `obs_rms` when enabled) from a full checkpoint or an actor-only checkpoint (such as a DAgger export with `critic_params=None`), keeping critics, entropy temperature, optimizers, and reward normalizer freshly initialized. Mutually exclusive with `--init_params`.
- `--actor_warmup_updates N`: freezes actor updates for the first `N` critic gradient updates while critics and target networks train normally.

Warm-started agents act from the loaded policy during `steps <= learning_starts` instead of sampling uniform random actions.

```bash
uv run python -m experiments.cli.dpg --algo FlashSAC --env Pendulum-v1 \
  --init_actor_params runs/dagger_student/params --actor_warmup_updates 2000
```

### Mixed precision

`--compute_dtype bfloat16` makes the hidden dense and convolution layers of the Flax models compute in bfloat16, for every runner. Parameters, optimizer state, normalization, and output heads stay float32, so checkpoints work with either setting. The default is `float32`; Haiku models do not support `bfloat16`.

`--matmul_precision` is a separate option: `tensorfloat32` speeds up the remaining float32 matrix products on recent NVIDIA GPUs. It never changes the dtype of the operands, so `--matmul_precision bfloat16` is not mixed precision.

### Measure performance

These options turn off everything around the training loop, so that a run measures training alone:

| Option          | Effect                                                                                                                               |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `--logger none` | Writes no metrics, model files, or test video.                                                                                       |
| `--eval_num 0`  | Skips the periodic and the final evaluation of `qnet`, `dpg`, and `pg`. APE-X and IMPALA never evaluate and do not have this option. |
| `--skip_test`   | Skips the test episodes after training. APE-X and IMPALA accept it, but never run a test.                                            |

```bash
uv run python -m experiments.cli.dpg --algo SAC --env Pendulum-v1 --steps 5000 --learning_starts 1000 \
  --logger none --eval_num 0 --skip_test
```

The runners do not measure or check themselves. The [performance audit](.agents/skills/perf-audit/SKILL.md) runs them unmodified, with the same options and its own:

```bash
uv run python .agents/skills/perf-audit/scripts/perf_audit.py dpg --algo SAC --env Pendulum-v1 --steps 5000 --learning_starts 1000 \
  --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles
```

It reports the steady-state throughput and peak memory, fails on implicit transfers (`--strict_transfers`) and late compiles (`--strict_compiles`), lists where explicit transfers happen (`--trace_transfers`), summarizes a profile (`--profile_steps`), and writes everything to a file (`--json`).

## Implementation Status

- :heavy_check_mark: : Implemented as an option
- :white_check_mark: : Implemented and on by default, as in the paper
- :x: : Not implemented or not applicable

### Supported Environments

| **Name**  | **Q-Net based**    | **Actor-Critic based** | **DPG based**      | **APE-X and IMPALA** |
| --------- | ------------------ | ---------------------- | ------------------ | -------------------- |
| Gymnasium | :heavy_check_mark: | :heavy_check_mark:     | :heavy_check_mark: | :heavy_check_mark:   |
| EnvPool   | :heavy_check_mark: | :heavy_check_mark:     | :heavy_check_mark: | :x:                  |
| mjlab     | :x:                | :heavy_check_mark:     | :heavy_check_mark: | :x:                  |
| Isaac Lab | :x:                | :heavy_check_mark:     | :heavy_check_mark: | :x:                  |

mjlab and Isaac Lab actions are continuous, so the Q-Net family cannot use them.

### Implemented Algorithms

Every algorithm has a Flax model builder. Haiku builders exist for all of them except BBF, CrossQ, XQC, and FlashSAC. SPR and BBF require image observations.

#### Q-Net bases

| **Name**      | `Double`[^DOUBLE]  | `Dueling`[^DUELING] | `Per`[^PER]        | `N-step`[^RAINBOW] | `NoisyNet`[^NOISY] | `Munchausen`[^MUNCHAUSEN] | `Ape-X`[^APEX]     | `HL-Gauss`[^HL_GAUSS] |
| ------------- | ------------------ | ------------------- | ------------------ | ------------------ | ------------------ | ------------------------- | ------------------ | --------------------- |
| DQN[^DQN]     | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :heavy_check_mark: | :x:                   |
| C51[^C51]     | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :heavy_check_mark: | :heavy_check_mark:    |
| QRDQN[^QRDQN] | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :heavy_check_mark: | :x:                   |
| IQN[^IQN]     | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :heavy_check_mark: | :x:                   |
| FQF[^FQF]     | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :x:                | :x:                   |
| SPR[^SPR]     | :white_check_mark: | :white_check_mark:  | :white_check_mark: | :white_check_mark: | :white_check_mark: | :heavy_check_mark:        | :x:                | :heavy_check_mark:    |
| BBF[^BBF]     | :white_check_mark: | :white_check_mark:  | :white_check_mark: | :white_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :x:                | :heavy_check_mark:    |

#### Actor-Critic based

| **Name**               | `Box`              | `Discrete`         | `IMPALA`[^IMPALA]                  |
| ---------------------- | ------------------ | ------------------ | ---------------------------------- |
| A2C[^A3C]              | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:                 |
| PPO[^PPO]              | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:[^APPO][^IMPACT] |
| Truly PPO(TPPO)[^TPPO] | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:                 |
| SPO[^SPO]              | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:                 |

IMPALA TPPO can intermittently produce `NaN` when replay is on (`--buffer_size` above 0) and actions are continuous; see [#95](https://github.com/tinker495/jax-baseline/issues/95).

#### DPG bases

| **Name**            | `Per`[^PER]                   | `N-step`[^RAINBOW] | `Ape-X`[^APEX]     | `Simba`[^SIMBA]    | `Simba-v2`[^SIMBAv2] |
| ------------------- | ----------------------------- | ------------------ | ------------------ | ------------------ | -------------------- |
| DDPG[^DDPG]         | :heavy_check_mark:            | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:   |
| TD3[^TD3]           | :heavy_check_mark:            | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:   |
| SAC[^SAC]           | :heavy_check_mark:            | :heavy_check_mark: | :x:                | :heavy_check_mark: | :heavy_check_mark:   |
| DAC[^DAC]           | :x:                           | :x:                | :x:                | :x:                | :x:                  |
| TQC[^TQC]           | :heavy_check_mark:            | :heavy_check_mark: | :x:                | :heavy_check_mark: | :heavy_check_mark:   |
| TD7[^TD7]           | :white_check_mark:(LAP[^LaP]) | :x:                | :x:                | :heavy_check_mark: | :heavy_check_mark:   |
| CrossQ[^CrossQ]     | :heavy_check_mark:            | :heavy_check_mark: | :x:                | :heavy_check_mark: | :heavy_check_mark:   |
| XQC[^XQC]           | :heavy_check_mark:            | :heavy_check_mark: | :x:                | :x:                | :x:                  |
| FlashSAC[^FlashSAC] | :x:                           | :heavy_check_mark: | :x:                | :x:                | :x:                  |
| BRO[^BRO]           | :x:                           | :x:                | :x:                | :x:                | :x:                  |

`Simba` and `Simba-v2` are selected through the [model JSON](experiments/configs/models/README.md) and need the Flax backend.

## Reference

- [Timeseries Observation Memory Contract](docs/timeseries_memory.md)
- [Loss Metrics Reference](docs/loss_metrics.md)

## Performance Comparison

- [DQN 5M](docs/dqn_5m.md)
- [DQN 100K](docs/dqn_100k.md)
- [DPG](docs/dpg_comparison.md)
- [FlashSAC vs PyTorch reference (Humanoid-v4, mjlab G1)](docs/flash_sac_implement.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and pull request standards, and [AGENTS.md](AGENTS.md) for the engineering rules.

## License

[MIT](LICENSE)

[^DOUBLE]: [Double DQN paper](https://arxiv.org/abs/1509.06461)

[^DUELING]: [Dueling DQN paper](https://arxiv.org/abs/1511.06581)

[^PER]: [PER](https://arxiv.org/abs/1511.05952)

[^RAINBOW]: [RAINBOW DQN](https://arxiv.org/abs/1710.02298)

[^NOISY]: [Noisy network](https://arxiv.org/abs/1706.10295)

[^MUNCHAUSEN]: [Munchausen rl](https://arxiv.org/abs/2007.14430)

[^APEX]: [Ape-X](https://arxiv.org/abs/1803.00933)

[^HL_GAUSS]: [HL-Gauss](https://arxiv.org/abs/2403.03950)

[^DQN]: [DQN](https://arxiv.org/abs/1312.5602v1)

[^C51]: [C51](https://arxiv.org/abs/1707.06887)

[^QRDQN]: [QRDQN](https://arxiv.org/abs/1710.10044)

[^IQN]: [IQN](https://arxiv.org/abs/1806.06923)

[^FQF]: [FQF](https://arxiv.org/abs/1911.02140)

[^SPR]: [SPR](https://arxiv.org/abs/2007.05929)

[^BBF]: [BBF](https://arxiv.org/abs/2305.19452)

[^IMPALA]: [IMPALA](https://arxiv.org/abs/1802.01561)

[^A3C]: [A3C](https://arxiv.org/pdf/1602.01783)

[^PPO]: [PPO](https://arxiv.org/abs/1707.06347)

[^APPO]: [IMPALA + PPO, APPO](https://docs.ray.io/en/latest/rllib/rllib-algorithms.html#appo)

[^IMPACT]: [IMPACT](https://arxiv.org/pdf/1912.00167)

[^TPPO]: [Truly PPO](https://arxiv.org/abs/1903.07940)

[^SPO]: [SPO](https://arxiv.org/abs/2401.16025)

[^SIMBA]: [SIMBA](https://arxiv.org/abs/2410.09754)

[^SIMBAv2]: [SIMBAv2](https://arxiv.org/abs/2502.15280)

[^DDPG]: [DDPG](https://arxiv.org/abs/1509.02971)

[^TD3]: [TD3](https://arxiv.org/abs/1802.09477)

[^SAC]: [SAC](https://arxiv.org/abs/1812.05905)

[^DAC]: [DAC](https://arxiv.org/abs/2310.19527)

[^TQC]: [TQC](https://arxiv.org/abs/2005.04269)

[^TD7]: [TD7](https://arxiv.org/abs/2306.02451)

[^LaP]: [LaP](https://arxiv.org/abs/2007.06049)

[^CrossQ]: [CrossQ](https://arxiv.org/abs/1902.05605)

[^XQC]: [XQC](https://arxiv.org/pdf/2509.25174)

[^FlashSAC]: [FlashSAC](https://github.com/Holiday-Robot/FlashSAC/tree/87edc9061150ae9e962dd84e6544e27a1554b3ab)

[^BRO]: [BRO](https://arxiv.org/abs/2405.16158)
