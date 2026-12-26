# Jax-Baseline

[English](README.md) | [한국어](docs/ko/README.md)

Jax-Baseline is a collection of reinforcement learning algorithms written in JAX. It has two parts:

- **`jaxbl`** is the installable algorithm core. It is pure JAX, works with any neural network library, and depends only on `jax`, `numpy`, and `optax`.
- **The reference implementation** around it provides environments, Flax and Haiku models, replay storage, loggers, and command-line runners. It is used from a checkout of this repository.

## Features

- Value-based, actor-critic, and deterministic/stochastic policy gradient algorithms behind one set of command-line runners.
- Training steps compiled with JAX's Just-In-Time (JIT) compilation, with transfers between host and device kept explicit. `--strict_transfers` fails a run on any implicit transfer during training, and `--strict_compiles` on any compilation after warmup.
- APE-X and IMPALA in a single process, without Ray.
- CPU replay in Rust and GPU replay in JAX.

## Architecture

| Path                                                    | Contents                                                                                     | In the `jaxbl` wheel |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------- | -------------------- |
| [`src/jaxbl/`](src/jaxbl/)                              | Algorithms, math, and the protocols for environments, replay, loggers, and checkpoint stores | Yes                  |
| [`env_builder/`](env_builder/)                          | Gymnasium, EnvPool, and mjlab adapters                                                       | No                   |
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

### Measure performance

#### Throughput

Every runner ends training with a summary of its speed. This command measures a run without logging, evaluation, or test episodes:

```bash
uv run python -m experiments.cli.dpg --algo SAC --env Pendulum-v1 --steps 5000 --learning_starts 1000 \
  --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles
```

```text
Performance
  warmup       : 14.91 s, 8 compiles (7.03 s)
  steady state : 7.29 s, 274.4 env steps/s, 274.4 updates/s, 0 compiles (0.00 s)
  peak memory  : 242.8 MiB of 16374.0 MiB on NVIDIA GeForce RTX 4080 SUPER
```

- **Steady state:** it starts after the first whole log interval with updates, when every stage has been compiled, and ends with training. `qnet`, `dpg`, and `pg` set the interval with `--log_interval`; it is 200 learner iterations for APE-X and 10 for IMPALA. A shorter run reports that it did not reach the steady state. The performance monitor itself adds only two device synchronizations, at the start and the end of the steady state. The training loop keeps its own, such as periodic logging or IMPALA's wait for the accelerator. Periodic evaluations inside it count as training time, so turn them off with `--eval_num 0`.
- **Compiles:** the time includes tracing and loading from the persistent compilation cache.
- **Peak memory:** the highest use of accelerator memory by JAX since the process started. CPU runs omit it. It includes scratch buffers that XLA allocates while it compiles on a GPU, which can exceed what training needs (243 MiB instead of 7 MiB in the run above). The runners cache compiled programs, so to compare two setups, run each twice and use the second run.

| Option               | Effect                                                                                                                                                                                                                                                      |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--logger none`      | Writes no metrics, model files, or test video. With the other loggers, the summary is also logged under `performance/`.                                                                                                                                     |
| `--eval_num 0`       | Skips the periodic and the final evaluation of `qnet`, `dpg`, and `pg`. APE-X and IMPALA never evaluate and do not have this option.                                                                                                                        |
| `--skip_test`        | Skips the test episodes after training. APE-X and IMPALA accept it, but never run a test.                                                                                                                                                                   |
| `--strict_transfers` | Fails on an implicit transfer. On a CPU it only catches transfers from host to device, so check the other direction on a GPU.                                                                                                                               |
| `--strict_compiles`  | Fails when anything is compiled in the steady state, and names the function. Scheduled parameter resets and the annealed return horizon of BBF are allowed. TD7 and runs with `--use_checkpointing` can fail, because their training pulses vary in length. |

#### Trace a window of the run

`--profile_steps START:END` records part of the training with the JAX profiler and prints what limits it. All runners accept it, with or without a logger:

```bash
uv run python -m experiments.cli.dpg --algo SAC --env Pendulum-v1 --steps 5000 --learning_starts 1000 \
  --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles --profile_steps 4000:4100
```

```text
Profile of steps 4000:4100
  window       : 0.449 s, 100 env steps, 100 updates
  H2D copies   : 500 (5.00/env step, 5.00/update), 0.11 MiB, 0.77 ms
  D2H copies   : 920 (9.20/env step, 9.20/update), 25.68 MiB, 4.65 ms
  D2D copies   : 3757 (37.57/env step, 37.57/update), 40.21 MiB, 4.19 ms
  GPU active   : 1.8% of the window, idle 98.2%
  GPU kernels  : 5048 (50.48/env step, 50.48/update)
  dispatches   : 300 (3.00/env step, 3.00/update)
  host reads   : 920 (9.20/env step, 9.20/update), blocked 172.64 ms
  stages       : step.action 47.1%, step.env 1.0%, step.record 0.2%, train.sample 18.2%, train.update 27.8%, other 5.6%
```

START and END count like `--steps` in the [table of runners](#run-experiments): environment transitions for `qnet`, `dpg`, and `pg`, learner iterations for APE-X and IMPALA. The window opens and closes between iterations, so with several workers both ends round up to the next vector step. Start it after the warmup; the summary warns if something was compiled inside. A hundred to a few hundred iterations are enough, and longer traces take a lot of memory.

| Line                       | Meaning                                                                                                                                                                                                    |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `H2D`, `D2H`, `D2D copies` | Copies that the GPU performed from host to device, back, and within the device: their number, size, and duration. One array is at least one copy, so one `device_put` of a batch counts several times.     |
| `GPU active`               | Share of the window in which at least one kernel ran. Copies do not count.                                                                                                                                 |
| `GPU kernels`              | Kernels launched. A simulator that runs on the same GPU in this process counts as well, here and in the lines above.                                                                                       |
| `dispatches`               | Calls of compiled JAX functions, including those of a policy that acts on the CPU.                                                                                                                         |
| `host reads`               | JAX arrays read by the host, such as with `device_get`, and how long that blocked it. The time includes waiting for the computation.                                                                       |
| `stages`, `actor thread`   | How the thread that trains spent its time, and the actor thread of APE-X and IMPALA. `train.sample` includes the wait for rollouts. Dispatch is asynchronous, so a stage can wait for the work of another. |

- **Cost:** the window waits for the device once at each end. Tracing slows the steps inside it, and XLA launches kernels one by one instead of in command buffers. Take the throughput from the steady state, which leaves the window out.
- **Trace files:** they are kept in the run directory, or in `--profile_dir`, and the summary prints the path. Open them with [XProf](https://github.com/openxla/xprof). `--logger none` discards the trace unless `--profile_dir` is given.
- **CPU runs:** they report the dispatches, host reads, and stages only.
- **Sweeps:** quote the window in YAML, as in `profile_steps: "4000:4100"`.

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

mjlab actions are continuous, so the Q-Net family cannot use it.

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
