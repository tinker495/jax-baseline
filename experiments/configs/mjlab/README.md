# mjlab Experiment Examples

[English](README.md) | [한국어](../../../docs/ko/mjlab.md)

These examples follow the environments and PPO settings of the **official v1.6.0 release**, matching this repository's `mjlab>=1.6,<1.7` dependency. The PPO examples below are starting points that translate the official RSL-RL settings into the arguments of this repository's JAX PPO. Because that is a separate PPO implementation, reproducing the official training results is not guaranteed. You can extend the existing flat-terrain locomotion to rough terrain, or switch the control task to Cartpole or YAM for comparison.

## PPO

| PPO example                          | Environment ID                                     | Recommended use                                                                                      | Source of the official PPO settings                                                                     |
| ------------------------------------ | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| [Cartpole](pg_mjlab_cartpole.yaml)   | `Mjlab-Cartpole-Balance`, `Mjlab-Cartpole-Swingup` | Compare balancing and swing-up with a small model; the two environments run in sequence              | [Cartpole](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/cartpole/cartpole_env_cfg.py) |
| [Go1 rough](pg_mjlab_go1_rough.yaml) | `Mjlab-Velocity-Rough-Unitree-Go1`                 | Compare terrain adaptation of quadruped locomotion, after the existing [Go1 flat](pg_mjlab_go1.yaml) | [Go1](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/velocity/config/go1/rl_cfg.py)     |
| [G1 rough](pg_mjlab_g1_rough.yaml)   | `Mjlab-Velocity-Rough-Unitree-G1`                  | Compare terrain adaptation of humanoid locomotion, after the existing [G1 flat](pg_mjlab_g1.yaml)    | [G1](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/velocity/config/g1/rl_cfg.py)       |
| [YAM lift](pg_mjlab_yam.yaml)        | `Mjlab-Lift-Cube-Yam`                              | Train a robot arm to lift a cube from state observations                                             | [YAM](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/manipulation/config/yam/rl_cfg.py) |

Cartpole is an mjlab environment with continuous effort actions and a smooth reward. The registered IDs, and the PPO settings shared by flat and rough, are in the [Cartpole registration](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/cartpole/__init__.py), [Go1 registration](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/velocity/config/go1/__init__.py), [G1 registration](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/velocity/config/g1/__init__.py), and [YAM registration](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/manipulation/config/yam/__init__.py).

The recommended values shared by all PPO examples are:

- Adam with a learning rate of `0.001`, adapted to a target KL of `0.01`;
- `gamma: 0.99`, `lamda: 0.95`, and `epoch_num: 5`;
- each rollout split into four minibatches;
- a policy and value clip of `0.2`, and a gradient norm limit of `1.0`.

The new PPO examples normalize advantages over the whole rollout, like the official defaults, and therefore use `gae_normalize_scope: batch`. To compare them directly with the existing flat examples, which use `minibatch`, match the condition with `--set gae_normalize_scope=batch`. The current `pg` CLI has no options for the official initial Gaussian standard deviation of `1.0` and value loss coefficient of `1.0`, so the examples use the defaults of the local PPO implementation. See the [official PPO configuration contract](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/rl/config.py) and the [local PG options](../../cli/pg.py).

| Example       | Actor/critic hidden layers and activation | Observation RMS | Entropy | `worker` | `batch` | `mini_batch` | Official iterations | `steps`       |
| ------------- | ----------------------------------------- | --------------- | ------- | -------- | ------- | ------------ | ------------------- | ------------- |
| Cartpole each | 64, 64 · ELU                              | Off             | 0.01    | 1,024    | 32      | 8,192        | 500                 | 16,384,000    |
| Go1 rough     | 512, 256, 128 · ELU                       | On              | 0.01    | 4,096    | 24      | 24,576       | 10,000              | 983,040,000   |
| G1 rough      | 512, 256, 128 · ELU                       | On              | 0.01    | 4,096    | 24      | 24,576       | 30,000              | 2,949,120,000 |
| YAM lift      | 512, 256, 128 · ELU                       | On              | 0.005   | 4,096    | 24      | 24,576       | 5,000               | 491,520,000   |

In `pg`, `batch` is the rollout length of one environment, and `mini_batch` is the number of samples in one update. The values above are converted as `mini_batch = worker × batch / 4` and `steps = worker × batch × official iterations`. The Cartpole budget applies to each environment. The 4,096 environments follow the [official G1 training example](https://github.com/mujocolab/mjlab/blob/v1.6.0/README.md#training-examples). The 4,096 for Go1 and YAM and the 1,024 for Cartpole are choices made for these examples, not optimal values for a particular GPU. The examples keep the environment's default episode length and curriculum. They leave `env_observation_key` unset, so the actor and critic receive their own observations.

### Running

Use Python 3.11–3.13 and an NVIDIA GPU, and run from the repository root. After installing the required dependency group and extra, use `--no-sync` to keep that installation unchanged.

```bash
uv sync --group mjlab --extra cuda12
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_cartpole.yaml --dry-run
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_cartpole.yaml
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_yam.yaml
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_go1_rough.yaml
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_g1_rough.yaml
```

`--dry-run` shows the commands, the arguments, and the model JSON. It does not create environments or check that training converges. Add `--set logger=tensorboard` if you only need local logs. Logs go to `runs/mjlab/` by default, and the settings and seed of each run are saved in `run.json`.

If the GPU runs out of memory, reduce the number of environments and the minibatch size together. This Go1 example keeps four minibatches and 10,000 iterations:

```bash
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_go1_rough.yaml --set worker=1024 --set mini_batch=6144 --set steps=245760000
```

The seed is fixed at `0`. To compare results, repeat with `--set seed=1` and `--set seed=2` in the same environment with the same budget, and look at both the evaluation reward and its variance.

## FlashSAC

FlashSAC examples are available for the same environments. They are starting points translated from the existing [Go1 flat](flashsac_mjlab_go1.yaml) and [G1 flat](flashsac_mjlab_g1.yaml) configs and the [official FlashSAC settings for GPU simulators](https://github.com/Holiday-Robot/FlashSAC/blob/87edc9061150ae9e962dd84e6544e27a1554b3ab/scripts/run_isaaclab.sh). Their environments, observation layout, and buffer size differ from the official IsaacLab benchmark, and they are not recommendations tuned for these mjlab environments.

| FlashSAC example                           | Environment                        | `steps` per environment | GPU `buffer_size` |
| ------------------------------------------ | ---------------------------------- | ----------------------- | ----------------- |
| [Cartpole](flashsac_mjlab_cartpole.yaml)   | Balance and Swingup in sequence    | 50,000,896              | 1,000,000         |
| [Go1 rough](flashsac_mjlab_go1_rough.yaml) | `Mjlab-Velocity-Rough-Unitree-Go1` | 50,000,896              | 1,000,000         |
| [G1 rough](flashsac_mjlab_g1_rough.yaml)   | `Mjlab-Velocity-Rough-Unitree-G1`  | 50,000,896              | 1,000,000         |
| [YAM lift](flashsac_mjlab_yam.yaml)        | `Mjlab-Lift-Cube-Yam`              | 50,000,896              | 1,000,000         |

The FlashSAC examples share these settings:

- `worker: 1024`, `train_freq: 1024`, `gradient_steps: 2`, `batch: 2048`, `learning_starts: 100000`, `n_step: 3`, and `gamma: 0.99`.
- Once training starts, each vector step performs two critic updates and, with `actor_update_period: 2`, one actor update.
- The Adam learning rate decays from `0.0003` to `0.00015` on a cosine schedule.
- They use the existing FlashSAC ReLU residual models (actor 128×2, critic 256×2), `target_update_tau: 0.01`, `ent_coef: auto_0.01`, `sigma_target: 0.15`, and reward normalization.
- They use neither observation RMS normalization nor prioritized replay.

To account for the large observations of the rough environments, the new examples reduce the official replay of 10 million transitions to 1 million. If GPU memory allows, adjust it with an override such as `--set buffer_size=5e6`. When you change `worker`, set `train_freq` to the same value to keep the number of updates per vector step. To compare sample efficiency with PPO, also match the total transition budget with `--set steps=...`.

```bash
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/flashsac_mjlab_cartpole.yaml --dry-run
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/flashsac_mjlab_cartpole.yaml
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/flashsac_mjlab_go1_rough.yaml
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/flashsac_mjlab_g1_rough.yaml
uv run --no-sync python -m experiments.cli.exp experiments/configs/mjlab/flashsac_mjlab_yam.yaml
```

## Environments Not Included Yet

- **Image observations:** `Mjlab-Lift-Cube-Yam-Rgb`, `Mjlab-Lift-Cube-Yam-Depth`, and `Mjlab-Multi-Cube-Seg-Yam` officially use `SpatialSoftmaxCNNModel`, which combines images with state. Changing only the environment ID of the current MLP examples cannot reproduce that setup, so they are on hold. See the [image observation settings](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/manipulation/config/yam/env_cfgs.py) and the [image PPO model](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/manipulation/config/yam/rl_cfg.py).
- **Motion tracking:** `Mjlab-Tracking-Flat-Unitree-G1` and `Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation` need a motion NPZ file in mjlab format. They remain candidates until the environment setup of this repository accepts an input equivalent to `--env.commands.motion.motion-file` or `--registry-name` of the official `train` command. See the [official motion input](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/scripts/train.py#L67-L92) and [motion preparation](https://github.com/mujocolab/mjlab/blob/v1.6.0/docs/source/training/motion_imitation.rst).
