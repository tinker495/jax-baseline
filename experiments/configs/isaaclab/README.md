# Isaac Lab Experiments

This guide runs the Isaac Lab tasks of [FlashSAC's benchmark](https://github.com/Holiday-Robot/FlashSAC/blob/87edc9061150ae9e962dd84e6544e27a1554b3ab/scripts/run_isaaclab.sh) with `--env_backend isaaclab`. The first target is `Isaac-Velocity-Flat-G1-v0`, headless. It is a different task from [mjlab's G1](../mjlab/README.md): do not compare their returns.

> \[!NOTE\]
> Verified with Isaac Sim and PhysX on CUDA (RTX 4080 SUPER, 16 GiB): Cartpole with training and evaluation simulators side by side, G1 step by step against FlashSAC's own wrapper, and a short G1 FlashSAC training with 1,024 environments at 35,000 environment steps per second, without implicit transfers or late compilations. A full-length G1 training and its return are not verified yet.

## Supported Versions

| Component     | Required                                                      | Checked by                           | Tested with                      |
| ------------- | ------------------------------------------------------------- | ------------------------------------ | -------------------------------- |
| Platform      | Linux, x86-64                                                 | Adapter, before Isaac Sim starts     | Ubuntu 22.04                     |
| Python        | 3.12                                                          | Isaac Sim's package, at installation | 3.12.16                          |
| Isaac Sim     | 6.0.x                                                         | Adapter, before Isaac Sim starts     | 6.0.0.1                          |
| Isaac Lab     | package `isaaclab` 6.1.14, which is tag `v3.0.0-beta2.patch1` | Adapter, before Isaac Sim starts     | same                             |
| JAX           | 0.12.2 or later with a CUDA plugin, for `--env_jax_arrays`    | Adapter, before and after the start  | 0.12.2, CUDA 12 plugin           |
| PyTorch       | sees the GPU of `--env_device`                                | Adapter, after the start             | 2.11.0, CUDA 12.8                |
| Warp, Newton  | what Isaac Lab installs                                       | Not checked                          | 1.13.0, 1.2.1                    |
| NVIDIA driver | what Isaac Sim accepts; 6.0 recommends 580.95.05              | Isaac Sim, at its start              | 580.196.07 (development machine) |

The adapter pins the versions because it overrides `ManagerBasedRLEnv._reset_idx`:

- Isaac Lab 2.x needs Python 3.10 or 3.11, and this repository needs 3.12 or later.
- Isaac Lab 3.0.0 and later need Isaac Sim 6.2.

## Setup

Isaac Sim pins exact versions of many packages, so it needs its own virtual environment, not `uv sync`. Run from the repository root. The environment takes about 27 GiB.

```bash
VENV=$PWD/runs/venvs/isaaclab
SRC=$PWD/runs/venvs/isaaclab-src
git clone --filter=blob:none --branch v3.0.0-beta2.patch1 https://github.com/isaac-sim/IsaacLab "$SRC"
uv venv --python 3.12 --seed "$VENV"

cat > runs/venvs/requirements.in <<END
isaacsim[all,extscache]==6.0.0.1
torch==2.11.0
torchvision==0.26.0
-e $SRC/source/isaaclab
-e $SRC/source/isaaclab_assets
-e $SRC/source/isaaclab_tasks
-e $SRC/source/isaaclab_physx[newton]
-e $SRC/source/isaaclab_newton[all]
-e $SRC/source/isaaclab_contrib
-e $SRC/source/isaaclab_ovphysx
-e $SRC/source/isaaclab_visualizers
hydra-core
-e $PWD[cuda12]
jax==0.12.2
flax
flashbax>=0.1.3,<0.2
ferrb @ git+https://github.com/tinker495/ferrb@v0.2.0
python-dotenv
pyyaml
tensorboardX
tqdm
pytest
END

# Isaac Sim and Isaac Lab pin different versions of these packages.
cat > runs/venvs/overrides.txt <<END
coverage==7.6.1
pillow==12.2.0
newton[sim]==1.2.1
warp-lang==1.13.0
typing_extensions==4.12.2
END

uv pip install --python "$VENV/bin/python" --link-mode copy \
  -r runs/venvs/requirements.in --override runs/venvs/overrides.txt \
  --extra-index-url https://pypi.nvidia.com \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match --prerelease=allow
```

- **Copies, not links:** `--link-mode copy` keeps files that Isaac Sim writes out of the uv cache and out of other environments.
- **License:** Isaac Sim asks for its [license](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) at the first import. Read it, then answer the prompt once or set `OMNI_KIT_ACCEPT_EULA=YES`. A run without a terminal stops until you do.
- **CUDA libraries:** if the shell sets `LD_LIBRARY_PATH` to a system CUDA such as `/usr/local/cuda/lib64`, start Python with `env -u LD_LIBRARY_PATH`. PyTorch and JAX bring their own CUDA libraries, and the system's would replace them.
- **Assets:** robots load from NVIDIA's public asset server at startup, so the machine needs network access. For a local copy, change `persistent.isaac.asset_root.cloud` in Isaac Lab's `apps/isaaclab.python.kit`.

## Running

```bash
runs/venvs/isaaclab/bin/python -m experiments.cli.exp experiments/configs/isaaclab/flashsac_isaaclab_g1.yaml --dry-run
XLA_PYTHON_CLIENT_PREALLOCATE=false runs/venvs/isaaclab/bin/python -m experiments.cli.exp \
  experiments/configs/isaaclab/flashsac_isaaclab_g1.yaml --set buffer_size=5e6
```

- **Memory:** the recipe's 10,000,000 transitions take 10.6 GiB on their own, which a 16 GiB GPU does not hold next to a simulator. `buffer_size=5e6` takes 5.3 GiB and fits, see the table below. Give both implementations the same size and record the result as a reduced comparison. Without `XLA_PYTHON_CLIENT_PREALLOCATE=false`, JAX reserves 75% of the memory up front.
- **Startup checks:** the adapter checks the versions, the device, and that the assets are reachable. Each simulator prints the free memory at its start and warns below 3 GiB, about what one G1 simulator with 1,024 environments takes. The training simulator starts before the replay and the networks exist and says that an evaluation adds a second simulator.
- **Workers:** at least 2. One worker is not supported.
- **Video:** the final test runs without video.

GPU memory of G1 with 1,024 environments, measured on an RTX 4080 SUPER without preallocation:

| Process or run                                                | GPU memory |
| ------------------------------------------------------------- | ---------- |
| One simulator                                                 | 3.0 GiB    |
| Training with `buffer_size=5e6`, before the first evaluation  | 12.1 GiB   |
| Training with `buffer_size=5e6`, from the first evaluation on | 15.0 GiB   |

The last row leaves about 1 GiB of a 16 GiB GPU, so close other programs that use it.

## Behavior

### Episode ends

Isaac Lab resets finished episodes inside `step()` and returns the observation after the reset. The adapter observes the scene right before that reset:

- **`get_result()`** returns the finished episode's own last observation, for terminations and time-outs. Time-out bootstrapping uses it.
- **`current_obs()`** returns the new episode's first observation.
- **Stale caches:** this Isaac Lab version caches the base's tilt and velocity for one time step and does not refresh them at a reset. Unpatched, a new episode's first observation contains the finished episode's motion. The adapter clears these caches.
- **Commands and pushes:** the terminal observation shows the command of the finished step, before Isaac Lab updates commands and applies interval events.
- **Random stream:** the extra observation draws noise, so a seeded run departs from unpatched Isaac Lab at the first reset.

The adapter refuses tasks whose terminal observation it cannot provide: direct workflows, observation histories, and class-based observation terms, modifiers, or noise models.

### Observations

| Observation groups | Option                      | Actor sees         | Critic sees           |
| ------------------ | --------------------------- | ------------------ | --------------------- |
| `policy`           | none                        | `policy`           | `policy`              |
| `policy`, `critic` | none                        | `policy`           | `critic`              |
| `policy`, `critic` | `--env_share_actor_obs`     | `policy`           | `policy` and `critic` |
| any                | `--env_observation_key KEY` | the selected group | the selected group    |

Other groups are refused unless you select one. `--env_share_actor_obs` matches FlashSAC's `asymmetric_observation=true`. With `false`, as in its recipe, FlashSAC gives both groups to both networks, which has no equivalent here. The G1 task only has `policy` (123 values), so there both networks of both implementations see the same input.

### Data path

With `--env_jax_arrays`, each result is copied once on the GPU and handed to JAX through DLPack. The host does not wait for the copy: JAX's stream waits for PyTorch's on the device. A stress test with a busy PyTorch stream found no corrupt value in 900 steps with this handoff, and corrupt values without it (JAX 0.12.2, PyTorch 2.11.0). JAX 0.10.0 did read unfinished copies, so the adapter refuses versions before 0.12.2. It never uses `jax.dlpack.from_dlpack(copy=True)`, which crashed the process in the same test.

### Evaluation

Evaluation runs in a second process with its own simulator and random generators, seeded with the training seed + 1. One process can hold only one simulation, and PhysX does not expose the contact solver state that an exact restore would need, so `--env_reuse_for_eval` is refused. The cost is the memory and startup time of a second simulator, and data that passes through host memory. Per evaluation step, the training process downloads the actions and uploads only the observation for the next action; the simulator's process uploads the actions and downloads each result array. Rewards, flags, and successors stay in NumPy, because the evaluation loop reads them on the host. Training steps are not affected.

The second simulator starts at the first evaluation and then stays until the run ends:

- **Periodic evaluation** (`--eval_num` above 0) first evaluates at step 0, so a second simulator that does not fit into memory stops the run before training.
- **`--eval_num 0 --skip_test`** never starts it. Such a run, for example a performance audit, uses one simulator.
- **`--eval_num 0` alone** starts it only for the final test, so a failure to start appears after training.

The evaluation process has 15 minutes to start, and 2 minutes each to take a request and to answer it. A process that hangs or dies is ended and stops the run with an error.

## Differences from FlashSAC's Wrapper

| Item                                          | FlashSAC                                             | This repository                                |
| --------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------- |
| Successor at episode ends                     | The next episode's first observation                 | The finished episode's last observation        |
| Base motion in an episode's first observation | Left over from before the reset                      | The new episode's own                          |
| Evaluation                                    | Resets the training environment                      | Separate process; training continues untouched |
| Data path                                     | NumPy: GPU → CPU → GPU at every step                 | DLPack, on the GPU                             |
| Mixed precision                               | float16 autocast with a GradScaler                   | float32                                        |
| Actions                                       | Clipped to \[-1, 1\], times a bound (1; Franka 3)    | Same                                           |
| Initial episode steps                         | Random at every full reset, except before evaluation | Same                                           |
| Episode, decimation                           | 1,000 steps of 20 ms, 4 physics steps each           | Same, from the task                            |

FlashSAC pins Isaac Lab 2.1.0 or 2.3.0. The G1 task changed since: in `v3.0.0-beta2.patch1`, unlike 2.3.0, robots are pushed at intervals and start episodes with a random base velocity. Results are comparable only if both implementations run on the same Isaac Lab version.

## Tests

`tests/test_isaaclab_env.py` specifies the adapter with a fake simulator. It needs PyTorch, but no GPU and no Isaac Sim:

```bash
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu runs/venvs/isaaclab/bin/python -m pytest tests/test_isaaclab_env.py
```
