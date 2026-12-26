# Jax-Baseline

[English](../../README.md) | [한국어](README.md)

> 영문 정본: [README.md](../../README.md) — 내용이 다를 경우 영문 문서를 기준으로 합니다.

Jax-Baseline은 JAX로 작성한 강화학습 알고리즘 모음입니다. 두 부분으로 이루어집니다.

- **`jaxbl`** 은 설치할 수 있는 알고리즘 코어입니다. 순수 JAX로 작성되어 신경망 라이브러리에 상관없이 쓸 수 있고, `jax`, `numpy`, `optax`에만 의존합니다.
- **레퍼런스 구현**은 코어를 둘러싼 환경, Flax·Haiku 모델, replay 저장소, logger, 명령행 runner입니다. 이 저장소를 내려받아 사용합니다.

## 특징

- 가치 기반, actor-critic, 결정적·확률적 policy gradient 알고리즘을 같은 형식의 명령행 runner로 실행합니다.
- 학습 스텝을 JAX의 Just-In-Time(JIT) 컴파일로 실행하고, 호스트와 장치 사이의 전송은 명시적으로 처리합니다. `--strict_transfers`를 켜면 학습 중 암묵적 전송이 하나라도 생길 때, `--strict_compiles`를 켜면 워밍업 뒤에 컴파일이 생길 때 실행이 실패합니다.
- APE-X와 IMPALA를 Ray 없이 프로세스 하나에서 실행합니다.
- CPU replay는 Rust로, GPU replay는 JAX로 동작합니다.

## 아키텍처

| 경로                                         | 내용                                                                        | `jaxbl` wheel 포함 |
| -------------------------------------------- | --------------------------------------------------------------------------- | ------------------ |
| [`src/jaxbl/`](../../src/jaxbl/)             | 알고리즘, 수학 함수, 그리고 환경·replay·logger·체크포인트 저장소의 프로토콜 | 예                 |
| [`env_builder/`](../../env_builder/)         | Gymnasium, EnvPool, mjlab 어댑터                                            | 아니요             |
| [`model_builder/`](../../model_builder/)     | JSON 파일로 설정하는 Flax·Haiku 네트워크                                    | 아니요             |
| [`replay_memory/`](../../replay_memory/)     | 코어의 프로토콜을 따르는 replay 저장소                                      | 아니요             |
| [`experiments/cli/`](../../experiments/cli/) | 학습, YAML sweep, 대시보드 runner                                           | 아니요             |
| [`experiments/configs/`](configs.md)         | 미리 정의한 sweep과 네트워크 정의                                           | 아니요             |
| [`examples/`](../../examples/)               | 외부 환경·신경망 라이브러리 없이 코어만 쓰는 예제                           | 아니요             |

- **코어:** 알고리즘은 환경, 네트워크, optimizer, replay, logger를 호출자에게서 받습니다. [`examples/minimal_pure_jax_sac.py`](../../examples/minimal_pure_jax_sac.py)는 직접 작성한 환경, 순수 JAX 네트워크, NumPy replay 버퍼로 `jaxbl.SAC`를 학습합니다.
- **Replay:** CPU 메모리의 replay 버퍼는 모두 Rust로 작성한 [`ferrb`](https://github.com/tinker495/ferrb)가 맡고, GPU 메모리의 replay는 [Flashbax](https://github.com/instadeepai/flashbax)가 맡습니다. 로컬 `qnet`·`dpg` runner는 `--memory_backend {auto,cpu,gpu}`로 고릅니다. `auto`는 환경 관측이 놓인 장치를 따릅니다.
- **Sebulba APE-X·IMPALA:** 액터 스레드 하나가 모든 worker를 진행시키며 compiled 호출 한 번으로 행동을 고르고, 메인 스레드는 학습합니다. 모두 프로세스 하나에서 실행됩니다. GPU에서 학습하는 IMPALA는 관측이 이미지가 아니면 CPU에서 행동을 고릅니다. 작은 네트워크는 GPU를 한 번 왕복하는 것보다 CPU에서 더 빨리 끝나기 때문입니다.

## 설치

[uv](https://docs.astral.sh/uv/)와 Python 3.12 이상을 사용합니다. 저장소를 clone한 뒤 모든 명령을 저장소 루트에서 실행합니다.

### 코어만 설치

```bash
python -m pip install .
```

`jaxbl`과 `jax`, `numpy`, `optax>=0.2.5`만 설치하며 레퍼런스 구현은 설치하지 않습니다. uv 환경에서는 `uv sync --no-default-groups`가 같은 역할을 합니다.

### 레퍼런스 runner

`uv sync`는 코어와 함께 `dev`, `reference` 의존성 그룹을 `.venv`에 설치합니다. 이때 `ferrb`를 소스에서 빌드하므로 [Rust 툴체인](https://rustup.rs/) 1.93 이상이 필요합니다. 이 기본 그룹만으로 `CartPole-v1`, `Pendulum-v1` 같은 Gymnasium 고전 제어 환경을 학습할 수 있으며, APE-X와 IMPALA도 마찬가지입니다.

다른 환경과 선택 기능을 쓰려면 그룹을 추가해야 합니다. Box2D, Atari, MuJoCo 환경을 추가하고 테스트 영상을 녹화하려면 다음과 같이 설치합니다.

```bash
uv sync --group atari --group box2d --group mujoco --group other
```

| 그룹            | 필요한 경우                                            |
| --------------- | ------------------------------------------------------ |
| `atari`         | Atari 환경                                             |
| `box2d`         | Box2D 환경, 테스트 영상에 쓰는 고전 제어 환경의 렌더링 |
| `mujoco`        | Gymnasium MuJoCo 환경                                  |
| `other`         | `qnet`, `dpg`, `pg`가 학습 뒤에 녹화하는 테스트 영상   |
| `envpool`       | `--env_backend envpool`                                |
| `mjlab`         | `--env_backend mjlab`. Python 3.14 미만이 필요합니다.  |
| `haiku`         | `--model_lib haiku`                                    |
| `wandb`, `aim`  | `--logger wandb`, `--logger aim`                       |
| `dashboard`     | TensorBoard 뷰어                                       |
| `all-reference` | `mjlab`을 제외한 위의 모든 그룹과 CUDA 12용 JAX        |

- **테스트 영상:** `qnet`, `dpg`, `pg`는 최종 테스트를 녹화합니다. 녹화에 필요한 패키지가 없으면 학습 전에 설치 명령을 담은 경고를 출력하고, 테스트를 녹화 없이 실행합니다.
- **NVIDIA GPU:** `--extra cuda12`와 `--extra cuda13` 중 하나를 추가합니다. 둘은 함께 설치할 수 없습니다. `all-reference`에는 CUDA 12가 들어 있어 `cuda13`과 함께 설치할 수 없습니다. extra는 이 둘뿐이고 나머지는 모두 의존성 그룹입니다.
- **mjlab:** `other`, `all-reference`와 함께 설치할 수 없습니다. [mjlab 안내](mjlab.md)를 따릅니다.
- **Atari ROM:** 처음 Atari를 실행하기 전에 AutoROM으로 라이선스에 동의합니다.

```bash
uv run --group atari AutoROM --accept-license
```

## 빠른 시작

코어만 쓰는 예제를 학습합니다.

```bash
uv run python examples/minimal_pure_jax_sac.py
```

CartPole에서 DQN을 학습합니다. CPU에서 1분 안에 끝납니다.

```bash
uv run python -m experiments.cli.qnet --algo DQN --env CartPole-v1 --steps 10000 --eval_num 2 --eval_eps 5
```

Sebulba 방식으로 IMPALA PPO를 학습합니다.

```bash
uv run python -m experiments.cli.impala --algo PPO --env CartPole-v1 --worker 2 --batch 32 --sample_size 8 --steps 200
```

## 실험 실행

알고리즘 계열마다 runner가 따로 있습니다. `--help`를 붙이면 옵션 목록이 나옵니다.

| Runner                                | 알고리즘                                        | `--steps`의 단위 |
| ------------------------------------- | ----------------------------------------------- | ---------------- |
| `python -m experiments.cli.qnet`      | DQN, C51, QRDQN, IQN, FQF, SPR, BBF             | 환경 transition  |
| `python -m experiments.cli.dpg`       | DDPG, TD3, SAC, TQC, TD7, CrossQ, XQC, FlashSAC | 환경 transition  |
| `python -m experiments.cli.pg`        | A2C, PPO, TPPO, SPO                             | 환경 transition  |
| `python -m experiments.cli.apex_qnet` | APE-X DQN, C51, QRDQN, IQN                      | learner 반복     |
| `python -m experiments.cli.apex_dpg`  | APE-X DDPG, TD3                                 | learner 반복     |
| `python -m experiments.cli.impala`    | IMPALA A2C, PPO, TPPO, SPO                      | learner 반복     |

미리 정의한 sweep은 벤치마크와 환경별로 [`experiments/configs/`](configs.md)에 있습니다. `--dry-run`으로 미리 확인하고, 학습할 때는 이 옵션을 뺍니다.

```bash
uv run python -m experiments.cli.exp experiments/configs/atari/dqn_breakout.yaml --dry-run
```

Atari에서 Q-Net을 직접 실행하려면 다음 명령을 씁니다. `--algo`에는 DQN 대신 C51, QRDQN, IQN, FQF를 지정할 수 있습니다.

```bash
uv run python -m experiments.cli.qnet --algo DQN --env BreakoutNoFrameskip-v4 \
  --learning_rate 0.0002 --steps 5e5 --batch 32 --train_freq 1 --target_update 1000 \
  --model experiments/configs/models/mlp_512x1_relu.json \
  --final_eps 0.01 --learning_starts 20000 --gamma 0.995
```

로그는 기본적으로 TensorBoard 형식으로 `runs/`에 저장됩니다. 다음 명령으로 볼 수 있습니다.

```bash
uv run --group dashboard python -m experiments.cli.dashboard
```

logger와 로그 경로 설정은 [`.env.example`](../../.env.example)에 있습니다.

### 성능 측정

#### 처리량

모든 runner는 학습이 끝나면 속도 요약을 출력합니다. 다음 명령은 로그, 평가, 테스트 에피소드 없이 측정합니다.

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

- **정상 상태(steady state):** 업데이트가 있는 첫 로그 구간 하나가 온전히 지나 모든 단계가 컴파일된 뒤에 시작하고, 학습과 함께 끝납니다. 로그 간격은 `qnet`·`dpg`·`pg`에서는 `--log_interval`로 정하고, APE-X는 learner 반복 200회, IMPALA는 10회입니다. 이보다 짧은 실행은 정상 상태에 도달하지 못했다고 출력합니다. 성능 측정 자체가 추가하는 장치 동기화는 정상 상태의 시작과 끝, 두 번뿐입니다. 주기적 로깅이나 IMPALA의 가속기 대기처럼 학습 루프에 원래 있는 동기화는 이와 별개입니다. 그 안의 주기적 평가는 학습 시간에 포함되므로 `--eval_num 0`으로 끕니다.
- **컴파일(compiles):** 시간에는 tracing과 영구 컴파일 캐시에서 읽는 시간이 들어 있습니다.
- **최대 메모리(peak memory):** 프로세스가 시작된 뒤 JAX가 가속기 메모리를 가장 많이 쓴 값입니다. CPU 실행에서는 나오지 않습니다. XLA가 GPU에서 컴파일하면서 잡는 임시 버퍼도 들어가므로 학습에 필요한 양보다 클 수 있습니다(위 실행에서는 7 MiB가 아니라 243 MiB). 러너는 컴파일한 프로그램을 캐시에 저장하므로, 두 설정을 비교하려면 각각 두 번 실행하고 두 번째 값을 쓰세요.

| 옵션                 | 효과                                                                                                                                                                                                              |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--logger none`      | 지표, 모델 파일, 테스트 영상을 쓰지 않습니다. 다른 logger를 쓰면 요약이 `performance/` 아래에도 기록됩니다.                                                                                                       |
| `--eval_num 0`       | `qnet`·`dpg`·`pg`의 주기적 평가와 최종 평가를 건너뜁니다. APE-X와 IMPALA는 평가하지 않으므로 이 옵션이 없습니다.                                                                                                  |
| `--skip_test`        | 학습 뒤의 테스트 에피소드를 건너뜁니다. APE-X와 IMPALA도 받지만 원래 테스트를 하지 않습니다.                                                                                                                      |
| `--strict_transfers` | 암묵적 전송이 생기면 실패합니다. CPU에서는 호스트에서 장치로 가는 전송만 잡으므로 반대 방향은 GPU에서 확인합니다.                                                                                                 |
| `--strict_compiles`  | 정상 상태에서 컴파일이 일어나면 함수 이름을 알리며 실패합니다. 예정된 파라미터 리셋과 BBF의 return horizon 전환은 허용합니다. TD7과 `--use_checkpointing` 실행은 학습 pulse의 길이가 변하므로 실패할 수 있습니다. |

#### 실행 구간 추적

`--profile_steps START:END`는 학습의 일부를 JAX profiler로 기록하고, 무엇이 속도를 제한하는지 출력합니다. 모든 runner에서 logger가 있든 없든 쓸 수 있습니다.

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

START와 END의 단위는 [runner 표](#%EC%8B%A4%ED%97%98-%EC%8B%A4%ED%96%89)의 `--steps`와 같습니다. `qnet`·`dpg`·`pg`는 환경 전이 수, APE-X와 IMPALA는 learner 반복 수입니다. 구간은 반복과 반복 사이에서 열리고 닫히므로, 워커가 여럿이면 양 끝이 다음 벡터 스텝으로 올림됩니다. 워밍업이 끝난 뒤에 시작하세요. 구간 안에서 컴파일이 일어나면 요약이 알려 줍니다. 반복 백 번에서 수백 번이면 충분하고, 더 길게 기록하면 메모리를 많이 씁니다.

| 줄                         | 의미                                                                                                                                                                                           |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `H2D`, `D2H`, `D2D copies` | GPU가 실제로 수행한 호스트→장치, 장치→호스트, 장치 내부 복사의 횟수, 크기, 시간. 배열마다 한 번 이상 복사하므로 배치를 `device_put` 한 번으로 보내도 여러 번으로 셉니다.                       |
| `GPU active`               | 구간 중 커널이 하나라도 실행된 시간의 비율. 복사는 넣지 않습니다.                                                                                                                              |
| `GPU kernels`              | 실행한 커널 수. 같은 프로세스에서 같은 GPU를 쓰는 시뮬레이터의 작업도 이 줄과 위의 줄들에 포함됩니다.                                                                                          |
| `dispatches`               | 컴파일된 JAX 함수의 호출 수. CPU에서 행동하는 정책의 호출도 포함합니다.                                                                                                                        |
| `host reads`               | `device_get` 등으로 호스트가 읽은 JAX 배열 수와 그동안 멈춘 시간. 계산이 끝나기를 기다린 시간도 들어 있습니다.                                                                                 |
| `stages`, `actor thread`   | 학습하는 스레드와 APE-X·IMPALA의 actor 스레드가 시간을 쓴 곳. `train.sample`에는 rollout을 기다린 시간이 들어 있습니다. dispatch는 비동기라서 한 단계가 다른 단계의 작업을 기다릴 수 있습니다. |

- **비용:** 구간의 양 끝에서 장치를 한 번씩 기다립니다. 추적하는 동안에는 스텝이 느려지고, XLA가 커널을 command buffer로 묶지 않고 하나씩 실행합니다. 처리량은 이 구간을 빼고 계산하는 정상 상태의 값을 쓰세요.
- **추적 파일:** 실행 디렉터리나 `--profile_dir`에 남고, 요약에 경로가 나옵니다. [XProf](https://github.com/openxla/xprof)로 엽니다. `--logger none`이면 `--profile_dir`을 주지 않는 한 버립니다.
- **CPU 실행:** dispatch, 호스트 읽기, 단계만 보고합니다.
- **sweep:** YAML에서는 `profile_steps: "4000:4100"`처럼 따옴표로 감쌉니다.

## 구현 현황

- :heavy_check_mark: : 옵션으로 구현됨
- :white_check_mark: : 구현되어 있으며 논문처럼 기본으로 켜져 있음
- :x: : 구현되지 않았거나 해당 없음

### 지원 환경

| **이름**  | **Q-Net 계열**     | **Actor-Critic 계열** | **DPG 계열**       | **APE-X·IMPALA**   |
| --------- | ------------------ | --------------------- | ------------------ | ------------------ |
| Gymnasium | :heavy_check_mark: | :heavy_check_mark:    | :heavy_check_mark: | :heavy_check_mark: |
| EnvPool   | :heavy_check_mark: | :heavy_check_mark:    | :heavy_check_mark: | :x:                |
| mjlab     | :x:                | :heavy_check_mark:    | :heavy_check_mark: | :x:                |

mjlab의 행동은 연속값이므로 Q-Net 계열에서는 쓸 수 없습니다.

### 구현된 알고리즘

모든 알고리즘에 Flax 모델 빌더가 있습니다. Haiku 빌더는 BBF, CrossQ, XQC, FlashSAC을 제외한 알고리즘에 있습니다. SPR과 BBF는 이미지 관측이 필요합니다.

#### Q-Net 계열

| **이름**      | `Double`[^DOUBLE]  | `Dueling`[^DUELING] | `Per`[^PER]        | `N-step`[^RAINBOW] | `NoisyNet`[^NOISY] | `Munchausen`[^MUNCHAUSEN] | `Ape-X`[^APEX]     | `HL-Gauss`[^HL_GAUSS] |
| ------------- | ------------------ | ------------------- | ------------------ | ------------------ | ------------------ | ------------------------- | ------------------ | --------------------- |
| DQN[^DQN]     | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :heavy_check_mark: | :x:                   |
| C51[^C51]     | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :heavy_check_mark: | :heavy_check_mark:    |
| QRDQN[^QRDQN] | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :heavy_check_mark: | :x:                   |
| IQN[^IQN]     | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :heavy_check_mark: | :x:                   |
| FQF[^FQF]     | :heavy_check_mark: | :heavy_check_mark:  | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :x:                | :x:                   |
| SPR[^SPR]     | :white_check_mark: | :white_check_mark:  | :white_check_mark: | :white_check_mark: | :white_check_mark: | :heavy_check_mark:        | :x:                | :heavy_check_mark:    |
| BBF[^BBF]     | :white_check_mark: | :white_check_mark:  | :white_check_mark: | :white_check_mark: | :heavy_check_mark: | :heavy_check_mark:        | :x:                | :heavy_check_mark:    |

#### Actor-Critic 계열

| **이름**               | `Box`              | `Discrete`         | `IMPALA`[^IMPALA]                  |
| ---------------------- | ------------------ | ------------------ | ---------------------------------- |
| A2C[^A3C]              | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:                 |
| PPO[^PPO]              | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:[^APPO][^IMPACT] |
| Truly PPO(TPPO)[^TPPO] | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:                 |
| SPO[^SPO]              | :heavy_check_mark: | :heavy_check_mark: | :heavy_check_mark:                 |

IMPALA TPPO는 replay를 켜고(`--buffer_size`가 0보다 큼) 연속 행동을 쓸 때 간헐적으로 `NaN`이 발생할 수 있습니다. [#95](https://github.com/tinker495/jax-baseline/issues/95)를 참고하세요.

#### DPG 계열

| **이름**            | `Per`[^PER]                   | `N-step`[^RAINBOW] | `Ape-X`[^APEX]     | `Simba`[^SIMBA]    | `Simba-v2`[^SIMBAv2] |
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

`Simba`와 `Simba-v2`는 [모델 JSON](models.md)에서 선택하며 Flax backend가 필요합니다.

## 성능 비교

- [DQN 5M](../dqn_5m.md)
- [DQN 100K](../dqn_100k.md)
- [DPG](../dpg_comparison.md)
- [FlashSAC과 PyTorch 레퍼런스 비교 (Humanoid-v4, mjlab G1)](../flash_sac_implement.md)

## 기여

개발 환경 설정과 PR 기준은 [CONTRIBUTING.md](../../CONTRIBUTING.md)에, 엔지니어링 규칙은 [AGENTS.md](../../AGENTS.md)에 있습니다. 규칙의 한국어 요약은 [에이전트 가이드](agents-guide.md)에서 볼 수 있습니다.

## 라이선스

[MIT](../../LICENSE)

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
