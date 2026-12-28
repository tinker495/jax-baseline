# JSON 네트워크 설정

[English](../../experiments/configs/models/README.md) | [한국어](models.md)

> 영문 정본: [experiments/configs/models/README.md](../../experiments/configs/models/README.md) — 내용이 다를 경우 영문 문서를 기준으로 합니다.

YAML의 `actor_model`과 `critic_model`에서 각각 JSON 파일을 지정합니다.
Q-Net 계열은 `model`을 사용합니다.

```yaml
base:
  actor_model: ../models/mlp_512x3_relu.json
  critic_model: ../models/mlp_256x2_relu.json
```

## MLP

MLP의 `layers`는 순서대로 은닉층의 너비를 나타냅니다. `[512, 512, 512]`는
512 유닛 은닉층 세 개입니다. 입력 크기와 출력 헤드는 환경과 알고리즘에서 결정합니다.
`activation`에 문자열을 지정하면 모든 은닉층에 적용하고, 배열을 지정하면 각 층에
차례로 적용합니다. 배열 길이는 `layers`와 같아야 합니다.

```json
{
  "type": "mlp",
  "layers": [512, 256, 128],
  "activation": ["relu", "silu", "tanh"],
  "embedding_mode": "normal"
}
```

`layers: []`는 은닉층을 생략합니다. 모델 파일을 지정하지 않으면 CLI의
기본 네트워크를 사용합니다.
지원하는 활성화 함수는 `relu`, `tanh`, `elu`, `gelu`, `silu`, `sigmoid`,
`leaky_relu`, `identity`입니다. 너비는 양의 정수여야 하며 알 수 없는 키나
활성화 함수는 오류로 처리합니다.

TD7의 MLP에는 은닉층이 하나 이상 필요합니다. 첫 층의 너비는 해당 역할의
SALE 인코더와 입력 투영 너비에도 적용됩니다. SIMBAv2 TD7의 `blocks`는
인코더와 네트워크의 각 잔차 블록 구간에 동일하게 적용됩니다.

## 잔차 네트워크

SIMBA, SIMBAv2, FlashSAC의 잔차 네트워크는 `blocks` 배열에 각 블록의
출력 너비를 순서대로 지정합니다. `[512, 512]`는 출력 너비가 512인 블록 두 개입니다.
Flax의 DDPG, TD3, SAC, TQC, CrossQ, TD7에서 MLP, SIMBA, SIMBAv2는
JSON의 `type`으로 선택하며, actor와 critic에 서로 다른 구조를 사용할 수 있습니다.
XQC와 Haiku 빌더는 MLP를 사용합니다.

```json
{
  "type": "simba",
  "blocks": [512, 256],
  "activation": "relu",
  "embedding_mode": "normal"
}
```

`type`에는 `simba`, `simbav2`, `flashsac`을 사용할 수 있습니다.
`flashsac`은 FlashSAC 알고리즘의 블록입니다.
`blocks`는 양의 정수로 이루어진 비어 있지 않은 배열이어야 합니다.
첫 값은 입력 임베딩 너비도 결정하며, 마지막 값은 출력 헤드에 전달되는 너비입니다.
예시의 `[512, 256]`처럼 너비가 달라지는 구간에는 투영을 적용합니다.
별도의 `width` 필드와 정수 형태의 `blocks`, 빈 배열은 허용하지 않습니다.

관측값의 평균과 표준편차를 누적해 정규화하는 기능은 네트워크 구조와 독립적입니다.
`dpg`와 `pg`에서는 CLI의 `--obs_rms_norm` 또는 YAML의 `obs_rms_norm: true`로
설정하며 기본값은 꺼짐입니다. FlashSAC은 외부 관측 RMS 정규화를 지원하지 않습니다.

## 이미지 임베딩

이미지 관측의 인코더는 각 모델 JSON의 `embedding_mode`로 지정합니다.
기본값은 `normal`이며, Flax는 `normal`과 `resnet`을 지원하고 Haiku는
`normal`을 지원합니다. FlashSAC은 벡터 관측과 `normal` 설정만 허용합니다.
벡터 관측에는 이미지 인코더를 적용하지 않습니다.

```json
{
  "type": "mlp",
  "layers": [512, 256],
  "activation": "relu",
  "embedding_mode": "resnet"
}
```

`actor_model`의 설정은 `actor_` 및 공유 `unified_` 이미지에 적용됩니다.
`critic_model`의 설정은 critic 전용 `critic_` 이미지에 적용됩니다.
공유 이미지의 임베딩은 actor가 생성하며 critic도 같은 임베딩을 사용합니다.

공유 이미지의 인코더를 학습시키는 손실은 계열마다 다릅니다. `pg`와 `impala`에서는
critic 손실이 actor 손실과 함께 인코더를 학습시키며, 가중치는 `--val_coef`(기본값 0.25)입니다.
`dpg`에서는 critic 손실이 인코더를 학습시키지 않습니다.

### CNN 출력 투영층

Flax MLP에서 `visual_projection`을 지정하면 각 이미지의 CNN 출력을 평탄화한 뒤
이미지별로 독립된 밀집층과 활성화 함수를 적용합니다. 이후 다른 관측과 결합합니다.
`embedding_mode`와 마찬가지로 `unified_` 이미지의 투영층은 `actor_model`에서만
설정합니다. 벡터 관측에는 투영층을 적용하지 않습니다.

Atari PPO에서 `actor_model`과 `critic_model`을 모두
[mlp_visual_512_relu.json](../../experiments/configs/models/mlp_visual_512_relu.json)으로
지정하면 공유 이미지 하나에서 얻은 512개 특성을 두 선형 헤드가 함께 사용합니다.

```json
{
  "type": "mlp",
  "layers": [],
  "visual_projection": { "units": 512, "activation": "relu" }
}
```

`visual_projection`에 정수를 지정하면 모델의 `activation` 이름(기본값 `relu`)을
사용합니다. `activation`이 배열이면 위와 같이 객체로 지정합니다. 이 옵션을 생략하면
기존 구조와 체크포인트 형식이 유지됩니다.

Haiku와 공간 차원을 유지하는 SPR 및 BBF는 이 옵션을 지원하지 않습니다.
XQC는 이미지 인코더 내부의 밀집층에 단위 노름 제약을 적용할 수 없어 이 옵션을 허용하지 않습니다.

## 초기화

`init`이 없으면 각 빌더가 정한 초기 가중치를 그대로 사용합니다. 대부분 균등 분포 커널과
무작위 편향입니다. 모델 JSON에 `init`을 지정하면 층의 역할에 따라 초깃값을 바꿉니다.
파라미터를 만들 때 한 번만 적용하며, 파라미터의 형태와 컴파일된 학습 단계는 바뀌지 않습니다.

```json
{
  "type": "mlp",
  "layers": [512],
  "init": "orthogonal"
}
```

CNN 출력 투영층과 함께 쓰면 CleanRL의 Atari PPO 네트워크가 됩니다.
`actor_model`과 `critic_model`에 모두 사용합니다.

```json
{
  "type": "mlp",
  "layers": [],
  "visual_projection": { "units": 512, "activation": "relu" },
  "init": "orthogonal"
}
```

프리셋은 커널 초기화 함수의 이름이며, 참조 구현의 스케일을 함께 지정합니다.
두 프리셋 모두 편향을 0으로 설정합니다.

| 프리셋         | `conv_scale` | `hidden_scale` | `policy_scale` | `value_scale` | 참조                  |
| -------------- | ------------ | -------------- | -------------- | ------------- | --------------------- |
| `orthogonal`   | √2           | √2             | 0.01           | 1             | CleanRL PPO           |
| `lecun_normal` | 1            | 1              | 1              | 1             | Flax 기본값 (SBX TQC) |

프리셋의 일부를 바꾸려면 객체로 작성합니다. `kernel`은 필수이고, 나머지 키의 기본값은
해당 프리셋의 값입니다. 스케일은 커널에 곱하는 값이며 양수여야 합니다.

```json
{
  "type": "mlp",
  "layers": [256, 256],
  "init": {
    "kernel": "orthogonal",
    "bias": "zeros",
    "hidden_scale": 1.0,
    "value_scale": 0.5
  }
}
```

- `conv_scale`: 모든 합성곱 층. `embedding_mode`와 마찬가지로 공유 `unified_` 이미지의
  인코더와 그 `visual_projection`에는 `actor_model`의 `init`을 적용합니다.
- `hidden_scale`: 출력 헤드가 아닌 모든 dense 층. `visual_projection`, TD7의 인코더, IQN과 FQF의 임베딩,
  SPR과 BBF의 투영 층을 포함합니다.
- `policy_scale`: 행동 로짓 또는 정책의 평균과 표준편차 헤드, 그리고 분위수 비율을 제안하는
  FQF의 헤드.
- `value_scale`: critic이나 Q-네트워크의 가치, 분위수, 범주 로짓 헤드. dueling 네트워크의
  두 갈래를 모두 포함합니다. TQC와 QRDQN에서는 분위수 개수에 따라 작아지는 기본 범위를 대체합니다.
- `bias`: `zeros` 또는 `default`. `default`는 `init`이 없을 때 빌더가 사용하는 편향입니다.
  SAC, TQC, CrossQ의 표준편차 헤드는 두 경우 모두 편향 10을 유지합니다.
  이 편향이 초기 탐색의 크기를 정하기 때문입니다.

모델에 없는 역할의 스케일은 무시하므로 actor와 critic이 같은 파일을 사용할 수 있습니다.
noisy 층의 노이즈와 모든 정규화 층은 원래 초깃값을 유지합니다.

`init`은 Flax의 `mlp`와 `simba`에서 사용할 수 있습니다. SIMBAv2, FlashSAC, XQC는 커널을
단위 노름으로 정규화해 스케일이 효과가 없으므로 오류로 처리하며, Haiku 빌더에서도 오류입니다.

## 경로와 입출력

`exp`는 모든 모델 상대 경로를 **YAML 파일이 있는 디렉터리** 기준으로 해석합니다.
`--set actor_model=...` 등의 덮어쓰기에도 같은 기준을 적용합니다.
`pg`, `dpg`, `qnet`, `impala`, `apex_dpg`, `apex_qnet`을 직접 실행할 때는
현재 디렉터리를 기준으로 해석합니다.

모델 JSON을 검증하고 펼쳐진 설정과 실행 명령을 확인합니다.

```bash
uv run python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_go1.yaml --dry-run
```

정규화된 JSON을 파일로 내보내려면 출력 디렉터리를 지정합니다.
아래 명령은 학습을 실행하지 않고 `runs/models/001-actor_model.json` 등의 파일을
작성하며, 출력된 실행 명령도 내보낸 파일을 참조합니다.

```bash
uv run python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_go1.yaml --dry-run --export-models runs/models
```

내보낸 파일은 수정한 후 모델 입력으로 다시 사용할 수 있습니다.
`--export-models`의 출력 디렉터리는 현재 디렉터리를 기준으로 해석합니다.
`--dry-run`을 생략하면 내보낸 모델을 사용해 학습도 실행합니다.

한 번의 실행에서만 모델을 바꾸려면 `--set`을 사용합니다.

```bash
uv run python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_go1.yaml --dry-run --set actor_model=../models/mlp_256x2_relu.json
```
