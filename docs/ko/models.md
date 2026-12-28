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
