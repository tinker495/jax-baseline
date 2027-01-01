# 시계열 관측 메모리 규약 (Timeseries Observation Memory Contract)

> 영문 정본: [docs/timeseries_memory.md](../timeseries_memory.md) — 내용이 다를 경우 영문 문서를 기준으로 합니다.

이 문서는 `jax-baseline`이 리플레이 배치와 롤아웃을 기존의 분리된 `(obses, nxtobses)` 쌍 대신 **단일 관측 시계열** `obs_series`와 **정적 디스크립터** `SeriesSpec`으로 통일한 이유, 얻는 이점, 정량적 개선 폭, 그리고 [`src/jaxbl/core/timeseries.py`](../../src/jaxbl/core/timeseries.py) 사용법을 안내합니다.

> 오프폴리시·온폴리시·IMPALA·APE-X 학습기는 모두 `obs_series`와 정적 `SeriesSpec`을 사용합니다. 전환 과정은 [#207](https://github.com/tinker495/jax-baseline/issues/207)에 기록되어 있습니다.

______________________________________________________________________

## 설계 철학

**경험은 시퀀스이고, 전이는 그 시퀀스를 잘라낸 뷰입니다.** 마르코프 전이 `(s_t, a_t, r_t, s_{t+1})`는 에이전트와 환경의 상호작용을 기술하는 수학적 정의일 뿐, 두 끝점을 별도의 배열로 저장하라는 요구가 아닙니다. 한 에피소드 안에서 에이전트가 받는 것은 `o_0, o_1, o_2, …`로 이어지는 하나의 관측 흐름이며, `obs`와 `next_obs`는 그 흐름에서 몇 스텝 간격으로 캡처한 두 장면입니다. 프레임 스택 역시 같은 흐름을 조금 더 넓게 캡처한 뷰에 지나지 않습니다.

따라서 이 규약은 메모리 보관과 호스트↔디바이스 전송, 정보 관리 자체를 **가공 전 원시(`raw`) 시계열** 형태로 유지하고, 뷰의 조립과 가공은 학습 연산 경계로 미룹니다. 여기서 `raw`란 저장 당시의 자료형과 시간 순서를 유지한 원형을 뜻합니다. 롤아웃과 리플레이는 이 시계열과 읽는 방법을 담은 정적 명세(`SeriesSpec`)만 넘기고, 프레임 스태킹·자료형 승격·정규화·증강은 컴파일된 학습 업데이트 안에서 수행합니다.

이 모델은 시간적 연속성의 경계도 정직하게 다룹니다. 시퀀스에서 이웃한 관측이 다음 상태가 되는 것은 같은 에피소드 안에서뿐이며, 리셋 시점에는 종료 관측과 새 에피소드의 첫 관측이 별개로 구분됩니다. 뷰가 경계를 넘지 않도록 `done` 플래그와 `filled`, `episode_starts` 마스크로 멈출 지점을 표시하고, `n`-step 리플레이처럼 멀리 떨어진 양 끝 상태만 필요한 전이에는 그 두 구간만 담습니다.

전송량·메모리·연산 절감은 별도의 편법이 아니라 이 데이터 모델에서 자연스럽게 따라 나오는 귀결입니다. 경험이 쌓이는 형태 그대로 관측을 유지해 두면, 여러 뷰가 겹치는 구간마다 사본을 만들지 않고 원본을 공유할 수 있기 때문입니다.

______________________________________________________________________

## 왜 `(obses, nxtobses)` 쌍을 단일 시계열로 바꿨는가?

기존의 `(obses, nxtobses)` 쌍 방식은 순서가 반대입니다. 두 뷰를 먼저 조립한 뒤 별도의 배열로 저장하고 전송하기 때문에, 겹치는 구간마다 파이프라인 전 단계가 비용을 치릅니다:

1. **프레임 스택 시각 전이 (`F = 4`, `n_step = 1`):** `obses`는 `[f_{t-3}, f_{t-2}, f_{t-1}, f_t]`, `nxtobses`는 `[f_{t-2}, f_{t-1}, f_t, f_{t+1}]`로 4장 중 3장이 완전히 겹칩니다. 그럼에도 호스트에서 스택을 두 번 조립해 PCIe로 **5장 대신 8장**을 보냅니다.
1. **시각 시퀀스 (`SPR` `K = 5`, `BBF` `K = 10`):** 스텝마다 겹치는 프레임을 통째로 복제해 **9장 대신 24장**(`SPR`), **14장 대신 44장**(`BBF`)을 전송하며, 스캔 전에 전체 청크를 `uint8 → float32`로 변환·증강하면서 VRAM이 4배로 부풉니다.
1. **온폴리시·IMPALA 롤아웃 (`T` 스텝):** 같은 에피소드 안의 연속된 스텝에서는 `obs_{t+1} == nxtobs_t`인데도 `(obses, nxtobses)`를 따로 저장해 **T + 1 대신 2T** 관측을 보관·전송하고, 크리틱도 **W(T + 1)행 대신 2WT행**을 두 번 평가합니다.
1. **프로듀서별 분기 난립:** 호스트 리플레이(`ferrb`), GPU 리플레이(`FlashbaxReplayBuffer`), `EpochBuffer`, 컴파일 XLA 롤아웃, `IMPALA RolloutQueue`가 각기 다른 언패킹·정규화·크리틱 평가 경로를 유지해야 했습니다.

______________________________________________________________________

## 공통 규약

모든 메모리·롤아웃 프로듀서는 관측을 **원본 저장 dtype 그대로**(`uint8` 또는 `float32`, 사전 정규화 금지) **단일 시간 축** `obs_series`으로 내보내고, 컴파일 타임 정적 디스크립터를 함께 전달합니다:

| 필드         | 형태                                                                            | JAX 구분                         |
| ------------ | ------------------------------------------------------------------------------- | -------------------------------- |
| `obs_series` | 저장 dtype의 `(rows, L_k, *entry_k)` 평면 `dict[str, Array]`                    | Traced 배열                      |
| `SeriesSpec` | 키 정렬된 `tuple[tuple[str, LeafView], ...]` (`@jax.tree_util.register_static`) | Static, hashable (배열 리프 0개) |

```python
@jax.tree_util.register_static
@dataclass(frozen=True, slots=True)
class LeafView:
    window: int = 1  # F >= 1: 마지막 축에 오래된 프레임부터 이어 붙일 연속 항목 수
    next_offset: int | None = (
        1  # int >= 1: 정적 다음 상태 이동량; None: 시퀀스(위치 인덱싱)
    )
```

### 핵심 설계 불변식

- **정적 파라미터 단 2개(`window`, `next_offset`):** 프로듀서 이름, 레이아웃 문자열 enum, `stride`, 동적 `offsets` 배열이 `ferrb`와 `jax-baseline` 어디에도 존재하지 않습니다.
- **모든 전이·롤아웃 추출은 `0 FLOPs` 정적 슬라이스:**
  - 비압축/벡터 전이와 모든 `(rows, T + 1)` 롤아웃은 `LeafView(1, 1)`을 사용합니다.
  - 압축 `n_step = 1` 전이는 `LeafView(F, 1)` (`L = F + 1`)을 사용합니다.
  - 압축 `n_step >= 2` 또는 `explicit_next` 전이는 `[s_t, s_{t+k}]`를 `L = 2F`에 배치해 정적 `LeafView(F, F)`로 읽습니다. 에피소드가 조기 종료(`k < n_step`)되어도 동적 `offsets` 없이 항상 정적 슬라이스로 처리되며 4× 저장 압축은 그대로 유지됩니다.
- **시퀀스는 `LeafView(F, None)` + `filled` 클램핑:** 에피소드가 일찍 끝나 `filled.sum()`을 넘어선 위치는 마지막 유효 상태로 클램핑되어 기존 tail-stack 패딩과 비트 단위로 일치합니다.
- **온폴리시·IMPALA 트렁케이션 부트스트랩 통일(#207):** 에피소드가 롤아웃 도중 트렁케이션되면 `t + 1` 슬롯에 종료 관측 대신 다음 에피소드의 리셋 관측이 들어오므로, 온폴리시 GAE와 IMPALA V-trace는 트렁케이션 스텝을 `V(s_t)`로 부트스트랩합니다(롤아웃 컷오프의 정확한 `V(s_T)`와 오프폴리시 리플레이의 정확한 `s_{t+1}^{terminal}`은 그대로 유지).
- **스캔 경계에서 압축 `uint8` 유지:** 추출 함수는 저장 dtype(`uint8`)을 유지하므로, 다중 업데이트·다중 에포크 `lax.scan`은 압축 `uint8`을 들고 있다가 실제 실행 중인 미니배치만 `float32` 변환·정규화·증강합니다.
- **왜 `jnp.einsum` 대신 정적 `LeafView`인가?** CPU XLA에서 `(64, 7, 84, 84, 1)` `uint8` (`F = 4`) 실측 비교:
  - **정적 슬라이스 (`LeafView`)**: `0 FLOPs`, 메모리 접근 `3.6 MB`, 출력 `1.8 MB`, `uint8` 유지, `NaN` 안전.
  - **동적 개더 (`LeafView` 시퀀스)**: `1,152 FLOPs`, 메모리 접근 `5.0 MB`, 출력 `1.8 MB`, `uint8` 유지, `NaN` 안전.
  - **직접 `jnp.einsum`**: `28,453,696 FLOPs`, 메모리 접근 `35.7 MB`, `float32` 승격(출력 `7.2 MB` + 임시 `12.7 MB`), 미사용 프레임의 `0 * NaN = NaN` **오염 누출**.

______________________________________________________________________

## 워크로드별 규약 및 정량 개선 효과

기존 `(obses, nxtobses)` 쌍 대비 관측 페이로드(배치·롤아웃당 전송/보유 바이트)와 크리틱 연산 절감량입니다:

| 프로듀서 / 워크로드                                                                    | `obs_series` 리프 형상                | `LeafView(window, next_offset)` |                             기존 대비 관측 페이로드 | 추가 이점                                                                                                     |
| -------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------: | --------------------------------------------------: | ------------------------------------------------------------------------------------------------------------- |
| 벡터 / 비압축 전이 (`ferrb`, `Flashbax`, `APE-X`, 모든 `n_step`)                       | `(B, 2, *obs)`                        |                        `(1, 1)` |                                양 끝점 2개만 (`0%`) | `0 FLOPs` 정적 슬라이스, GPU 링 개더 1회                                                                      |
| Atari `F=4` 전이, `n = 1` (`ferrb v0.3.0`, `Flashbax`, `APE-X`)                        | `(B, 5, H, W, C)`                     |                        `(4, 1)` |                         **−37.5%** (`8 → 5` 프레임) | 4× 리플레이 RAM/VRAM 압축, `0 FLOPs` 슬라이스                                                                 |
| Atari `F=4` 전이, `n ≥ 2` 또는 `explicit_next` (압축)                                  | `(B, 8, H, W, C)`                     |                        `(4, 4)` |                                            H2D `0%` | 4× 리플레이 RAM/VRAM 압축, `0 FLOPs` 슬라이스, `offsets` 제거                                                 |
| `SPR` (`K = 5`, `F = 4`) 압축 시퀀스                                                   | `(B, 9, H, W, C)`                     |                     `(4, None)` |                        **−62.5%** (`24 → 9` 프레임) | 미니배치 단위 변환·증강 (`uint8` 스캔)                                                                        |
| `BBF` (`K = 10`, `F = 4`) 압축 시퀀스                                                  | `(B, 14, H, W, C)`                    |                     `(4, None)` |                       **−68.2%** (`44 → 14` 프레임) | 미사용 타임스텝 생략, 청크 VRAM 4× 절감                                                                       |
| 혼합 관측 딕셔너리 (`pixels` `F=4, n=1` + `proprio` `F=1, n=1`)                        | `pixels:(B,5,...)`, `proprio:(B,2,D)` | `pixels:(4,1)`, `proprio:(1,1)` |                                           키별 최적 | 하나의 공통 규약으로 혼합 관측 처리                                                                           |
| 온폴리시 `EpochBuffer` + `DeviceEpochState` + `_compiled_rollout` (`A2C/PPO/SPO/TPPO`) | `(W, T + 1, *obs)`                    |                        `(1, 1)` |                        **−48% ~ −50%** (`2T → T+1`) | 크리틱 평가 행 수 ~2배 감소, Breakout 115.6 MB `f32` 복사 제거, 네이티브 시뮬레이터 `auto_reset` 활성화(#205) |
| `IMPALA` `RolloutQueue` (`IMPALA`, `IMPALA_PPO/SPO/TPPO`)                              | `(S, T + 1, *obs)`                    |                        `(1, 1)` |                        **−48% ~ −50%** (`2T → T+1`) | 크리틱 평가 행 수 ~2배 감소, 액터→러너 큐 RAM 절반                                                            |
| 단일 프레임 Atari 롤아웃 (`episode_starts`, Wave 4 #216)                               | `(rows, T + F, H, W, 1)`              |                        `(4, 1)` | **−85.9% ~ −87.1%** (`T=32` 기준 `256 → 36` 프레임) | 온폴리시와 Gymnasium IMPALA에 적용. EnvPool IMPALA는 큐에서 리셋 전용 행을 건너뛰므로 전체 스택 저장          |

Atari에서 `episode_starts`는 첫 프레임을 반복해 스택을 채우는 위치를 표시합니다. `EpochBuffer`, `DeviceEpochState`, `_compiled_rollout`은 리셋 전용 행을 보존하므로 EnvPool에서 목숨을 잃은 뒤에도 스택에 남는 프레임을 복원할 수 있습니다.

관측 정규화를 쓰지 않으면 온폴리시 롤아웃은 행동 시점 상태에 대한 크리틱의 `values` `(W, T)`도 저장합니다. 이 값은 정책의 CNN 연산 한 번을 함께 쓰므로, 업데이트는 마지막 부트스트랩 상태만 평가합니다. `obs_rms_norm`을 켜면 업데이트가 통계를 먼저 갱신하므로 `T + 1`개 상태를 모두 평가합니다. 액터에 `encode`가 없는 사용자 정의 모델도 크리틱에 PRNG 키가 필요할 수 있으므로 업데이트가 모든 상태를 평가합니다.

______________________________________________________________________

## 핵심 API 빠른 안내

모든 헬퍼는 [`src/jaxbl/core/timeseries.py`](../../src/jaxbl/core/timeseries.py)와 [`src/jaxbl/core/replay_protocol.py`](../../src/jaxbl/core/replay_protocol.py)에 있습니다:

```python
from jaxbl.core.timeseries import (
    LeafView,
    SeriesSpec,
    evaluate_series_values,
    extract_and_augment,
    extract_and_normalize,
    extract_obs_pair,
    extract_windows,
)

# 1. 프로듀서의 series_spec() 매핑으로 정적 스펙 생성 (고유 스펙당 XLA 컴파일 1회).
spec = SeriesSpec.from_mapping({"pixels": (4, 1), "state": (1, 1)})

# 2. 오프폴리시 전이: 0-FLOP 정적 슬라이스로 (obses, nxtobses) 추출 (저장 dtype 유지).
obses, nxtobses = extract_obs_pair(batch["obs_series"], spec)

# 3. 시퀀스 (SPR / BBF): 필요한 타임스텝만 추출·증강 (`filled` 클램핑 적용).
seq_spec = SeriesSpec.from_mapping({"pixels": (4, None)})
used_obs = extract_and_augment(
    batch["obs_series"],
    seq_spec,
    positions=range(6),
    key=aug_key,
    augment_fn=aug,
    filled=batch["filled"],
)

# 4. 온폴리시 & IMPALA 롤아웃: (rows, T + 1, *obs)에 대해 크리틱 단일 배치 평가.
rollout_spec = SeriesSpec.from_mapping({"unified_obs": (1, 1)})
values, next_values = evaluate_series_values(
    critic_fn, batch["obs_series"], rollout_spec
)
```

### 함수 요약

- **`LeafView(window=1, next_offset=1)` / `SeriesSpec`**: `jax.jit(..., static_argnames=...)`에 바로 넣을 수 있는 불변·정렬·0-리프 정적 PyTree입니다(동일 스펙 재호출 시 재컴파일 0회 검증).
- **`extract_windows(series, spec, positions, *, filled=None, episode_starts=None)`**: 정수·정수 시퀀스·traced 배열 위치에서 상태를 추출합니다. 윈도우 덧셈 전 `int32`로 확장해 `window = 255`에서도 오버플로가 없으며 저장 dtype을 유지합니다.
- **`extract_obs_pair(series, spec)`**: 전이 배치를 정적 슬라이스로 `(obses, nxtobses)`로 분해합니다.
- **`extract_and_normalize(...)` / `extract_and_augment(...)`**: 윈도우를 추출하고 필요 시 `uint8 → float32 / 255.0` 변환 후, 스택이 완성된 상태에서 키별 정규화(`obs_apply`) 또는 증강을 적용합니다.
- **`evaluate_series_values(value_fn, series, spec, *, episode_starts=None, batch_size=None, valid=None)`**: `(rows, states)`를 단일 배치로 펼쳐 크리틱을 한 번만 호출하고 `(values[:, :-1], values[:, 1:])`를 반환합니다. `batch_size`를 지정하면 크리틱이 상태를 그 수만큼씩 나눠 읽으므로 `uint8` 롤아웃 전체가 한꺼번에 `float32`로 변환되지 않습니다. 선택적 `valid` 마스크는 스택을 복원한 뒤 유효하지 않은 상태를 0으로 채웁니다.
- `EpochBuffer.add`는 매 스텝 현재 관측을 저장합니다. `finish(final_obs)`로 마지막 관측을 한 번 전달한 뒤 `get_series()`로 롤아웃을 가져옵니다. `DeviceEpochState`와 `_compiled_rollout`도 같은 형식을 사용합니다.
- `ferrb >= 0.3.0`과 `FlashbaxReplayBuffer`는 모두 `SeriesReplay` 규약을 직접 구현합니다. 전이에는 `series_spec()`과 `sample_series(...)`를 사용합니다. 시퀀스에는 두 메서드에 동일한 `sequence_length`를 전달합니다. 디바이스 리플레이를 사용하는 학습기는 컴파일된 업데이트 안에서 `DeviceSeriesReplay._sample_series`를 호출합니다.
