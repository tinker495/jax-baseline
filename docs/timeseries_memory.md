# Timeseries Observation Memory Contract

[English](timeseries_memory.md) | [한국어](ko/timeseries_memory.md)

This guide explains why `jax-baseline` represents replay batches and rollouts as a single observation time series (`obs_series`) paired with a static descriptor (`SeriesSpec`), what benefits it unlocks, and how to use [`src/jaxbl/core/timeseries.py`](../src/jaxbl/core/timeseries.py).

> Off-policy, on-policy, IMPALA, and APE-X learners all consume `obs_series` with a static `SeriesSpec`. The migration is documented in [#207](https://github.com/tinker495/jax-baseline/issues/207).

______________________________________________________________________

## Design Philosophy

**Experience is a sequence, and a transition is a view of it.** A Markov transition `(s_t, a_t, r_t, s_{t+1})` describes an interaction; it does not require storing its endpoints as separate arrays. Within an episode, an agent receives a single stream of observations `o_0, o_1, o_2, …`. What RL code calls `obs` and `next_obs` are simply two captures taken along that stream, and a frame stack is just a wider capture of the same stream.

The contract therefore treats the **raw observation sequence** as the primary data for storage, host↔device transport, and memory management, deferring view assembly and transformation to the compute boundary. Here, *raw* means preserving time order and the native stored dtype before learner-specific processing. Producers emit the sequence alongside a static view specification (`SeriesSpec`) that describes how to read it; frame stacking, dtype promotion, normalization, and augmentation happen inside the learner's compiled update.

The model also respects where temporal continuity ends. Adjacent entries are successors only within an episode; at a reset, the terminal observation and the next episode's initial observation remain distinct. Episode flags together with `filled` and `episode_starts` masks mark where a view must stop, and when an `n`-step transition needs only two distant endpoints, its series packs just those two regions.

Reductions in memory, transfer volume, and redundant compute are not ad-hoc tricks — they follow directly from the data model. Keeping observations intact in their sequential form until the point of use lets overlapping views share their underlying data instead of storing, moving, or evaluating duplicate copies.

______________________________________________________________________

## Why Replace Separate `(obses, nxtobses)` Pairs?

The traditional `(obses, nxtobses)` pair layout reverses that order: it materializes both views up front and stores and transfers them as separate arrays, so every stage of the pipeline pays for the overlap:

1. **Frame-stacked visual transitions (`F = 4`, `n_step = 1`):** `obses` holds `[f_{t-3}, f_{t-2}, f_{t-1}, f_t]` and `nxtobses` holds `[f_{t-2}, f_{t-1}, f_t, f_{t+1}]`. Three of the four frames are identical, so the host rebuilds two 4-frame stacks and transfers **8 frames instead of 5** over PCIe.
1. **Visual sequences (`SPR` `K = 5`, `BBF` `K = 10`):** Stacked sequences repeat overlapping frames at every step, transferring **24 frames instead of 9** (`SPR`) or **44 frames instead of 14** (`BBF`), and eager pre-scan conversion/augmentation inflates VRAM by 4× (`uint8 → float32`) across the entire chunk.
1. **On-policy and IMPALA rollouts (`T` steps):** Within an episode, consecutive steps share `obs_{t+1} == nxtobs_t`, yet storing `(obses, nxtobses)` duplicates **2T** observations instead of **T + 1** and evaluates the critic twice (**2WT** rows instead of **W(T + 1)**).
1. **Fragmented consumer logic:** Host replay (`ferrb`), GPU replay (`FlashbaxReplayBuffer`), `EpochBuffer`, compiled XLA rollouts, and `IMPALA` `RolloutQueue` previously each needed their own unpacking, dtype conversion, and critic evaluation paths.

______________________________________________________________________

## The Common Contract

Every memory or rollout producer emits observations along a **single time axis** (`obs_series`), in their **raw stored dtype** (`uint8` or `float32`, never pre-normalized), paired with a compile-time static descriptor:

| Field        | Form                                                                         | JAX Kind                          |
| ------------ | ---------------------------------------------------------------------------- | --------------------------------- |
| `obs_series` | Flat `dict[str, Array]` of `(rows, L_k, *entry_k)` in stored dtype           | Traced array                      |
| `SeriesSpec` | Sorted `tuple[tuple[str, LeafView], ...]` (`@jax.tree_util.register_static`) | Static, hashable (0 array leaves) |

```python
@jax.tree_util.register_static
@dataclass(frozen=True, slots=True)
class LeafView:
    window: int = 1  # F >= 1: consecutive entries stacked oldest-first on the last axis
    next_offset: int | None = (
        1  # int >= 1: static successor shift; None: sequence (indexed by position)
    )
```

### Design Invariants

- **Only two static parameters (`window`, `next_offset`):** No producer names, no layout enums, no `stride` parameter, and no dynamic `offsets` array anywhere in `ferrb` or `jax-baseline`.
- **Every transition and rollout is a 0-FLOP static slice:**
  - Uncompressed / vector transitions and all `(rows, T + 1)` rollouts use `LeafView(1, 1)`.
  - Compressed `n_step = 1` transitions use `LeafView(F, 1)` (`L = F + 1`).
  - Compressed `n_step >= 2` or `explicit_next` transitions pack `[s_t, s_{t+k}]` into `L = 2F` with static `LeafView(F, F)` — eliminating dynamic `offsets` even when an episode terminates early (`k < n_step`), while keeping full 4× storage compression.
- **Sequences use `LeafView(F, None)` with `filled`:** Positions past the end of a sequence (`filled.sum()`) clamp to the last valid state, matching legacy tail-stack padding bit-for-bit.
- **Unified on-policy & IMPALA truncation bootstrapping (#207):** When an episode truncates mid-rollout, slot `t + 1` holds the next episode's reset observation rather than the terminal successor, so on-policy GAE and IMPALA V-trace bootstrap truncated steps from `V(s_t)` (preserving exact `V(s_T)` at rollout cutoffs and exact `s_{t+1}^{terminal}` in off-policy replay).
- **Compact raw `uint8` across `lax.scan`:** Extraction functions preserve stored dtype (`uint8` stays `uint8`), so multi-update and multi-epoch scans keep compact `uint8` tensors across scan boundaries and cast/normalize/augment only the active minibatch.
- **Why static `LeafView` instead of literal `jnp.einsum`?** On a `(64, 7, 84, 84, 1)` `uint8` batch (`F = 4`) under CPU XLA:
  - **Static slice (`LeafView`)**: `0 FLOPs`, `3.6 MB` accessed, `1.8 MB` output, stays `uint8`, `NaN`-safe.
  - **Dynamic gather (`LeafView` for sequences)**: `1,152 FLOPs`, `5.0 MB` accessed, `1.8 MB` output, stays `uint8`, `NaN`-safe.
  - **Literal `jnp.einsum`**: `28,453,696 FLOPs`, `35.7 MB` accessed, promotes to `float32` (`7.2 MB` output + `12.7 MB` scratch), and **leaks `0 * NaN = NaN`** from unused frames.

______________________________________________________________________

## Workload Matrix and Quantified Impact

All figures below compare the exact observation payload (bytes transferred / held per batch or rollout) and critic evaluations against the legacy `(obses, nxtobses)` pair layout:

| Producer / Workload                                                                     | `obs_series` Leaf Shape               | `LeafView(window, next_offset)` |                      Observation Payload vs Legacy | Additional Gain                                                                                       |
| --------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------: | -------------------------------------------------: | ----------------------------------------------------------------------------------------------------- |
| Vector / uncompressed transition (`ferrb`, `Flashbax`, `APE-X`, any `n_step`)           | `(B, 2, *obs)`                        |                        `(1, 1)` |                            2 endpoints only (`0%`) | 0-FLOP static slice, 1 GPU ring gather                                                                |
| Atari `F=4` transition, `n = 1` (`ferrb v0.3.0`, `Flashbax`, `APE-X`)                   | `(B, 5, H, W, C)`                     |                        `(4, 1)` |                        **−37.5%** (`8 → 5` frames) | 4× replay RAM/VRAM compression, 0-FLOP slice                                                          |
| Atari `F=4` transition, `n ≥ 2` or `explicit_next` (compressed)                         | `(B, 8, H, W, C)`                     |                        `(4, 4)` |                                           `0%` H2D | 4× replay RAM/VRAM compression, 0-FLOP slice, zero `offsets`                                          |
| `SPR` (`K = 5`, `F = 4`) compressed sequence                                            | `(B, 9, H, W, C)`                     |                     `(4, None)` |                       **−62.5%** (`24 → 9` frames) | Minibatch-only cast & augmentation (`uint8` scan)                                                     |
| `BBF` (`K = 10`, `F = 4`) compressed sequence                                           | `(B, 14, H, W, C)`                    |                     `(4, None)` |                      **−68.2%** (`44 → 14` frames) | Skips unused timesteps, 4× lower chunk VRAM                                                           |
| Mixed observation dict (`pixels` `F=4, n=1` + `proprio` `F=1, n=1`)                     | `pixels:(B,5,...)`, `proprio:(B,2,D)` | `pixels:(4,1)`, `proprio:(1,1)` |                                   Optimal per leaf | Single shared contract across dict leaves                                                             |
| On-policy `EpochBuffer` + `DeviceEpochState` + `_compiled_rollout` (`A2C/PPO/SPO/TPPO`) | `(W, T + 1, *obs)`                    |                        `(1, 1)` |                      **−48% to −50%** (`2T → T+1`) | ~2× fewer critic rows; no 115.6 MB `f32` Breakout copy; unblocks native simulator `auto_reset` (#205) |
| `IMPALA` `RolloutQueue` (`IMPALA`, `IMPALA_PPO/SPO/TPPO`)                               | `(S, T + 1, *obs)`                    |                        `(1, 1)` |                      **−48% to −50%** (`2T → T+1`) | ~2× fewer critic rows & half actor→learner queue RAM                                                  |
| Single-frame Atari rollouts (`episode_starts`, Wave 4 #216)                             | `(rows, T + F, H, W, 1)`              |                        `(4, 1)` | **−85.9% to −87.1%** (`256 → 36` frames at `T=32`) | On-policy and Gymnasium IMPALA. EnvPool IMPALA keeps full stacks as its queue skips reset-only rows.  |

For Atari, `episode_starts` marks where the stack repeats the first frame. `EpochBuffer`, `DeviceEpochState`, and `_compiled_rollout` keep reset-only rows, including the frames EnvPool continues to use after a lost life.

Without observation normalization, on-policy rollouts also carry the critic's `values` `(W, T)` of the acting states. They come from the policy's own CNN pass, so the update evaluates only the final bootstrap state. With `obs_rms_norm`, an update first moves the statistics and therefore evaluates all `T + 1` states. So does the update of a custom model whose actor has no `encode`, because its critic may need a PRNG key.

______________________________________________________________________

## Core API Quick Reference

All helpers live in [`src/jaxbl/core/timeseries.py`](../src/jaxbl/core/timeseries.py) and [`src/jaxbl/core/replay_protocol.py`](../src/jaxbl/core/replay_protocol.py):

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

# 1. Build a static spec from a producer's series_spec() mapping (compiled once per distinct spec).
spec = SeriesSpec.from_mapping({"pixels": (4, 1), "state": (1, 1)})

# 2. Off-policy transitions: 0-FLOP static slicing into (obses, nxtobses), preserving stored dtype.
obses, nxtobses = extract_obs_pair(batch["obs_series"], spec)

# 3. Sequences (SPR / BBF): extract and augment only the requested timesteps, clamped by `filled`.
seq_spec = SeriesSpec.from_mapping({"pixels": (4, None)})
used_obs = extract_and_augment(
    batch["obs_series"],
    seq_spec,
    positions=range(6),
    key=aug_key,
    augment_fn=aug,
    filled=batch["filled"],
)

# 4. On-policy & IMPALA rollouts: single batched critic pass over (rows, T + 1, *obs).
rollout_spec = SeriesSpec.from_mapping({"unified_obs": (1, 1)})
values, next_values = evaluate_series_values(
    critic_fn, batch["obs_series"], rollout_spec
)
```

### Summary of Functions

- **`LeafView(window=1, next_offset=1)` / `SeriesSpec`**: Immutable, sorted, zero-leaf static PyTrees safe as `jax.jit(..., static_argnames=...)` arguments (verified: 0 recompiles for equivalent specs, +1 compile per distinct spec).
- **`extract_windows(series, spec, positions, *, filled=None, episode_starts=None)`**: Extracts states at an `int`, sequence of ints, or traced array of positions, widening positions to `int32` before window indexing (`window = 255` safe) and preserving raw dtype.
- **`extract_obs_pair(series, spec)`**: Static-slice `(obses, nxtobses)` extraction for transitions.
- **`extract_and_normalize(...)` / `extract_and_augment(...)`**: Extracts windows, converts `uint8 → float32 / 255.0` (optional), then applies per-key normalization (`obs_apply`) or augmentation *after* stacking.
- **`evaluate_series_values(value_fn, series, spec, *, episode_starts=None, batch_size=None, valid=None)`**: Flattens `(rows, states)` into one batched critic call and returns `(values[:, :-1], values[:, 1:])`. With `batch_size`, the critic reads that many states at a time, so a `uint8` rollout is never `float32` as a whole. The optional `valid` mask clears invalid states after stacking.
- `EpochBuffer.add` stores the current observation at each step. Supply the final observation once with `finish(final_obs)`, then consume the rollout with `get_series()`. `DeviceEpochState` and `_compiled_rollout` produce the same layout.
- Both `ferrb >= 0.3.0` and `FlashbaxReplayBuffer` implement the `SeriesReplay` protocol directly. Use `series_spec()` and `sample_series(...)` for transitions. For sequences, pass the same `sequence_length` to both methods. Device learners call `DeviceSeriesReplay._sample_series` inside the compiled update.
