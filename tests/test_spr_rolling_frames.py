"""Specification tests for rolling unique-frame sequence replay and SPR/BBF augmentation.

Author: Antigravity (coding agent).
Context: Verifies that compact rolling frame sequences ``(B, K + F, H, W, C_frame)`` preserve
exact observation reconstruction across replay backends (``_SequenceReplay`` and
``FlashbaxReplayBuffer``) and produce bit-identical per-timestep DrQ/SPR augmentations in
``SPR._image_augmentation`` and ``SPR._first_stacked_obs``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PriorityNeed,
    SelfPredictionReplayNeed,
)
from jaxbl.SPR.spr import SPR
from replay_memory.flashbax_buffer import FlashbaxReplayBuffer
from replay_memory.replay_factory import _pack_rolling_frames, make_replay_buffer


def _make_rolling_episode(
    rng,
    length: int,
    height: int,
    width: int,
    frame_channels: int,
    n_frames: int,
    *,
    pad_zero: bool = False,
):
    """Return raw unique frames ``(length + 1, H, W, C_frame)`` and stacked transitions."""
    frames = rng.integers(1, 256, size=(length + 1, height, width, frame_channels), dtype=np.uint8)

    def stack_at(step: int) -> np.ndarray:
        parts = []
        for age in range(n_frames - 1, -1, -1):
            src = step - age
            if src < 0:
                parts.append(np.zeros_like(frames[0]) if pad_zero else frames[0])
            else:
                parts.append(frames[src])
        return np.concatenate(parts, axis=-1)

    obses = [stack_at(t) for t in range(length)]
    nxtobses = [stack_at(t + 1) for t in range(length)]
    return frames, obses, nxtobses


def _reconstruct_stack(frames: np.ndarray, offset: int, n_frames: int) -> np.ndarray:
    window = frames[offset : offset + n_frames]
    height, width, channels = window.shape[1:]
    return np.transpose(window, (1, 2, 0, 3)).reshape(height, width, n_frames * channels)


def _dummy_spr(obs_space: dict[str, tuple[int, ...]]) -> SPR:
    agent = object.__new__(SPR)
    agent.observation_space = obs_space
    agent.shift_size = 4
    agent.intensity_scale = 0.05
    return agent


@pytest.mark.parametrize("frame_channels", [1, 3])
def test_spr_augmentation_matches_stacked_bit_for_bit(frame_channels: int) -> None:
    """Rolling-frame augmentation must match stacked augmentation bit-for-bit per timestep."""
    n_frames = 4
    seq_len = 10
    batch_size = 4
    height, width = 16, 16
    obs_channels = frame_channels * n_frames
    rng = np.random.default_rng(0)

    stacked_rows = []
    rolling_rows = []
    for _ in range(batch_size):
        raw = rng.integers(
            0, 256, size=(seq_len + n_frames, height, width, frame_channels), dtype=np.uint8
        )
        rolling_rows.append(raw)
        stacked_rows.append(
            np.stack(
                [_reconstruct_stack(raw, step, n_frames) for step in range(seq_len + 1)],
                axis=0,
            )
        )

    stacked = jnp.asarray(np.stack(stacked_rows), dtype=jnp.float32) / 255.0
    rolling = jnp.asarray(np.stack(rolling_rows), dtype=jnp.float32) / 255.0

    agent = _dummy_spr({"pixels": (height, width, obs_channels)})
    key = jax.random.PRNGKey(123)
    aug_stacked = agent._image_augmentation(stacked, key, stack_frames=1)
    aug_rolling = agent._image_augmentation(rolling, key, stack_frames=n_frames)

    assert aug_rolling.shape == (batch_size, seq_len + 1, height, width, obs_channels)
    np.testing.assert_array_equal(np.asarray(aug_rolling), np.asarray(aug_stacked))

    first_from_stacked = agent._first_stacked_obs("pixels", stacked)
    first_from_rolling = agent._first_stacked_obs("pixels", rolling)
    np.testing.assert_array_equal(np.asarray(first_from_rolling), np.asarray(first_from_stacked))


def test_pack_rolling_frames_and_cpu_sequence_replay() -> None:
    """CPU ``_SequenceReplay`` returns ``(B, K + F, H, W, C_frame)`` when compressed."""
    n_frames = 4
    seq_len = 5
    rng = np.random.default_rng(7)
    replay = make_replay_buffer(
        SelfPredictionReplayNeed(
            buffer_size=64,
            observation_space={"pixels": (12, 12, 4)},
            action_shape_or_n=1,
            worker_size=1,
            n_step=3,
            gamma=0.99,
            priority=PriorityNeed(alpha=0.6, eps=1e-3),
            compress_observations=True,
            n_frames=n_frames,
            prediction_depth=seq_len,
            memory_backend="cpu",
            seed=11,
        )
    )

    history = []
    for ep_len in (8, 3, 12):
        _, obses, nxtobses = _make_rolling_episode(rng, ep_len, 12, 12, 1, n_frames)
        for step in range(ep_len):
            ended = step == ep_len - 1
            replay.add(
                {"pixels": obses[step]},
                np.array([len(history)], dtype=np.float32),
                1.0,
                {"pixels": nxtobses[step]},
                ended,
                False,
            )
            history.append((obses[step], nxtobses[step], ended))

    batch = replay.sample(16, beta=0.4)
    frames = batch["obses"]["pixels"]
    assert frames.shape == (16, seq_len + n_frames, 12, 12, 1)
    for row in range(16):
        start = int(batch["actions"][row, 0, 0])
        valid = int(batch["filled"][row].sum())
        for step in range(valid):
            np.testing.assert_array_equal(
                _reconstruct_stack(frames[row], step, n_frames), history[start + step][0]
            )
        np.testing.assert_array_equal(
            _reconstruct_stack(frames[row], valid, n_frames), history[start + valid - 1][1]
        )

    # Direct check on `_pack_rolling_frames` for RGB 4-frame stacks.
    rgb = rng.integers(0, 256, size=(2, seq_len + n_frames, 8, 8, 3), dtype=np.uint8)
    stacked_rgb = np.stack(
        [
            np.stack([_reconstruct_stack(rgb[b], t, n_frames) for t in range(seq_len + 1)], axis=0)
            for b in range(2)
        ],
        axis=0,
    )
    packed_rgb = _pack_rolling_frames(stacked_rgb, n_frames)
    np.testing.assert_array_equal(packed_rgb, rgb)


@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("pad_zero", [False, True])
def test_flashbax_compressed_sequence_replay_exact_with_wraparound(
    prioritized: bool, pad_zero: bool
) -> None:
    """``FlashbaxReplayBuffer`` compressed sequences reconstruct exact stacks across wraparound."""
    n_frames = 4
    seq_len = 5
    capacity = 16
    rng = np.random.default_rng(19)
    need = SelfPredictionReplayNeed(
        buffer_size=capacity,
        observation_space={"pixels": (10, 10, 4)},
        action_shape_or_n=1,
        worker_size=1,
        n_step=3,
        gamma=0.99,
        priority=PriorityNeed(alpha=0.6, eps=1e-3) if prioritized else None,
        compress_observations=True,
        n_frames=n_frames,
        prediction_depth=seq_len,
        memory_backend="gpu",
        device=jax.devices()[0],
        seed=5,
    )
    replay = FlashbaxReplayBuffer(need)

    # Stored observations must hold single frames (1 channel instead of 4).
    assert replay.state.experience["obses"]["pixels"].shape == (1, capacity, 10, 10, 1)
    assert replay.state.experience["nxtobses"]["pixels"].shape == (1, capacity, 10, 10, 1)

    history = []
    # Exceed capacity several times to exercise ring wraparound and stale-slot retirement.
    for ep_len in (9, 4, 11, 7, 10):
        _, obses, nxtobses = _make_rolling_episode(
            rng, ep_len, 10, 10, 1, n_frames, pad_zero=pad_zero
        )
        for step in range(ep_len):
            ended = step == ep_len - 1
            replay.add(
                {"pixels": obses[step]},
                np.array([len(history)], dtype=np.float32),
                float(step),
                {"pixels": nxtobses[step]},
                ended,
                False,
            )
            history.append((obses[step], nxtobses[step], ended))

        batch = jax.device_get(replay.sample(24, beta=0.4))
        frames = batch["obses"]["pixels"]
        assert frames.shape == (24, seq_len + n_frames, 10, 10, 1)
        for row in range(24):
            start = int(batch["actions"][row, 0, 0])
            valid = int(batch["filled"][row].sum())
            assert valid >= 1
            for step in range(valid):
                np.testing.assert_array_equal(
                    _reconstruct_stack(frames[row], step, n_frames), history[start + step][0]
                )
            np.testing.assert_array_equal(
                _reconstruct_stack(frames[row], valid, n_frames), history[start + valid - 1][1]
            )


def test_gpu_replay_compression_validation() -> None:
    """Reject unsupported GPU compression configurations early."""
    with pytest.raises(ValueError, match="sequence replay"):
        FlashbaxReplayBuffer(
            LocalReplayNeed(
                buffer_size=32,
                observation_space={"pixels": (8, 8, 4)},
                action_shape_or_n=1,
                compress_observations=True,
                memory_backend="gpu",
                device=jax.devices()[0],
            )
        )
    with pytest.raises(ValueError, match="not divisible"):
        FlashbaxReplayBuffer(
            SelfPredictionReplayNeed(
                buffer_size=32,
                observation_space={"pixels": (8, 8, 3)},
                action_shape_or_n=1,
                prediction_depth=5,
                compress_observations=True,
                n_frames=4,
                memory_backend="gpu",
                device=jax.devices()[0],
            )
        )
