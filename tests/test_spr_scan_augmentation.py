"""Specification tests for in-scan SPR/BBF augmentation and unused-timestep skipping.

Author: Antigravity (coding agent).
Context: Verifies issue #173 requirements on top of rolling-frame sequences (#174):
1. Raw ``uint8`` sequences passed to ``SPR._image_augmentation`` produce bit-identical results
   to pre-normalized ``float32 / 255.0`` sequences, with or without ``step_indexes``.
2. ``SPR._augment_train_obses`` skips unused timesteps when ``horizon <= prediction_depth``
   and when ``horizon > prediction_depth`` (reusing the prefix augmentation whenever
   ``last_idxs < prediction_depth``), matching stacked and rolling representations bit-for-bit.
3. ``SPR._train_step`` keeps chunked observations in ``uint8`` across ``scan_with_resets``
   and produces identical parameter updates for stacked and rolling-frame inputs.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jaxbl.math.distributional import make_distributional_backend
from jaxbl.optim import track_optimizer
from jaxbl.SPR.spr import SPR


def _reconstruct_stack(frames: np.ndarray, offset: int, n_frames: int) -> np.ndarray:
    window = frames[offset : offset + n_frames]
    height, width, channels = window.shape[1:]
    return np.transpose(window, (1, 2, 0, 3)).reshape(height, width, n_frames * channels)


def _make_paired_sequences(
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    height: int,
    width: int,
    frame_channels: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build identical uint8 sequences in rolling ``(B, K + F, H, W, C)`` and stacked forms."""
    rolling = rng.integers(
        0, 256, size=(batch_size, seq_len + n_frames, height, width, frame_channels), dtype=np.uint8
    )
    stacked = np.stack(
        [
            np.stack(
                [_reconstruct_stack(rolling[b], t, n_frames) for t in range(seq_len + 1)], axis=0
            )
            for b in range(batch_size)
        ],
        axis=0,
    )
    return rolling, stacked


def _dummy_spr(
    obs_space: dict[str, tuple[int, ...]],
    *,
    prediction_depth: int = 5,
    n_step: int = 10,
    batch_size: int = 2,
    prioritized_replay: bool = True,
) -> SPR:
    agent = object.__new__(SPR)
    agent.observation_space = obs_space
    agent.shift_size = 4
    agent.intensity_scale = 0.05
    agent.prediction_depth = prediction_depth
    agent.n_step = n_step
    agent.gamma = 0.99
    agent.batch_size = batch_size
    agent.prioritized_replay = prioritized_replay
    agent.double_q = True
    agent.munchausen = False
    agent.spr_weight = 5.0
    agent.action_size = (3,)
    agent._backend = make_distributional_backend(
        hl_gauss=False, support_min=-10.0, support_max=10.0, n_bins=5
    )
    agent.optimizer = track_optimizer(optax.sgd(1e-2), 1e-2)
    return agent


def _attach_linear_nets(agent: SPR, n_actions: int = 3, n_bins: int = 5, feat_dim: int = 4):
    """Attach minimal deterministic linear networks for end-to-end ``_train_step`` tests."""
    channels = agent.observation_space["pixels"][-1]
    enc = jnp.linspace(0.05, 0.2, channels * feat_dim, dtype=jnp.float32)
    head = jnp.linspace(-0.1, 0.1, feat_dim * n_actions * n_bins, dtype=jnp.float32)
    trans = jnp.linspace(-0.05, 0.15, (feat_dim + n_actions) * feat_dim, dtype=jnp.float32)
    params = {
        "enc": enc.reshape((channels, feat_dim)),
        "head": head.reshape((feat_dim, n_actions, n_bins)),
        "trans": trans.reshape((feat_dim + n_actions, feat_dim)),
        "proj": jnp.eye(feat_dim, dtype=jnp.float32) * 0.5 + 0.1,
        "pred": jnp.eye(feat_dim, dtype=jnp.float32) * 0.5 + 0.1,
    }

    def preproc(p, key, obses):
        del key
        mean_channels = jnp.mean(obses["pixels"], axis=(1, 2))
        return mean_channels @ p["enc"] + 0.25

    def model(p, key, features):
        del key
        logits = jnp.einsum("bf,fan->ban", features, p["head"])
        return jax.nn.softmax(logits, axis=-1)

    def transition(p, key, features, action_one_hot):
        del key
        return jnp.concatenate((features, action_one_hot), axis=-1) @ p["trans"] + 0.25

    def projection(p, key, features):
        del key
        return features @ p["proj"] + 0.25

    def prediction(p, key, proj):
        del key
        return proj @ p["pred"] + 0.25

    agent.preproc = preproc
    agent.model = model
    agent.transition = transition
    agent.projection = projection
    agent.prediction = prediction
    return params


@pytest.mark.parametrize("frame_channels", [1, 3])
def test_uint8_augmentation_matches_float_and_step_indexes(frame_channels: int) -> None:
    """Raw uint8 augmentation matches pre-normalized float32 bit-for-bit."""
    n_frames = 4
    seq_len = 10
    batch_size = 3
    height, width = 12, 12
    rng = np.random.default_rng(1)
    rolling_u8, stacked_u8 = _make_paired_sequences(
        rng, batch_size, seq_len, height, width, frame_channels, n_frames
    )

    agent = _dummy_spr({"pixels": (height, width, frame_channels * n_frames)})
    key = jax.random.PRNGKey(42)

    aug_u8_rolling = agent._image_augmentation(jnp.asarray(rolling_u8), key, stack_frames=n_frames)
    aug_f32_stacked = agent._image_augmentation(
        jnp.asarray(stacked_u8, dtype=jnp.float32) / 255.0, key, stack_frames=1
    )
    assert aug_u8_rolling.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(aug_u8_rolling), np.asarray(aug_f32_stacked))

    step_indexes = jnp.array([[0, 1, 2, 3, 4, 5, 10], [0, 1, 2, 3, 4, 5, 7], [0, 1, 2, 3, 4, 5, 6]])
    sel_rolling = agent._image_augmentation(
        jnp.asarray(rolling_u8), key, stack_frames=n_frames, step_indexes=step_indexes
    )
    sel_stacked = agent._image_augmentation(
        jnp.asarray(stacked_u8), key, stack_frames=1, step_indexes=step_indexes
    )
    assert sel_rolling.shape == (batch_size, 7, height, width, frame_channels * n_frames)
    np.testing.assert_array_equal(np.asarray(sel_rolling), np.asarray(sel_stacked))


def test_short_horizon_skips_unused_tail_frames_and_reuses_prefix() -> None:
    """When ``horizon <= prediction_depth``, tail frames past ``prediction_depth`` are untouched."""
    n_frames = 4
    pred_depth = 5
    seq_len = 10
    batch_size = 4
    height, width = 12, 12
    rng = np.random.default_rng(3)
    rolling_u8, stacked_u8 = _make_paired_sequences(
        rng, batch_size, seq_len, height, width, 1, n_frames
    )
    last_idxs = jnp.array([[0], [2], [4], [1]], dtype=jnp.int32)
    agent = _dummy_spr({"pixels": (height, width, n_frames)}, prediction_depth=pred_depth)
    key = jax.random.PRNGKey(7)

    parsed_r, target_r, nxt_r = agent._augment_train_obses(
        {"pixels": jnp.asarray(rolling_u8)}, last_idxs, key, horizon=pred_depth
    )
    parsed_s, target_s, nxt_s = agent._augment_train_obses(
        {"pixels": jnp.asarray(stacked_u8)}, last_idxs, key, horizon=pred_depth
    )

    assert parsed_r["pixels"].shape == (batch_size, height, width, n_frames)
    assert target_r["pixels"].shape == (batch_size, pred_depth, height, width, n_frames)
    assert nxt_r["pixels"].shape == (batch_size, height, width, n_frames)
    np.testing.assert_array_equal(np.asarray(parsed_r["pixels"]), np.asarray(parsed_s["pixels"]))
    np.testing.assert_array_equal(np.asarray(target_r["pixels"]), np.asarray(target_s["pixels"]))
    np.testing.assert_array_equal(np.asarray(nxt_r["pixels"]), np.asarray(nxt_s["pixels"]))

    # Bootstrap observations must reuse the exact prefix target augmentations.
    for row in range(batch_size):
        idx = int(last_idxs[row, 0])
        np.testing.assert_array_equal(
            np.asarray(nxt_r["pixels"][row]), np.asarray(target_r["pixels"][row, idx])
        )

    # Mutating unused tail frames (beyond prediction_depth + n_frames) must have zero effect.
    corrupted = rolling_u8.astype(np.float32) / 255.0
    tail_start = pred_depth + n_frames
    corrupted[:, tail_start:] = np.nan
    parsed_c, target_c, nxt_c = agent._augment_train_obses(
        {"pixels": jnp.asarray(corrupted)}, last_idxs, key, horizon=pred_depth
    )
    np.testing.assert_array_equal(np.asarray(parsed_c["pixels"]), np.asarray(parsed_r["pixels"]))
    np.testing.assert_array_equal(np.asarray(target_c["pixels"]), np.asarray(target_r["pixels"]))
    np.testing.assert_array_equal(np.asarray(nxt_c["pixels"]), np.asarray(nxt_r["pixels"]))


def test_long_horizon_reuses_prefix_and_skips_unused_middle_frames() -> None:
    """Long horizon reuses prefix for early ends and skips unused middle timesteps."""
    n_frames = 4
    pred_depth = 5
    seq_len = 10
    batch_size = 3
    height, width = 12, 12
    rng = np.random.default_rng(11)
    rolling_u8, stacked_u8 = _make_paired_sequences(
        rng, batch_size, seq_len, height, width, 1, n_frames
    )
    # Row 0: early termination inside prefix; Row 1: boundary at step 5; Row 2: full n_step=10.
    last_idxs = jnp.array([[2], [5], [9]], dtype=jnp.int32)
    agent = _dummy_spr({"pixels": (height, width, n_frames)}, prediction_depth=pred_depth)
    key = jax.random.PRNGKey(99)

    parsed_r, target_r, nxt_r = agent._augment_train_obses(
        {"pixels": jnp.asarray(rolling_u8)}, last_idxs, key, horizon=seq_len
    )
    parsed_s, target_s, nxt_s = agent._augment_train_obses(
        {"pixels": jnp.asarray(stacked_u8)}, last_idxs, key, horizon=seq_len
    )

    np.testing.assert_array_equal(np.asarray(parsed_r["pixels"]), np.asarray(parsed_s["pixels"]))
    np.testing.assert_array_equal(np.asarray(target_r["pixels"]), np.asarray(target_s["pixels"]))
    np.testing.assert_array_equal(np.asarray(nxt_r["pixels"]), np.asarray(nxt_s["pixels"]))

    # Row 0 has last_idx=2 < prediction_depth, so parsed_nxtobses must reuse target_obses[0, 2].
    np.testing.assert_array_equal(
        np.asarray(nxt_r["pixels"][0]), np.asarray(target_r["pixels"][0, 2])
    )

    # For stacked sequences, frames 6..9 on row 2 (last_idx=9 -> step 10) are never consumed.
    corrupted_stacked = stacked_u8.astype(np.float32) / 255.0
    unused_start = pred_depth + 1
    corrupted_stacked[2, unused_start:10] = np.nan
    corrupted_stacked[0, unused_start:] = np.nan
    parsed_c, target_c, nxt_c = agent._augment_train_obses(
        {"pixels": jnp.asarray(corrupted_stacked)}, last_idxs, key, horizon=seq_len
    )
    np.testing.assert_array_equal(np.asarray(parsed_c["pixels"]), np.asarray(parsed_s["pixels"]))
    np.testing.assert_array_equal(np.asarray(target_c["pixels"]), np.asarray(target_s["pixels"]))
    np.testing.assert_array_equal(np.asarray(nxt_c["pixels"]), np.asarray(nxt_s["pixels"]))


@pytest.mark.parametrize("horizon", [5, 10])
@pytest.mark.parametrize("prioritized", [False, True])
def test_train_step_in_scan_uint8_matches_rolling_and_stacked(
    horizon: int, prioritized: bool
) -> None:
    """``_train_step`` augments uint8 chunks inside scan identically for rolling and stacked."""
    n_frames = 4
    pred_depth = 5
    seq_len = 10
    chunk_size = 2
    batch_size = 2
    total = chunk_size * batch_size
    height, width = 12, 12
    rng = np.random.default_rng(23)

    rolling_u8, stacked_u8 = _make_paired_sequences(rng, total, seq_len, height, width, 1, n_frames)
    agent = _dummy_spr(
        {"pixels": (height, width, n_frames)},
        prediction_depth=pred_depth,
        n_step=horizon,
        batch_size=batch_size,
        prioritized_replay=prioritized,
    )
    params = _attach_linear_nets(agent)
    target_params = jax.tree.map(lambda x: x * 0.9, params)
    opt_state = agent.optimizer.init(params)

    actions = jnp.asarray(rng.integers(0, 3, size=(total, seq_len, 1), dtype=np.int32))
    rewards = jnp.asarray(rng.standard_normal((total, seq_len)).astype(np.float32))
    terminateds = jnp.zeros((total, seq_len), dtype=jnp.float32)
    filled = jnp.ones((total, seq_len), dtype=jnp.float32)
    filled = filled.at[0, 3:].set(0.0)
    weights = jnp.linspace(0.5, 1.5, total, dtype=jnp.float32) if prioritized else 1

    compiled = jax.jit(agent._train_step, static_argnames=("resets", "horizon", "diagnostics"))
    key = jax.random.PRNGKey(13)
    out_rolling = compiled(
        params,
        target_params,
        opt_state,
        jnp.asarray(1, dtype=jnp.int32),
        key,
        {"pixels": jnp.asarray(rolling_u8)},
        actions,
        rewards,
        terminateds,
        filled,
        weights,
        resets=(),
        horizon=horizon,
        diagnostics=True,
    )
    out_stacked = compiled(
        params,
        target_params,
        opt_state,
        jnp.asarray(1, dtype=jnp.int32),
        key,
        {"pixels": jnp.asarray(stacked_u8)},
        actions,
        rewards,
        terminateds,
        filled,
        weights,
        resets=(),
        horizon=horizon,
        diagnostics=True,
    )

    assert np.isfinite(float(out_rolling[3]))
    for leaf_r, leaf_s in zip(jax.tree.leaves(out_rolling[:6]), jax.tree.leaves(out_stacked[:6])):
        np.testing.assert_array_equal(np.asarray(leaf_r), np.asarray(leaf_s))
    if prioritized:
        assert out_rolling[5].shape == (total,)
    else:
        assert out_rolling[5] is None
