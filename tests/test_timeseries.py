"""Contract of timeseries observations (#208, part of #207), on CPU.

Author: ksjung (tinker495)
Why: every replay and rollout is to store each observation entry once and to describe how states are
read from the series. Learners must see the same states as from the stacked pairs of today.
What: each test names the behavior that it specifies. Expected states come from joining frames in
plain NumPy, from a simulated frame stack, or from the whole states that ``ReplayBuffer.sample``
returns for the same draws, never from the output of the extraction functions.
"""

from __future__ import annotations

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PrioritizedReplayBuffer,
    PriorityNeed,
    ReplayBuffer,
    SelfPredictionReplayNeed,
    SeriesReplay,
)
from jaxbl.core.timeseries import (
    LeafView,
    SeriesSpec,
    ensure_series_batch,
    evaluate_series_values,
    extract_and_augment,
    extract_and_normalize,
    extract_obs_pair,
    extract_windows,
    pack_endpoints,
)
from replay_memory import replay_factory

ROWS = 3
PIXEL = (2, 2, 1)


def spec_of(**views):
    return SeriesSpec.from_mapping(views)


def random_series(length, entry=PIXEL, dtype=np.uint8, rows=ROWS, seed=0):
    values = np.random.default_rng(seed).integers(0, 256, (rows, length, *entry))
    return values.astype(dtype)


def join(frames):
    """A frame stack as environments build it: oldest first along the last axis."""
    return np.concatenate(list(frames), axis=-1)


def primitives(jaxpr):
    names = set()
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for value in eqn.params.values():
            if hasattr(value, "jaxpr"):
                names |= primitives(value.jaxpr)
    return names


# --- LeafView and SeriesSpec -------------------------------------------------------------------


@pytest.mark.parametrize("arguments", [(0, 1), (-1, 1), (1, 0), (4, -1)])
def test_leaf_view_rejects_empty_windows_and_successors_that_are_not_later(arguments):
    with pytest.raises(ValueError):
        LeafView(*arguments)


@pytest.mark.parametrize(
    "value", [True, 1.5, 4.0, float("nan"), "4", np.int32(4), np.array([4, 4])]
)
def test_leaf_view_accepts_only_exact_ints(value):
    with pytest.raises(ValueError, match="window"):
        LeafView(value, 1)
    with pytest.raises(ValueError, match="next_offset"):
        LeafView(4, value)


def test_leaf_view_requires_a_window():
    with pytest.raises(ValueError, match="window"):
        LeafView(None, 1)


def test_leaf_view_defaults_to_whole_states_with_the_successor_next():
    assert LeafView() == LeafView(window=1, next_offset=1)


def test_spec_is_static_hashable_and_independent_of_key_order():
    spec = spec_of(proprio=(1, 1), pixels=LeafView(4, None))
    same = spec_of(pixels=(4, None), proprio=LeafView())
    assert spec == same and hash(spec) == hash(same)
    assert spec != spec_of(pixels=(4, 1), proprio=(1, 1))
    assert spec.views == (("pixels", LeafView(4, None)), ("proprio", LeafView(1, 1)))
    assert jax.tree.leaves(spec) == [] and jax.tree.leaves(LeafView()) == []


def test_spec_reads_like_a_dict():
    spec = spec_of(proprio=(1, 1), pixels=(4, 4))
    assert list(spec.keys()) == ["pixels", "proprio"]
    assert spec["pixels"] == LeafView(4, 4)
    assert "proprio" in spec and "other" not in spec
    with pytest.raises(KeyError):
        spec["other"]


def test_spec_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="unique"):
        SeriesSpec((("obs", LeafView()), ("obs", LeafView(4))))


def test_spec_stores_immutable_pairs_whatever_it_is_built_from():
    pair = ["obs", LeafView()]
    spec = SeriesSpec([pair])
    pair[0] = "changed"
    assert spec.views == (("obs", LeafView()),)
    assert hash(spec) == hash(spec_of(obs=(1, 1)))


@pytest.mark.parametrize("pair", [(0, LeafView()), ("obs", (1, 1)), ("obs", None)])
def test_spec_rejects_pairs_that_are_not_a_key_and_a_view(pair):
    with pytest.raises(TypeError, match="LeafView"):
        SeriesSpec((pair,))


def test_each_distinct_spec_compiles_once():
    traced = []

    @jax.jit
    def pair(series, spec):
        traced.append(spec)
        return extract_obs_pair(series, spec)

    series = {"a": random_series(8), "b": random_series(8, (3,), np.float32)}
    for _ in range(3):
        pair(series, spec_of(a=(4, 4), b=(1, 1)))
        pair(series, spec_of(b=(1, 1), a=(4, 4)))
    assert len(traced) == 1
    pair(series, spec_of(a=(4, 1), b=(1, 1)))
    assert len(traced) == 2


# --- extract_windows ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("window", [1, 3, 4, 255])
def test_every_form_of_position_reads_the_same_windows(window, dtype):
    leaf = random_series(window + 10, dtype=dtype)
    spec = spec_of(obs=(window, None))

    def state(row, position):
        position = int(position)  # NumPy keeps uint8 + int in uint8, which wraps around
        return join(leaf[row, position : position + window])

    for position in (0, 7, 10):
        states = extract_windows({"obs": leaf}, spec, position)["obs"]
        assert states.dtype == dtype
        np.testing.assert_array_equal(states, [state(row, position) for row in range(ROWS)])

    read = jax.jit(lambda series, positions: extract_windows(series, spec, positions)["obs"])
    # uint8 positions: 10 + 254 does not fit into their own type.
    per_row = np.array([10, 0, 3], np.uint8)
    states = read({"obs": leaf}, per_row)
    assert states.dtype == dtype
    np.testing.assert_array_equal(states, [state(row, p) for row, p in enumerate(per_row)])

    several = np.array([[0, 10], [9, 2], [5, 5]], np.uint8)
    np.testing.assert_array_equal(
        read({"obs": leaf}, several),
        [[state(row, p) for p in positions] for row, positions in enumerate(several)],
    )

    np.testing.assert_array_equal(
        read({"obs": leaf}, np.uint8(10)), [state(row, 10) for row in range(ROWS)]
    )
    for shared in ([0, 10, 4], (2, 3), range(2, 6)):
        np.testing.assert_array_equal(
            extract_windows({"obs": leaf}, spec, shared)["obs"],
            [[state(row, p) for p in shared] for row in range(ROWS)],
        )


def test_windows_join_channels_and_vectors_along_the_last_axis():
    pixels, vectors = random_series(6, (2, 2, 3)), random_series(6, (5,), np.float32)
    spec = spec_of(pixels=(4, 1), vectors=(3, 1))
    states = extract_windows({"pixels": pixels, "vectors": vectors}, spec, 1)
    assert states["pixels"].shape == (ROWS, 2, 2, 12)
    assert states["vectors"].shape == (ROWS, 15)
    np.testing.assert_array_equal(states["pixels"], [join(row[1:5]) for row in pixels])
    np.testing.assert_array_equal(states["vectors"], [join(row[1:4]) for row in vectors])


@pytest.mark.parametrize("position", [-1, 5, [0, 5], range(3, 6)])
def test_static_positions_outside_the_series_are_rejected(position):
    with pytest.raises(ValueError, match="exceed"):
        extract_windows({"obs": random_series(8)}, spec_of(obs=(4, None)), position)


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("steps", [1, 2, 5])
def test_filled_repeats_the_last_state_like_padded_stacks(window, steps):
    depth = 5
    leaf = random_series(depth + window, dtype=np.float32)
    # A sequence of n steps has n + 1 states. Entries after them must not matter.
    lengths = [steps, 3, depth]
    filled = np.arange(depth) < np.array(lengths)[:, None]
    padded = []
    for row, length in enumerate(lengths):
        states = [join(leaf[row, p : p + window]) for p in range(length + 1)]
        padded.append(states + [states[-1]] * (depth - length))
        leaf[row, length + window :] = np.nan
    padded = np.array(padded)

    series, spec = {"obs": leaf}, spec_of(obs=(window, None))
    np.testing.assert_array_equal(
        extract_windows(series, spec, range(depth + 1), filled=filled)["obs"], padded
    )
    for position in range(depth + 1):
        np.testing.assert_array_equal(
            extract_windows(series, spec, position, filled=filled)["obs"], padded[:, position]
        )
    per_row = np.array([5, 4, 1], np.uint8)
    np.testing.assert_array_equal(
        extract_windows(series, spec, per_row, filled=filled)["obs"],
        padded[np.arange(ROWS), per_row],
    )


@pytest.mark.parametrize("window", [1, 4])
def test_static_positions_past_a_sequence_clamp_like_traced_ones(window):
    depth = 5
    leaf = random_series(depth + window)
    lengths = np.array([0, 2, depth])  # the first row has no filled step, only its first state
    filled = np.arange(depth) < lengths[:, None]
    series, spec = {"obs": leaf}, spec_of(obs=(window, None))
    last = np.array([join(leaf[row, n : n + window]) for row, n in enumerate(lengths)])
    first = np.array([join(row[:window]) for row in leaf])

    for position in (depth, depth + 1, depth + 20):
        for form in (position, np.full(ROWS, position)):
            states = extract_windows(series, spec, form, filled=filled)["obs"]
            np.testing.assert_array_equal(states, last)
    states = extract_windows(series, spec, [0, depth + 1], filled=filled)["obs"]
    np.testing.assert_array_equal(states, np.stack((first, last), axis=1))


def test_filled_does_not_excuse_impossible_positions():
    spec, filled = spec_of(obs=(4, None)), np.ones((ROWS, 5), bool)
    for position in (-1, [-1, 2]):
        with pytest.raises(ValueError, match="exceed"):
            extract_windows({"obs": random_series(9)}, spec, position, filled=filled)
    # Five filled steps need 5 + 4 entries.
    with pytest.raises(ValueError, match="exceed"):
        extract_windows({"obs": random_series(8)}, spec, 6, filled=filled)


def test_a_window_starts_over_at_an_episode_start_and_otherwise_reads_the_history():
    hist_0, hist_1, hist_2, *frames = random_series(3 + 5, rows=1)[0]
    series = {"obs": np.stack((hist_0, hist_1, hist_2, *frames))[None]}
    starts = np.array([[False, False, True, False, False]])
    states = extract_windows(series, spec_of(obs=(4, 1)), range(5), episode_starts=starts)["obs"][0]
    np.testing.assert_array_equal(states[0], join([hist_0, hist_1, hist_2, frames[0]]))
    np.testing.assert_array_equal(states[1], join([hist_1, hist_2, frames[0], frames[1]]))
    np.testing.assert_array_equal(states[2], join([frames[2]] * 4))
    np.testing.assert_array_equal(states[3], join([frames[2]] * 3 + [frames[3]]))
    np.testing.assert_array_equal(states[4], join([frames[2]] * 2 + [frames[3], frames[4]]))


@pytest.mark.parametrize("window", [1, 3, 4])
def test_episode_starts_match_a_simulated_frame_stack(window):
    rows, states = 6, 12
    starts = np.random.default_rng(1).random((rows, states)) < 0.3
    starts[0] = False
    starts[1, 0] = True
    leaf = random_series(window - 1 + states, dtype=np.float32, rows=rows)
    leaf[1, : window - 1] = np.nan  # history of an episode that is over
    expected = []
    for row in range(rows):
        stack = deque(leaf[row, : window - 1], maxlen=window)
        for step, frame in enumerate(leaf[row, window - 1 :]):
            stack.extend([frame] * (window if starts[row, step] else 1))
            expected.append(join(stack))
    expected = np.array(expected).reshape(rows, states, *expected[0].shape)

    series, spec = {"obs": leaf}, spec_of(obs=(window, 1))
    np.testing.assert_array_equal(
        extract_windows(series, spec, range(states), episode_starts=starts)["obs"], expected
    )
    np.testing.assert_array_equal(
        extract_windows(series, spec, 5, episode_starts=starts)["obs"], expected[:, 5]
    )
    per_row = np.array([0, 0, 3, 11, 7, 2], np.uint8)
    np.testing.assert_array_equal(
        extract_windows(series, spec, per_row, episode_starts=starts)["obs"],
        expected[np.arange(rows), per_row],
    )


# --- extract_obs_pair --------------------------------------------------------------------------


@pytest.mark.parametrize("next_offset", [1, 4])
@pytest.mark.parametrize("window", [1, 3, 4, 255])
def test_transition_pairs_are_slices_in_the_stored_dtype(window, next_offset):
    leaf = random_series(window + next_offset)
    spec = spec_of(obs=(window, next_offset))
    obses, nxtobses = extract_obs_pair({"obs": leaf}, spec)
    assert obses["obs"].dtype == nxtobses["obs"].dtype == np.uint8
    np.testing.assert_array_equal(obses["obs"], [join(row[:window]) for row in leaf])
    np.testing.assert_array_equal(nxtobses["obs"], [join(row[next_offset:]) for row in leaf])

    used = primitives(jax.make_jaxpr(lambda s: extract_obs_pair(s, spec))({"obs": leaf}).jaxpr)
    assert "slice" in used
    computing = {"gather", "dynamic_slice", "dot_general", "convert_element_type", "add", "mul"}
    assert used.isdisjoint(computing)


def test_mixed_observations_follow_the_view_of_each_key():
    pixels, proprio = random_series(5), random_series(2, (3,), np.float32)
    series = {"pixels": pixels, "proprio": proprio}
    obses, nxtobses = extract_obs_pair(series, spec_of(pixels=(4, 1), proprio=(1, 1)))
    np.testing.assert_array_equal(obses["pixels"], [join(row[:4]) for row in pixels])
    np.testing.assert_array_equal(nxtobses["pixels"], [join(row[1:]) for row in pixels])
    np.testing.assert_array_equal(obses["proprio"], proprio[:, 0])
    np.testing.assert_array_equal(nxtobses["proprio"], proprio[:, 1])


def test_sequences_have_no_transition_pair():
    series = {"pixels": random_series(8), "proprio": random_series(2, (3,))}
    with pytest.raises(ValueError, match="pixels"):
        extract_obs_pair(series, spec_of(pixels=(4, None), proprio=(1, 1)))


def test_nan_in_unused_entries_never_reaches_a_state():
    leaf = random_series(8, dtype=np.float32)
    leaf[:, [3, 7]] = np.nan
    obses, nxtobses = extract_obs_pair({"obs": leaf}, spec_of(obs=(3, 4)))
    assert np.isfinite(obses["obs"]).all() and np.isfinite(nxtobses["obs"]).all()
    gathered = extract_windows({"obs": leaf}, spec_of(obs=(3, None)), np.array([0, 4, 0]))
    assert np.isfinite(gathered["obs"]).all()


# --- Model inputs ------------------------------------------------------------------------------


def test_normalization_sees_whole_states_after_the_uint8_conversion():
    pixels, proprio = random_series(5), random_series(2, (3,), np.float32)
    series = {"pixels": pixels, "proprio": proprio}
    spec = spec_of(pixels=(4, 1), proprio=(1, 1))
    stacked = np.array([join(row[1:]) for row in pixels])

    plain = extract_and_normalize(series, spec, 1)
    assert plain["pixels"].dtype == plain["proprio"].dtype == jnp.float32
    np.testing.assert_allclose(plain["pixels"], stacked / 255.0, rtol=1e-6)
    np.testing.assert_array_equal(plain["proprio"], proprio[:, 1])

    def shift(obses, means):
        return {key: value - means[key] for key, value in obses.items()}

    # One mean per stacked channel only fits after stacking.
    means = {"pixels": np.arange(4, dtype=np.float32), "proprio": np.ones(3, np.float32)}
    shifted = extract_and_normalize(series, spec, 1, obs_apply=shift, obs_stats=means)
    np.testing.assert_allclose(shifted["pixels"], stacked / 255.0 - np.arange(4), atol=1e-6)
    np.testing.assert_allclose(shifted["proprio"], proprio[:, 1] - 1, rtol=1e-6)

    raw = extract_and_normalize(series, spec, 1, convert_uint8=False)
    assert raw["pixels"].dtype == np.uint8
    np.testing.assert_array_equal(raw["pixels"], stacked)


def test_augmentation_gets_only_the_requested_states():
    leaf = random_series(9)
    series, spec = {"obs": leaf}, spec_of(obs=(4, None))
    key = jax.random.key(0)
    calls = []

    def augment(received, obses):
        calls.append((received, obses["obs"].shape, obses["obs"].dtype))
        return {name: value + 1 for name, value in obses.items()}

    states = extract_and_augment(series, spec, [0, 2], key, augment)["obs"]
    expected = np.array([[join(row[p : p + 4]) for p in (0, 2)] for row in leaf])
    np.testing.assert_allclose(states, expected / 255.0 + 1, rtol=1e-6)

    per_row = np.array([5, 0, 1], np.uint8)
    states = extract_and_augment(series, spec, per_row, key, augment, convert_uint8=False)["obs"]
    expected = np.array([join(leaf[row, p : p + 4]) for row, p in enumerate(per_row)])
    np.testing.assert_array_equal(states, expected + np.uint8(1))

    assert [call[1:] for call in calls] == [
        ((ROWS, 2, 2, 2, 4), jnp.float32),
        ((ROWS, 2, 2, 4), jnp.uint8),
    ]
    assert all(received is key for received, *_ in calls)


@pytest.mark.parametrize("window", [1, 4])
def test_one_critic_pass_values_all_states_and_successors(window):
    states = 6
    leaf = random_series(window - 1 + states, (3,), np.float32)
    weights = np.arange(1, 3 * window + 1, dtype=np.float32)
    batches = []

    def critic(obses):
        batches.append(obses["obs"].shape)
        return obses["obs"] @ weights[:, None]

    values, next_values = evaluate_series_values(critic, {"obs": leaf}, spec_of(obs=(window, 1)))
    assert batches == [(ROWS * states, 3 * window)]
    expected = np.array(
        [[[join(row[p : p + window]) @ weights] for p in range(states)] for row in leaf]
    )
    np.testing.assert_allclose(values, expected[:, :-1], rtol=1e-6)
    np.testing.assert_allclose(next_values, expected[:, 1:], rtol=1e-6)


# Batches bound the memory of the critic pass and change nothing else. The remainder is its own batch:
# 16 * 129 = 2064 states are 8 batches of 256 and one of 16. Integer weights make all sums exact.
@pytest.mark.parametrize(
    "rows, states, batch_size, shapes",
    [
        (16, 129, 256, [256, 16]),
        (3, 4, 6, [6]),
        (3, 4, 5, [5, 2]),
        (3, 4, 12, [12]),
        (3, 4, 256, [12]),
    ],
)
def test_critic_pass_in_batches_equals_a_single_one(rows, states, batch_size, shapes):
    leaf = random_series(states, (3,), rows=rows)
    weights = np.arange(1, 4, dtype=np.float32)
    traced = []

    def critic(obses):
        traced.append(len(obses["obs"]))
        return obses["obs"].astype(jnp.float32) @ weights[:, None]

    series, spec = {"obs": leaf}, spec_of(obs=(1, 1))
    values, next_values = evaluate_series_values(critic, series, spec, batch_size=batch_size)
    assert traced == shapes
    expected = (leaf.astype(np.float32) @ weights)[..., None]
    np.testing.assert_array_equal(values, expected[:, :-1])
    np.testing.assert_array_equal(next_values, expected[:, 1:])


def test_critic_pass_rejects_empty_batches():
    with pytest.raises(ValueError, match="positive"):
        evaluate_series_values(
            lambda obses: obses["obs"], {"obs": random_series(4)}, spec_of(obs=(1, 1)), batch_size=0
        )


def test_critic_pass_respects_episode_starts():
    leaf = np.array([[[1.0], [2.0], [4.0], [8.0]]], np.float32)
    values, next_values = evaluate_series_values(
        lambda obses: obses["obs"].sum(axis=-1),
        {"obs": leaf},
        spec_of(obs=(2, 1)),
        episode_starts=np.array([[False, True, False]]),
    )
    # States: [1, 2], then [4, 4] after the reset, then [4, 8].
    np.testing.assert_array_equal(values, [[3.0, 8.0]])
    np.testing.assert_array_equal(next_values, [[8.0, 12.0]])


def test_critic_pass_rejects_keys_with_different_numbers_of_states():
    series = {"a": random_series(5, (3,)), "b": random_series(6, (3,))}
    with pytest.raises(ValueError, match="numbers of states"):
        evaluate_series_values(lambda obses: obses["a"], series, spec_of(a=(1, 1), b=(1, 1)))


# --- Legacy batches ----------------------------------------------------------------------------


def test_legacy_pairs_become_a_series_with_the_same_states():
    obses = {"obs": random_series(4, seed=1)[:, 0]}
    nxtobses = {"obs": random_series(4, seed=2)[:, 0]}
    batch = {"obses": obses, "nxtobses": nxtobses, "rewards": np.ones((ROWS, 1))}
    spec = spec_of(obs=(1, 1))
    packed = ensure_series_batch(batch, spec)
    assert set(packed) == {"obs_series", "rewards"} and "obses" in batch
    assert isinstance(packed["obs_series"]["obs"], np.ndarray)  # no transfer on the host
    read, read_next = extract_obs_pair(packed["obs_series"], spec)
    np.testing.assert_array_equal(read["obs"], obses["obs"])
    np.testing.assert_array_equal(read_next["obs"], nxtobses["obs"])
    assert ensure_series_batch(packed, spec) is packed

    on_device = pack_endpoints(
        jax.tree.map(jnp.asarray, obses), jax.tree.map(jnp.asarray, nxtobses)
    )
    assert isinstance(on_device["obs"], jax.Array)
    np.testing.assert_array_equal(on_device["obs"], packed["obs_series"]["obs"])


def test_legacy_batches_reject_views_that_would_stack_them_again():
    batch = {"obses": {"obs": random_series(4)}, "nxtobses": {"obs": random_series(4)}}
    with pytest.raises(ValueError, match="whole states"):
        ensure_series_batch(batch, spec_of(obs=(4, 4)))


# --- Series from ferrb -------------------------------------------------------------------------


def make_need(compress, prioritized, n_step=1, depth=None):
    options = dict(
        buffer_size=64,
        observation_space={"pixels": (4, 4, 4), "proprio": (3,)},
        action_shape_or_n=1,
        n_step=n_step,
        priority=PriorityNeed(alpha=0.6, eps=1e-6) if prioritized else None,
        compress_observations=compress,
        seed=7,
    )
    if depth is None:
        return LocalReplayNeed(**options)
    return SelfPredictionReplayNeed(**options, prediction_depth=depth)


def fill(replay, steps=150):
    """Frame-stacked episodes of 2 to 9 steps, enough to wrap around the replay."""
    rng = np.random.default_rng(3)

    def observe(stack):
        return {"pixels": join(stack)[None], "proprio": rng.normal(size=(1, 3)).astype(np.float32)}

    def frame():
        return rng.integers(0, 256, (4, 4, 1), np.uint8)

    remaining = 0
    for step in range(1, steps + 1):
        if remaining == 0:
            remaining = int(rng.integers(2, 10))
            stack = deque([frame()] * 4, maxlen=4)
            obs = observe(stack)
        remaining = 0 if step == steps else remaining - 1  # the last episode is complete too
        stack.append(frame())
        nxtobs = observe(stack)
        action, reward = rng.normal(size=(1, 1)).astype(np.float32), rng.normal(size=1)
        ended, terminal = remaining == 0, rng.random() < 0.5
        replay.add(obs, action, reward, nxtobs, [ended and terminal], [ended and not terminal])
        obs = nxtobs


def twins(need, make=replay_factory.make_replay_buffer):
    """Two replays with the same contents and the same random draws ahead."""
    replays = make(need), make(need)
    for replay in replays:
        fill(replay)
    return replays


def assert_same_columns(series, whole):
    assert set(series) - {"obs_series"} == set(whole) - {"obses", "nxtobses"}
    for name in set(series) - {"obs_series"}:
        np.testing.assert_array_equal(series[name], whole[name])


def assert_same_states(states, whole):
    assert set(states) == set(whole)
    for key, value in whole.items():
        assert states[key].dtype == value.dtype
        np.testing.assert_array_equal(states[key], value)


@pytest.mark.parametrize("n_step", [1, 3])
@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("compress", [False, True])
def test_ferrb_series_hold_the_transitions_of_sample(compress, prioritized, n_step):
    whole_replay, series_replay = twins(make_need(compress, prioritized, n_step))
    spec = SeriesSpec.from_mapping(series_replay.series_spec())
    for _ in range(3):
        whole, series = whole_replay.sample(16, 0.5), series_replay.sample_series(16, 0.5)
        assert_same_columns(series, whole)
        obses, nxtobses = extract_obs_pair(series["obs_series"], spec)
        assert_same_states(obses, whole["obses"])
        assert_same_states(nxtobses, whole["nxtobses"])
        if prioritized:
            priorities = np.arange(1, 17, dtype=np.float32)
            whole_replay.update_priorities(whole["indexes"], priorities)
            series_replay.update_priorities(series["indexes"], priorities)


@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("compress", [False, True])
def test_ferrb_series_hold_the_sequences_of_sample(compress, prioritized):
    depth = 5
    whole_replay, series_replay = twins(make_need(compress, prioritized, depth=depth))
    whole = whole_replay.sample(32, 0.5)
    series = series_replay.sample_series(32, 0.5, sequence_length=depth)
    assert not whole["filled"].all()  # some sequences are padded
    assert_same_columns(series, whole)
    spec = SeriesSpec.from_mapping(series_replay.series_spec(sequence_length=depth))
    assert all(view.next_offset is None for view in spec.values())
    states = extract_windows(series["obs_series"], spec, range(depth + 1), filled=series["filled"])
    assert_same_states(states, whole["obses"])


def test_sequence_replays_return_transitions_without_a_sequence_length():
    replay, _ = twins(make_need(compress=False, prioritized=False, depth=5))
    batch = replay.sample_series(8)
    assert "filled" not in batch and batch["rewards"].shape == (8, 1)
    obses, nxtobses = extract_obs_pair(
        batch["obs_series"], SeriesSpec.from_mapping(replay.series_spec())
    )
    assert obses["pixels"].shape == nxtobses["pixels"].shape == (8, 4, 4, 4)


def test_uniform_series_of_a_prioritized_replay_have_no_priorities():
    replay, _ = twins(make_need(compress=False, prioritized=True))
    assert {"weights", "indexes"} <= set(replay.sample_series(8))
    assert {"weights", "indexes"}.isdisjoint(replay.sample_series(8, uniform=True))


@pytest.mark.parametrize(
    "make", [replay_factory.make_replay_buffer, replay_factory.make_apex_replay]
)
def test_host_replays_keep_their_interface_and_add_series(make):
    replay = make(make_need(compress=False, prioritized=True))
    for protocol in (ReplayBuffer, PrioritizedReplayBuffer, SeriesReplay):
        assert isinstance(replay, protocol)
    fill(replay, steps=20)
    assert len(replay) == 20
    assert replay.prioritized
    obs = {"pixels": np.zeros((4, 4, 4), np.uint8), "proprio": np.zeros(3, np.float32)}
    replay.add_worker(0, obs, np.zeros(1, np.float32), 0.0, obs, True)
    assert len(replay) == 21
    with replay.prefetch(4) as batches:
        assert set(next(batches)["obses"]) == {"pixels", "proprio"}


def test_a_replay_that_samples_series_itself_is_not_wrapped(monkeypatch):
    class Native:
        def __init__(self, **options):
            pass

        def sample_series(self, *args, **kwargs):
            pass

    monkeypatch.setattr(replay_factory.ferrb, "ReplayBuffer", Native)
    need = make_need(compress=False, prioritized=True)
    assert type(replay_factory.make_replay_buffer(need)) is Native
    assert type(replay_factory.make_apex_replay(need)) is Native
