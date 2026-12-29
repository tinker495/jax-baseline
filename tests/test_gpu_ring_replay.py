"""Contract of the device replay that stores every observation once (#181), on CPU.

Author: ksjung (tinker495)
Why: the replay kept ``obses`` and ``nxtobses`` of every transition. It now reads successors from the
next row of a Flashbax trajectory buffer, or from a small ring of terminal observations.
What: each test names the behavior that it specifies. Expected transitions come from ``Model``, which
replays the recorded steps in plain Python, never from the output of the replay.
"""

from __future__ import annotations

import re
from collections import Counter
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flashbax.buffers import sum_tree
from flashbax.buffers.prioritised_trajectory_buffer import (
    PrioritisedTrajectoryBufferState,
)
from flashbax.buffers.trajectory_buffer import TrajectoryBufferState

from jaxbl.core.replay_protocol import (
    DeviceSeriesReplay,
    LocalReplayNeed,
    PriorityNeed,
    SelfPredictionReplayNeed,
)
from jaxbl.core.rollout import ActionSelection, RolloutEngine, RolloutSpec
from replay_memory.flashbax_buffer import FlashbaxReplayBuffer

CPU = jax.devices("cpu")[0]
GAMMA = 0.5  # returns of small integers stay exact


def make_replay(size, workers=1, horizon=1, prioritized=False, depth=None, eps=0.0):
    options = dict(
        buffer_size=size,
        observation_space={"policy": (1,), "critic": (2,)},
        action_shape_or_n=1,
        worker_size=workers,
        n_step=horizon,
        gamma=GAMMA,
        priority=PriorityNeed(alpha=0.5, eps=eps) if prioritized else None,
        memory_backend="gpu",
        device=CPU,
    )
    if depth is None:
        return FlashbaxReplayBuffer(LocalReplayNeed(**options))
    return FlashbaxReplayBuffer(SelfPredictionReplayNeed(**options, prediction_depth=depth))


def observe(values):
    """Two observation groups of different shapes that both identify the state."""
    values = np.asarray(values, np.float32)
    return {"policy": values[..., None], "critic": np.stack((values, -values), axis=-1)}


def assert_observes(actual, values):
    jax.tree.map(np.testing.assert_array_equal, actual, observe(values))


class Model:
    """Random episodes, and in plain Python the transitions that a replay may return of them.

    States have unique numbers. A terminal state is followed by the first state of the next episode,
    or, for workers with NEXT_STEP autoreset, first by a reset-only step that is masked. ``breaks``
    is how often an episode stops without a flag: by a jump to another state or by a masked step.
    """

    def __init__(self, seed, workers, end_rate=0.2, masked=True, breaks=0.0):
        self.rng = np.random.default_rng(seed)
        self.workers, self.end_rate, self.breaks = workers, end_rate, breaks
        self.steps = [[] for _ in range(workers)]
        self.states = np.arange(workers) * 100_000 + 1
        # The first worker resets within the step and stores every step.
        self.next_step_reset = masked & (np.arange(workers) > 0)
        self.reset_only = np.zeros(workers, bool)
        self.broken = set()  # (time, worker) of the steps after which an episode stopped silently

    def step(self):
        """Arguments of the next ``add``."""
        ends = self.rng.random((2, self.workers)) < self.end_rate / 2
        rewards = self.rng.integers(-8, 8, self.workers).astype(np.float32)
        active = ~self.reset_only
        for worker, history in enumerate(self.steps):
            if history and history[-1] and self.rng.random() < self.breaks and active[worker]:
                if not (history[-1][3] or history[-1][4]):
                    history[-1][4] = True  # as good as truncated
                    self.broken.add((len(history) - 1, worker))
                active[worker] = self.rng.random() < 0.5
                self.states[worker] += 50
            state = int(self.states[worker])
            step = [state, rewards[worker], state + 1, *ends[:, worker]]
            history.append(step if active[worker] else None)
        states = self.states.copy()
        done = ends.any(axis=0) & active
        self.reset_only = done & self.next_step_reset
        # The terminal state is what a reset-only step sees; otherwise 50 marks the reset.
        self.states = states + np.where(active & (~done | self.reset_only), 1, 51)
        inputs = (observe(states), states % 1000, rewards, observe(states + 1), *ends)
        return inputs if active.all() else (*inputs, active)

    def windows(self, depth, capacity, slots=256):
        """Per sampleable state, its stored steps up to an episode end or ``depth`` of them.

        Only the newest ``slots`` ends still have their terminal observation. A silent end shows
        with the next step, after all flagged ends of its own step.
        """
        ended = [
            (time, worker)
            for worker, history in enumerate(self.steps)
            for time, step in enumerate(history)
            if step and (step[3] or step[4])
        ]
        ended.sort(key=lambda end: (end[0], end in self.broken, end[1]))
        kept, found = set(ended[-slots:]), {}
        for worker, history in enumerate(self.steps):
            newest = len(history) - depth
            for start in range(max(newest - max(capacity, 2), 0), newest):
                if history[start] is None:
                    continue
                window = []
                for time in range(start, start + depth):
                    window.append(history[time])
                    if window[-1][3] or window[-1][4]:
                        break
                if (time, worker) in kept or not (window[-1][3] or window[-1][4]):
                    found[window[0][0]] = window
        return found


def peek(replay, rows):
    """Draw from the current key without advancing it."""
    return replay._sample_series_compiled(
        replay.state, replay._key, rows, 0.4, sequence_length=replay.prediction_depth
    )[1]


def assert_transitions(batch, windows):
    """Every sampled row is the n-step transition of its first state."""
    starts = batch["obs_series"]["policy"][:, 0, 0].astype(int)
    expected = [windows[start] for start in starts]
    returns = [sum(GAMMA**i * step[1] for i, step in enumerate(window)) for window in expected]
    assert_observes(jax.tree.map(lambda x: x[:, 0], batch["obs_series"]), starts)
    assert_observes(
        jax.tree.map(lambda x: x[:, 1], batch["obs_series"]), [window[-1][2] for window in expected]
    )
    np.testing.assert_array_equal(batch["actions"][:, 0], starts % 1000)
    np.testing.assert_array_equal(batch["rewards"][:, 0], returns)
    # Binary, also when the episode ended before the horizon.
    np.testing.assert_array_equal(batch["terminateds"][:, 0], [w[-1][3] for w in expected])
    return set(starts)


def assert_sequences(batch, windows, depth):
    """Every sampled row holds the steps after its first state, the last one repeated."""
    starts = batch["obs_series"]["policy"][:, 0, 0].astype(int)
    for row, start in enumerate(starts):
        window = windows[start]
        steps = [window[min(i, len(window) - 1)] for i in range(depth)]
        np.testing.assert_array_equal(batch["filled"][row], np.arange(depth) < len(window))
        np.testing.assert_array_equal(batch["actions"][row, :, 0], [s[0] % 1000 for s in steps])
        np.testing.assert_array_equal(batch["rewards"][row], [step[1] for step in steps])
        np.testing.assert_array_equal(batch["terminateds"][row], [step[3] for step in steps])
        obses = jax.tree.map(lambda value, row=row: value[row], batch["obs_series"])
        assert_observes(obses, [start, *(step[2] for step in steps)])
    return set(starts)


def live_rows(replay):
    """Rows that can be sampled, after checking everything that is derived from them."""
    state = jax.device_get(replay.state)
    np.testing.assert_array_equal(
        state.block_counts, state.live.reshape(len(state.block_counts), -1).sum(axis=1)
    )
    rows = np.flatnonzero(state.live)
    assert len(rows) == len(replay)
    return rows


def prioritized_rows(replay):
    """Rows whose leaf of Flashbax's sum tree holds a priority."""
    tree = replay.state.buf.sum_tree_state
    return np.flatnonzero(sum_tree.get_batch(tree, jnp.arange(tree.capacity)))


def end_steps(replay, count, first=0):
    """One-step episodes of one worker: state ``2 * i`` times out in state ``2 * i + 1``."""
    for i in range(first, first + count):
        replay.add(observe([2 * i]), [2 * i], [2 * i], observe([2 * i + 1]), [False], [True])


def mask_step(replay):
    """A reset-only step of one worker, recognizable by its action."""
    replay.add(observe([-1]), [-1], [0], observe([-2]), [False], [False], [False])


def single_draws(replay, draws=4096):
    """Actions of independent samples of one row."""
    keys = jax.random.split(jax.random.PRNGKey(131207), draws)
    batches = jax.vmap(lambda key: replay._sample_series(replay.state, key, 1, 0.4)[1])(keys)
    return np.asarray(batches["actions"]).reshape(-1)


def fill(replay, steps, first=0):
    """An endless episode of one worker whose states count up."""
    for i in range(first, first + steps):
        replay.add(observe([i]), [i], [1], observe([i + 1]), [False])


# Author: ksjung (tinker495). Specifies the storage of #181: Flashbax's own trajectory states, whose
# rows hold one observation, behind the protocol by which the learners recognize a device replay.
@pytest.mark.parametrize(
    "prioritized, state_type",
    [(False, TrajectoryBufferState), (True, PrioritisedTrajectoryBufferState)],
)
def test_storage_is_a_flashbax_trajectory_buffer(prioritized, state_type):
    replay = make_replay(24, workers=3, horizon=3, prioritized=prioritized)
    assert isinstance(replay, DeviceSeriesReplay)
    assert type(replay.state.buf) is state_type
    assert "nxtobses" not in replay.state.buf.experience
    # Eight steps per worker and the three newest ones, whose returns are incomplete.
    assert replay.state.buf.experience["obses"]["critic"].shape == (3, 11, 2)


# Author: ksjung (tinker495). Specifies the transitions: discounted sums up to the horizon or the
# first episode end, the successor that the step reported (also at a timeout), a binary termination
# flag, and no masked or overwritten step. An episode that stops without a flag, by a jump to another
# state or by a masked step, counts as truncated there. Rings of 4 to 13 steps wrap many times; single device
# steps mix with host blocks of any length, and all three ways of sampling agree.
@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("horizon, capacity", [(1, 3), (1, 8), (3, 1), (3, 5), (5, 8)])
def test_transitions_match_the_recorded_steps(horizon, capacity, prioritized):
    workers = 3
    replay = make_replay(capacity * workers, workers, horizon, prioritized)
    model = Model(horizon * 10 + capacity, workers, breaks=0.1)
    fused = jax.jit(replay._sample_series, static_argnums=(2, 3))
    checks = {horizon + 1, horizon + 2, 9, 14, 21, 40, 41, 77, 150}
    for tick in range(1, 151):
        inputs = model.step()
        replay.add(*(jax.device_put(inputs, CPU) if tick % 17 == 0 else inputs))
        if tick not in checks:
            continue
        windows = model.windows(horizon, capacity)
        rows = live_rows(replay)
        assert len(rows) == len(windows)
        if prioritized:
            # Any other row's mass would dilute the chances of these.
            np.testing.assert_array_equal(prioritized_rows(replay), rows)
        if not windows:
            continue
        preview = jax.device_get(peek(replay, 256))
        _, inside = jax.device_get(fused(replay.state, replay._key, 256, 0.4))
        batch = jax.device_get(replay.sample_series(256))
        jax.tree.map(np.testing.assert_array_equal, batch, preview)
        jax.tree.map(np.testing.assert_array_equal, batch, inside)
        assert assert_transitions(batch, windows) == set(windows)
        if prioritized:
            # The masses must stay with their rows through the insertions that follow.
            replay.update_priorities(batch["indexes"], model.rng.integers(1, 9, 256))
            again = jax.device_get(replay.sample_series(256))
            assert assert_transitions(again, windows) <= set(windows)
            assert np.isfinite(again["weights"]).all() and again["weights"].max() == 1


# Author: ksjung (tinker495). Specifies the sequences of SPR and BBF: single rewards and all the
# observations of a window. Past an episode end, the last transition and its true successor repeat.
@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_prediction_sequences_stop_at_episode_ends(prioritized, masked):
    replay = make_replay(16, workers=2, horizon=10, prioritized=prioritized, depth=5)
    model = Model(3, 2, masked=masked, breaks=0.1)
    for tick in range(1, 61):
        replay.add(*model.step())
        if tick in (6, 13, 14, 37, 60):
            windows = model.windows(5, 8)
            assert len(replay) == len(windows)
            batch = jax.device_get(replay.sample_series(128, sequence_length=5))
            assert assert_sequences(batch, windows, 5) == set(windows)
            assert ("weights" in batch) == prioritized


# Author: ksjung (tinker495). Specifies the warmup of a Flashbax trajectory buffer: the first sample
# needs a whole window, and an episode end does not shorten it. Clearing starts over.
@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("options, window", [({"horizon": 3}, 4), ({"depth": 5}, 6)])
def test_sampling_starts_with_a_complete_window(prioritized, options, window):
    replay = make_replay(8, prioritized=prioritized, **options)
    for _ in range(2):
        replay.add(observe([1]), [1], [1], observe([2]), [True])
        fill(replay, window - 2, first=10)
        assert len(replay) == 0
        with pytest.raises(ValueError, match="empty replay"):
            replay.sample_series(1, sequence_length=options.get("depth"))
        fill(replay, 1, first=9 + window)
        assert len(replay) == 1
        assert (
            replay.sample_series(1, sequence_length=options.get("depth"))["obs_series"][
                "policy"
            ].reshape(-1)[0]
            == 1
        )
        replay.clear()


# Author: ksjung (tinker495). Specifies ``store_mask``: the reset-only step right after an episode end
# is never a start, not even with one-step episodes, where it is every other step. A mask that first
# appears after the learner sampled must not compile the learner's program again.
@pytest.mark.parametrize("prioritized", [False, True])
def test_reset_only_steps_are_never_sampled(prioritized):
    replay = make_replay(12, prioritized=prioritized)
    sample = jax.jit(replay._sample_series, static_argnums=(2, 3))
    fill(replay, 4)
    sample(replay.state, replay._key, 64, 0.4)
    for i in range(10, 40, 2):
        replay.add(observe([i]), [i], [i], observe([i + 1]), [False], [True])
        replay.add(observe([-1]), [0], [0], observe([-2]), [False], [False], [False])
    assert len(replay) == 6
    for seed in range(20):
        key = jax.device_put(jax.random.PRNGKey(seed), CPU)  # committed, like the replay's own
        _, batch = sample(replay.state, key, 64, 0.4)
        starts = np.asarray(batch["actions"][:, 0])
        # Thirteen steps are stored; the newest is incomplete and every other one is a reset.
        assert set(starts) <= set(range(28, 40, 2))
        assert_observes(jax.tree.map(lambda x: x[:, 1], batch["obs_series"]), starts + 1)
    assert sample._cache_size() == 1


# Author: ksjung (tinker495). Regression: a sample of one row returned a masked step when all of its
# sixteen random candidates were masked. Any share of masked steps must do, on every draw.
@pytest.mark.parametrize("prioritized", [False, True])
def test_single_row_samples_avoid_masked_steps(prioritized):
    alternating = make_replay(12, prioritized=prioritized)
    for i in range(20):
        end_steps(alternating, 1, first=i)
        mask_step(alternating)
    assert set(single_draws(alternating)) == set(range(28, 40, 2))
    alternating._key = jax.device_put(jax.random.PRNGKey(131207), CPU)
    assert alternating.sample_series(1)["actions"][0, 0] in range(28, 40, 2)

    lonely = make_replay(64, workers=32, prioritized=prioritized)
    active = np.arange(32) == 7
    for i in range(5):
        states = 100 * i + np.arange(32)
        zeros = np.zeros(32)
        lonely.add(observe(states), states, zeros, observe(states + 1), ~active, active, active)
    assert set(single_draws(lonely)) == {207, 307}


# Author: ksjung (tinker495). Regression: a replay of one transition became empty again when a masked
# step took the only complete place, after it had been found ready to sample. NEXT_STEP autoreset
# masks at most every other step, and with two complete places per worker one is always stored.
@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("options", [{"horizon": 1}, {"horizon": 3}, {"depth": 2}])
def test_the_smallest_replay_never_empties_again(options, prioritized):
    replay = make_replay(1, prioritized=prioritized, **options)
    ready = False
    for i in range(12):
        for add in (lambda i=i: end_steps(replay, 1, first=i), lambda: mask_step(replay)):
            add()
            ready |= len(replay) > 0
            if ready:
                assert len(live_rows(replay)) >= 1
                assert (
                    replay.sample_series(1, sequence_length=options.get("depth"))[
                        "actions"
                    ].reshape(-1)[0]
                    >= 0
                )
    assert ready


# Author: ksjung (tinker495). Specifies the uniform sampler's search at the edges of its blocks of 256
# rows: empty blocks are skipped, and the first and the last row of a block are reached.
@pytest.mark.parametrize("rows", [[0], [255], [256], [1002], [0, 255, 256, 511, 1002], [300, 301]])
def test_uniform_rows_cover_exactly_the_live_ones(rows):
    replay = make_replay(1002)
    state = replay.state
    live = np.zeros(state.live.shape, bool)
    live[rows] = True
    counts = live.reshape(len(state.block_counts), -1).sum(axis=1)
    state = state._replace(live=jnp.asarray(live), block_counts=jnp.asarray(counts, jnp.int32))
    drawn = Counter(np.asarray(replay._uniform_rows(state, replay._key, 5000)).tolist())
    assert set(drawn) == set(rows)
    mean = 5000 / len(rows)
    assert all(abs(count - mean) < 5 * np.sqrt(mean) for count in drawn.values())


class EndlessEnv:
    """Every session starts ten states later, and no step reports an episode end."""

    def __init__(self):
        self.state = 0

    def reset(self):
        self.state = (self.state // 10 + 1) * 10
        return jax.tree.map(lambda value: value[0], observe([self.state])), {}

    def step(self, action):
        self.state += 1
        return jax.tree.map(lambda value: value[0], observe([self.state])), 1.0, False, False, {}


# Author: ksjung (tinker495). Regression: a second training session resets the environment without
# flagging the end of the first one, and its first observation was returned as the successor of the
# first session's last step. The successor is the one that the step reported.
@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("options", [{"horizon": 1}, {"horizon": 3}, {"horizon": 3, "steps": 2}])
def test_training_sessions_do_not_continue_each_other(options, staged):
    steps, horizon = options.get("steps", 1), options["horizon"]
    replay = make_replay(16, horizon=horizon)
    unused = mock.Mock(side_effect=AssertionError("the test does not train"))
    spec = RolloutSpec(
        env=EndlessEnv(),
        replay_buffer=replay,
        learning_starts=1000,
        train_freq=1,
        gradient_steps=1,
        eval_freq=None,
        worker_size=1,
        single_action=lambda obs, _: ActionSelection(np.zeros(1), np.zeros(1)),
        vector_action=unused,
        force_reset=None,
        train=unused,
        evaluate=unused,
        describe=unused,
        bind_loss_window=lambda _: None,
        record_rollout_episode=unused,
        checkpoint_on_episode_end=unused,
        checkpoint_pulse=unused,
    )
    engine = RolloutEngine(spec)
    for _ in range(6):
        engine.learn_single_env(range(steps))
        if not staged:
            replay.flush()
    batch = jax.device_get(replay.sample_series(256))
    seen = {
        (int(start), int(successor)): reward
        for start, successor, reward in zip(
            batch["obs_series"]["policy"][:, 0, 0],
            batch["obs_series"]["policy"][:, 1, 0],
            batch["rewards"][:, 0],
        )
    }
    # Every start bootstraps from the last state of its own session.
    stored = [(10 * s + i, 10 * s + steps) for s in range(1, 7) for i in range(steps)][:-horizon]
    returns = {pair: sum(GAMMA**i for i in range(pair[1] - pair[0])) for pair in stored}
    assert seen == returns
    assert not batch["terminateds"].any()


# Author: ksjung (tinker495). Specifies that a replay without any storable step is empty.
@pytest.mark.parametrize("prioritized", [False, True])
def test_a_replay_of_masked_steps_is_empty(prioritized):
    replay = make_replay(4, prioritized=prioritized)
    for _ in range(9):
        replay.add(observe([1]), [1], [1], observe([2]), [False], [False], [False])
    assert len(replay) == 0
    with pytest.raises(ValueError, match="empty replay"):
        replay.sample_series(1)


# Author: ksjung (tinker495). Specifies uniform sampling: every start has the same probability, beside
# masked steps too. The bound is five standard deviations of a binomial count.
def test_uniform_samples_are_uniform():
    # 459 rows lie in two blocks of the sampler.
    replay, model = make_replay(450, workers=3, horizon=3), Model(0, 3, end_rate=0.5)
    for _ in range(400):
        replay.add(*model.step())
    windows, draws = model.windows(3, 150), 200_000
    batch = jax.device_get(replay.sample_series(draws))
    counts = Counter(batch["obs_series"]["policy"][:, 0, 0].astype(int))
    assert set(counts) == set(windows)
    mean = draws / len(windows)
    assert all(abs(count - mean) < 5 * np.sqrt(mean) for count in counts.values())


# Author: ksjung (tinker495). Specifies PER: a start's mass is |p|**alpha, weights are normalized by the
# largest one of the sample, a zero mass is never drawn, and a new start gets the largest mass so far.
def test_priorities_and_importance_weights():
    replay = make_replay(4, prioritized=True)
    fill(replay, 5)
    batch = jax.device_get(replay.sample_series(4))
    starts = batch["obs_series"]["policy"][:, 0, 0]
    np.testing.assert_array_equal(np.sort(starts), np.arange(4))
    replay.update_priorities(batch["indexes"], -(starts**2))
    batch = jax.device_get(replay.sample_series(600, beta=0.5))
    starts = batch["obs_series"]["policy"][:, 0, 0]
    # Stratified draws from masses 0, 1, 2 and 3 meet their expected counts exactly.
    assert Counter(starts) == {1: 100, 2: 200, 3: 300}
    np.testing.assert_allclose(batch["weights"], starts**-0.5, rtol=1e-6)
    fill(replay, 1, first=5)
    starts = jax.device_get(replay.sample_series(900))["obs_series"]["policy"][:, 0, 0]
    assert Counter(starts) == {1: 100, 2: 200, 3: 300, 4: 300}


# Author: ksjung (tinker495). Specifies late priority updates: they never make a start of a step that is
# incomplete, masked or gone, however large they are.
def test_late_priorities_revive_nothing():
    replay = make_replay(4, horizon=3, prioritized=True)
    fill(replay, 20)
    replay.add(observe([20]), [20], [1], observe([21]), [False], [True])
    replay.add(observe([-1]), [0], [0], observe([-1]), [False], [False], [False])
    fill(replay, 3, first=30)
    # Seven stored steps: 19, 20, the reset, 30, 31, 32 and the oldest, 18.
    before = prioritized_rows(replay)
    assert len(before) == 3
    replay.update_priorities(np.arange(7), np.full(7, 1e6))
    np.testing.assert_array_equal(prioritized_rows(replay), before)
    batch = jax.device_get(replay.sample_series(256))
    assert set(batch["actions"][:, 0]) == {18, 19, 20}
    assert len(replay) == 3


# Author: ksjung (tinker495). Specifies ``eps=0``: when every priority has become zero, sampling falls
# back to uniform with unit weights, and priorities that are written afterwards count again.
def test_all_zero_priorities_fall_back_to_uniform():
    replay = make_replay(6, prioritized=True)
    fill(replay, 7)
    replay.update_priorities(replay.sample_series(6)["indexes"], np.zeros(6))
    batch = jax.device_get(replay.sample_series(256))
    assert set(batch["actions"][:, 0]) == set(range(6))
    np.testing.assert_array_equal(batch["weights"], np.ones(256))
    row = int(np.flatnonzero(batch["actions"][:, 0] == 4)[0])
    replay.update_priorities(batch["indexes"][[row]], np.ones(1))
    assert set(jax.device_get(replay.sample_series(64))["actions"][:, 0]) == {4}


# Author: ksjung (tinker495). Specifies the bound of the terminal ring, max(256, size // 64) and enough
# for a window and two more steps of every worker: exactly the transitions that need an older terminal
# observation leave, and no sample ever gets the terminal observation of another episode.
@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("workers, horizon", [(1, 1), (1, 3), (100, 3)])
def test_lost_terminal_observations_take_their_transitions_along(workers, horizon, prioritized):
    # Beside a large ring, one step touches few blocks of the live rows, which are then counted alone.
    capacity = 3000 if workers == 1 else 24
    replay = make_replay(capacity * workers, workers, horizon, prioritized)
    slots = max(256, (horizon + 3) * workers)
    model = Model(horizon, workers, end_rate=0.8, breaks=0.05)
    for _ in range(3):
        for _ in range(capacity // 2):
            replay.add(*model.step())
        for _ in range(100):
            replay.add(*jax.device_put(model.step(), CPU))
        windows = model.windows(horizon, capacity, slots)
        rows = live_rows(replay)
        assert len(rows) == len(windows)
        if prioritized:
            np.testing.assert_array_equal(prioritized_rows(replay), rows)
        assert assert_transitions(jax.device_get(replay.sample_series(1024)), windows) <= set(
            windows
        )
    assert len(windows) < len(model.windows(horizon, capacity, slots=10**6))


def assert_same_replay(actual, expected):
    """The whole device state is equal, and so is the next sample."""
    jax.tree.map(np.testing.assert_array_equal, actual.state, expected.state)
    if len(expected):
        jax.tree.map(np.testing.assert_array_equal, peek(actual, 64), peek(expected, 64))


# Author: ksjung (tinker495). Regression: of a flagged and a silent end of the same step, the one that
# lost its terminal observation first depended on whether a flush separated that step from the next,
# which reveals the silent end. Ends leave in their order of arrival: here worker 1's flagged one.
@pytest.mark.parametrize("flushed", [(), (2,), range(131)], ids=["blocks", "after-2", "every-step"])
def test_simultaneous_ends_leave_in_their_order_of_arrival(flushed):
    replay = make_replay(512, workers=2, horizon=3, prioritized=True)
    for time in range(131):
        # Worker 0 continues through step 2, jumps, and then ends every step; worker 1 always does.
        states = np.array([time if time < 3 else 10 * time, 10_000 + 10 * time])
        ends = np.array([time >= 3, time < 130])
        replay.add(observe(states), states, states, observe(states + 1), ends)
        if time in flushed:
            replay.flush()
    # 128 complete starts per worker. Of 259 ends, 256 keep their observation: worker 1's at the
    # steps 0, 1 and 2 are the oldest. Worker 0's starts 0 to 2 all end silently after step 2.
    times = replay.state.buf.experience["ends"].shape[1]
    expected = [*range(128), *range(times + 3, times + 128)]
    np.testing.assert_array_equal(live_rows(replay), expected)
    np.testing.assert_array_equal(prioritized_rows(replay), expected)


# Author: ksjung (tinker495). Specifies ``flush``: blocks are inserted as if their steps were added one
# by one. Wherever flushes split the same stream, also through evictions, the state is bitwise equal.
@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize(
    "size, workers, options",
    [(600, 3, {"horizon": 3}), (18, 3, {"horizon": 1}), (400, 2, {"depth": 5})],
)
def test_flushes_do_not_change_the_replay(size, workers, options, prioritized):
    model, rng = Model(size, workers, end_rate=0.9, breaks=0.3), np.random.default_rng(size)
    single, blocks, *split = [
        make_replay(size, workers, prioritized=prioritized, **options) for _ in range(4)
    ]
    for time in range(1, 451):
        inputs = model.step()
        for replay in (single, blocks, *split):
            replay.add(*inputs)
        single.flush()
        for replay, rate in zip(split, (0.05, 0.4)):
            if rng.random() < rate:
                replay.flush()
        if time % 150 == 0:
            for replay in (blocks, *split):
                assert_same_replay(replay, single)
            if prioritized:
                rows, priorities = live_rows(single), rng.random(len(single))
                for replay in (single, blocks, *split):
                    replay.update_priorities(rows, priorities)


# Author: ksjung (tinker495). Regression: starts that had lost their terminal observation kept their
# mass in the sum tree, so that most draws of a mostly zero-priority replay were uniform instead.
def test_lost_starts_leave_no_priority_mass():
    replay = make_replay(512, prioritized=True)
    end_steps(replay, 512)
    # 256 terminal observations are left, one of them that of the newest, incomplete start.
    rows = live_rows(replay)
    np.testing.assert_array_equal(rows, np.arange(256, 511))
    priorities = np.zeros(255)
    priorities[[10, 200]] = 1, 9
    replay.update_priorities(rows, priorities)
    # With alpha = 0.5 the masses are 1 and 3.
    assert replay.state.buf.sum_tree_state.nodes[0] == 4
    batch = jax.device_get(replay.sample_series(2600))
    assert Counter(batch["indexes"].tolist()) == {266: 650, 456: 1950}
    assert Counter(batch["actions"][:, 0].tolist()) == {532: 650, 912: 1950}


# Author: ksjung (tinker495). Specifies AGENTS.md's hot-path rules: inserting, sampling and writing
# priorities transfer nothing implicitly and contain no loop or branch, whose condition a GPU would
# hand to the host. Host blocks of any length compile nothing after the first one.
@pytest.mark.parametrize("prioritized", [False, True])
def test_the_hot_path_neither_synchronizes_nor_compiles(prioritized):
    replay, model = make_replay(600, 2, 3, prioritized, eps=1e-6), Model(1, 2)
    for _ in range(70):
        replay.add(*model.step())
    device_step = jax.device_put(model.step(), CPU)
    state, key = replay.state, replay._key
    programs = [
        jax.make_jaxpr(replay._add)(state, (), *replay.prepare_add(*device_step[:6])),
        jax.make_jaxpr(lambda state, key: replay._sample_series(state, key, 8, 0.4))(state, key),
    ]
    if prioritized:
        update = jax.make_jaxpr(replay._update_priorities)
        programs.append(update(state, jnp.zeros(8, jnp.int32), jnp.ones(8)))
    for program in programs:
        assert not {"while", "scan", "cond"} & primitives(program.jaxpr)

    compiles = []

    def listen(event, *_, **__):
        if event == "/jax/core/compile/backend_compile_duration":
            compiles.append(event)

    replay.add(*device_step[:6])
    batch = replay.sample_series(8)
    if prioritized:
        replay.update_priorities(batch["indexes"], np.ones(8, np.float32))
    jax.monitoring.register_event_duration_secs_listener(listen)
    try:
        with jax.transfer_guard("disallow"):
            for staged in range(1, 70, 4):
                for _ in range(staged):
                    replay.add(*model.step())
                batch = replay.sample_series(8)
                if prioritized:
                    replay.update_priorities(batch["indexes"], np.ones(8, np.float32))
    finally:
        jax.monitoring.unregister_event_duration_listener(listen)
    assert not compiles


# Author: ksjung (tinker495). Specifies the read cost of n-step samples: two observations per sample
# from the ring, however long the horizon. Only self-prediction reads all of its window.
@pytest.mark.parametrize("prioritized", [False, True])
def test_n_step_samples_read_two_observations(prioritized):
    need = LocalReplayNeed(
        buffer_size=4096,
        observation_space={"policy": (99,), "critic": (111,)},
        action_shape_or_n=29,
        worker_size=16,
        n_step=3,
        priority=PriorityNeed(0.6, 1e-6) if prioritized else None,
        memory_backend="gpu",
        device=CPU,
    )
    replay, batch = FlashbaxReplayBuffer(need), 512
    lowered = replay._sample_series_compiled.lower(replay.state, replay._key, batch, 0.4)
    ring = r"stablehlo.gather.*\(tensor<16x259x{0}xf32>, .*\) -> tensor<(.+)x{0}xf32>"
    for size in (99, 111):
        assert re.findall(ring.format(size), lowered.as_text()) == [f"{batch}x2"]


# Author: ksjung (tinker495). Regression: XLA made ``last_nxtobs`` a plain copy of the input, which a
# CUDA graph runs as a memcpy node. That failed on Isaac Lab, whose observations torch and JAX allocate
# in turns. Fused computations may read an input, but none may be copied on its own, reshaped or not.
@pytest.mark.parametrize("prioritized", [False, True])
def test_a_device_step_copies_no_input_unchanged(prioritized):
    replay = make_replay(600, workers=2, horizon=3, prioritized=prioritized)
    inputs = replay.prepare_add(*jax.device_put(Model(0, 2).step(), CPU))
    compiled = jax.jit(replay._add, donate_argnums=0).lower(replay.state, (), *inputs).compile()
    entry = compiled.as_text().split("\nENTRY ")[1]
    views = set(re.findall(r"(%(?:batch|truncated|active)\S*) = \S+ parameter\(", entry))
    assert len(views) == len(jax.tree.leaves(inputs))
    for name, operation, source in re.findall(r"(%\S+) = \S+ (bitcast|copy)\((%[^,)]+)", entry):
        if source in views:
            assert operation == "bitcast", f"{source} is copied"
            views.add(name)


# Author: ksjung (tinker495). Specifies the cost of a prioritized insertion: one pass over the sum tree,
# which writes each of its levels once, whatever becomes of the rows.
def test_an_insertion_passes_the_sum_tree_once():
    replay = make_replay(600, workers=2, horizon=3, prioritized=True)
    inputs = replay.prepare_add(*jax.device_put(Model(0, 2).step(), CPU))
    program = replay._add_compiled.lower(replay.state, (), *inputs).as_text()
    tree = replay.state.buf.sum_tree_state
    writes = re.findall(rf"-> tensor<{tree.nodes.size}xf32>", program)
    assert len(writes) == tree.tree_depth + 1


# Author: ksjung (tinker495). Specifies that compiling the insertions of every block length uploads
# nothing: the first flush of three steps transfers the blocks of two steps and of one, only.
def test_the_first_flush_uploads_only_its_steps(monkeypatch):
    replay, uploads, put = make_replay(600), [], jax.device_put
    fill(replay, 3)

    def counted(tree, *args):
        uploads.append(len(jax.tree.leaves(tree)[0]))
        return put(tree, *args)

    monkeypatch.setattr(jax, "device_put", counted)
    replay.flush()
    assert len(replay._insert_sizes) == 7
    assert uploads == [2, 1]


def primitives(jaxpr):
    """Names of all operations, also of those inside other ones."""
    names = set()
    for equation in jaxpr.eqns:
        names.add(equation.primitive.name)
        for parameter in jax.tree.leaves(
            list(equation.params.values()), is_leaf=lambda value: hasattr(value, "eqns")
        ):
            inner = getattr(parameter, "jaxpr", parameter)
            if hasattr(inner, "eqns"):
                names |= primitives(inner)
    return names


# Author: ksjung (tinker495). Specifies the budgets of #181 for all device arrays of the replay: within
# 5% of the issue's table and more than 40% below the old rows of two observations, an action, a
# reward and a float termination flag.
@pytest.mark.parametrize(
    "size, space, actions, budget_mib",
    [
        (5_000_000, {"policy": (99,), "critic": (111,)}, 29, 4597),
        (5_000_000, {"policy": (123,)}, 37, 3090),
        (10_000_000, {"policy": (123,)}, 37, 6180),
    ],
    ids=["mjlab-5m", "isaaclab-5m", "isaaclab-10m"],
)
def test_storage_budget(size, space, actions, budget_mib):
    need = LocalReplayNeed(
        buffer_size=size,
        observation_space=space,
        action_shape_or_n=actions,
        worker_size=1024,
        n_step=3,
        memory_backend="gpu",
        device=CPU,
    )

    def allocate():
        replay = FlashbaxReplayBuffer(need)
        return replay.state, replay._pending, replay._key, replay._device_masks

    arrays = jax.tree.leaves(jax.eval_shape(allocate))
    total = sum(array.size * array.dtype.itemsize for array in arrays)
    old = size * 4 * (2 * sum(shape[0] for shape in space.values()) + actions + 2)
    print(f"{total / 1e6:.1f} MB, {total / 2**20:.1f} MiB; before {old / 2**20:.1f} MiB")
    assert total < 0.6 * old
    assert abs(total / 2**20 - budget_mib) < 0.05 * budget_mib
