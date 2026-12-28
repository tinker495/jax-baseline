"""CPU specifications for the device replay in #181. Author: ksjung (tinker495)."""

from collections import deque

import jax
import numpy as np
import pytest

from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PriorityNeed,
    SelfPredictionReplayNeed,
)
from replay_memory.flashbax_buffer import FlashbaxReplayBuffer


def _replay(size, workers=1, horizon=1, prioritized=False, depth=None):
    options = dict(
        buffer_size=size,
        observation_space={"policy": (1,), "critic": (2,)},
        action_shape_or_n=1,
        worker_size=workers,
        n_step=horizon,
        gamma=0.5,
        priority=PriorityNeed(alpha=0.5, eps=0) if prioritized else None,
        memory_backend="gpu",
        device=jax.devices("cpu")[0],
    )
    if depth is None:
        return FlashbaxReplayBuffer(LocalReplayNeed(**options))
    return FlashbaxReplayBuffer(SelfPredictionReplayNeed(**options, prediction_depth=depth))


def _obs(values):
    values = np.asarray(values, np.float32)
    return {"policy": values[..., None], "critic": np.stack((values, -values), axis=-1)}


def _assert_obs(actual, values):
    for name, expected in _obs(values).items():
        np.testing.assert_array_equal(actual[name], expected)


# Author: ksjung (tinker495). A FIFO of completed returns is independent of the
# implementation's storage. Idle ticks must neither contribute nor finish a return.
@pytest.mark.parametrize("horizon", [1, 3, 5])
@pytest.mark.parametrize("prioritized", [False, True])
def test_completed_returns_through_wrap_and_reset(horizon, prioritized):
    replay = _replay(24, workers=3, horizon=horizon, prioritized=prioritized)
    waiting = [deque() for _ in range(3)]
    ready = [deque(maxlen=8) for _ in range(3)]
    current = np.array([10, 10000, 20000])
    fused_sample = jax.jit(replay._sample, static_argnums=(2, 3))
    for tick in range(83):
        # The second worker skips reset-only rows. The third also pauses mid-episode.
        active = np.array([True, tick % 7 != 6, tick % 4 != 1])
        terminated = np.array([tick % 13 == 7, tick % 14 == 5, False])
        truncated = np.array([tick % 13 == 12, tick % 14 == 12, tick % 9 == 0])
        done = terminated | truncated
        nxt = current + np.where(done, 50, 1)
        rewards = current % 11 - 5
        inputs = (
            _obs(np.where(active, current, -1)),
            (current + 2)[:, None],
            rewards,
            _obs(np.where(active, nxt, -1)),
            terminated,
            truncated,
            active,
        )
        # Mix immediate device writes with padded host blocks, some longer than a ring.
        replay.add(*(jax.device_put(inputs, replay.device) if tick % 17 == 0 else inputs))
        for w in np.flatnonzero(active):
            queue = waiting[w]
            queue.append((current[w], rewards[w]))
            while queue and (len(queue) == horizon or done[w]):
                total = sum(0.5**i * reward for i, (_, reward) in enumerate(queue))
                ready[w].append((queue[0][0], total, nxt[w], terminated[w]))
                queue.popleft()
            current[w] = current[w] + 100 if done[w] else nxt[w]
        if tick not in (0, 4, 18, 39, 82):
            continue

        expected = {start: row for lane in ready for start, *row in lane}
        assert len(replay) == len(expected)
        # Use the same key on all paths. The original replay returns the final
        # binary termination flag even when a timeout shortens the return.
        peek = jax.device_get(replay.peek(1024))
        _, fused = jax.device_get(fused_sample(replay.state, replay._key, 1024, 0.4))
        sample = jax.device_get(replay.sample(1024))
        starts = sample["obses"]["policy"][:, 0]
        assert set(starts) == set(expected)
        returns, successors, flags = np.array([expected[s] for s in starts]).T
        _assert_obs(sample["obses"], starts)
        _assert_obs(sample["nxtobses"], successors)
        np.testing.assert_array_equal(sample["actions"][:, 0], starts + 2)
        np.testing.assert_array_equal(sample["rewards"][:, 0], returns)
        for batch in (sample, peek, fused):
            np.testing.assert_array_equal(batch["obses"]["policy"][:, 0], starts)
            np.testing.assert_array_equal(batch["terminateds"][:, 0], flags)


# Author: ksjung (tinker495). A timeout completes the pending starts but must
# not include the following reset. Clearing must also discard unfinished history.
def test_pending_tail_and_clear():
    replay = _replay(7, horizon=5)
    replay.add(_obs([1]), [1], [1], _obs([2]), [False])
    with pytest.raises(ValueError, match="empty replay"):
        replay.sample(1)
    replay.add(_obs([2]), [2], [1], _obs([3]), [False], [True])
    assert len(replay) == 2
    replay.add(_obs([10]), [1], [1], _obs([11]), [False])
    replay.clear()
    assert len(replay) == 0
    replay.add(_obs([20]), [1], [1], _obs([21]), [True])
    assert len(replay) == 1
    _assert_obs(replay.sample(1)["obses"], [20])


# Author: ksjung (tinker495). PER masses are |p|**alpha, with importance
# weights normalized by the largest weight in the sample. A zero leaf stays excluded.
def test_priority_updates_and_importance_weights():
    replay = _replay(4, prioritized=True)
    for i in range(4):
        replay.add(_obs([i]), [i], [1], _obs([i + 1]), [False])
    batch = jax.device_get(replay.sample(4))
    starts = batch["obses"]["policy"][:, 0]
    np.testing.assert_array_equal(np.sort(starts), np.arange(4))
    replay.update_priorities(batch["indexes"], -(starts**2))
    sampled = jax.device_get(replay.sample(600, beta=0.5))
    values, counts = np.unique(sampled["obses"]["policy"], return_counts=True)
    np.testing.assert_array_equal(values, [1, 2, 3])
    np.testing.assert_array_equal(counts, [100, 200, 300])
    np.testing.assert_allclose(sampled["weights"], sampled["obses"]["policy"][:, 0] ** -0.5)
    replay.add(_obs([4]), [4], [1], _obs([5]), [False])
    # The replacement of the zero leaf inherits the largest mass, three.
    _, counts = np.unique(jax.device_get(replay.sample(900))["obses"]["policy"], return_counts=True)
    np.testing.assert_array_equal(counts, [100, 200, 300, 300])


# Author: ksjung (tinker495). Under sustained one-step episodes, the bounded
# side storage must evict whole old rows before reusing their terminal observations.
@pytest.mark.parametrize("prioritized", [False, True])
def test_terminal_overflow_never_exposes_a_reset(prioritized):
    replay = _replay(128, horizon=3, prioritized=prioritized)
    for i in range(400):
        replay.add(_obs([2 * i]), [i], [i], _obs([2 * i + 1]), [False], [True])
    count = len(replay)
    assert 64 <= count <= 128
    batch = jax.device_get(replay.sample(4096))
    starts = batch["actions"][:, 0]
    assert set(starts) == set(range(400 - count, 400))
    _assert_obs(batch["obses"], 2 * starts)
    _assert_obs(batch["nxtobses"], 2 * starts + 1)
    np.testing.assert_array_equal(batch["rewards"][:, 0], starts)


# Author: ksjung (tinker495). SPR and BBF request individual rewards with
# a validity mask, repeat the final transition, and stop at either end or the live tail.
@pytest.mark.parametrize("prioritized", [False, True])
def test_prediction_sequences_stop_at_resets_and_newest_row(prioritized):
    replay = _replay(8, horizon=10, prioritized=prioritized, depth=5)
    for i in range(25):
        nxt = 100 + i if i in (18, 22) else i + 1
        replay.add(_obs([i]), [i], [-i], _obs([nxt]), [i == 18], [i == 22], [i != 19])
    peek = jax.device_get(replay.peek(256))
    batch = jax.device_get(replay.sample(256))
    for left, right in zip(jax.tree.leaves(peek), jax.tree.leaves(batch)):
        np.testing.assert_array_equal(left, right)
    starts, rows = np.unique(batch["actions"][:, 0, 0], return_index=True)
    assert set(starts) == {16, 17, 18, 20, 21, 22, 23, 24}
    for start, row in zip(starts, rows):
        end = next(i for i in (18, 22, 24) if i >= start)
        times = start + np.arange(5)
        actions = np.minimum(times, end)
        np.testing.assert_array_equal(batch["filled"][row], times <= end)
        np.testing.assert_array_equal(batch["actions"][row, :, 0], actions)
        np.testing.assert_array_equal(batch["rewards"][row], -actions)
        np.testing.assert_array_equal(batch["terminateds"][row], actions == 18)
        successors = np.where(np.isin(actions, [18, 22]), actions + 100, actions + 1)
        _assert_obs({k: x[row] for k, x in batch["obses"].items()}, np.r_[start, successors])


# Author: ksjung (tinker495). #181 budgets two 210- or 123-float observations,
# action, reward and float termination per old row. Count every new device array,
# including the terminal reserve, unfinished rows, PRNG, masks and cursor metadata.
@pytest.mark.parametrize(
    "size,space,actions,old_row,target_mib",
    [
        (5_000_000, {"policy": (99,), "critic": (111,)}, 29, 1804, 4597),
        (5_000_000, {"policy": (123,)}, 37, 1140, 3090),
        (10_000_000, {"policy": (123,)}, 37, 1140, 6180),
    ],
)
def test_g1_storage_budget(size, space, actions, old_row, target_mib):
    need = LocalReplayNeed(
        buffer_size=size,
        observation_space=space,
        action_shape_or_n=actions,
        worker_size=1024,
        n_step=3,
        memory_backend="gpu",
        device=jax.devices("cpu")[0],
    )

    def allocation():
        replay = FlashbaxReplayBuffer(need)
        return replay.state, replay._pending, replay._key, replay._device_masks

    arrays = jax.tree.leaves(jax.eval_shape(allocation))
    total = sum(x.size * np.dtype(x.dtype).itemsize for x in arrays)
    assert total * 5 <= size * old_row * 3
    target_bytes = target_mib * 2**20
    assert abs(total - target_bytes) * 20 <= target_bytes


# Author: ksjung (tinker495). An update delayed until after eviction must not
# resurrect an incomplete tail. Even when all live priorities vanish, draw live rows.
def test_stale_priority_cannot_expose_unfinished_tail():
    replay = _replay(2, horizon=3, prioritized=True)
    for i in range(3):
        replay.add(_obs([i]), [i], [i], _obs([i + 1]), [False])
    first = replay.sample(1)["indexes"]
    for i in range(3, 5):
        replay.add(_obs([i]), [i], [i], _obs([i + 1]), [False])
    replay.update_priorities(first, np.array([1e6]))
    batch = jax.device_get(replay.sample(2))
    np.testing.assert_array_equal(np.sort(batch["actions"][:, 0]), [1, 2])
    replay.update_priorities(batch["indexes"], np.zeros(2))
    batch = jax.device_get(replay.sample(64))
    assert set(batch["actions"][:, 0]) == {1, 2}
    np.testing.assert_array_equal(batch["weights"], np.ones(64))


# Author: ksjung (tinker495). A partial vector step must be retained even
# if the only active worker's number exceeds the buffer capacity.
def test_capacity_smaller_than_vector_step():
    replay = _replay(1, workers=3)
    for active in ([True, False, False], [False, False, True]):
        replay.add(
            _obs([1, 2, 3]),
            np.arange(1, 4),
            np.zeros(3),
            _obs([2, 3, 4]),
            np.ones(3, dtype=bool),
            store_mask=np.asarray(active),
        )
        assert len(replay) == 1
        _assert_obs(replay.sample(1)["obses"], [active.index(True) + 1])
