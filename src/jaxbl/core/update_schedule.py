"""Update schedule: how a pulse of gradient updates is split into compiled chunks.

The rollout and the checkpoint controller decide when to train and how many updates to run.
This module only decides how many of them one compiled call holds. What crosses between host
and device at once is a separate decision of the replay (see ``replay_batching``).
"""

import math
from contextlib import contextmanager

# Update-loop scans unroll this many iterations per while-loop step: a rolled scan pays a
# host sync per iteration (RLPD Walker2d: ~2.3x faster at 20 updates), while fully unrolling
# a worker-32 group (640 updates) stalled for 12+ minutes at 14 GB RSS, likely compiling.
# ponytail: one cap for every algorithm; tune per model if compile time or speed demands it.
SCAN_UNROLL = 8


def update_group_iters(worker_size, train_freq):
    """Update iterations in one train pulse: a whole vector step's worth, at least one.

    Rollouts only train in whole groups (carrying the remainder), so every pulse is
    a multiple of the group and never splits into ragged chunks.
    """
    return max(1, worker_size // train_freq)


def update_group_size(agent):
    """Gradient updates in one whole group (gradient_steps x worker_size / train_freq)."""
    return agent.gradient_steps * update_group_iters(agent.worker_size, agent.train_freq)


def steps_per_update_group(worker_size, train_freq):
    """Vector steps from one regular pulse to the next, when every worker is active."""
    return math.ceil(train_freq * update_group_iters(worker_size, train_freq) / worker_size)


def update_chunk_size(agent):
    """Updates in one full chunk: whole groups and whole actor periods, at most the chunk cap.

    A group is never split: when no such chunk fits the cap, the chunk is one group.
    """
    max_chunk = int(agent.max_updates_per_chunk)
    if max_chunk <= 0:
        raise ValueError("max_updates_per_chunk must be greater than 0")
    unit = _chunk_unit(agent)
    return max_chunk // unit * unit or update_group_size(agent)


def _chunk_unit(agent):
    """Fewest updates that make whole groups and whole actor periods."""
    return math.lcm(update_group_size(agent), agent._schedule_period)


def update_chunk_sizes(agent):
    """The chunk sizes of this run, largest first: a full chunk, a short chunk and one group.

    Every size costs compile time before the first update. The short chunk, an eighth of a full
    one, keeps short pulses and the ends of long ones from running group by group: on a GPU,
    a call costs far more than the updates of a small network.
    """
    group, chunk, unit = update_group_size(agent), update_chunk_size(agent), _chunk_unit(agent)
    sizes = {group, chunk, chunk // 8 // unit * unit or group}
    if not agent.use_checkpointing:
        # A regular pulse is one group, or up to two when the workers' steps leave a remainder.
        ragged = agent.worker_size > agent.train_freq and agent.worker_size % agent.train_freq
        sizes = {size for size in sizes if size <= (2 * group if ragged else group)}
    return tuple(sorted(sizes, reverse=True))


def update_chunks(agent, gradient_steps):
    """Split a pulse into the largest chunks that fit, down to single update groups.

    Pulses of any length thus run programs of a few sizes only. A chunk of more than one group
    starts on a multiple of the actor period, so its delayed updates always have the same
    positions. It never holds a scheduled reset, whose position would make every such chunk a
    new program.
    """
    group = update_group_size(agent)
    if gradient_steps % group:
        raise ValueError(
            f"Pulse of {gradient_steps} updates is not a multiple of the update group ({group})"
        )
    period, reset_period = agent._schedule_period, agent._reset_period
    sizes = update_chunk_sizes(agent)
    step = agent.train_steps_count
    end = step + gradient_steps

    def fits(size):
        return (
            step % period == 0
            and step + size <= end
            and (reset_period is None or step // reset_period == (step + size) // reset_period)
        )

    chunks = []
    while step < end:
        chunks.append(next(size for size in sizes if size == group or fits(size)))
        step += chunks[-1]
    return tuple(chunks)


def chunk_phases(agent, chunk_size):
    """Positions in the actor period at which chunks of this size start."""
    period = agent._schedule_period
    if chunk_size % period == 0 and chunk_size != update_group_size(agent):
        return (0,)
    return tuple({(agent.train_steps_count + i * chunk_size) % period for i in range(period)})


@contextmanager
def rehearsal(agent):
    """Call updates only to compile them: the learner state they return is discarded."""
    carry = agent._train_state, agent._train_key, agent._update_count
    try:
        yield
    finally:
        agent._train_state, agent._train_key, agent._update_count = carry
