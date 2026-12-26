"""Small helpers for chunked replay training pulses."""

import math
from contextlib import contextmanager

import jax
import numpy as np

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


def bulk_group_size(agent):
    """Gradient updates in one whole group (gradient_steps x worker_size / train_freq)."""
    return agent.gradient_steps * update_group_iters(agent.worker_size, agent.train_freq)


def uses_bulk_pulse(agent):
    """Whether this run's pulses train in compiled chunks instead of update by update.

    It depends on the run, not on the length of one pulse: a short pulse of a checkpointed run
    must not bring in the programs of the update-by-update path.
    """
    return (
        agent.supports_bulk_training
        and bulk_chunk_size(agent) > 1
        and (agent.use_checkpointing or bulk_group_size(agent) > 1)
    )


def bulk_chunk_size(agent):
    """Updates in one full chunk: whole groups and whole actor periods, at most the pulse cap.

    A group is never split: when no such chunk fits the cap, the chunk is one group.
    """
    max_chunk = int(agent.max_bulk_updates_per_pulse)
    if max_chunk <= 0:
        raise ValueError("max_bulk_updates_per_pulse must be greater than 0")
    unit = _chunk_unit(agent)
    return max_chunk // unit * unit or bulk_group_size(agent)


def _chunk_unit(agent):
    """Fewest updates that make whole groups and whole actor periods."""
    return math.lcm(bulk_group_size(agent), agent._schedule_period)


def bulk_chunk_sizes(agent):
    """The chunk sizes of this run, largest first: a full chunk, a short chunk and one group.

    Every size costs compile time before the first update. The short chunk, an eighth of a full
    one, keeps short pulses and the ends of long ones from running group by group: on a GPU,
    a call costs far more than the updates of a small network.
    """
    group, chunk, unit = bulk_group_size(agent), bulk_chunk_size(agent), _chunk_unit(agent)
    sizes = {group, chunk, chunk // 8 // unit * unit or group}
    if not agent.use_checkpointing:
        # A regular pulse is one group, or up to two when the workers' steps leave a remainder.
        ragged = agent.worker_size > agent.train_freq and agent.worker_size % agent.train_freq
        sizes = {size for size in sizes if size <= (2 * group if ragged else group)}
    return tuple(sorted(sizes, reverse=True))


def bulk_chunk_schedule(agent, gradient_steps):
    """Split a pulse into the largest chunks that fit, down to single update groups.

    Pulses of any length thus run programs of a few sizes only. A chunk of more than one group
    starts on a multiple of the actor period, so its delayed updates always have the same
    positions. It never holds a scheduled reset, whose position would make every such chunk a
    new program.
    """
    group = bulk_group_size(agent)
    if gradient_steps % group:
        raise ValueError(
            f"Pulse of {gradient_steps} updates is not a multiple of the update group ({group})"
        )
    period, reset_period = agent._schedule_period, agent._reset_period
    sizes = bulk_chunk_sizes(agent)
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
    if chunk_size % period == 0 and chunk_size != bulk_group_size(agent):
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


def resize_batch(data, rows):
    """Repeat a replay sample up to ``rows`` rows, in the memory that holds the sample."""

    def resize(value):
        resized = np.resize(jax.device_get(value), (rows, *value.shape[1:]))
        return jax.device_put(resized, value.sharding) if isinstance(value, jax.Array) else resized

    return jax.tree.map(resize, data)


def normalize_bulk_weight_value(value):
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) < 2:
        return value
    return value / value.max(axis=1, keepdims=True)


def reshape_bulk_value(value, chunk_size, batch_size):
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) == 0:
        return value
    if len(shape) >= 2 and shape[0] == chunk_size and shape[1] == batch_size:
        return value
    expected_flat = chunk_size * batch_size
    if shape[0] != expected_flat:
        return value
    return value.reshape((chunk_size, batch_size, *shape[1:]))


def host_priority_values(values):
    """CPU PER write-back: one explicit device->host transfer, flattened on the host."""
    return np.asarray(jax.device_get(values)).reshape(-1)


@jax.jit(static_argnames=("chunk_size", "batch_size", "flat", "obs_apply", "reward_apply"))
def _prepare_batch(
    batch, obs_stats, reward_stats, chunk_size, batch_size, flat, obs_apply, reward_apply
):
    if chunk_size is not None and "weights" in batch:
        # PER weights are max-normalized per update, as a single-update sample would be.
        weights = normalize_bulk_weight_value(
            reshape_bulk_value(batch["weights"], chunk_size, batch_size)
        )
        batch["weights"] = weights.reshape(batch["weights"].shape) if flat else weights
    if chunk_size is not None and not flat:
        batch = jax.tree.map(lambda value: reshape_bulk_value(value, chunk_size, batch_size), batch)
    if obs_apply is not None:
        batch["obses"] = obs_apply(batch["obses"], obs_stats)
        batch["nxtobses"] = obs_apply(batch["nxtobses"], obs_stats)
    if reward_apply is not None:
        batch["rewards"] = reward_apply(batch["rewards"], reward_stats)
    return batch


def prepare_replay_batch(
    data, *, chunk_size=None, batch_size=None, flat=False, obs_rms=None, rewards=None
):
    """Replay sample -> learner batch with one explicit transfer and one compiled call.

    Bulk samples (``chunk_size`` updates of ``batch_size``) get PER weights normalized per
    update and become ``(chunk, batch, ...)``, or stay flat for learners that slice the
    chunk themselves (``flat``). Observations and rewards are normalized with the current
    device statistics whatever the replay storage. ``indexes`` stays where the replay
    produced it for the priority write-back.
    """
    batch = jax.device_put({name: value for name, value in data.items() if name != "indexes"})
    batch = _prepare_batch(
        batch,
        None if obs_rms is None else obs_rms.stats,
        None if rewards is None else rewards.stats,
        chunk_size=chunk_size,
        batch_size=batch_size,
        flat=flat,
        obs_apply=None if obs_rms is None else obs_rms.apply,
        reward_apply=None if rewards is None else rewards.apply,
    )
    if "indexes" in data:
        batch["indexes"] = data["indexes"]
    return batch
