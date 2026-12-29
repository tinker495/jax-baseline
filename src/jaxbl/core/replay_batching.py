"""Replay batching: what a learner reads from and writes back to its replay at once.

A host replay is sampled for a whole update chunk, so its minibatches share one upload and
their priorities one download. A device replay moves nothing: every update of the chunk draws
its own minibatch inside the compiled call.
"""

from functools import partial

import jax
import numpy as np

from jaxbl.core.replay_protocol import (
    DeviceReplayBuffer,
    DeviceSeriesReplay,
    SeriesReplay,
)
from jaxbl.core.timeseries import SeriesSpec, extract_obs_pair


def _of_sequences(method, sequence_length):
    """A series method of a replay, bound to a sequence length if there is one.

    Transition replays need not know the argument, so they are never passed it.
    """
    if sequence_length is None:
        return method
    return partial(method, sequence_length=sequence_length)


def transition_spec(replay, *, sequence_length: int | None = None) -> SeriesSpec | None:
    """Resolve the layout once, when the learner creates its replay.

    Learners that train on sequences instead of transitions pass their ``sequence_length`` and keep
    it as ``_sequence_length``.
    """
    if not isinstance(replay, SeriesReplay):
        return None
    # Protocol checks alone can miss an instance that shadows a method with None.
    if isinstance(replay, DeviceReplayBuffer) and (
        not isinstance(replay, DeviceSeriesReplay) or not callable(replay._sample_series)
    ):
        raise TypeError("Device series replay requires a callable _sample_series")
    return SeriesSpec.from_mapping(_of_sequences(replay.series_spec, sequence_length)())


def sample_batch(agent, batch_size):
    replay = agent.replay_buffer
    sample = replay.sample_series if agent._series_spec is not None else replay.sample
    sample = _of_sequences(sample, getattr(agent, "_sequence_length", None))
    if agent.prioritized_replay:
        return sample(batch_size, agent.prioritized_replay_beta0)
    return sample(batch_size)


def resize_batch(data, rows):
    """Repeat a host replay sample up to ``rows`` rows."""
    return jax.tree.map(lambda value: np.resize(value, (rows, *value.shape[1:])), data)


def split_batch(data, chunk_size):
    """Host replay sample as ``(chunk, batch, ...)`` arrays; ``indexes`` stays with the sample."""
    return jax.tree.map(
        lambda value: value.reshape(chunk_size, len(value) // chunk_size, *value.shape[1:]),
        {name: value for name, value in data.items() if name != "indexes"},
    )


def host_priority_values(values):
    """CPU PER write-back: one explicit device->host transfer, flattened on the host."""
    return np.asarray(jax.device_get(values)).reshape(-1)


@jax.jit(static_argnames=("chunk_size", "batch_size", "flat", "reward_apply"))
def _prepare_batch(
    batch,
    reward_stats,
    chunk_size,
    batch_size,
    flat,
    reward_apply,
    series_spec: SeriesSpec | None = None,
):
    if "obs_series" in batch:
        if series_spec is None:
            raise ValueError("obs_series requires a SeriesSpec")
        # Registered static: the spec follows the batch through reshape and scan with no
        # array leaves. The observations stay in their stored dtype until a single update.
        batch["series_spec"] = series_spec
    if "weights" in batch:
        # The scale that a replay gives its weights depends on the backend and on the sample size.
        # Every update divides them by the largest weight of its own minibatch instead.
        weights = batch["weights"].reshape((chunk_size, -1))
        weights = weights / weights.max(axis=1, keepdims=True)
        batch["weights"] = weights.reshape(batch["weights"].shape)
    if not flat:
        batch = jax.tree.map(
            lambda value: value.reshape((chunk_size, batch_size, *value.shape[1:])), batch
        )
    if reward_apply is not None:
        batch["rewards"] = reward_apply(batch["rewards"], reward_stats)
    return batch


def unpack_minibatch(batch, *, obs_apply=None, obs_stats=None):
    """Read and normalize just one update's observations inside the learner scan.

    Sequences stay packed: only their learner knows which of the steps it reads.
    """
    batch = dict(batch)
    if "obs_series" in batch and any(
        view.next_offset is not None for view in batch["series_spec"].values()
    ):
        batch["obses"], batch["nxtobses"] = extract_obs_pair(
            batch.pop("obs_series"), batch.pop("series_spec")
        )
    if obs_stats is not None:
        batch["obses"] = obs_apply(batch["obses"], obs_stats)
        batch["nxtobses"] = obs_apply(batch["nxtobses"], obs_stats)
    return batch


def learner_batches(data, *, agent, chunk_size, reward_stats):
    """Prepare weights and rewards without expanding observation windows."""
    return _prepare_batch(
        {name: value for name, value in data.items() if name != "indexes"},
        reward_stats,
        chunk_size=chunk_size,
        batch_size=agent.batch_size,
        flat=True,
        series_spec=agent._series_spec,
        reward_apply=None if reward_stats is None else agent.reward_normalizer.apply,
    )


def update_from_replay(carry, update, *, agent, obs_stats, reward_stats):
    """One update on a device replay: draw a minibatch, train, write its priorities back.

    ``carry`` is ``(learner, replay_state, replay_key)``. A scan over this step draws every
    minibatch from the whole replay, with the priorities that the previous update wrote.
    ``update(learner, batch)`` returns ``(learner, priorities, outputs)``.
    """
    learner, replay_state, replay_key = carry
    replay = agent.replay_buffer
    sample = replay._sample_series if agent._series_spec is not None else replay._sample
    sample = _of_sequences(sample, getattr(agent, "_sequence_length", None))
    replay_key, data = sample(
        replay_state, replay_key, agent.batch_size, agent.prioritized_replay_beta0
    )
    batch = learner_batches(
        data,
        agent=agent,
        chunk_size=1,
        reward_stats=reward_stats,
    )
    batch = unpack_minibatch(
        batch, obs_apply=None if obs_stats is None else agent.obs_rms.apply, obs_stats=obs_stats
    )
    learner, priorities, outputs = update(learner, batch)
    if agent.prioritized_replay:
        replay_state = replay._update_priorities(replay_state, data["indexes"], priorities)
    return (learner, replay_state, replay_key), outputs


def zeros_like_outputs(outputs, sharding):
    """Device zeros with the shapes of a lowered call's outputs, to rehearse what reads them."""
    return jax.device_put(
        jax.tree.map(lambda leaf: np.zeros(leaf.shape, leaf.dtype), outputs), sharding
    )


def prepare_replay_batch(
    data, *, chunk_size, batch_size, flat=False, rewards=None, series_spec: SeriesSpec | None = None
):
    """Host replay sample -> learner batch with one explicit transfer and one compiled call.

    PER weights are divided by the largest weight of their update's minibatch. A sample
    (``chunk_size`` updates of ``batch_size``) becomes ``(chunk, batch, ...)``, or stays flat for
    learners that slice the chunk themselves (``flat``). Rewards are normalized with the
    current device statistics. ``indexes`` stays on the host for the priority write-back.
    """
    batch = jax.device_put({name: value for name, value in data.items() if name != "indexes"})
    batch = _prepare_batch(
        batch,
        None if rewards is None else rewards.stats,
        chunk_size=chunk_size,
        batch_size=batch_size,
        flat=flat,
        series_spec=series_spec,
        reward_apply=None if rewards is None else rewards.apply,
    )
    if "indexes" in data:
        batch["indexes"] = data["indexes"]
    return batch
