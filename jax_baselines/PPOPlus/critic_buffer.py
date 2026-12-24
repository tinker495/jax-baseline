"""Fixed-capacity device-resident circular replay buffer for PPO+ Q-critics."""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class CriticBufferState(NamedTuple):
    """Pure-JAX circular replay buffer donated in place inside ``PPOPlus._train_step``."""

    obses: dict[str, jax.Array]
    actions: jax.Array
    rewards: jax.Array
    nxtobses: dict[str, jax.Array]
    terminateds: jax.Array
    cursor: jax.Array
    size: jax.Array


def infer_obs_dtypes(
    observation_space: Mapping[str, Any],
    sample_obs: Mapping[str, Any] | None = None,
) -> dict[str, jnp.dtype]:
    """Infer storage dtype per observation key without truncating float 3D tensors to uint8."""
    dtypes: dict[str, jnp.dtype] = {}
    for key in observation_space:
        if sample_obs is not None and key in sample_obs:
            raw_dtype = np.asarray(sample_obs[key]).dtype
            dtypes[key] = jnp.uint8 if raw_dtype == np.uint8 else jnp.float32
        else:
            dtypes[key] = jnp.float32
    return dtypes


def init_critic_buffer(
    capacity: int,
    observation_space: Mapping[str, Any],
    action_size: tuple[int, ...] | list[int],
    obs_dtypes: Mapping[str, jnp.dtype],
) -> CriticBufferState:
    """Allocate an empty circular device replay buffer of ``capacity`` transitions."""

    def _empty_obs() -> dict[str, jax.Array]:
        return {
            key: jnp.zeros((capacity, *shape), dtype=obs_dtypes[key])
            for key, shape in observation_space.items()
        }

    return CriticBufferState(
        obses=_empty_obs(),
        actions=jnp.zeros((capacity, *action_size), dtype=jnp.float32),
        rewards=jnp.zeros((capacity, 1), dtype=jnp.float32),
        nxtobses=_empty_obs(),
        terminateds=jnp.zeros((capacity, 1), dtype=jnp.float32),
        cursor=jnp.zeros((), dtype=jnp.int32),
        size=jnp.zeros((), dtype=jnp.int32),
    )


def append_critic_buffer(
    buf: CriticBufferState,
    obses: dict[str, jax.Array],
    actions: jax.Array,
    rewards: jax.Array,
    nxtobses: dict[str, jax.Array],
    terminateds: jax.Array,
    active: jax.Array,
    *,
    reset_before_append: bool = False,
) -> CriticBufferState:
    """Append active transitions circularly, keeping newest entries if count exceeds capacity."""
    capacity = buf.actions.shape[0]
    cursor = jnp.zeros((), dtype=jnp.int32) if reset_before_append else buf.cursor
    size = jnp.zeros((), dtype=jnp.int32) if reset_before_append else buf.size

    active_flat = active.reshape(-1).astype(bool)
    ranks = jnp.cumsum(active_flat, dtype=jnp.int32) - 1
    count = jnp.sum(active_flat, dtype=jnp.int32)
    keep = active_flat & (ranks >= count - capacity)
    write_offset = ranks - jnp.maximum(count - capacity, 0)
    indexes = jnp.where(keep, (cursor + write_offset) % capacity, capacity)

    new_obses = jax.tree.map(
        lambda dst, src: dst.at[indexes].set(
            src.reshape((-1, *dst.shape[1:])).astype(dst.dtype), mode="drop"
        ),
        buf.obses,
        obses,
    )
    new_nxtobses = jax.tree.map(
        lambda dst, src: dst.at[indexes].set(
            src.reshape((-1, *dst.shape[1:])).astype(dst.dtype), mode="drop"
        ),
        buf.nxtobses,
        nxtobses,
    )
    new_actions = buf.actions.at[indexes].set(
        actions.reshape((-1, *buf.actions.shape[1:])).astype(buf.actions.dtype), mode="drop"
    )
    new_rewards = buf.rewards.at[indexes].set(
        rewards.reshape((-1, 1)).astype(buf.rewards.dtype), mode="drop"
    )
    new_terminateds = buf.terminateds.at[indexes].set(
        terminateds.reshape((-1, 1)).astype(buf.terminateds.dtype), mode="drop"
    )
    written = jnp.minimum(count, capacity)
    return CriticBufferState(
        obses=new_obses,
        actions=new_actions,
        rewards=new_rewards,
        nxtobses=new_nxtobses,
        terminateds=new_terminateds,
        cursor=(cursor + written) % capacity,
        size=jnp.minimum(size + written, capacity),
    )
