"""Worker-major on-policy batches stored in CPU or GPU memory."""

from __future__ import annotations

from functools import partial
from typing import Any, Literal, NamedTuple, NotRequired, TypedDict

import jax
import jax.numpy as jnp
import numpy as np

from jaxbl.core.rollout_frames import (
    prepend_history,
    rollout_spec,
    split_device_observation,
    split_observation,
)
from jaxbl.core.timeseries import SeriesSpec

_Array = np.ndarray | jax.Array
OldPolicy = tuple[_Array, _Array | tuple[_Array, _Array]]


class SeriesEpochBatch(TypedDict):
    """Worker-major rollout of ``T`` steps that stores every observation once.

    ``obs_series`` has ``T + window`` entries per key in their stored dtype.
    The last window is the observation after the rollout. A timeout bootstraps
    from its own observation, regardless of when the environment resets.
    ``values`` are the critic's values ``(W, T)`` of the acting observations, if acting has them.
    """

    obs_series: dict[str, _Array]
    episode_starts: NotRequired[_Array]
    actions: _Array
    rewards: _Array
    flags: _Array
    old_policy: NotRequired[OldPolicy]
    values: NotRequired[_Array]


_TERMINATED, _TRUNCATED, _VALID = np.uint8(1), np.uint8(2), np.uint8(4)
_STACK_START = np.uint8(8)


def encode_transition_flags(terminated, truncated, valid):
    """Pack the boolean flags of each transition into one ``uint8``, so they transfer as one array.

    ``valid`` is false for the row of a ``NEXT_STEP`` environment that only resets a worker: the
    environment ignored its action, so the learner must too.
    """
    return terminated * _TERMINATED | truncated * _TRUNCATED | valid * _VALID


def decode_transition_flags(flags):
    """Unpack ``(terminated, truncated, valid)`` inside the compiled learner.

    A reset-only row reads as terminal, so it neither bootstraps nor joins the two episodes.
    """
    valid = (flags & _VALID) != 0
    return ((flags & _TERMINATED) != 0) | ~valid, (flags & _TRUNCATED) != 0, valid


def _per_worker(value, dtype, worker_size):
    """One value per worker; free for device arrays that are already canonical."""
    xp = jnp if isinstance(value, jax.Array) else np
    return xp.asarray(value, dtype).reshape(worker_size)


def _stack_rollout(xp, transitions, final_obs, history=None, final_start=None):
    """Join the steps along axis 1, and ``final_obs`` to the observations as their last entry."""
    obses = [transition["obses"] for transition in transitions]
    steps = [
        {name: value for name, value in transition.items() if name != "obses"}
        for transition in transitions
    ]
    batch = jax.tree.map(lambda *values: xp.stack(values, axis=1), *steps)
    obses.append(final_obs)
    batch["obs_series"] = jax.tree.map(lambda *values: xp.stack(values, axis=1), *obses)
    if history:
        batch["obs_series"] = prepend_history(xp, batch["obs_series"], history)
        starts = batch.get("episode_starts")
        if starts is None:
            starts = (batch["flags"] & _STACK_START) != 0
            batch["flags"] = batch["flags"] & ~_STACK_START
        batch["episode_starts"] = xp.concatenate((starts, final_start[:, None]), axis=1)
    return batch


_stack_series = jax.jit(partial(_stack_rollout, jnp))


class DeviceEpochState(NamedTuple):
    """Private worker-major storage for one rollout, donated from step to step.

    At index t the observation for t is already in the batch. Its policy
    output is recorded together with the environment result. The completed
    batch belongs to the learner and is never donated to a subsequent rollout.
    """

    index: jax.Array
    batch: SeriesEpochBatch

    @classmethod
    def start(cls, buffer: EpochBuffer, obs, episode_start, policy):
        """Reserve all rows and seed the first stack from the simulator's history."""
        buffer.check_observation(obs)
        steps = buffer.epoch_size
        frames, history = split_observation(obs, buffer.series_spec, first=True)
        initial = prepend_history(jnp, jax.tree.map(lambda x: x[:, None], frames), history)

        def reserve(rows, extra):
            return jnp.pad(rows, [(0, 0), (0, extra)] + [(0, 0)] * (rows.ndim - 2))

        workers = policy["actions"].shape[0]
        batch = jax.tree.map(lambda x: jnp.zeros((workers, steps, *x.shape[1:]), x.dtype), policy)
        batch["obs_series"] = jax.tree.map(lambda x: reserve(x, steps), initial)
        batch["rewards"] = jnp.zeros((workers, steps), jnp.float32)
        batch["flags"] = jnp.zeros((workers, steps), jnp.uint8)
        if history:
            batch["episode_starts"] = reserve(episode_start[:, None], steps)
        return cls(jnp.zeros((), jnp.int32), batch)

    def advance(self, buffer: EpochBuffer, policy, rewards, flags, next_obs, next_start):
        """Record step t and the observation at t+1, including the cutoff."""
        buffer.check_observation(next_obs)
        spec = buffer.series_spec
        t, batch = self
        batch = batch.copy()

        def write(rows, value, index):
            return jax.lax.dynamic_update_slice_in_dim(rows, value[:, None], index, axis=1)

        # The simulator reveals the reward dtype on its first result. This is a
        # no-op for float32 and for every subsequent write of any fixed dtype.
        batch["rewards"] = write(batch["rewards"].astype(rewards.dtype), rewards, t)
        batch["flags"] = write(batch["flags"], flags, t)
        frames, _ = split_observation(next_obs, spec)
        batch["obs_series"] = {
            k: write(rows, frames[k], t + spec[k].window) for k, rows in batch["obs_series"].items()
        }
        if next_start is not None:
            batch["episode_starts"] = write(batch["episode_starts"], next_start, t + 1)
        for name, value in policy.items():
            batch[name] = jax.tree.map(lambda rows, x: write(rows, x, t), batch[name], value)
        return DeviceEpochState(t + 1, batch)


class EpochBuffer:
    def __init__(
        self,
        epoch_size: int,
        observation_space: dict,
        worker_size=1,
        action_space=1,
        memory_backend: Literal["cpu", "gpu"] = "cpu",
        memory_device: jax.Device | None = None,
        series_spec: SeriesSpec | None = None,
    ):
        if epoch_size < 1 or worker_size < 1:
            raise ValueError("epoch_size and worker_size must be positive")
        if not isinstance(observation_space, dict) or not observation_space:
            raise ValueError("observation_space must be a non-empty dict")
        if memory_backend not in ("cpu", "gpu"):
            raise ValueError("memory_backend must be 'cpu' or 'gpu'")
        if memory_device is not None and memory_device.platform != memory_backend:
            raise ValueError("memory_device must match memory_backend")
        self.memory_backend = memory_backend
        self._device = memory_device
        if memory_backend == "gpu" and self._device is None:
            try:
                devices = jax.devices("gpu")
            except RuntimeError as error:
                raise RuntimeError(
                    "GPU epoch memory requires an available JAX GPU device"
                ) from error
            if not devices:
                raise RuntimeError("GPU epoch memory requires an available JAX GPU device")
            self._device = devices[0]
        self.epoch_size = epoch_size
        self.observation_space = observation_space
        self.worker_size = worker_size
        self.action_shape = (
            (action_space,) if isinstance(action_space, int) else tuple(action_space)
        )
        self.series_spec = series_spec or rollout_spec(observation_space)
        self._compressed = any(v.window > 1 for v in self.series_spec.values())
        self._history = {}
        self._final_start = None
        self._transitions: list[dict[str, Any]] = []
        self._final_obs: dict[str, _Array] | None = None

    def clear(self):
        """Drop the rows of a rollout that was interrupted before its update."""
        self._transitions.clear()
        self._history = {}
        self._final_start = None
        self._final_obs = None

    def check_observation(self, obs):
        """Validate static metadata before storing a rollout observation."""
        if not isinstance(obs, dict) or obs.keys() != self.observation_space.keys():
            raise ValueError("Observation keys must match observation_space")
        for key, shape in self.observation_space.items():
            expected = (self.worker_size, *shape)
            if obs[key].shape != expected:
                raise ValueError(f"Expected observation {key!r} with shape {expected}")

    def _split(self, obs, first):
        if not self._compressed:
            return obs, {}
        split = (
            split_device_observation
            if isinstance(next(iter(obs.values())), jax.Array)
            else split_observation
        )
        return split(obs, self.series_spec, first)

    def _store(self, tree):
        if self.memory_backend == "cpu":
            return jax.tree.map(lambda value: np.array(value, copy=True), jax.device_get(tree))
        return jax.device_put(tree, self._device)

    def add(
        self,
        obs_t,
        action,
        reward,
        flags,
        *,
        old_policy: OldPolicy | None = None,
        values=None,
        episode_start=None,
    ):
        """Store one step. Call ``finish`` with the observation after the last step."""
        if len(self._transitions) >= self.epoch_size or self._final_obs is not None:
            raise ValueError("EpochBuffer is full; consume the rollout before adding transitions")
        self.check_observation(obs_t)
        if old_policy is not None:
            log_prob, distribution = old_policy
            if log_prob.shape != (self.worker_size, 1):
                raise ValueError(
                    f"Expected old-policy log probabilities with shape {(self.worker_size, 1)}"
                )
            if isinstance(distribution, tuple):
                if len(distribution) != 2 or any(
                    value.shape != (self.worker_size, *self.action_shape) for value in distribution
                ):
                    raise ValueError("Expected old-policy mean and log std with the action shape")
            elif (
                distribution.ndim != 2
                or distribution.shape[0] != self.worker_size
                or distribution.shape[1] < 1
            ):
                raise ValueError("Expected old-policy probabilities with shape (workers, actions)")
        obs_t, history = self._split(obs_t, not self._transitions)
        transition: dict[str, Any] = {
            "obses": obs_t,
            "actions": action,
            "rewards": _per_worker(reward, None, self.worker_size),
            "flags": _per_worker(flags, np.uint8, self.worker_size),
        }
        if old_policy is not None:
            transition["old_policy"] = old_policy
        if values is not None:
            transition["values"] = _per_worker(values, None, self.worker_size)
        # One explicit transfer to the memory device (device leaves download to a CPU buffer,
        # host leaves upload to a GPU buffer); leaves already there stay in place.
        if self._compressed:
            if episode_start is None:
                raise ValueError("Frame rollouts require episode_start")
            # Host masks travel in an unused bit of the flags upload. Already
            # device-resident masks need neither packing nor an additional dispatch.
            if isinstance(transition["flags"], np.ndarray):
                transition["flags"] = transition["flags"] | (episode_start * _STACK_START)
            else:
                transition["episode_starts"] = episode_start
        transition, history = self._store((transition, history))
        if transition["actions"].shape != (self.worker_size, *self.action_shape):
            raise ValueError(
                f"Expected actions with shape {(self.worker_size, *self.action_shape)}"
            )
        if self._transitions and (
            jax.tree.structure(transition) != jax.tree.structure(self._transitions[0])
            or [value.shape for value in jax.tree.leaves(transition)]
            != [value.shape for value in jax.tree.leaves(self._transitions[0])]
        ):
            raise ValueError(
                "Transition structure and shapes must remain constant within a rollout"
            )
        if history:
            self._history = history
        self._transitions.append(transition)

    @property
    def finished(self) -> bool:
        """Whether the rollout has its final observation and waits for its update."""
        return self._final_obs is not None

    def finish(self, final_obs, *, episode_start=None):
        """End the rollout with the observation that follows its last step."""
        if not self._transitions:
            raise ValueError("Cannot finish an empty EpochBuffer")
        if self.finished:
            raise ValueError("The rollout already has its final observation")
        self.check_observation(final_obs)
        if self._history:
            if episode_start is None:
                raise ValueError("Frame rollouts require the cutoff episode_start")
            final_obs, _ = self._split(final_obs, False)
        else:
            episode_start = None
        self._final_obs, self._final_start = self._store((final_obs, episode_start))

    def get_series(self, final_obs=None, *, episode_start=None) -> SeriesEpochBatch:
        """Consume the rollout. ``final_obs`` is for a rollout that ``finish`` has not ended."""
        if final_obs is not None:
            self.finish(final_obs, episode_start=episode_start)
        if not self._transitions:
            raise ValueError("Cannot consume an empty EpochBuffer")
        if not self.finished:
            raise ValueError("A rollout needs the observation that follows its last step")
        args = self._transitions, self._final_obs, self._history, self._final_start
        batch = _stack_rollout(np, *args) if self.memory_backend == "cpu" else _stack_series(*args)
        self.clear()
        return batch
