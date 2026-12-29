"""Worker-major on-policy batches stored in CPU or GPU memory."""

from __future__ import annotations

from functools import partial
from typing import Any, Literal, NotRequired, TypedDict

import jax
import jax.numpy as jnp
import numpy as np

from jaxbl.core.rollout_frames import (
    CONTINUES,
    episode_start,
    frame_starts,
    prepend_history,
    rollout_spec,
    split_device_observation,
    split_observation,
)
from jaxbl.core.timeseries import SeriesSpec, extract_windows

_Array = np.ndarray | jax.Array
OldPolicy = tuple[_Array, _Array | tuple[_Array, _Array]]


class SeriesEpochBatch(TypedDict):
    """Worker-major rollout of ``T`` steps that stores every observation once.

    ``obs_series`` has ``T + window`` entries per key in their stored dtype.
    The last window is the observation after the rollout. A timeout bootstraps
    from its own observation, regardless of when the environment resets.
    """

    obs_series: dict[str, _Array]
    episode_starts: NotRequired[_Array]
    actions: _Array
    rewards: _Array
    flags: _Array
    old_policy: NotRequired[OldPolicy]


class EpochBatch(TypedDict):
    """Legacy rollout with each successor stored next to its observation; removed in #218."""

    obses: dict[str, _Array]
    actions: _Array
    rewards: _Array
    nxtobses: dict[str, _Array]
    flags: _Array
    old_policy: NotRequired[OldPolicy]


_TERMINATED, _TRUNCATED, _VALID = np.uint8(1), np.uint8(2), np.uint8(4)


def encode_transition_flags(terminated, truncated, valid, history_continues=None):
    """Pack the boolean flags of each transition into one ``uint8``, so they transfer as one array.

    ``valid`` is false for the row of a ``NEXT_STEP`` environment that only resets a worker: the
    environment ignored its action, so the learner must too. CONTINUES marks
    reset-only rows whose frame remains part of the next acting stack.
    """
    flags = terminated * _TERMINATED | truncated * _TRUNCATED | valid * _VALID
    if history_continues is not None:
        flags = flags | ((~valid & history_continues) * CONTINUES)
    return flags


def decode_transition_flags(flags):
    """Unpack ``(terminated, truncated, valid)`` inside the compiled learner.

    A reset-only row reads as terminal, so it neither bootstraps nor joins the two episodes.
    """
    valid = (flags & _VALID) != 0
    return ((flags & _TERMINATED) != 0) | ~valid, (flags & _TRUNCATED) != 0, valid


def clear_invalid_rows(valid, rollout):
    """Zero the rows of ``rollout`` that are not ``valid``, before a model or a loss reads them.

    A masked loss alone does not keep them out of its gradient: the zero cotangent of a row still
    multiplies the derivatives at its values, and ``0 * NaN`` is NaN.
    """

    def clear(value):
        mask = valid.reshape(valid.shape + (1,) * (value.ndim - valid.ndim))
        return jnp.where(mask, value, jnp.zeros_like(value))

    return jax.tree.map(clear, rollout)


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
    if final_obs is not None:
        obses.append(final_obs)
    batch["obs_series"] = jax.tree.map(lambda *values: xp.stack(values, axis=1), *obses)
    if history:
        batch["obs_series"] = prepend_history(xp, batch["obs_series"], history)
        starts = jax.tree.map(
            lambda x, end: xp.concatenate((x, end[:, None]), axis=1),
            batch["episode_starts"],
            final_start,
        )
        batch["episode_starts"] = episode_start(*starts) if isinstance(starts, tuple) else starts
    return batch


_stack_series = jax.jit(partial(_stack_rollout, jnp))


@jax.jit
def _legacy_stacks(series, spec, starts, flags):
    return extract_windows(
        series, spec, range(starts.shape[1]), episode_starts=frame_starts(starts, flags)
    )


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

    def _check_keys(self, obs):
        if not isinstance(obs, dict) or obs.keys() != self.observation_space.keys():
            raise ValueError("Observation keys must match observation_space")

    def _check_shapes(self, obs):
        for key, shape in self.observation_space.items():
            expected = (self.worker_size, *shape)
            if obs[key].shape != expected:
                raise ValueError(f"Expected observation {key!r} with shape {expected}")

    def _split(self, obs, first):
        self._check_shapes(obs)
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
        nxtobs_t=None,
        flags=None,
        *,
        old_policy: OldPolicy | None = None,
        episode_start=None,
    ):
        """Store one step. ``nxtobs_t`` is only for legacy callers of ``get_buffer`` (#218)."""
        if len(self._transitions) >= self.epoch_size or self._final_obs is not None:
            raise ValueError("EpochBuffer is full; consume the rollout before adding transitions")
        if flags is None:
            raise ValueError("A transition needs its flags")
        self._check_keys(obs_t)
        if nxtobs_t is not None:
            self._check_keys(nxtobs_t)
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
        # The legacy pair API explicitly retains full observations.
        if nxtobs_t is None:
            obs_t, history = self._split(obs_t, not self._transitions)
        else:
            self._check_shapes(obs_t)
            history = {}
        transition: dict[str, Any] = {
            "obses": obs_t,
            "actions": action,
            "rewards": _per_worker(reward, None, self.worker_size),
            "flags": _per_worker(flags, np.uint8, self.worker_size),
        }
        if nxtobs_t is not None:
            transition["nxtobses"] = nxtobs_t
        if old_policy is not None:
            transition["old_policy"] = old_policy
        # One explicit transfer to the memory device (device leaves download to a CPU buffer,
        # host leaves upload to a GPU buffer); leaves already there stay in place.
        if self._compressed and nxtobs_t is None:
            if episode_start is None:
                raise ValueError("Frame rollouts require episode_start")
            transition["episode_starts"] = episode_start
        transition, history = self._store((transition, history))
        if nxtobs_t is not None:
            self._check_shapes(transition["nxtobses"])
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
        self._check_keys(final_obs)
        if self._history:
            if episode_start is None:
                raise ValueError("Frame rollouts require the cutoff episode_start")
            final_obs, _ = self._split(final_obs, False)
        else:
            self._check_shapes(final_obs)
            episode_start = None
        self._final_obs, self._final_start = self._store((final_obs, episode_start))

    def _consume(self):
        if not self._transitions:
            raise ValueError("Cannot consume an empty EpochBuffer")
        args = self._transitions, self._final_obs, self._history, self._final_start
        batch = _stack_rollout(np, *args) if self.memory_backend == "cpu" else _stack_series(*args)
        self.clear()
        return batch

    def get_series(self, final_obs=None, *, episode_start=None) -> SeriesEpochBatch:
        """Consume the rollout. ``final_obs`` is for a rollout that ``finish`` has not ended."""
        if final_obs is not None:
            self.finish(final_obs, episode_start=episode_start)
        if self._transitions and not self.finished:
            raise ValueError("A rollout needs the observation that follows its last step")
        batch = self._consume()
        batch.pop("nxtobses", None)
        return batch

    def get_buffer(self) -> EpochBatch:
        """Legacy view of the rollout as pairs of an observation and its successor (#218).

        Without explicit successors, a finished rollout pairs each entry of its series with the next.
        """
        if self._transitions and "nxtobses" not in self._transitions[0] and not self.finished:
            raise ValueError("A rollout needs the observation that follows its last step")
        steps = len(self._transitions)
        batch = self._consume()
        series = batch.pop("obs_series")
        if "episode_starts" in batch:
            args = series, self.series_spec, batch.pop("episode_starts"), batch["flags"]
            if self.memory_backend == "cpu":
                args = jax.device_put(args, jax.devices("cpu")[0])
                series = jax.device_get(_legacy_stacks(*args))
            else:
                series = _legacy_stacks(*args)
        successors = {key: value[:, 1:] for key, value in series.items()}
        obses = {key: value[:, :steps] for key, value in series.items()}
        return {"obses": obses, "nxtobses": successors, **batch}
