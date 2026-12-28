"""Worker-major on-policy batches stored in CPU or GPU memory."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

import jax
import jax.numpy as jnp
import numpy as np

_Array = np.ndarray | jax.Array
OldPolicy = tuple[_Array, _Array | tuple[_Array, _Array]]


class EpochBatch(TypedDict):
    obses: dict[str, np.ndarray | jax.Array]
    actions: np.ndarray | jax.Array
    rewards: np.ndarray | jax.Array
    # None in a batch that has ``values``.
    nxtobses: dict[str, np.ndarray | jax.Array] | None
    flags: np.ndarray | jax.Array
    old_policy: NotRequired[OldPolicy]
    # Values of the observations and of their successors, if the rollout computed them.
    values: NotRequired[tuple[_Array, _Array]]


_TERMINATED, _TRUNCATED, _VALID = np.uint8(1), np.uint8(2), np.uint8(4)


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


@jax.jit
def _stack_transitions(transitions: list[EpochBatch]) -> EpochBatch:
    return jax.tree.map(lambda *values: jnp.stack(values, axis=1), *transitions)


class EpochBuffer:
    def __init__(
        self,
        epoch_size: int,
        observation_space: dict,
        worker_size=1,
        action_space=1,
        memory_backend: Literal["cpu", "gpu"] = "cpu",
        memory_device: jax.Device | None = None,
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
        self._transitions: list[EpochBatch] = []

    def add(
        self,
        obs_t,
        action,
        reward,
        nxtobs_t,
        flags,
        *,
        old_policy: OldPolicy | None = None,
    ):
        if len(self._transitions) >= self.epoch_size:
            raise ValueError("EpochBuffer is full; consume the rollout before adding transitions")
        if (
            not isinstance(obs_t, dict)
            or not isinstance(nxtobs_t, dict)
            or obs_t.keys() != self.observation_space.keys()
            or nxtobs_t.keys() != obs_t.keys()
        ):
            raise ValueError("Observation keys must match observation_space")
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
        transition: EpochBatch = {
            "obses": obs_t,
            "actions": action,
            "rewards": _per_worker(reward, None, self.worker_size),
            "nxtobses": nxtobs_t,
            "flags": _per_worker(flags, np.uint8, self.worker_size),
        }
        if old_policy is not None:
            transition["old_policy"] = old_policy
        # One explicit transfer to the memory device (device leaves download to a CPU buffer,
        # host leaves upload to a GPU buffer); leaves already there stay in place.
        transition = (
            jax.tree.map(lambda value: np.array(value, copy=True), jax.device_get(transition))
            if self.memory_backend == "cpu"
            else jax.device_put(transition, self._device)
        )
        for key, shape in self.observation_space.items():
            expected = (self.worker_size, *shape)
            if (
                transition["obses"][key].shape != expected
                or transition["nxtobses"][key].shape != expected
            ):
                raise ValueError(f"Expected observation {key!r} with shape {expected}")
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
        self._transitions.append(transition)

    def get_buffer(self) -> EpochBatch:
        if not self._transitions:
            raise ValueError("Cannot consume an empty EpochBuffer")
        if self.memory_backend == "cpu":
            transitions: EpochBatch = jax.tree.map(
                lambda *values: np.stack(values, axis=1), *self._transitions
            )
        else:
            transitions = _stack_transitions(self._transitions)
        self._transitions.clear()
        return transitions
