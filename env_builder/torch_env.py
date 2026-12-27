"""Bridge a batched torch simulator to the core's vector environment contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces

from env_builder.metrics import EnvMetrics, metric_leaves
from env_builder.observations import _to_numpy, normalize_observation
from jaxbl.core.env_protocols import (
    EnvInfo,
    Observation,
    ObservationSpace,
    VectorizedEnv,
)
from jaxbl.core.runtime_adapters import MetricLogger

Array: TypeAlias = np.ndarray | jax.Array


def _merge_reset_rows(successor, current, terminated, truncated, xp=jnp):
    """Take the rows of finished episodes from ``current`` and all others from ``successor``."""
    done = terminated | truncated
    return {
        key: xp.where(done.reshape(done.shape + (1,) * (value.ndim - 1)), current[key], value)
        for key, value in successor.items()
    }


_merge_reset_rows_compiled = jax.jit(_merge_reset_rows)
_done_flags_compiled = jax.jit(
    lambda terminated, truncated: (terminated.astype(bool), truncated.astype(bool))
)


class TorchVectorizedEnv(VectorizedEnv):
    """Copies, observation roles and metrics shared by the torch simulator adapters.

    A subclass implements ``reset`` and ``step`` for its simulator. It sets ``_obs`` to the
    observation for the next action and ``_pending`` to the completed transition.
    """

    env_info: EnvInfo
    actor_group: ClassVar[str]
    critic_group: ClassVar[str]

    def __init__(
        self, env, torch, *, observation_key=None, jax_arrays=False, share_actor_obs=False
    ):
        self.env = env
        self._torch = torch
        self.jax_arrays = jax_arrays
        self.worker_num = env.num_envs
        self._no_autoreset = jnp.zeros(self.worker_num, dtype=bool) if jax_arrays else None
        self._observation_key = observation_key
        self._share_actor_obs = share_actor_obs
        self._unsynced_device = None
        self._obs: Observation = {}
        self._pending: tuple[Observation, Array, Array, Array, dict[str, Any]] | None = None
        self._metrics = EnvMetrics(array_converter=_to_numpy)
        self._closed = False

    def _describe(self, env_id: str, backend: str, seed: int | None, seed_rule: str) -> None:
        """Publish the spaces and metadata once the first reset has shown the observations."""
        if self._share_actor_obs and not any(key.startswith("critic_") for key in self._obs):
            raise ValueError("share_actor_obs requires actor and critic observation groups")
        shape = tuple(self.env.single_action_space.shape)
        self.action_space = spaces.Box(-1.0, 1.0, shape=shape, dtype=np.float32)
        self.observation_space: ObservationSpace = {
            key: list(value.shape[1:]) for key, value in self._obs.items()
        }
        self.env_info = {
            "observation_space": self.observation_space,
            "action_size": list(shape),
            "action_type": "continuous",
            "env_type": backend,
            "env_id": env_id,
            "worker_num": self.worker_num,
            "core_env_type": "VectorizedEnv",
            "runtime": {
                "backend": backend,
                "backend_env_id": env_id,
                "seed": seed,
                "seed_rule": seed_rule,
                "reward_clipping": "none",
                "episodic_life": False,
            },
            "autoreset_steps": False,
        }

    def _array(self, value) -> Array:
        if not self.jax_arrays:
            return _to_numpy(value).copy()
        if isinstance(value, self._torch.Tensor):
            # Copy on the producer stream before the simulator reuses its mutable buffers. The
            # import is zero-copy; _finish_copies() must run before any JAX op reads the buffer.
            clone = value.detach().clone(memory_format=self._torch.contiguous_format)
            if clone.is_cuda:
                self._unsynced_device = clone.device
            return jax.dlpack.from_dlpack(clone)
        return jnp.array(value, copy=True)

    def _finish_copies(self) -> None:
        # JAX consumers do not reliably wait for a busy torch stream behind a DLPack import:
        # with a copy still queued, the reward normalizer read garbage (reward_scale inf/NaN).
        # One stream sync after all of a step's copies, before JAX reads any of them.
        if self._unsynced_device is not None:
            self._torch.cuda.current_stream(self._unsynced_device).synchronize()
            self._unsynced_device = None

    def _done_flags(self, terminated: Array, truncated: Array) -> tuple[Array, Array]:
        if self.jax_arrays:
            return _done_flags_compiled(terminated, truncated)
        return terminated.astype(bool), truncated.astype(bool)

    def _with_done_rows(self, observation, done_rows, terminated, truncated) -> Observation:
        """``observation`` with the rows of finished episodes taken from ``done_rows``."""
        if self.jax_arrays:
            return _merge_reset_rows_compiled(observation, done_rows, terminated, truncated)
        return _merge_reset_rows(observation, done_rows, terminated, truncated, xp=np)

    def _selected(self, observation) -> Observation:
        roles = {self.actor_group: "actor", self.critic_group: "critic"}
        if (
            self._observation_key is None
            and isinstance(observation, Mapping)
            and roles.keys() <= observation.keys()
        ):
            shared = {key: value for key, value in observation.items() if key not in roles}
            selected = normalize_observation(shared, array_converter=self._array) if shared else {}
            for group, role in roles.items():
                # share_actor_obs marks the actor group unified_, so the critic sees actor ⊕ critic
                # like FlashSAC's IsaacLab wrapper; otherwise the critic sees its own group only.
                prefix = "unified" if role == "actor" and self._share_actor_obs else role
                for key, value in normalize_observation(
                    observation[group], array_converter=self._array
                ).items():
                    name = f"{prefix}_{key.removeprefix('unified_')}"
                    if name in selected:
                        raise ValueError(f"Observation key {name!r} is produced twice")
                    selected[name] = value
            return dict(sorted(selected.items()))
        return normalize_observation(
            observation, self._observation_key, array_converter=self._array
        )

    def _native_actions(self, action: Any):
        """Import a batch of actions as a float tensor on the simulator's device."""
        if self._pending is not None:
            raise RuntimeError("step() called before collecting the previous result")
        actions = (
            self._torch.from_dlpack(action)
            if isinstance(action, jax.Array)
            else self._torch.as_tensor(action)
        )
        expected = (self.worker_num, *self.action_space.shape)
        if actions.shape != expected:
            raise ValueError(f"Expected actions with shape {expected}, got {actions.shape}")
        return actions.to(dtype=self._torch.float32, device=self.env.device)

    def get_info(self) -> EnvInfo:
        return self.env_info

    def current_obs(self) -> Observation:
        return self._obs

    def get_result(self) -> tuple[Observation, Array, Array, Array, dict[str, Any]]:
        if self._pending is None:
            raise RuntimeError("get_result() called without a preceding step()")
        result, self._pending = self._pending, None
        return result

    def _record_metrics(self, values: Mapping[str, Any]) -> None:
        native: dict[Any, dict[str, Any]] = {}
        scalars = {}
        for name, value in metric_leaves(values).items():
            if not isinstance(value, self._torch.Tensor):
                scalars[name] = value
                continue
            if not value.numel() or value.is_complex():
                raise ValueError(f"Environment metric {name!r} must contain real numeric values")
            if value.device not in native:
                native[value.device] = {}
            native[value.device][name] = (
                value.detach() if value.ndim == 0 else value.detach().float().mean()
            )
        for tensors in native.values():
            self._metrics.add_batch(tuple(tensors), self._torch.stack(tuple(tensors.values())))
        self._metrics.add(scalars)

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        """Average fresh native log events, already reduced over their reset cohorts."""
        del active
        if flush:
            self._metrics.log(logger, steps, namespace)

    def real_reset_mask(self, terminateds, truncateds, infos):
        del infos
        return terminateds | truncateds

    def autoreset_mask(self, terminateds, truncateds, infos):
        del truncateds, infos
        if self.jax_arrays:
            return self._no_autoreset
        return np.zeros_like(terminateds, dtype=bool)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.env.close()
