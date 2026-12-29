"""Bridge a batched torch simulator to the core's vector environment contract."""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import lru_cache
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


# With jax 0.10.0 the DLPack import let the reward normalizer read copies
# that were not finished (reward_scale became inf or NaN). 0.12.2 is the oldest version tested clean.
_MIN_JAX = (0, 12, 2)


def check_jax_version() -> None:
    """Refuse JAX versions that are not known to wait for torch's copies."""
    if jax.__version_info__ < _MIN_JAX:
        raise ImportError(
            f"jax_arrays needs JAX {'.'.join(map(str, _MIN_JAX))} or later, found {jax.__version__}: "
            "an older version can read simulator results before torch has written them"
        )


class StepLayout:
    """Static byte ranges shared by torch writes, NumPy views and the compiled JAX reader."""

    def __init__(self, structure, specs):
        self.structure = structure
        self.fields = []
        self.nbytes = 0
        for shape, torch_dtype in specs:
            dtype = np.dtype(str(torch_dtype).removeprefix("torch."))
            start = (self.nbytes + 63) // 64 * 64
            self.nbytes = start + math.prod(shape) * dtype.itemsize
            self.fields.append((slice(start, self.nbytes), shape, dtype))
        self.needs_x64 = any(dtype.itemsize == 8 for _, _, dtype in self.fields)
        self.unpack_jax = jax.jit(self.unpack)

    @staticmethod
    @lru_cache(maxsize=64)
    def for_specs(structure, specs):
        # Cache only metadata. A packet may still be in flight at the next step.
        return StepLayout(structure, specs)

    @classmethod
    def pack(cls, torch, transition, *, done_rows=None, reset=None):
        """Copy the transition before any deferred reset can overwrite simulator buffers."""
        if reset is not None:
            done_rows = transition[0]  # Reserve matching fields for the reset observations.
        tensors, structure = jax.tree.flatten((transition, done_rows))
        specs = tuple((value.shape, value.dtype) for value in tensors)
        layout = cls.for_specs(structure, specs)
        # new_empty preserves the simulator device and tensor subclass. Never recycle an
        # externally owned packet: the preceding JAX dispatch may still be reading it.
        packet = tensors[0].new_empty(layout.nbytes, dtype=torch.uint8)

        def write(fields, values):
            for (region, shape, _), value in zip(fields, values, strict=True):
                # A typed destination handles strided sources without a contiguous temporary.
                packet[region].view(value.dtype).view(shape).copy_(value.detach())

        if reset is None:
            write(layout.fields, tensors)
        else:
            split = len(tensors) - len(done_rows)
            write(layout.fields[:split], tensors[:split])
            rows = structure.children()[1].flatten_up_to(reset())
            if tuple((value.shape, value.dtype) for value in rows) != specs[split:]:
                raise ValueError("Reset observations changed shape or dtype")
            write(layout.fields[split:], rows)
        return layout, packet

    def unpack(self, packet):
        transition, done_rows = self.structure.unflatten(
            packet[region].view(dtype).reshape(shape) for region, shape, dtype in self.fields
        )
        if done_rows is not None:
            obs, _, terminated, truncated, _ = transition
            xp = np if isinstance(packet, np.ndarray) else jnp
            done_rows = _merge_reset_rows(obs, done_rows, terminated, truncated, xp)
        return transition, done_rows

    def read(self, torch, packet, jax_arrays):
        if not jax_arrays:
            return self.unpack(packet.cpu().numpy())
        # DLPack makes JAX's stream wait for the writes on torch's stream. Neither force
        # copy=True (segfaults on JAX 0.12.2 / torch 2.11) nor donate this external buffer.
        with torch.cuda.device_of(packet):
            data = jax.dlpack.from_dlpack(packet)
        if self.needs_x64:
            # Preserve int64 even when the learner uses JAX's default 32-bit mode.
            with jax.enable_x64():
                return self.unpack_jax(data)
        return self.unpack_jax(data)


class TorchVectorizedEnv(VectorizedEnv):
    """Copies, observation roles and metrics shared by the torch simulator adapters.

    A subclass implements ``reset`` and ``step`` for its simulator. It sets ``_obs`` to the
    observation for the next action and ``_pending`` to the completed transition.
    """

    env_info: EnvInfo
    actor_group: ClassVar[str]
    critic_group: ClassVar[str]

    def __init__(
        self,
        env,
        torch,
        *,
        observation_key=None,
        jax_arrays=False,
        share_actor_obs=False,
        capture_terminal_obs: bool = True,
    ):
        if jax_arrays:
            check_jax_version()
        self.env = env
        self._torch = torch
        self.jax_arrays = jax_arrays
        self.capture_terminal_obs = capture_terminal_obs
        self.worker_num = env.num_envs
        self._no_autoreset = jnp.zeros(self.worker_num, dtype=bool) if jax_arrays else None
        self._observation_key = observation_key
        self._share_actor_obs = share_actor_obs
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

    def _transfer(
        self,
        obs,
        reward=None,
        terminated=None,
        truncated=None,
        *,
        info=None,
        done_rows=None,
        reset=None,
    ):
        """Cross once, merging optional finished rows in the same compiled call.

        Isaac supplies terminal rows saved before its native reset. MJLab supplies a reset
        callback instead, so its pre-reset tensors can go straight into the packet.
        """
        metadata, info_tree = jax.tree.flatten(info)
        extras = tuple(x for x in metadata if isinstance(x, self._torch.Tensor))
        if reward is not None:
            terminated, truncated = terminated.bool(), truncated.bool()
        transition = (obs, reward, terminated, truncated, extras)
        layout, packet = StepLayout.pack(self._torch, transition, done_rows=done_rows, reset=reset)
        (obs, reward, terminated, truncated, extras), merged = layout.read(
            self._torch, packet, self.jax_arrays
        )
        arrays = iter(extras)
        info = info_tree.unflatten(
            next(arrays) if isinstance(x, self._torch.Tensor) else x for x in metadata
        )
        return (obs, reward, terminated, truncated, info), merged

    def _initial_observation(self, observation, info=None):
        (self._obs, _, _, _, info), _ = self._transfer(self._selected(observation), info=info)
        return self._obs, info

    def _selected(self, observation):
        """Select native tensors before taking a snapshot of the whole step."""
        roles = {self.actor_group: "actor", self.critic_group: "critic"}
        if (
            self._observation_key is None
            and isinstance(observation, Mapping)
            and roles.keys() <= observation.keys()
        ):
            shared = {key: value for key, value in observation.items() if key not in roles}
            selected = normalize_observation(shared, array_converter=None) if shared else {}
            for group, role in roles.items():
                # share_actor_obs marks the actor group unified_, so the critic sees actor ⊕ critic
                # like FlashSAC's IsaacLab wrapper; otherwise the critic sees its own group only.
                prefix = "unified" if role == "actor" and self._share_actor_obs else role
                for key, value in normalize_observation(
                    observation[group], array_converter=None
                ).items():
                    name = f"{prefix}_{key.removeprefix('unified_')}"
                    if name in selected:
                        raise ValueError(f"Observation key {name!r} is produced twice")
                    selected[name] = value
            return dict(sorted(selected.items()))
        return normalize_observation(observation, self._observation_key, array_converter=None)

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
