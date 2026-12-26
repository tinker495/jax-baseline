"""Lazy mjlab adapters preserving terminal observations across partial resets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from typing import Any, TypeAlias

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
    SingleEnv,
    VectorizedEnv,
)
from jaxbl.core.runtime_adapters import MetricLogger

Array: TypeAlias = np.ndarray | jax.Array


def _merge_reset_rows(successor, current, terminated, truncated, xp=jnp):
    """Take reset rows from ``current``; a partial reset may recompute noisy observations."""
    done = terminated | truncated
    return {
        key: xp.where(done.reshape(done.shape + (1,) * (value.ndim - 1)), current[key], value)
        for key, value in successor.items()
    }


_merge_reset_rows_compiled = jax.jit(_merge_reset_rows)
_done_flags_compiled = jax.jit(
    lambda terminated, truncated: (terminated.astype(bool), truncated.astype(bool))
)


class MjlabVectorizedEnv(VectorizedEnv):
    env_info: EnvInfo

    def __init__(
        self,
        env_id,
        env,
        torch,
        seed=None,
        observation_key=None,
        jax_arrays=False,
        *,
        reuse_for_eval=False,
        share_actor_obs=False,
    ):
        self.env = env
        self._torch = torch
        self.jax_arrays = jax_arrays
        self._reuse_for_eval = reuse_for_eval
        self.worker_num = env.num_envs
        self._no_autoreset = jnp.zeros(self.worker_num, dtype=bool) if jax_arrays else None
        self._observation_key = observation_key
        self._share_actor_obs = share_actor_obs
        self._unsynced_device = None
        self._pending: tuple[Observation, Array, Array, Array, dict[str, Any]] | None = None
        self._closed = False
        self._frame = None
        self.reset(seed=seed)
        if share_actor_obs and not any(key.startswith("critic_") for key in self._obs):
            raise ValueError("share_actor_obs requires actor and critic observation groups")
        if reuse_for_eval:
            from env_builder.mjlab_state import validate_state_preservation

            validate_state_preservation(env)
        shape = tuple(env.single_action_space.shape)
        self.action_space = spaces.Box(-1.0, 1.0, shape=shape, dtype=np.float32)
        self.observation_space: ObservationSpace = {
            key: list(value.shape[1:]) for key, value in self._obs.items()
        }
        self.env_info: EnvInfo = {
            "observation_space": self.observation_space,
            "action_size": list(shape),
            "action_type": "continuous",
            "env_type": "mjlab",
            "env_id": env_id,
            "worker_num": self.worker_num,
            "core_env_type": "VectorizedEnv",
            "runtime": {
                "backend": "mjlab",
                "backend_env_id": env_id,
                "seed": seed,
                "seed_rule": "backend-managed streams from configuration and reset seed",
                "reward_clipping": "none",
                "episodic_life": False,
            },
            "autoreset_steps": False,
        }

    def _array(self, value) -> Array:
        if not self.jax_arrays:
            return _to_numpy(value).copy()
        if isinstance(value, self._torch.Tensor):
            # Copy on the producer stream before mjlab reuses its mutable buffers. The import is
            # zero-copy; _finish_copies() must run before any JAX op reads the buffer.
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

    def _snapshot(self, value):
        if isinstance(value, Mapping):
            return {key: self._snapshot(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self._snapshot(item) for item in value)
        if isinstance(value, (self._torch.Tensor, np.ndarray, jax.Array)):
            return self._array(value)
        return value

    def _selected(self, observation) -> Observation:
        if (
            self._observation_key is None
            and isinstance(observation, Mapping)
            and {"actor", "critic"} <= observation.keys()
        ):
            shared = {
                key: value for key, value in observation.items() if key not in ("actor", "critic")
            }
            selected = normalize_observation(shared, array_converter=self._array) if shared else {}
            for role in ("actor", "critic"):
                # share_actor_obs marks the actor group unified_, so the critic sees actor ⊕ critic
                # like FlashSAC's IsaacLab wrapper; otherwise the critic sees its own group only.
                prefix = "unified" if role == "actor" and self._share_actor_obs else role
                for key, value in normalize_observation(
                    observation[role], array_converter=self._array
                ).items():
                    name = f"{prefix}_{key.removeprefix('unified_')}"
                    if name in selected:
                        raise ValueError(f"Observation key {name!r} is produced twice")
                    selected[name] = value
            return dict(sorted(selected.items()))
        return normalize_observation(
            observation, self._observation_key, array_converter=self._array
        )

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if self._pending is not None:
            raise RuntimeError("reset() called while a step is in flight")
        self._frame = None
        self._metrics = EnvMetrics(array_converter=_to_numpy)
        observation, info = self.env.reset(seed=seed)
        self._obs = self._selected(observation)
        info = self._snapshot({key: value for key, value in info.items() if key != "log"})
        self._finish_copies()
        return self._obs, info

    def current_obs(self) -> Observation:
        return self._obs

    @property
    def metadata(self):
        return self.env.metadata

    @contextmanager
    def rendering_context(self) -> Iterator[None]:
        if self._closed:
            raise RuntimeError("Cannot render a closed environment")
        if self.env.render_mode == "rgb_array":
            yield
            return
        from mjlab.viewer.offscreen_renderer import OffscreenRenderer

        with closing(
            OffscreenRenderer(
                model=self.env.sim.mj_model,
                cfg=replace(self.env.cfg.viewer, env_idx=0),
                scene=self.env.scene,
                sim_model=self.env.sim.model,
                expanded_fields=self.env.sim.expanded_fields,
            )
        ) as renderer:
            renderer.initialize()
            self.env._offline_renderer = renderer
            self.env.render_mode = "rgb_array"
            try:
                yield
            finally:
                self.env.render_mode = None
                self.env._offline_renderer = None
                self._frame = None

    def render(self):
        return self._frame if self._frame is not None else self.env.render()

    @contextmanager
    def _native_reset(self) -> Iterator[None]:
        """Evaluation never stores terminal successors, so mjlab resets finished rows inside
        step() and skips the adapter's separate reset call."""
        self.env.cfg.auto_reset = True
        try:
            yield
        finally:
            self.env.cfg.auto_reset = False

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        if not self._reuse_for_eval:
            with self._native_reset():
                yield
            return
        if self._closed:
            raise RuntimeError("Cannot evaluate a closed environment")
        from env_builder.mjlab_state import preserve_mjlab_state

        observation, frame, pending, metrics = self._obs, self._frame, self._pending, self._metrics
        with preserve_mjlab_state(self.env):
            # mjlab.step has finished; _pending contains copied transition data.
            self._pending = None
            self._metrics = EnvMetrics(array_converter=_to_numpy)
            try:
                with self._native_reset():
                    yield
            finally:
                self._obs, self._frame, self._pending = observation, frame, pending
                self._metrics = metrics

    @contextmanager
    def testing_context(self) -> Iterator[None]:
        """Test at the trained difficulty without advancing reset-time curricula."""
        if self._closed:
            raise RuntimeError("Cannot test a closed environment")
        from mjlab.managers.curriculum_manager import NullCurriculumManager

        with self.evaluation_context():
            if self._pending is not None:
                self.get_result()
            curriculum = self.env.curriculum_manager
            self.env.curriculum_manager = NullCurriculumManager()
            try:
                print(f"Test curriculum: fixed at environment step {self.env.common_step_counter}")
                yield
            finally:
                # Restore before evaluation_context restores manager-owned state.
                self.env.curriculum_manager = curriculum

    def get_info(self) -> EnvInfo:
        return self.env_info

    def step(self, action: Any) -> None:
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
        actions = actions.to(dtype=self._torch.float32, device=self.env.device)
        observation, reward, terminated, truncated, info = self.env.step(actions)
        self._record_metrics(info["log"])
        if self.env.render_mode == "rgb_array":
            self._frame = np.array(self.env.render(), copy=True)
        # Snapshot terminal data before partial reset mutates simulator buffers.
        successor = self._selected(observation)
        done = terminated | truncated
        reward = self._array(reward)
        terminated, truncated = self._array(terminated), self._array(truncated)
        info = self._snapshot({key: value for key, value in info.items() if key != "log"})
        self._finish_copies()
        terminated, truncated = (
            _done_flags_compiled(terminated, truncated)
            if self.jax_arrays
            else (terminated.astype(bool), truncated.astype(bool))
        )
        self._obs = successor
        # Native auto-reset (evaluation) already returned reset observations for done rows.
        if self.env.cfg.auto_reset:
            self._pending = successor, reward, terminated, truncated, info
            return
        done_ids = self._torch.nonzero(done, as_tuple=False).flatten()
        if done_ids.numel():
            current, reset_info = self.env.reset(env_ids=done_ids)
            self._record_metrics(reset_info["log"])
            current = self._selected(current)
            self._finish_copies()
            self._obs = (
                _merge_reset_rows_compiled(successor, current, terminated, truncated)
                if self.jax_arrays
                else _merge_reset_rows(successor, current, terminated, truncated, xp=np)
            )
        self._pending = successor, reward, terminated, truncated, info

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


class MjlabSingleEnv(SingleEnv):
    def __init__(self, vector: MjlabVectorizedEnv):
        self._vector = vector
        self.runtime = vector.env_info["runtime"]
        self.render_mode = vector.env.render_mode
        self.metadata = dict(vector.env.metadata)
        self.observation_space = vector.observation_space
        self.action_space = vector.action_space
        self._cached_reset: Observation | None = self._current()

    def _current(self) -> Observation:
        return {key: value[0].copy() for key, value in self._vector.current_obs().items()}

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        if not self._vector._reuse_for_eval:
            yield
            return
        cached_reset = self._cached_reset
        with self._vector.evaluation_context():
            self._cached_reset = None
            try:
                yield
            finally:
                self._cached_reset = cached_reset

    @contextmanager
    def testing_context(self) -> Iterator[None]:
        cached_reset = self._cached_reset
        with self._vector.testing_context():
            self._cached_reset = None
            try:
                yield
            finally:
                self._cached_reset = cached_reset if self._vector._reuse_for_eval else None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        del options
        self._vector._frame = None
        if seed is None and self._cached_reset is not None:
            observation, self._cached_reset = self._cached_reset, None
            return observation, {}
        self._cached_reset = None
        _, info = self._vector.reset(seed=seed)
        return self._current(), info

    def step(self, action: Any) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        # Host actions reach the simulator through torch, without a detour over a JAX array.
        action = action if isinstance(action, jax.Array) else np.asarray(action)
        self._vector.step(action[None])
        observation, reward, terminated, truncated, info = self._vector.get_result()
        reward, terminated, truncated = jax.device_get((reward[0], terminated[0], truncated[0]))
        terminated, truncated = bool(terminated), bool(truncated)
        if terminated or truncated:
            self._cached_reset = self._current()
        return (
            {key: value[0] for key, value in observation.items()},
            float(reward),
            terminated,
            truncated,
            info,
        )

    def render(self):
        return self._vector.render()

    def rendering_context(self):
        return self._vector.rendering_context()

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        self._vector.log_metrics(logger, steps, namespace=namespace, active=active, flush=flush)

    def close(self) -> None:
        self._vector.close()


def make_mjlab_env(
    env_id,
    worker_num=1,
    seed=None,
    observation_key=None,
    episode_length=None,
    device="cuda:0",
    render_mode=None,
    jax_arrays=False,
    reuse_for_eval=False,
    share_actor_obs=False,
) -> MjlabSingleEnv | MjlabVectorizedEnv:
    if render_mode not in (None, "rgb_array"):
        raise ValueError("mjlab supports only render_mode=None or 'rgb_array'")
    if worker_num < 1:
        raise ValueError("worker_num must be at least 1")
    if episode_length is not None and episode_length < 1:
        raise ValueError("episode_length must be at least 1")
    if reuse_for_eval and render_mode is not None:
        raise ValueError("reuse_for_eval requires a headless training environment")
    if share_actor_obs and observation_key is not None:
        raise ValueError("share_actor_obs needs both observation groups; drop observation_key")
    try:
        import mjlab.tasks  # noqa: F401 - registers built-in tasks
        import torch
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.registry import load_env_cfg
    except ImportError as exc:
        raise ImportError(
            "mjlab is required; install it on Python 3.12–3.13 with: uv sync --group mjlab"
        ) from exc

    cfg = load_env_cfg(env_id)
    group = None if observation_key is None else observation_key.split(".")[0]
    if group in cfg.observations:
        # Groups the adapter never returns would still be computed on every step and reset.
        cfg.observations = {group: cfg.observations[group]}
    cfg.scene.num_envs = worker_num
    cfg.seed = seed
    cfg.auto_reset = False
    if episode_length is not None:
        cfg.episode_length_s = episode_length * (cfg.sim.mujoco.timestep * cfg.decimation)
    env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)
    try:
        vector = MjlabVectorizedEnv(
            env_id,
            env,
            torch,
            seed,
            observation_key,
            jax_arrays,
            reuse_for_eval=reuse_for_eval,
            share_actor_obs=share_actor_obs,
        )
        return MjlabSingleEnv(vector) if worker_num == 1 else vector
    except Exception:
        env.close()
        raise
