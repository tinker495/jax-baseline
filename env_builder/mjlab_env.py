"""Lazy mjlab adapters preserving terminal observations across partial resets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from typing import Any

import jax
import numpy as np

from env_builder.metrics import EnvMetrics
from env_builder.observations import _to_numpy
from env_builder.torch_env import TorchVectorizedEnv
from jaxbl.core.env_protocols import Observation, SingleEnv
from jaxbl.core.runtime_adapters import MetricLogger


class MjlabVectorizedEnv(TorchVectorizedEnv):
    actor_group = "actor"
    critic_group = "critic"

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
        super().__init__(
            env,
            torch,
            observation_key=observation_key,
            jax_arrays=jax_arrays,
            share_actor_obs=share_actor_obs,
        )
        self._reuse_for_eval = reuse_for_eval
        self._frame = None
        self.reset(seed=seed)
        self._describe(
            env_id, "mjlab", seed, "backend-managed streams from configuration and reset seed"
        )
        if reuse_for_eval:
            from env_builder.mjlab_state import validate_state_preservation

            validate_state_preservation(env)

    def _snapshot(self, value):
        if isinstance(value, Mapping):
            return {key: self._snapshot(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self._snapshot(item) for item in value)
        if isinstance(value, (self._torch.Tensor, np.ndarray, jax.Array)):
            return self._array(value)
        return value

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

    def step(self, action: Any) -> None:
        actions = self._native_actions(action)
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
        terminated, truncated = self._done_flags(terminated, truncated)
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
            # A partial reset may recompute noisy observations, so only the reset rows change.
            self._obs = self._with_done_rows(successor, current, terminated, truncated)
        self._pending = successor, reward, terminated, truncated, info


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
