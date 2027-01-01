import random
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from importlib.util import find_spec
from typing import Any, Literal

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import concatenate, iterate
from gymnasium.wrappers.utils import rescale_box

from env_builder.backends import ENV_BACKENDS, TORCH_BACKENDS
from env_builder.env_plugins import EnvModules, load_env_plugins
from env_builder.gym_rendering import GymRenderingWrapper
from env_builder.metrics import GymEnvMetrics, GymLoggingWrapper, track_games
from env_builder.observations import (
    flatten_observation_space,
    normalize_observation,
    normalize_observation_space,
)
from env_builder.seeding import seed_env
from jaxbl.core.env_protocols import (
    CompiledStep,
    CompiledVectorizedEnv,
    Env,
    EnvInfo,
    EnvironmentMetadata,
    Observation,
    PreparedEnvSpec,
    SingleEnv,
    VectorizedEnv,
)
from jaxbl.core.runtime_adapters import MetricLogger

__all__ = [
    "Env",
    "EnvInfo",
    "EnvPoolVectorizedEnv",
    "GymVectorizedEnv",
    "PreparedEnvSpec",
    "VectorizedEnv",
    "get_env_builder",
    "get_env_info",
    "get_env_type",
    "missing_video_groups",
]


def get_env_type(env_id: str, *, env_module: EnvModules = None) -> str:
    load_env_plugins("gymnasium", env_module)
    try:
        spec = gym.spec(env_id)
    except (gym.error.NameNotFound, gym.error.NamespaceNotFound) as error:
        # Importing the Atari wrappers registers the Atari ids.
        try:
            import env_builder.atari_wrappers  # noqa: F401
        except ImportError as exc:
            raise ImportError(f"{env_id!r} is not registered with Gymnasium. {exc}") from error
        spec = gym.spec(env_id)
    module = str(spec.entry_point).partition(":")[0]
    if module.startswith("ale_py"):
        return "atari_env"
    if module.startswith("gymnasium.envs."):
        return module.split(".")[2]
    if module.startswith("shimmy."):
        return module.split(".")[1]
    return module.split(".")[0]


def missing_video_groups(env_info: EnvInfo) -> dict[str, str]:
    """Map each module that recording this environment lacks to its dependency group."""
    required = {"imageio_ffmpeg": "other"}
    if env_info["runtime"]["backend"] == "gymnasium" and get_env_type(env_info["env_id"]) in (
        "box2d",
        "classic_control",
        "toy_text",
    ):
        required["pygame"] = "box2d"
    return {module: group for module, group in required.items() if find_spec(module) is None}


def _action_meta(action_space) -> tuple[list[int], Literal["discrete", "continuous"]]:
    if hasattr(action_space, "n"):
        return [int(action_space.n)], "discrete"
    if hasattr(action_space, "shape") and action_space.shape:
        return [int(action_space.shape[0])], "continuous"
    raise ValueError(f"Unsupported action space type: {type(action_space)}")


def _normalize_action_space(env):
    action_space = env.action_space
    if not isinstance(action_space, spaces.Box):
        return env
    if not (np.isfinite(action_space.low).all() and np.isfinite(action_space.high).all()):
        return env
    unit = np.ones(action_space.shape, dtype=action_space.dtype)
    return gym.wrappers.RescaleAction(env, min_action=-unit, max_action=unit)


def _real_reset_mask(is_atari, terminateds, truncateds, infos):
    terminateds = np.asarray(terminateds, dtype=bool)
    truncateds = np.asarray(truncateds, dtype=bool)
    if not (is_atari and isinstance(infos, dict) and "lives" in infos):
        return terminateds | truncateds
    lives = np.asarray(infos["lives"], dtype=np.int32)
    if lives.shape == ():
        lives = np.full(terminateds.shape, lives.item(), dtype=np.int32)
    return truncateds | (terminateds & (lives.reshape(-1) == 0))


def _autoreset_mask(terminateds, truncateds):
    return np.asarray(terminateds, dtype=bool) | np.asarray(truncateds, dtype=bool)


def _single_env_info(env, env_id: str) -> EnvInfo:
    runtime: EnvironmentMetadata = env.runtime
    if not isinstance(env, SingleEnv):
        raise ValueError("Single env must satisfy the SingleEnv protocol")
    action_size, action_type = _action_meta(env.action_space)
    observation_space = env.observation_space
    if isinstance(observation_space, spaces.Dict):
        observation_space = {
            key: list(leaf.shape) for key, leaf in observation_space.spaces.items()
        }
    return {
        "observation_space": observation_space,
        "action_size": action_size,
        "action_type": action_type,
        "env_type": "single",
        "env_id": env_id,
        "worker_num": 1,
        "core_env_type": "SingleEnv",
        "runtime": runtime,
    }


def get_env_info(env, env_id: str) -> EnvInfo:
    """Describe an environment after the adapter has resolved its backend."""
    if not isinstance(env, VectorizedEnv):
        return _single_env_info(env, env_id)
    return env.get_info()


def _close_envs(*envs):
    seen = set()
    for env in envs:
        if env is None or id(env) in seen:
            continue
        seen.add(id(env))
        close = getattr(env, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def get_env_builder(
    env_name,
    env_backend="gymnasium",
    *,
    observation_key=None,
    episode_length=None,
    device="cuda:0",
    jax_arrays=False,
    reuse_for_eval=False,
    share_actor_obs=False,
    capture_terminal_obs: bool = True,
    env_module: EnvModules = None,
):
    if env_backend not in ENV_BACKENDS:
        raise ValueError(f"env_backend must be one of {ENV_BACKENDS}, got {env_backend!r}")
    if jax_arrays and env_backend not in TORCH_BACKENDS:
        raise ValueError("jax_arrays requires env_backend='mjlab' or 'isaaclab'")
    if share_actor_obs and env_backend == "envpool":
        raise ValueError("share_actor_obs does not support EnvPool")
    if share_actor_obs and observation_key is not None:
        raise ValueError("share_actor_obs needs both observation groups; drop observation_key")
    if env_module and env_backend == "envpool":
        raise ValueError("EnvPool only supports its built-in environments")
    if reuse_for_eval and env_backend == "envpool":
        raise ValueError("EnvPool does not support training environment state preservation")
    if reuse_for_eval and env_backend == "isaaclab":
        raise ValueError("Isaac Lab evaluates in its own process: PhysX cannot restore a scene")

    def isaaclab_options(worker, seed):
        return {
            "env_id": env_name,
            "worker_num": worker,
            "seed": seed,
            "observation_key": observation_key,
            "episode_length": episode_length,
            "device": device,
            "share_actor_obs": share_actor_obs,
            "env_module": env_module,
        }

    def make_vector_env(worker, seed, render_mode=None, reuse_for_eval=False, metric_suffixes=None):
        # Vectorized backend is an explicit choice: gymnasium AsyncVectorEnv
        # (default, portable) or EnvPool (faster, only for envs it ships).
        if env_backend == "envpool":
            if not _is_envpool_supported(env_name):
                raise ValueError(
                    f"env_backend='envpool' requested but EnvPool has no spec for "
                    f"{env_name!r}; use env_backend='gymnasium' or a supported env id."
                )
            return EnvPoolVectorizedEnv(
                env_name,
                worker_num=worker,
                seed=seed,
                observation_key=observation_key,
                render_mode=render_mode,
                metric_suffixes=metric_suffixes,
            )
        return GymVectorizedEnv(
            env_name,
            worker_num=worker,
            seed=seed,
            observation_key=observation_key,
            reuse_for_eval=reuse_for_eval,
            share_actor_obs=share_actor_obs,
            env_module=env_module,
            render_mode=render_mode,
            metric_suffixes=metric_suffixes,
        )

    def env_builder(
        worker=1, render_mode=None, seed=None, *, capture_terminal_obs=capture_terminal_obs
    ):
        if env_backend == "mjlab":
            from env_builder.mjlab_env import make_mjlab_env

            return make_mjlab_env(
                env_name,
                worker_num=worker,
                seed=seed,
                observation_key=observation_key,
                episode_length=episode_length,
                device=device,
                render_mode=render_mode,
                jax_arrays=jax_arrays,
                reuse_for_eval=reuse_for_eval and render_mode is None,
                share_actor_obs=share_actor_obs,
                capture_terminal_obs=capture_terminal_obs,
                env_module=env_module,
            )
        if env_backend == "isaaclab":
            from env_builder.isaaclab_env import make_isaaclab_env

            if render_mode is not None:
                raise ValueError("The Isaac Lab adapter is headless and cannot render")
            return make_isaaclab_env(
                **isaaclab_options(worker, seed),
                jax_arrays=jax_arrays,
                capture_terminal_obs=capture_terminal_obs,
            )
        # EnvPool only has vector environments, so one worker is a batch of one.
        if worker > 1 or env_backend == "envpool":
            return make_vector_env(
                worker,
                seed,
                render_mode=render_mode,
                reuse_for_eval=reuse_for_eval and render_mode is None,
            )
        env_type = get_env_type(env_name, env_module=env_module)
        if env_type == "atari_env":
            from env_builder.atari_wrappers import make_wrap_atari

            env = make_wrap_atari(env_name, clip_rewards=True)
            depth = env.n_frames
        else:
            env = gym.make(env_name, render_mode=render_mode)
        try:
            leaves = flatten_observation_space(
                env.observation_space, observation_key, share_actor_obs=share_actor_obs
            )
        except Exception:
            env.close()
            raise
        env = gym.wrappers.TransformObservation(
            env,
            lambda observation: normalize_observation(
                observation, observation_key, share_actor_obs=share_actor_obs
            ),
            spaces.Dict(leaves),
        )
        env = _normalize_action_space(env)
        env = GymRenderingWrapper(env, restore_state=reuse_for_eval and render_mode is None)
        if reuse_for_eval and render_mode is None:
            from env_builder.gym_state import GymStateWrapper

            try:
                env = GymStateWrapper(env)
            except (TypeError, ValueError):
                env.close()
                raise
            if seed is None:
                env.reset()
        seed_env(env, seed)
        wrapped = GymLoggingWrapper(
            env, env_id=env_name, seed=seed, is_atari=env_type == "atari_env"
        )
        if env_type == "atari_env":
            wrapped.frame_stack = {"unified_obs": depth}
        return wrapped

    def make_eval_env(num_workers, seed, training_info, capture_terminal_obs):
        if env_backend == "isaaclab":
            from env_builder.isaaclab_env import IsaacLabEvaluationEnv

            # Only the seed differs, and knowing the rest lets the simulator start when needed.
            runtime = {**training_info["runtime"], "seed": seed}
            return IsaacLabEvaluationEnv(
                jax_arrays=jax_arrays,
                env_info={**training_info, "runtime": runtime},
                **isaaclab_options(num_workers, seed),
                capture_terminal_obs=capture_terminal_obs,
            )
        return env_builder(
            num_workers,
            seed=seed,
            render_mode="rgb_array" if env_backend == "envpool" else None,
            capture_terminal_obs=capture_terminal_obs,
        )

    def prepare_envs(num_workers=1, seed=None, *, capture_terminal_obs=capture_terminal_obs):
        eval_seed = None if seed is None else seed + 1
        env = eval_env = None
        try:
            env = env_builder(num_workers, seed=seed, capture_terminal_obs=capture_terminal_obs)
            info = get_env_info(env, env_name)
            eval_env = (
                env
                if reuse_for_eval
                else make_eval_env(num_workers, eval_seed, info, capture_terminal_obs)
            )
            return PreparedEnvSpec(
                env=env,
                eval_env=eval_env,
                env_info=info,
            )
        except Exception:
            _close_envs(env, eval_env)
            raise

    def prepare_actor_env(num_workers=1, seed=None, metric_suffixes=None):
        if env_backend in TORCH_BACKENDS:
            raise ValueError(
                f"Actor threads step Gymnasium or EnvPool environments, not {env_backend}"
            )
        return make_vector_env(num_workers, seed, metric_suffixes=metric_suffixes)

    env_builder.prepare_envs = prepare_envs
    env_builder.prepare_actor_env = prepare_actor_env
    env_builder.supports_render = env_backend != "isaaclab"

    env_info = {
        "env_type": "adapter_factory",
        "env_id": env_name,
        "supports_render": env_builder.supports_render,
    }
    return env_builder, env_info


def _get_envpool_env_id(env_name: str) -> str:
    """Convert environment name to EnvPool compatible format.

    EnvPool uses different naming conventions:
    - Atari: "Pong-v5" instead of "ALE/Pong-v5" or "PongNoFrameskip-v4"
    - MuJoCo: Same as gymnasium (e.g., "HalfCheetah-v4")
    - Classic: Same as gymnasium (e.g., "CartPole-v1")
    """
    # Handle ALE/ prefix
    env_name = env_name.removeprefix("ALE/")

    # Handle NoFrameskip Atari environments
    if "NoFrameskip" in env_name:
        # Convert "PongNoFrameskip-v4" to "Pong-v5"
        return env_name.replace("NoFrameskip", "").replace("-v4", "-v5")

    return env_name


def _is_envpool_supported(env_name: str) -> bool:
    """Return True if EnvPool has a spec for ``env_name``."""
    try:
        import envpool
    except ImportError as exc:
        raise ImportError(
            f"env_backend='envpool' needs the 'envpool' dependency group ({exc}); "
            "install it with: uv sync --group envpool"
        ) from exc
    try:
        envpool.make_spec(_get_envpool_env_id(env_name))
        return True
    except (KeyError, ValueError):
        return False


class EnvPoolVectorizedEnv(CompiledVectorizedEnv):
    """High-performance vectorized environment using EnvPool.

    EnvPool steps all environments in C++ threads instead of one Python process each.

    Features:
    - Auto-reset: Environments automatically reset when done
    - Synchronous API: Compatible with existing training loops
    - High performance: Up to 1M FPS for Atari, 3M FPS for MuJoCo
    - Compiled steps: EnvPool's XLA binding runs whole rollouts inside one JAX program
    """

    def __init__(
        self,
        env_id,
        worker_num=8,
        seed=None,
        observation_key=None,
        *,
        render_mode=None,
        metric_suffixes: Sequence[str] | None = None,
    ):
        import envpool

        self.env_id = env_id
        self.worker_num = worker_num
        self.render_mode = render_mode
        self.metadata = {"render_modes": ["rgb_array", "human"]}
        self._observation_key = observation_key

        # Convert env_id to EnvPool format
        envpool_env_id = _get_envpool_env_id(env_id)

        # Determine if this is an Atari environment
        self._is_atari = self._check_atari_env(envpool_env_id)
        self._metrics = GymEnvMetrics(
            worker_num, "reward" if self._is_atari else "original_reward", metric_suffixes
        )

        # Create EnvPool environment
        # EnvPool uses 'gymnasium' env_type for gymnasium compatibility
        env_kwargs: dict[str, Any] = {
            "num_envs": worker_num,
            # Lockstep async: with batch_size == num_envs every recv() waits for
            # all N envs, preserving the fixed-N-transitions-per-step contract
            # the algorithms rely on while still overlapping env stepping with
            # the caller's work between step() and get_result().
            "batch_size": worker_num,
            "render_mode": render_mode,
        }

        if seed is not None:
            env_kwargs["seed"] = seed

        # Atari-specific settings (matching existing atari_wrappers behavior)
        if self._is_atari:
            env_kwargs.update(
                {
                    "stack_num": 4,  # Frame stacking
                    "frame_skip": 4,  # Frame skipping
                    "episodic_life": True,  # Episodic life
                    "reward_clip": True,  # Clip rewards to {-1, 0, 1}
                    "img_height": 84,
                    "img_width": 84,
                    "gray_scale": True,
                }
            )

        self.env = envpool.make(envpool_env_id, env_type="gymnasium", **env_kwargs)
        if self._is_atari:
            self.frame_stack = {"unified_obs": env_kwargs["stack_num"]}
            # A lost life preserves frames across a skipped NEXT_STEP row.
            self.stack_spans_resets = True

        # Determine environment type for compatibility
        env_type = "atari_env" if self._is_atari else "envpool"

        # Store environment info matching the existing interface
        observation_space = self._format_observation_space(self.env.observation_space)
        action_size, action_type = _action_meta(self.env.action_space)
        self.env_info: EnvInfo = {
            "observation_space": observation_space,
            "action_size": action_size,
            "action_type": action_type,
            "env_type": env_type,
            "env_id": env_id,
            "worker_num": worker_num,
            "core_env_type": "VectorizedEnv",
            "runtime": {
                "backend": "envpool",
                "backend_env_id": envpool_env_id,
                "seed": seed,
                "seed_rule": "backend-managed streams from constructor seed",
                "reward_clipping": "sign" if self._is_atari else "none",
                "episodic_life": self._is_atari,
            },
        }

        # Set up action conversion for the normalized [-1, 1] core contract.
        if not isinstance(self.env.action_space, spaces.Box):
            self.action_conv = lambda a: a.flatten().astype(np.int32)
        elif (
            np.isfinite(self.env.action_space.low).all()
            and np.isfinite(self.env.action_space.high).all()
        ):
            unit = np.ones(self.env.action_space.shape, dtype=self.env.action_space.dtype)
            _, _, self.action_conv = rescale_box(self.env.action_space, -unit, unit)
        else:
            self.action_conv = lambda a: a

        # env_id vector for send(); recv() may hand back envs in completion
        # order, so every result is re-sorted to the canonical 0..N-1 layout
        # the training loop indexes by (scores, prev_done, replay rows).
        self._all_env_ids = np.arange(worker_num, dtype=np.int32)
        self._awaiting_recv = False
        self._xla: tuple[Any, ...] | None = None
        self.reset_count = 0

        self.reset()

    def _check_atari_env(self, env_id: str) -> bool:
        """Check if the environment is an Atari game."""
        import envpool

        spec = envpool.make_spec(env_id)
        return "Atari" in type(spec).__name__

    def get_info(self):
        return self.env_info

    def current_obs(self):
        # Compiled steps leave it on their device.
        self.obs = jax.device_get(self.obs)
        return self.obs

    def render(self):
        if self._awaiting_recv:
            raise RuntimeError("render() called while a step is in flight")
        frames = self.env.render(env_ids=[0])
        if frames is None:
            raise ValueError("EnvPool video recording requires render_mode='rgb_array'")
        return frames[0]

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if self._awaiting_recv:
            raise RuntimeError("reset() called while a step is in flight")
        if seed is not None:
            raise ValueError("EnvPool seeds are fixed at construction; recreate the env to reseed")
        self.reset_count += 1
        self.env.async_reset()
        raw_obs, _, _, _, info = self.env.recv()
        order = np.argsort(info["env_id"])
        self.obs = self._process_observations(raw_obs, order)
        self._metrics.reset()
        return self.obs, self._reorder_info(info, order)

    def step(self, actions):
        """Fire actions into all environments without blocking.

        ``send()`` hands the actions to EnvPool's C++ worker threads and
        returns immediately, so the caller can do useful work (e.g. a gradient
        step) while the environments advance. ``get_result()`` collects the
        outcome via ``recv()``.
        """
        self.env.send(self.action_conv(np.asarray(actions)), self._all_env_ids)
        self._awaiting_recv = True

    def get_result(self):
        """Block until the in-flight async step finishes and return its result.

        Returns:
            next_obs: Next observations (num_envs, ...)
            rewards: Rewards (num_envs,)
            terminateds: Terminated flags (num_envs,)
            truncateds: Truncated flags (num_envs,)
            infos: Info dicts
        """
        if not self._awaiting_recv:
            raise RuntimeError("get_result() called without a preceding step()")
        self._awaiting_recv = False

        next_obs, rewards, terminateds, truncateds, infos = self.env.recv()
        order = np.argsort(infos["env_id"])
        next_obs = self._process_observations(next_obs, order)
        rewards = rewards[order]
        terminateds = terminateds[order]
        truncateds = truncateds[order]
        infos = self._reorder_info(infos, order)
        if self._is_atari:
            infos["stack_start"] = self._stack_start(infos)

        self._metrics.capture(
            infos,
            terminateds | truncateds,
            self.real_reset_mask(terminateds, truncateds, infos),
            self.autoreset_mask(terminateds, truncateds, infos),
        )

        # NEXT_STEP autoreset leaves the terminal state available for rendering
        # until the next send() resets that worker.
        self.obs = next_obs

        return next_obs, rewards, terminateds, truncateds, infos

    def supports_compiled_steps(self, platform):
        # With one player per environment, a synchronous pool (batch_size == num_envs) returns its
        # results in the order of the actions, so ``compiled_step`` need not sort them by env_id.
        return (
            sys.platform == "linux"
            and platform in ("cpu", "gpu")
            and self.env.config.get("max_num_players", 1) == 1
        )

    def begin_compiled_steps(self, device):
        if self._awaiting_recv:
            raise RuntimeError("begin_compiled_steps() called while a step is in flight")
        if self._xla is None:
            self._xla = self.env.xla()
        games = self._metrics.device_state() if self._is_atari else None
        return jax.device_put(((self._xla[0], games), self.obs), device)

    def compiled_step(self, state, actions):
        handle, games = state
        *_, step = self._xla
        handle, (obs, rewards, terminateds, truncateds, infos) = step(
            handle, self.action_conv(actions)
        )
        # Every episode end is followed by a step that only resets, as in ``autoreset_mask``.
        autoreset = terminateds | truncateds
        if self._is_atari:
            # As in ``real_reset_mask``: a life loss ends an episode, but not the game.
            game_over = truncateds | (terminateds & (infos["lives"] == 0))
            games = track_games(games, infos["reward"], autoreset, game_over)
        obs = self._process_observations(obs, None, array_converter=jnp.asarray)
        return (handle, games), CompiledStep(
            obs, rewards, terminateds, truncateds, autoreset, self._stack_start(infos)
        )

    def _stack_start(self, infos):
        """On reset-only rows, a lost life advances the stack, a new game pads it."""
        return infos["elapsed_step"] == 0 if self._is_atari else None

    def end_compiled_steps(self, state, obs):
        # Reading the state also waits until the environments are idle.
        _, games = jax.device_get(state)
        if games is not None:
            self._metrics.load_device_state(games)
        self.obs = obs

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        self._metrics.log(logger, steps, namespace=namespace, active=active, flush=flush)

    def real_reset_mask(self, terminateds, truncateds, infos):
        return _real_reset_mask(self._is_atari, terminateds, truncateds, infos)

    def autoreset_mask(self, terminateds, truncateds, infos):
        # EnvPool ignores the next action after a life loss too, not only after a game over.
        return _autoreset_mask(terminateds, truncateds)

    def _reorder_info(self, infos, order):
        """Re-sort per-env info arrays into the canonical 0..N-1 layout.

        Only top-level arrays whose leading axis is the worker dimension are
        permuted -- that covers every field the algorithms consume (``reward``,
        ``lives``, their presence masks, ``env_id``). Nested values such as
        EnvPool's ``players`` dict are passed through unchanged: nothing reads
        them, and under the lockstep ``batch_size == num_envs`` config ``recv()``
        empirically returns envs already in order, so ``order`` is the identity
        and the reorder is purely defensive.
        """
        return {
            key: value[order]
            if isinstance(value, np.ndarray) and value.shape and value.shape[0] == self.worker_num
            else value
            for key, value in infos.items()
        }

    def close(self):
        """Close the environment."""
        self.env.close()

    def _process_observations(self, obs, order, **options):
        """Convert EnvPool outputs to channel-last format expected by models."""
        normalized = normalize_observation(obs, self._observation_key, **options)
        if order is not None:
            normalized = {key: value[order] for key, value in normalized.items()}
        if self._is_atari:
            normalized = {
                key: value.transpose(0, 2, 3, 1) if value.ndim == 4 else value
                for key, value in normalized.items()
            }
        return normalized

    def _format_observation_space(self, obs_space):
        """Return observation space matching processed observation format."""
        if self._is_atari:
            low = np.transpose(obs_space.low, (1, 2, 0))
            high = np.transpose(obs_space.high, (1, 2, 0))
            obs_space = spaces.Box(low=low, high=high, dtype=obs_space.dtype)
        return normalize_observation_space(obs_space, self._observation_key)


class GymVectorizedEnv(VectorizedEnv):
    """Vectorized environment that steps one Gymnasium environment per process."""

    def __init__(
        self,
        env_id,
        worker_num=8,
        seed=None,
        observation_key=None,
        *,
        reuse_for_eval=False,
        share_actor_obs=False,
        env_module: EnvModules = None,
        render_mode=None,
        metric_suffixes: Sequence[str] | None = None,
    ):
        self.env_id = env_id
        self.worker_num = worker_num
        self._observation_key = observation_key
        self._share_actor_obs = share_actor_obs
        self._reuse_for_eval = reuse_for_eval
        self._evaluation_active = False
        self._metrics = GymEnvMetrics(worker_num, worker_suffixes=metric_suffixes)
        self._pending_result: tuple[Observation, Any, Any, Any, dict[str, Any]] | None = None

        # Create vectorized environment using gymnasium
        # For Atari, we need to use custom wrappers, so we use AsyncVectorEnv with explicit constructors
        self._is_atari = get_env_type(env_id, env_module=env_module) == "atari_env"
        if self._is_atari:
            from env_builder.atari_wrappers import ATARI_FRAME_STACK

            self.frame_stack = {"unified_obs": ATARI_FRAME_STACK}
        self.reset_count = 0
        spec = gym.spec(env_id)

        def make_env(worker_index):
            def _make():
                # Spawned workers have their own registries, including any nested task IDs.
                load_env_plugins("gymnasium", env_module)
                if self._is_atari:
                    from env_builder.atari_wrappers import make_wrap_atari

                    env = make_wrap_atari(env_id, clip_rewards=True)
                else:
                    env = gym.make(spec, render_mode=render_mode)
                env = _normalize_action_space(env)
                env = GymRenderingWrapper(
                    env,
                    restore_state=reuse_for_eval,
                    recording_worker=worker_index == 0,
                )
                if reuse_for_eval:
                    from env_builder.gym_state import GymStateWrapper

                    try:
                        return GymStateWrapper(gym.wrappers.Autoreset(env))
                    except (TypeError, ValueError):
                        env.close()
                        raise
                return env

            return _make

        # Shared evaluation keeps NEXT_STEP reset state in the snapshotted wrapper.
        self.env = gym.vector.AsyncVectorEnv(
            [make_env(index) for index in range(worker_num)],
            context="spawn",
            autoreset_mode=(
                gym.vector.AutoresetMode.DISABLED
                if reuse_for_eval
                else gym.vector.AutoresetMode.NEXT_STEP
            ),
        )
        self.supports_rendering = self.env.call("supports_rendering")[0]

        # Store environment info
        action_size, action_type = _action_meta(self.env.single_action_space)
        try:
            observation_space = normalize_observation_space(
                self.env.single_observation_space, observation_key, share_actor_obs=share_actor_obs
            )
        except Exception:
            self.close()
            raise
        self.env_info: EnvInfo = {
            "observation_space": observation_space,
            "action_size": action_size,
            "action_type": action_type,
            "env_type": "gym_vector",
            "env_id": env_id,
            "worker_num": worker_num,
            "core_env_type": "VectorizedEnv",
            "runtime": {
                "backend": "gymnasium",
                "backend_env_id": env_id,
                "seed": seed,
                "seed_rule": "reset seed + worker index",
                "reward_clipping": "sign" if self._is_atari else "none",
                "episodic_life": self._is_atari,
            },
        }

        # Set up action conversion
        if not isinstance(self.env.single_action_space, spaces.Box):
            self.action_conv = lambda a: np.asarray(a).flatten().astype(np.int32)
        else:
            self.action_conv = lambda a: np.asarray(a)

        self._awaiting_result = False
        self.reset(seed=seed)

    def get_info(self):
        return self.env_info

    def current_obs(self):
        return self.obs

    @property
    def render_mode(self):
        return self.env.call("render_mode")[0]

    @property
    def metadata(self):
        return self.env.metadata

    def render(self):
        if self._awaiting_result:
            raise RuntimeError("render() called while a step is in flight")
        return self.env.call("render")[0]

    @contextmanager
    def rendering_context(self) -> Iterator[None]:
        try:
            self.env.call("start_rendering")
            yield
        finally:
            if self._awaiting_result:
                self.get_result()
            self.env.call("stop_rendering")

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if self._awaiting_result:
            raise RuntimeError("reset() called while a step is in flight")
        if self._is_atari:
            # Restart the game before outer wrappers rebuild their frame/reward state.
            self.env.set_attr("was_real_done", True)
        obs, info = self.env.reset(seed=seed)
        if not self._evaluation_active:
            self.reset_count += 1
        self.obs = normalize_observation(
            obs, self._observation_key, share_actor_obs=self._share_actor_obs
        )
        self._metrics.reset()
        return self.obs, info

    def step(self, actions):
        """Dispatch actions without blocking (gymnasium ``step_async``)."""
        if self._awaiting_result:
            raise RuntimeError("step() called before collecting the preceding result")
        self.env.step_async(self.action_conv(actions))
        self._awaiting_result = True

    def get_result(self):
        """Block on the in-flight async step and return its result."""
        if not self._awaiting_result:
            raise RuntimeError("get_result() called without a preceding step()")
        self._awaiting_result = False
        if self._pending_result is not None:
            result, self._pending_result = self._pending_result, None
            self.obs = result[0]
            return result

        next_obs, rewards, terminateds, truncateds, infos = self.env.step_wait()
        next_obs = normalize_observation(
            next_obs, self._observation_key, share_actor_obs=self._share_actor_obs
        )
        self.obs = next_obs
        self._metrics.capture(
            infos,
            terminateds | truncateds,
            self.real_reset_mask(terminateds, truncateds, infos),
            self.autoreset_mask(terminateds, truncateds, infos),
        )

        return next_obs, rewards, terminateds, truncateds, infos

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        self._metrics.log(logger, steps, namespace=namespace, active=active, flush=flush)

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        if not self._reuse_for_eval:
            metrics = self._metrics
            self._metrics = GymEnvMetrics(self.worker_num)
            try:
                yield
            finally:
                self._metrics = metrics
            return
        if self._evaluation_active:
            raise RuntimeError("Training environment is already borrowed for evaluation")
        from env_builder.gym_state import preserve_gym_spaces

        observation = self.obs
        awaiting = self._awaiting_result
        pending = self.get_result() if awaiting else None
        metrics = self._metrics
        vector_observation = deepcopy(self.env.observations)
        global_rng = random.getstate(), np.random.get_state()
        with preserve_gym_spaces(self.env.action_space, self.env.observation_space):
            self._evaluation_active = True
            try:
                self.env.call("save_training_state")
                try:
                    self._metrics = GymEnvMetrics(self.worker_num)
                    yield
                finally:
                    # Finish an evaluation step even when its action callback raises.
                    if self._awaiting_result:
                        self.get_result()
                    self.env.call("restore_training_state")
            finally:
                concatenate(
                    self.env.single_observation_space,
                    tuple(iterate(self.env.observation_space, vector_observation)),
                    self.env.observations,
                )
                self.obs = observation
                self._pending_result = pending
                self._awaiting_result = awaiting
                self._metrics = metrics
                self._evaluation_active = False
                random.setstate(global_rng[0])
                np.random.set_state(global_rng[1])

    def real_reset_mask(self, terminateds, truncateds, infos):
        return _real_reset_mask(self._is_atari, terminateds, truncateds, infos)

    def autoreset_mask(self, terminateds, truncateds, infos):
        return _autoreset_mask(terminateds, truncateds)

    def close(self):
        try:
            self.env.close(timeout=5)
        except (EOFError, OSError):
            # Gymnasium aborts on the broken pipe of a dead worker before it stops the others.
            for process in self.env.processes:
                if process.is_alive():
                    process.terminate()
            deadline = time.monotonic() + 5
            for process in self.env.processes:
                process.join(max(0.0, deadline - time.monotonic()))
                if process.is_alive():
                    process.kill()
                    process.join()
            for pipe in self.env.parent_pipes:
                # Gymnasium drops the pipe of a worker that raised.
                if pipe is not None:
                    pipe.close()
            self.env.closed = True
