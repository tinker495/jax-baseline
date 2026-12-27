"""Lazy Isaac Lab adapters: terminal observations in training, evaluation in its own process.

Only ``make_isaaclab_env`` starts Isaac Sim. A process can hold one Isaac Sim application with one
simulation, and PhysX cannot restore a scene exactly (its contact solver state is not readable),
so training and evaluation cannot share a process without evaluation disturbing training.
"""

from __future__ import annotations

import atexit
import faulthandler
import inspect
import multiprocessing
import re
import signal
import sys
import traceback
import warnings
from importlib import metadata
from typing import Any

import gymnasium as gym
import jax
import numpy as np

from env_builder.metrics import EnvMetrics
from env_builder.observations import _to_numpy
from env_builder.torch_env import TorchVectorizedEnv
from jaxbl.core.env_protocols import EnvInfo, Observation, VectorizedEnv
from jaxbl.core.runtime_adapters import MetricLogger

# Isaac Lab tag v3.0.0-beta2.patch1, whose package version is 6.1.14, and its Isaac Sim series.
# The adapter overrides ManagerBasedRLEnv._reset_idx, which other versions may call differently.
ISAACLAB_VERSION = "6.1.14"
ISAACSIM_SERIES = "6.0."
SETUP_GUIDE = "experiments/configs/isaaclab/README.md"

# Isaac Lab leaves actions unbounded. These are the bounds of FlashSAC's Isaac Lab wrapper, which
# clips actions to [-1, 1] and multiplies them by the bound; every other task uses 1.
_ACTION_BOUNDS = {"Isaac-Lift-Cube-Franka-v0": 3.0, "Isaac-Open-Drawer-Franka-v0": 3.0}

# Asset quantities that Isaac Lab derives once per time step from the root state. Writing a new root
# state leaves them unchanged, so a reset would show the finished episode's tilt and velocity.
_ROOT_STATE_CACHES = (
    "_projected_gravity_b",
    "_heading_w",
    "_root_link_vel_w",
    "_root_com_pose_w",
    "_root_link_lin_vel_b",
    "_root_link_ang_vel_b",
    "_root_com_lin_vel_b",
    "_root_com_ang_vel_b",
)

# Assumed, not measured: below this much free memory per simulator, startup warns.
_SIMULATOR_BYTES = 4 * 2**30

_app_device: str | None = None


class IsaacLabVectorizedEnv(TorchVectorizedEnv):
    """Step a ``ManagerBasedRLEnv`` that resets finished episodes inside ``step()``.

    Isaac Lab returns only the observation after that reset. The adapter observes the scene right
    before it, so a finished episode's successor is its own last state, not the next episode's
    first one. It also drops the root state caches at a reset, so the next episode's first
    observation does not contain the finished episode's motion.
    """

    actor_group = "policy"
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
        share_actor_obs=False,
        randomize_episode_starts=True,
    ):
        super().__init__(
            env,
            torch,
            observation_key=observation_key,
            jax_arrays=jax_arrays,
            share_actor_obs=share_actor_obs,
        )
        self._randomize_episode_starts = randomize_episode_starts
        self._action_bound = _ACTION_BOUNDS.get(env_id, 1.0)
        self._stepping = False
        self._terminal: Observation | None = None
        reject_stateful_observations(env.observation_manager)
        self._isaaclab_reset_idx = env._reset_idx
        env._reset_idx = self._reset_idx
        # The configuration already seeded the simulator's generators.
        self.reset()
        self._describe(env_id, "isaaclab", seed, "global generators seeded by the configuration")

    def _reset_idx(self, env_ids) -> None:
        """Replace ``ManagerBasedRLEnv._reset_idx``, which ``step()`` calls for finished rows."""
        if self._stepping:
            self._terminal = self._selected(self.env.observation_manager.compute())
        self._isaaclab_reset_idx(env_ids)
        scene = self.env.scene
        for asset in (*scene.articulations.values(), *scene.rigid_objects.values()):
            for name in _ROOT_STATE_CACHES:
                cache = getattr(asset.data, name)
                if cache is not None:  # Allocated at the first read.
                    cache.timestamp = -1.0
        if self._stepping:
            # Isaac Lab keeps this log until the next reset, so only a reset may read it.
            self._record_metrics(self.env.extras["log"])

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if self._pending is not None:
            raise RuntimeError("reset() called while a step is in flight")
        self._metrics = EnvMetrics(array_converter=_to_numpy)
        observation, _ = self.env.reset(seed=seed)
        if self._randomize_episode_starts:
            # Spread the time-outs over an episode, as FlashSAC's wrapper does for training.
            self.env.episode_length_buf = self._torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        self._obs = self._selected(observation)
        self._finish_copies()
        return self._obs, {}

    def step(self, action: Any) -> None:
        actions = self._native_actions(action).clamp(-1.0, 1.0) * self._action_bound
        self._terminal = None
        self._stepping = True
        try:
            observation, reward, terminated, truncated, _ = self.env.step(actions)
        finally:
            self._stepping = False
        current = self._selected(observation)
        reward = self._array(reward)
        terminated, truncated = self._array(terminated), self._array(truncated)
        self._finish_copies()
        terminated, truncated = self._done_flags(terminated, truncated)
        successor = (
            current
            if self._terminal is None
            else self._with_done_rows(current, self._terminal, terminated, truncated)
        )
        self._obs = current
        self._pending = successor, reward, terminated, truncated, {}


def reject_stateful_observations(manager) -> None:
    """Refuse observation terms that a second evaluation in one step would advance."""
    for group, terms in manager._group_obs_term_cfgs.items():
        for name, term in zip(manager.active_terms[group], terms, strict=True):
            functions = [term.func, *(modifier.func for modifier in term.modifiers or ())]
            if term.history_length or not all(map(inspect.isfunction, functions)):
                raise ValueError(
                    f"Observation term {group}/{name} keeps state between steps (a history, or a "
                    "class-based term or modifier), so its terminal observation is not available"
                )


def select_observation_groups(observations, observation_key: str | None) -> None:
    """Drop the groups the adapter never returns and refuse those without a known role."""
    groups = {name for name, group in vars(observations).items() if group is not None}
    if observation_key is not None:
        kept = {observation_key.split(".")[0]}
    else:
        kept = groups & {"policy", "critic"}
        if "policy" not in groups or kept != groups:
            raise ValueError(
                f"Observation groups {sorted(groups)} do not map to an actor and a critic; the "
                "adapter knows 'policy' and 'critic'. Select one group with observation_key."
            )
    if not kept <= groups:
        raise ValueError(f"Observation group {kept} is not one of {sorted(groups)}")
    for name in groups - kept:
        setattr(observations, name, None)


def _check_versions() -> None:
    try:
        isaacsim, isaaclab = metadata.version("isaacsim"), metadata.version("isaaclab")
    except metadata.PackageNotFoundError as exc:
        raise ImportError(
            f"env_backend='isaaclab' needs Isaac Sim and Isaac Lab; see {SETUP_GUIDE}"
        ) from exc
    if not isaacsim.startswith(ISAACSIM_SERIES) or isaaclab != ISAACLAB_VERSION:
        raise ImportError(
            f"The adapter supports isaacsim {ISAACSIM_SERIES}* with isaaclab {ISAACLAB_VERSION}, "
            f"found isaacsim {isaacsim} with isaaclab {isaaclab}; see {SETUP_GUIDE}"
        )


def _launch_app(device: str) -> None:
    """Start this process's only Isaac Sim application, headless, unless it already runs."""
    global _app_device
    if _app_device is not None:
        if _app_device != device:
            raise RuntimeError(f"Isaac Sim already runs on {_app_device}, not on {device}")
        return
    from isaaclab.app import AppLauncher

    # Kit parses the runner's arguments as its own, and Isaac installs signal handlers that end
    # the process before the runner can close its logger and environments.
    argv, stdout = sys.argv, sys.stdout
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGABRT, signal.SIGSEGV)
    handlers = [signal.getsignal(number) for number in signals]
    sys.argv = argv[:1]
    try:
        app = AppLauncher(headless=True, device=device).app
    finally:
        sys.argv, sys.stdout = argv, stdout
        for number, handler in zip(signals, handlers, strict=True):
            signal.signal(number, signal.SIG_DFL if handler is None else handler)
        faulthandler.enable()
    _app_device = device

    def close_app():
        # close() ends the process with this status, so an uncaught error must not become 0.
        app.close(exit_code=int(hasattr(sys, "last_exc")))

    atexit.register(close_app)


def _check_memory(torch, device: str, simulators: int) -> None:
    free, total = torch.cuda.mem_get_info(device)
    print(f"Isaac Lab on {device}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
    if free < simulators * _SIMULATOR_BYTES:
        warnings.warn(
            f"Only {free / 2**30:.1f} GiB is free on {device} for {simulators} simulator(s), the "
            "replay and the networks. Reduce worker or buffer_size, and set "
            "XLA_PYTHON_CLIENT_PREALLOCATE=false so that JAX does not reserve memory up front.",
            stacklevel=2,
        )


def _check_assets(scene, check_file_path) -> None:
    for name, entity in vars(scene).items():
        path = getattr(getattr(entity, "spawn", None), "usd_path", None)
        if isinstance(path, str) and not check_file_path(path):
            raise FileNotFoundError(
                f"Isaac Lab cannot read the asset of {name!r}: {path}. Check the network, or "
                f"point the asset root to a local copy ({SETUP_GUIDE})."
            )


def make_isaaclab_env(
    env_id,
    worker_num,
    seed=None,
    observation_key=None,
    episode_length=None,
    device="cuda:0",
    jax_arrays=False,
    share_actor_obs=False,
    *,
    for_evaluation=False,
) -> IsaacLabVectorizedEnv:
    """Start Isaac Sim in this process and create the environment."""
    if worker_num < 2:
        raise ValueError("Isaac Lab environments are vectorized; use at least 2 workers")
    if episode_length is not None and episode_length < 1:
        raise ValueError("episode_length must be at least 1")
    if share_actor_obs and observation_key is not None:
        raise ValueError("share_actor_obs needs both observation groups; drop observation_key")
    if not re.fullmatch(r"cuda:\d+", device):
        raise ValueError(f"Isaac Lab needs a device like 'cuda:0', got {device!r}")
    _check_versions()
    _launch_app(device)

    # These modules load only inside the running application.
    import torch
    from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
    from isaaclab.utils.assets import check_file_path
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    # The training process starts first and leaves room for the evaluation process.
    _check_memory(torch, device, simulators=1 if for_evaluation else 2)
    cfg = parse_env_cfg(env_id, device=device, num_envs=worker_num)
    if not isinstance(cfg, ManagerBasedRLEnvCfg):
        raise ValueError(
            f"{env_id} is not a manager-based task; the adapter cannot observe the end of an "
            "episode in a direct workflow"
        )
    select_observation_groups(cfg.observations, observation_key)
    _check_assets(cfg.scene, check_file_path)
    cfg.seed = seed
    if episode_length is not None:
        # Isaac Lab rounds the length up to whole steps; half a step absorbs the float error.
        cfg.episode_length_s = (episode_length - 0.5) * cfg.sim.dt * cfg.decimation
    env = gym.make(env_id, cfg=cfg).unwrapped
    try:
        if type(env).step is not ManagerBasedRLEnv.step:
            raise ValueError(f"{env_id} replaces ManagerBasedRLEnv.step, which the adapter needs")
        vector = IsaacLabVectorizedEnv(
            env_id,
            env,
            torch,
            seed,
            observation_key,
            jax_arrays,
            share_actor_obs=share_actor_obs,
            randomize_episode_starts=not for_evaluation,
        )
        if jax_arrays:
            simulator = next(iter(vector.current_obs().values())).device
            if simulator != jax.devices()[0]:
                raise ValueError(
                    f"The simulator runs on {simulator} and the learner on {jax.devices()[0]}; "
                    "select one GPU for both with CUDA_VISIBLE_DEVICES and device='cuda:0'"
                )
        return vector
    except Exception:
        env.close()
        raise


class _MetricRows:
    """Metric logger that keeps its rows for another process."""

    def __init__(self):
        self.rows: list[tuple[str, Any, int | None]] = []

    def log_metric(self, key: str, value: Any, step: int | None = None) -> None:
        self.rows.append((key, value, step))


class _EvaluationServer:
    """The calls that the training process may make on the evaluation environment."""

    def __init__(self, env):
        self._env = env

    def reset(self, seed):
        return self._env.reset(seed=seed)[0]

    def step(self, action):
        self._env.step(action)
        successor, reward, terminated, truncated, _ = self._env.get_result()
        return successor, self._env.current_obs(), reward, terminated, truncated

    def metrics(self, steps, namespace):
        logger = _MetricRows()
        self._env.log_metrics(logger, steps, namespace=namespace)
        return logger.rows


def _serve_evaluation(connection, make_env, options) -> None:
    """Run the evaluation environment until the training process closes the connection."""
    # Ctrl-C reaches the whole process group; the training process decides when to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Only the simulator uses the GPU here.
    jax.config.update("jax_platforms", "cpu")
    env = None
    try:
        env = make_env(**options, for_evaluation=True)
        server = _EvaluationServer(env)
        connection.send((None, (env.get_info(), env.current_obs())))
        while True:
            method, arguments = connection.recv()
            connection.send((None, getattr(server, method)(*arguments)))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except Exception:
        connection.send((traceback.format_exc(), None))
    finally:
        if env is not None:
            env.close()


class IsaacLabEvaluationEnv(VectorizedEnv):
    """Evaluation environment in a process with its own simulator and random generators.

    Observations and actions cross the process boundary in host memory, one transfer per
    direction and step. Training steps do not pass through here.

    With ``env_info``, the metadata to expect, the process starts at the first use of the
    environment, so a run that never evaluates starts one simulator. Without it, the process
    starts at once.
    """

    env_info: EnvInfo

    def __init__(
        self,
        *,
        jax_arrays=False,
        make_env=make_isaaclab_env,
        env_info: EnvInfo | None = None,
        **options,
    ):
        self.jax_arrays = jax_arrays
        self._make_env = make_env
        self._options = options
        self._process: Any = None
        self._in_flight = False
        self._closed = False
        self._expected = env_info
        if env_info is None:
            self._start()
        else:
            self.env_info = env_info

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        self._connection, connection = context.Pipe()
        self._process = context.Process(
            target=_serve_evaluation,
            args=(connection, self._make_env, self._options),
            name="isaaclab-evaluation",
            daemon=True,
        )
        self._process.start()
        connection.close()
        try:
            env_info, observation = self._receive()
            expected = self._expected or env_info
            differing = {
                key: (expected[key], env_info[key])
                for key in ("env_id", "worker_num", "observation_space", "action_size")
                if expected[key] != env_info[key]
            }
            if differing:
                raise RuntimeError(
                    "The evaluation environment differs from the training environment "
                    f"(expected, actual): {differing}"
                )
        except BaseException:
            self.close()
            raise
        self.env_info = env_info
        self._obs: Observation = self._delivered(observation)

    def _ensure_started(self) -> None:
        if self._closed:
            raise RuntimeError("The evaluation environment is closed")
        if self._process is None:
            self._start()

    def _receive(self):
        try:
            error, reply = self._connection.recv()
        except (EOFError, ConnectionResetError) as exc:
            self._process.join(timeout=5)
            raise RuntimeError(
                f"The evaluation process died with exit code {self._process.exitcode}"
            ) from exc
        if error is not None:
            raise RuntimeError(f"The evaluation process failed:\n{error}")
        return reply

    def _request(self, method: str, *arguments):
        self._ensure_started()
        if self._in_flight:
            raise RuntimeError(f"{method}() called while a step is in flight")
        self._connection.send((method, arguments))
        return self._receive()

    def _delivered(self, arrays):
        return jax.device_put(arrays) if self.jax_arrays else arrays

    def get_info(self) -> EnvInfo:
        return self.env_info

    def current_obs(self) -> Observation:
        self._ensure_started()
        return self._obs

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        self._obs = self._delivered(self._request("reset", seed))
        return self._obs, {}

    def step(self, action: Any) -> None:
        self._ensure_started()
        if self._in_flight:
            raise RuntimeError("step() called before collecting the previous result")
        self._connection.send(("step", (np.asarray(jax.device_get(action)),)))
        self._in_flight = True

    def get_result(self) -> tuple[Observation, Any, Any, Any, dict[str, Any]]:
        if not self._in_flight:
            raise RuntimeError("get_result() called without a preceding step()")
        self._in_flight = False
        successor, self._obs, reward, terminated, truncated = self._delivered(self._receive())
        return successor, reward, terminated, truncated, {}

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        del active
        if flush and self._process is not None:
            for key, value, step in self._request("metrics", steps, namespace):
                logger.log_metric(key, value, step)

    def real_reset_mask(self, terminateds, truncateds, infos):
        del infos
        return terminateds | truncateds

    def autoreset_mask(self, terminateds, truncateds, infos):
        del truncateds, infos
        return np.zeros(terminateds.shape, dtype=bool)

    def close(self) -> None:
        self._closed = True
        if self._process is None:
            return
        # The process ends when its connection closes; the simulator needs time to shut down.
        self._connection.close()
        self._process.join(timeout=30)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
