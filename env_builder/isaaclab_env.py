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
import pickle
import platform
import re
import signal
import socket
import struct
import sys
import time
import traceback
import warnings
from collections.abc import Callable
from importlib import metadata
from importlib.util import find_spec
from multiprocessing.connection import wait
from typing import Any

import gymnasium as gym
import jax
import numpy as np

from env_builder.env_plugins import EnvModules, load_env_plugins
from env_builder.metrics import EnvMetrics
from env_builder.observations import _to_numpy
from env_builder.torch_env import TorchVectorizedEnv, check_jax_version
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

# Below this much free memory, starting a simulator warns. One G1 simulator with 1,024 environments
# takes 2.95 GiB (PhysX on CUDA, RTX 4080 SUPER). More environments or contacts take more.
_SIMULATOR_BYTES = 3 * 2**30

# Seconds. A first start compiles shaders and downloads assets.
_START_TIMEOUT = 900.0
_REPLY_TIMEOUT = 120.0

_app_device: str | None = None


class IsaacLabVectorizedEnv(TorchVectorizedEnv):
    """Step a ``ManagerBasedRLEnv`` that resets finished episodes inside ``step()``.

    Isaac Lab returns only the observation after that reset. When the consumer needs a
    terminal successor, the adapter observes the scene right before the reset. It always
    drops the root state caches at a reset, so the next episode's first
    observation does not contain the finished episode's motion.
    """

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
        capture_terminal_obs: bool = True,
        randomize_episode_starts=True,
    ):
        super().__init__(
            env,
            torch,
            observation_key=observation_key,
            jax_arrays=jax_arrays,
            share_actor_obs=share_actor_obs,
            capture_terminal_obs=capture_terminal_obs,
        )
        self._randomize_episode_starts = randomize_episode_starts
        self._action_bound = _ACTION_BOUNDS.get(env_id, 1.0)
        self._stepping = False
        self._terminal = None
        if capture_terminal_obs:
            reject_stateful_observations(env.observation_manager)
        self._isaaclab_reset_idx = env._reset_idx
        env._reset_idx = self._reset_idx
        # The configuration already seeded the simulator's generators.
        self.reset()
        self._describe(env_id, "isaaclab", seed, "global generators seeded by the configuration")

    def _reset_idx(self, env_ids) -> None:
        """Replace ``ManagerBasedRLEnv._reset_idx``, which ``step()`` calls for finished rows."""
        if self._stepping and self.capture_terminal_obs:
            # The reset may overwrite the selected buffers before step returns.
            terminal = self._selected(self.env.observation_manager.compute())
            self._terminal = {key: self._clone(value) for key, value in terminal.items()}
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
        return self._initial_observation(observation, {})

    def step(self, action: Any) -> None:
        actions = self._native_actions(action).clamp(-1.0, 1.0) * self._action_bound
        self._terminal = None
        self._stepping = True
        try:
            observation, reward, terminated, truncated, _ = self.env.step(actions)
        finally:
            self._stepping = False
        (self._obs, reward, terminated, truncated, _), terminal = self._transfer(
            self._selected(observation), reward, terminated, truncated, done_rows=self._terminal
        )
        self._terminal = None
        successor = self._obs if terminal is None else terminal
        self._pending = successor, reward, terminated, truncated, {}

    def close(self) -> None:
        if not self._closed:
            self.env._reset_idx = self._isaaclab_reset_idx
            self._terminal = self._pending = None
            self._obs = {}
        super().close()


def _is_plain_function(func) -> bool:
    # Isaac Lab's configurations name functions by callable strings. The manager has replaced every
    # class by an instance of it, so a string that is left names a function.
    return inspect.isfunction(func) or isinstance(func, str)


def reject_stateful_observations(manager) -> None:
    """Refuse observation terms that a second evaluation in one step would advance."""
    for group, terms in manager._group_obs_term_cfgs.items():
        for name, term in zip(manager.active_terms[group], terms, strict=True):
            functions = [term.func, *(modifier.func for modifier in term.modifiers or ())]
            if term.noise is not None:
                functions.append(term.noise.func)  # A noise model object may hold a drifting bias.
            if term.history_length or not all(map(_is_plain_function, functions)):
                raise ValueError(
                    f"Observation term {group}/{name} keeps state between steps (a history, or a "
                    "class-based term, modifier or noise model), so its terminal observation is not available"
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


def _check_installation(jax_arrays: bool) -> None:
    """Refuse what cannot work before Isaac Sim starts, which takes a while.

    It does not ask torch about CUDA: Isaac Lab imports torch only once Kit runs, because its
    fork handlers can crash Kit's start.
    """
    system = platform.system(), platform.machine()
    if system != ("Linux", "x86_64"):
        raise RuntimeError(
            f"The Isaac Lab adapter needs Linux on x86_64, not {' on '.join(system)}"
        )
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
    if jax_arrays:
        check_jax_version()
        if not any(map(find_spec, ("jax_cuda12_plugin", "jax_cuda13_plugin"))):
            raise ImportError(f"jax_arrays needs JAX with CUDA; see {SETUP_GUIDE}")


def _check_cuda(torch, device: str, jax_arrays: bool) -> None:
    """Refuse a missing GPU by name. Isaac Sim has started, so torch may be used."""
    count = torch.cuda.device_count()
    if int(device.removeprefix("cuda:")) >= count:
        raise RuntimeError(f"PyTorch sees {count} CUDA device(s), so {device} does not exist")
    if jax_arrays and jax.default_backend() != "gpu":
        raise RuntimeError(f"jax_arrays needs JAX on the GPU, not on {jax.default_backend()}")


def _exit_status() -> tuple[Callable[[], int], Callable[[], None]]:
    """Watch how the program ends.

    The first result returns the exit status from an ``atexit`` hook, the second ends the watch.
    Python tells such hooks nothing: ``SystemExit`` reaches neither ``sys.excepthook`` nor
    ``sys.last_exc``. The exception that leaves the outermost frame decides the status.
    """
    outermost = sys._getframe()
    while outermost.f_back is not None:
        outermost = outermost.f_back
    ending: list[BaseException] = []

    def unwound(code, offset, exception):
        if sys._getframe(1) is outermost:
            ending.append(exception)

    monitoring = sys.monitoring
    tool = next(
        (number for number in range(5, -1, -1) if monitoring.get_tool(number) is None), None
    )
    if tool is None:
        raise RuntimeError(
            "The Isaac Lab adapter needs one of the six sys.monitoring tool IDs to pass on the exit "
            "status, and debuggers, profilers or coverage tools use all of them"
        )
    monitoring.use_tool_id(tool, "isaaclab-exit-status")
    monitoring.register_callback(tool, monitoring.events.PY_UNWIND, unwound)
    monitoring.set_events(tool, monitoring.events.PY_UNWIND)

    def status() -> int:
        exception = ending[-1] if ending else None
        if exception is None:
            return 0
        if isinstance(exception, SystemExit):
            code = exception.code
            return 0 if code is None else code if isinstance(code, int) else 1
        return 128 + signal.SIGINT if isinstance(exception, KeyboardInterrupt) else 1

    def release() -> None:
        monitoring.set_events(tool, monitoring.events.NO_EVENTS)
        monitoring.register_callback(tool, monitoring.events.PY_UNWIND, None)
        monitoring.free_tool_id(tool)

    return status, release


def _launch_app(device: str) -> None:
    """Start this process's only Isaac Sim application, headless, unless it already runs."""
    global _app_device
    if _app_device is not None:
        if _app_device != device:
            raise RuntimeError(f"Isaac Sim already runs on {_app_device}, not on {device}")
        return
    from isaaclab.app import AppLauncher

    status, release = _exit_status()  # It can fail, so it comes before the start.
    # Kit parses the runner's arguments as its own, and Isaac installs signal handlers that end
    # the process before the runner can close its logger and environments.
    argv, stdout = sys.argv, sys.stdout
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGABRT, signal.SIGSEGV)
    handlers = [signal.getsignal(number) for number in signals]
    sys.argv = argv[:1]
    try:
        app = AppLauncher(headless=True, device=device).app
    except BaseException:
        release()
        raise
    finally:
        sys.argv, sys.stdout = argv, stdout
        for number, handler in zip(signals, handlers, strict=True):
            signal.signal(number, signal.SIG_DFL if handler is None else handler)
        faulthandler.enable()
    _app_device = device
    # close() ends the process itself, with the status it is given.
    atexit.register(lambda: app.close(exit_code=status()))


def _check_memory(torch, device: str) -> None:
    free, total = torch.cuda.mem_get_info(device)
    print(
        f"Isaac Lab on {device}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free for this "
        "simulator. The first evaluation of a run starts a second one."
    )
    if free < _SIMULATOR_BYTES:
        warnings.warn(
            f"Only {free / 2**30:.1f} GiB is free on {device}. Reduce worker or buffer_size, and set "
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
    capture_terminal_obs: bool = True,
    *,
    for_evaluation=False,
    env_module: EnvModules = None,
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
    _check_installation(jax_arrays)
    _launch_app(device)

    # These modules load only inside the running application.
    import torch
    from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
    from isaaclab.utils.assets import check_file_path
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    _check_cuda(torch, device, jax_arrays)
    _check_memory(torch, device)
    load_env_plugins("isaaclab", env_module)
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
            capture_terminal_obs=capture_terminal_obs,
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


_LENGTH = struct.Struct("!Q")


def _send_message(connection: socket.socket, message, timeout: float | None = None) -> None:
    """Send a pickled message behind its length. ``timeout`` bounds the whole message."""
    data = pickle.dumps(message, pickle.HIGHEST_PROTOCOL)
    connection.settimeout(timeout)
    connection.sendall(_LENGTH.pack(len(data)) + data)


def _receive_message(connection: socket.socket, timeout: float | None = None, sentinel=None):
    """Receive one message. ``timeout`` bounds the whole message, not each part of it.

    ``sentinel`` is that of the sending process. Its death ends the wait even if another process
    still holds its connection.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    sources = [connection] if sentinel is None else [connection, sentinel]

    def read(size: int) -> bytearray:
        data = bytearray(size)
        received = 0
        while received < size:
            ready = wait(
                sources, None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            if not ready:
                raise TimeoutError
            count = connection.recv_into(memoryview(data)[received:]) if connection in ready else 0
            if not count:
                raise EOFError
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError
            received += count
        return data

    return pickle.loads(read(*_LENGTH.unpack(read(_LENGTH.size))))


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
        # No timeouts here: the training process may take any time between two requests, and its
        # end closes the connection.
        _send_message(connection, (None, (env.get_info(), env.current_obs())))
        while True:
            method, arguments = _receive_message(connection)
            _send_message(connection, (None, getattr(server, method)(*arguments)))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except Exception:
        _send_message(connection, (traceback.format_exc(), None))
    finally:
        if env is not None:
            env.close()


class IsaacLabEvaluationEnv(VectorizedEnv):
    """Evaluation environment in a process with its own simulator and random generators.

    Results cross the process boundary in host memory. The core reads rewards and flags on the
    host and gives only the observation for the next action to the policy, so ``jax_arrays`` puts
    that observation on the device and the rest of a result stays in NumPy. An evaluation step
    thus costs this process one download (the actions) and one upload (the observation), and the
    simulator's process one upload and a download per result array. Training does not pass here.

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
        start_timeout: float = _START_TIMEOUT,
        reply_timeout: float = _REPLY_TIMEOUT,
        **options,
    ):
        self.jax_arrays = jax_arrays
        self._start_timeout, self._reply_timeout = start_timeout, reply_timeout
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
        self._connection, connection = socket.socketpair()
        self._process = context.Process(
            target=_serve_evaluation,
            args=(connection, self._make_env, self._options),
            name="isaaclab-evaluation",
            daemon=True,
        )
        try:
            with connection:
                self._process.start()
            env_info, observation = self._receive(self._start_timeout)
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
            self._obs: Observation = self._delivered(observation)
        except BaseException:
            self.close()
            raise
        self.env_info = env_info

    def _ensure_started(self) -> None:
        if self._closed:
            raise RuntimeError("The evaluation environment is closed")
        if self._process is None:
            self._start()

    def _receive(self, timeout: float):
        """The reply to the last request. Any failure ends the process."""
        try:
            error, reply = _receive_message(self._connection, timeout, self._process.sentinel)
        except (EOFError, OSError) as exc:
            raise self._lost(exc, f"did not answer within {timeout:g} s") from exc
        if error is not None:
            self.close()
            raise RuntimeError(f"The evaluation process failed:\n{error}")
        return reply

    def _send(self, method: str, *arguments) -> None:
        timeout = self._reply_timeout
        try:
            _send_message(self._connection, (method, arguments), timeout)
        except OSError as exc:
            raise self._lost(exc, f"did not take a request within {timeout:g} s") from exc

    def _lost(self, exc: Exception, hung: str) -> Exception:
        """End the process after a failed exchange and say whether it hung or died."""
        if isinstance(exc, TimeoutError):
            self._process.kill()  # It would not notice a closed connection.
            self.close()
            return TimeoutError(f"The evaluation process {hung}")
        self.close()
        return RuntimeError(f"The evaluation process died with exit code {self._process.exitcode}")

    def _request(self, method: str, *arguments):
        self._ensure_started()
        if self._in_flight:
            raise RuntimeError(f"{method}() called while a step is in flight")
        self._send(method, *arguments)
        return self._receive(self._reply_timeout)

    def _delivered(self, observation: Observation) -> Observation:
        return jax.device_put(observation) if self.jax_arrays else observation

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
        self._send("step", np.asarray(jax.device_get(action)))
        self._in_flight = True

    def get_result(self) -> tuple[Observation, Any, Any, Any, dict[str, Any]]:
        if not self._in_flight:
            raise RuntimeError("get_result() called without a preceding step()")
        self._in_flight = False
        reply = self._receive(self._reply_timeout)
        successor, observation, reward, terminated, truncated = reply
        self._obs = self._delivered(observation)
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
        if self._process.pid is None:  # It could not even start.
            return
        self._process.join(timeout=30)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
