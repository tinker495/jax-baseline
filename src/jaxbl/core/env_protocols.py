"""Core-facing environment compatibility contracts.

The concrete Gymnasium/EnvPool adapter lives in the repo-local ``env_builder``
package.  Algorithm-core utilities depend on the small contracts in this module
instead of concrete backend packages.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import (
    Any,
    Literal,
    NamedTuple,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    runtime_checkable,
)

import jax
import jax.numpy as jnp
import numpy as np

from jaxbl.core.runtime_adapters import MetricLogger

# Keys retain their role from the environment boundary through replay and model input:
# unified_* is shared, actor_* is policy-only, and critic_* is value-only.
Observation: TypeAlias = dict[str, Any]
ObservationSpace: TypeAlias = dict[str, list[int]]


class EnvironmentMetadata(TypedDict):
    """Resolved backend and initialization semantics supplied by the adapter."""

    backend: str
    backend_env_id: str
    seed: int | None
    seed_rule: str
    reward_clipping: str
    episodic_life: bool


class EnvInfo(TypedDict):
    """Environment metadata shared across adapter and core layers."""

    observation_space: ObservationSpace
    action_size: list[int]
    action_type: Literal["discrete", "continuous"]
    env_type: str
    env_id: str
    worker_num: int
    core_env_type: str
    runtime: EnvironmentMetadata
    autoreset_steps: NotRequired[bool]


def make_env_info(
    observation_space: ObservationSpace,
    action_size: list[int],
    action_type: Literal["discrete", "continuous"],
    *,
    env_id: str = "custom",
    env_type: str = "custom",
    worker_num: int = 1,
    core_env_type: Literal["SingleEnv", "VectorizedEnv"] | None = None,
    seed: int | None = None,
    backend: str = "custom",
    seed_rule: str = "adapter-defined",
    reward_clipping: str = "none",
    episodic_life: bool = False,
    autoreset_steps: bool | None = None,
) -> EnvInfo:
    """Build a validated :class:`EnvInfo` mapping with sensible adapter defaults."""
    resolved_core_type = (
        core_env_type
        if core_env_type is not None
        else ("VectorizedEnv" if worker_num > 1 else "SingleEnv")
    )
    info: EnvInfo = {
        "observation_space": observation_space,
        "action_size": list(action_size),
        "action_type": action_type,
        "env_type": env_type,
        "env_id": env_id,
        "worker_num": int(worker_num),
        "core_env_type": resolved_core_type,
        "runtime": {
            "backend": backend,
            "backend_env_id": env_id,
            "seed": seed,
            "seed_rule": seed_rule,
            "reward_clipping": reward_clipping,
            "episodic_life": episodic_life,
        },
    }
    if autoreset_steps is not None:
        info["autoreset_steps"] = autoreset_steps
    return info


@dataclass(frozen=True)
class PreparedEnvSpec:
    """Adapter-prepared train/eval environments plus typed metadata."""

    env: Any
    eval_env: Any
    env_info: EnvInfo


@runtime_checkable
class EnvAdapter(Protocol):
    """Adapter contract consumed by core algorithms to build train/eval envs."""

    def prepare_envs(self, *, num_workers: int = 1, seed: int | None = None) -> PreparedEnvSpec:
        """Build training and evaluation environments.

        Adapters may also accept the keyword ``capture_terminal_obs: bool = True``.
        By default, steps return the observation before reset for finished workers.
        Consumers that ignore terminal successors can pass False to allow the reset
        observation instead. Adapters without this keyword keep the default behavior.
        """
        ...


@runtime_checkable
class ActorEnvAdapter(Protocol):
    """Adapter contract consumed by the Sebulba families, which act but never evaluate."""

    def prepare_actor_env(
        self,
        *,
        num_workers: int = 1,
        seed: int | None = None,
        metric_suffixes: Sequence[str] | None = None,
    ) -> VectorizedEnv:
        """Build a vector environment, for a single worker too.

        ``metric_suffixes``, one per worker, adds each worker's environment metrics under its
        own name to the averages over all workers.
        """
        ...


@runtime_checkable
class SingleEnv(Protocol):
    """Single-environment surface consumed by core metadata helpers."""

    observation_space: Any
    action_space: Any

    def reset(self, *args: Any, **kwargs: Any) -> tuple[Observation, dict[str, Any]]:
        ...

    def step(self, action: Any) -> tuple[Observation, Any, Any, Any, dict[str, Any]]:
        ...

    def close(self) -> Any:
        ...


@runtime_checkable
class VectorizedEnv(Protocol):
    """Async-style vectorized environment surface consumed by the core.

    ``get_result()[0]`` is the successor for the completed transition, while
    ``current_obs()`` is the observation for the next action. They may differ
    when an adapter performs same-step autoreset.
    """

    env_info: EnvInfo | None = None

    def get_info(self) -> EnvInfo:
        ...

    def current_obs(self) -> Observation:
        """Return the observation corresponding to the next action."""
        ...

    def step(self, action: Any) -> None:
        ...

    def get_result(self) -> tuple[Observation, Any, Any, Any, Any]:
        """Return the completed transition, including its observation successor."""
        ...

    def close(self) -> None:
        ...


class CompiledStep(NamedTuple):
    """Device results of one vector step, in worker order.

    ``next_obs`` is the successor of the transition and the observation of the next action. After
    an episode end it is therefore the terminal observation, and the next step ignores its action
    and only resets that worker, which ``autoreset`` announces (``NEXT_STEP`` autoreset).
    """

    next_obs: Observation
    rewards: jax.Array
    terminateds: jax.Array
    truncateds: jax.Array
    autoreset: jax.Array
    # Optional override when a reset does not always restart frame stacking.
    stack_start: jax.Array | None = None


@runtime_checkable
class CompiledVectorizedEnv(VectorizedEnv, Protocol):
    """Vectorized environment that can also step inside a compiled rollout.

    Its state is a device pytree from ``begin_compiled_steps`` to ``end_compiled_steps``. The other
    methods work again after the latter, and continue from the last compiled step.
    """

    # Resets of all workers so far. As long as it stays the same, a new run continues the episodes
    # of the last one. Other vectorized environments may provide it too.
    reset_count: int

    def supports_compiled_steps(self, platform: str) -> bool:
        """Whether programs for this JAX platform can step the environment."""
        ...

    def begin_compiled_steps(self, device: jax.Device | None) -> tuple[Any, Observation]:
        """Return the state and the current observation on ``device``, without stepping."""
        ...

    def compiled_step(self, state: Any, actions: jax.Array) -> tuple[Any, CompiledStep]:
        """Advance every worker once; for use under ``jax.jit``."""
        ...

    def end_compiled_steps(self, state: Any, obs: Observation) -> None:
        """Take back the state and the observation that the last compiled step returned."""
        ...


@runtime_checkable
class VectorizedEvalEnv(VectorizedEnv, Protocol):
    """Vector environment that can start an independent evaluation measurement."""

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        ...


@runtime_checkable
class EvaluationContextEnv(Protocol):
    """Adapter-owned evaluation isolation, including restoration on failure.

    Shared train/eval environments must preserve their simulator, task, RNG,
    observation caches and any completed result waiting for collection.
    """

    def evaluation_context(self) -> AbstractContextManager[None]:
        ...


@runtime_checkable
class EnvironmentLogging(Protocol):
    """Environment-owned diagnostics, independent of algorithm observations/rewards.

    Call after each consumed transition, before reset or evaluation. ``active``
    selects evaluation workers; adapters exclude their own autoreset dummy rows.
    ``flush=False`` accumulates without logging or host synchronization. A flush
    without a new transition only emits pending aggregates. Adapters never retain
    the logger, and shared evaluation must isolate their diagnostic state too.
    """

    def log_metrics(
        self,
        logger: MetricLogger,
        steps: int | None,
        *,
        namespace: str = "rollout",
        active: Any = None,
        flush: bool = True,
    ) -> None:
        ...


def log_environment_metrics(
    env: Any,
    logger: MetricLogger | None,
    steps: int | None,
    *,
    namespace: str = "rollout",
    active: Any = None,
    flush: bool = True,
) -> None:
    """Dispatch optional diagnostics through the environment protocol."""
    if logger is not None and isinstance(env, EnvironmentLogging):
        env.log_metrics(logger, steps, namespace=namespace, active=active, flush=flush)


# Backward-compatible name exported by env_builder; no separate ABC needed.
Env = VectorizedEnv


def batch_observation(observation: Observation) -> Observation:
    """Add the leading model batch dimension to a single observation."""
    if not isinstance(observation, dict):
        raise TypeError("observation must be a dict")
    return {key: value[None, ...] for key, value in observation.items()}


def _done_mask(terminateds: Any, truncateds: Any) -> np.ndarray | jax.Array:
    if isinstance(terminateds, jax.Array):
        return jnp.logical_or(terminateds, truncateds)
    return np.logical_or(
        np.asarray(terminateds, dtype=bool),
        np.asarray(truncateds, dtype=bool),
    )


def vector_autoreset_mask(
    env: Any, terminateds: Any, truncateds: Any, infos: Any
) -> np.ndarray | jax.Array:
    autoreset_mask = getattr(env, "autoreset_mask", None)
    if callable(autoreset_mask):
        mask = autoreset_mask(terminateds, truncateds, infos)
        return mask.astype(bool) if isinstance(mask, jax.Array) else np.asarray(mask, dtype=bool)
    return _done_mask(terminateds, truncateds)


def reset_for_evaluation(env: Any) -> Any:
    """Reset an adapter for an independent evaluation run."""
    reset = getattr(env, "reset_for_evaluation", None)
    return reset() if callable(reset) else env.reset()
