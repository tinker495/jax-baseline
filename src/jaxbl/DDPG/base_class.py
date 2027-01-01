import math
import os
import statistics
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jaxbl.core.checkpoint import make_checkpoint_scaffold, snapshot_pytree
from jaxbl.core.checkpoint_state import CheckpointState
from jaxbl.core.checkpoint_store import (
    CheckpointStore,
    NoOpCheckpointStore,
    checkpoint_store_or_default,
)
from jaxbl.core.env_info import get_local_env_info
from jaxbl.core.env_protocols import EnvAdapter
from jaxbl.core.eval import evaluate_policy, record_and_test
from jaxbl.core.normalization import RewardNormalizer, RunningMeanStd
from jaxbl.core.replay_batching import (
    learner_batches,
    transition_spec,
    unpack_minibatch,
)
from jaxbl.core.replay_protocol import (
    DeviceReplayBuffer,
    LocalReplayNeed,
    PriorityNeed,
    ReplayBufferFactory,
    require_replay_factory,
    select_replay_device,
)
from jaxbl.core.rollout import ActionSelection, CheckpointTrainPulse, RolloutSpec
from jaxbl.core.rollout_stats import EpisodeTracker
from jaxbl.core.seeding import key_gen, set_global_seeds
from jaxbl.core.training_session import TrainingSession, off_policy_loop
from jaxbl.core.update_schedule import SCAN_UNROLL, steps_per_update_group
from jaxbl.DDPG.metrics import stochastic_actor_metrics
from jaxbl.DDPG.training import DPGTrainingLifecycle, DPGTrainReport, changed_leaves
from jaxbl.math.metrics import MetricTotals, reduce_metrics
from jaxbl.optim import (
    OptimizerFactory,
    optimizer_metrics,
    require_optimizer_factory,
    track_optimizer,
)


class UpdateFlags(NamedTuple):
    """Static switches of one compiled update, decided on the host from the update schedule.

    A device predicate (`lax.cond`) would make the GPU copy it to the host every update.
    """

    actor: bool
    reset: bool
    diagnostics: bool


def merge_actor_metrics(metrics, actor_metrics, actor_updated):
    """Per-update metrics and counts; actor metrics count only on actor-update steps.

    Explicit dtypes: the placeholders of a skipped actor update are weakly typed otherwise, and
    folding both kinds of reports would compile the fold for every combination.
    """
    counts = {name: jnp.asarray(1, dtype=jnp.int32) for name in metrics}
    counts.update(dict.fromkeys(actor_metrics, jnp.asarray(actor_updated, dtype=jnp.int32)))
    metrics = {**metrics, **actor_metrics}
    return {name: jnp.asarray(value, dtype=jnp.float32) for name, value in metrics.items()}, counts


@jax.jit(static_argnums=1)
def _uniform_actions(key, shape):
    key, sample_key = jax.random.split(key)
    return jax.random.uniform(sample_key, shape, minval=-1.0, maxval=1.0), key


def resolve_checkpoint_path(path: str | os.PathLike[str]) -> str:
    """Resolve a checkpoint directory, accepting either ``<dir>`` or ``<dir>/params``."""
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Checkpoint path must be a nonempty string")
    if (
        os.path.isdir(raw)
        and not os.path.isfile(os.path.join(raw, "tree.pkl"))
        and os.path.isfile(os.path.join(raw, "params", "tree.pkl"))
    ):
        return os.path.join(raw, "params")
    return raw


def validate_checkpoint_pytree(loaded, template, *, name: str, device):
    """Validate pytree structure and leaf shapes against ``template`` and move to ``device``."""
    if loaded is None:
        raise ValueError(f"Checkpoint bundle is missing {name} (got None)")
    loaded_entries, loaded_treedef = jax.tree_util.tree_flatten_with_path(loaded)
    template_entries, template_treedef = jax.tree_util.tree_flatten_with_path(template)
    if loaded_treedef != template_treedef:
        raise ValueError(
            f"Checkpoint {name} pytree structure mismatch: "
            f"loaded={loaded_treedef} vs expected={template_treedef}"
        )
    matched = []
    for (path, loaded_leaf), (_, template_leaf) in zip(
        loaded_entries, template_entries, strict=True
    ):
        loaded_shape = tuple(np.shape(loaded_leaf))
        expected_shape = tuple(np.shape(template_leaf))
        if loaded_shape != expected_shape:
            key_path = jax.tree_util.keystr(path)
            raise ValueError(
                f"Checkpoint {name}{key_path} shape mismatch: "
                f"loaded={loaded_shape} vs expected={expected_shape}"
            )
        expected_dtype = jnp.asarray(template_leaf).dtype
        matched.append(jax.device_put(loaded_leaf, device).astype(expected_dtype))
    return template_treedef.unflatten(matched)


class Deterministic_Policy_Gradient_Family:
    _ent_coef: str | float
    ent_coef_learning_rate: float | optax.Schedule
    target_entropy: float
    _run_name = "DPG_network"
    # One pure update: `(state, key, step, flags, **batch) -> (state, (priorities, metrics,
    # counts))`. `step` is the device 1-based update count and `flags` the static
    # `UpdateFlags`; `metrics` always holds `loss/qloss`, diagnostics only when
    # `flags.diagnostics`. Every update of a chunk must return the same output structure.
    _train_step: Callable[..., tuple]
    # Behavior actions `(state, obses, key, ...) -> (actions, key, ...)` and eval actions
    # `(state, obses) -> actions`.
    _get_actions: Callable[..., tuple]
    _get_eval_actions: Callable[..., jax.Array]

    # Actor updates on 1-based update steps where (step - offset) % period == 0.
    _actor_schedule = (1, 0)

    def __init__(
        self,
        env_builder: EnvAdapter,
        model_builder_maker,
        num_workers=1,
        eval_eps=20,
        gamma=0.995,
        learning_rate=5e-5,
        buffer_size=50000,
        train_freq=1,
        gradient_steps=1,
        max_updates_per_chunk=32,
        batch_size=32,
        n_step=1,
        learning_starts=1000,
        target_network_update_tau=5e-4,
        prioritized_replay=False,
        prioritized_replay_alpha=0.6,
        prioritized_replay_beta0=0.4,
        prioritized_replay_eps=1e-3,
        scaled_by_reset=False,
        obs_rms_norm: bool = False,
        log_interval=200,
        log_dir=None,
        _init_setup_model=True,
        policy_kwargs=None,
        seed=None,
        optimizer_factory: OptimizerFactory | None = None,
        replay_factory: ReplayBufferFactory | None = None,
        # Checkpointing options (opt-in by default for base class)
        use_checkpointing=True,
        checkpoint_start_fraction=0.15,
        max_eps_before_checkpointing=10,
        initial_checkpoint_window=1,
        ckpt_baseline_mode="quantile",
        ckpt_baseline_q=None,
        checkpoint_store: CheckpointStore | None = None,
        reward_normalization=False,
        memory_backend: Literal["auto", "cpu", "gpu"] = "auto",
        offline_data: str | None = None,
        offline_ratio: float = 0.5,
        actor_warmup_updates: int = 0,
        init_params: str | os.PathLike[str] | None = None,
        init_actor_params: str | os.PathLike[str] | None = None,
    ):
        if memory_backend not in ("auto", "cpu", "gpu"):
            raise ValueError("memory_backend must be 'auto', 'cpu', or 'gpu'")
        if isinstance(actor_warmup_updates, bool) or not isinstance(actor_warmup_updates, int):
            raise ValueError("actor_warmup_updates must be a nonnegative integer")
        if actor_warmup_updates < 0:
            raise ValueError("actor_warmup_updates must be a nonnegative integer")
        if init_params is not None and init_actor_params is not None:
            raise ValueError("init_params and init_actor_params are mutually exclusive")
        if init_params is not None:
            init_params = os.fspath(init_params)
            if not isinstance(init_params, str) or not init_params.strip():
                raise ValueError("init_params must be a nonempty path string")
        if init_actor_params is not None:
            init_actor_params = os.fspath(init_actor_params)
            if not isinstance(init_actor_params, str) or not init_actor_params.strip():
                raise ValueError("init_actor_params must be a nonempty path string")
        self.checkpoint_store = checkpoint_store_or_default(checkpoint_store)
        if (init_params is not None or init_actor_params is not None) and isinstance(
            self.checkpoint_store, NoOpCheckpointStore
        ):
            raise FileNotFoundError("No checkpoint store was supplied")
        self.env_builder = env_builder
        self.model_builder_maker = model_builder_maker
        self.num_workers = num_workers
        self.eval_eps = eval_eps
        self.log_interval = log_interval
        self.policy_kwargs = policy_kwargs
        self.seed = 42 if seed is None else seed
        set_global_seeds(self.seed)
        self.key_seq = key_gen(self.seed)

        self.train_steps_count = 0
        self.learning_starts = learning_starts
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.max_updates_per_chunk = max_updates_per_chunk
        self.prioritized_replay = prioritized_replay
        self.prioritized_replay_eps = prioritized_replay_eps
        self.batch_size = batch_size
        self.offline_data = offline_data
        self.offline_ratio = offline_ratio
        self.actor_warmup_updates = actor_warmup_updates
        self.init_params = init_params
        self.init_actor_params = init_actor_params
        self._warm_started = False
        self.target_network_update_tau = target_network_update_tau
        self.prioritized_replay_alpha = prioritized_replay_alpha
        self.prioritized_replay_beta0 = prioritized_replay_beta0
        self.buffer_size = buffer_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self._gamma = self.gamma**n_step  # n_step gamma
        self.log_dir = log_dir
        self.n_step_method = n_step > 1
        self.n_step = n_step
        self.scaled_by_reset = scaled_by_reset
        self.reset_freq = 500000
        self.obs_rms_norm = obs_rms_norm
        self.optimizer_factory = require_optimizer_factory(optimizer_factory)
        self.optimizer = optax.with_extra_args_support(self._make_optimizer(self.learning_rate))
        self.replay_factory = replay_factory
        self.reward_normalization = bool(reward_normalization)

        self.get_env_setup()
        self._initial_reset = None
        self.memory_backend: Literal["cpu", "gpu"] = "cpu"
        self.memory_device = None
        if memory_backend != "cpu":
            if self.env_type == "SingleEnv":
                self._initial_reset = self.env.reset()
                initial_obs = self._initial_reset[0]
            else:
                initial_obs = self.env.current_obs()
            self.memory_device = select_replay_device(initial_obs, required=memory_backend == "gpu")
            if self.memory_device is not None:
                self.memory_backend = "gpu"
        print("memory backend : ", self.memory_backend)
        with jax.default_device(self.memory_device):
            self.reward_normalizer = (
                self._make_reward_normalizer() if self.reward_normalization else None
            )
        self.get_memory_setup()

        # Control model initialization timing across children
        self._init_setup_model = _init_setup_model
        if self._init_setup_model:
            with jax.default_device(self.memory_device):
                self.setup_model()
        # Drawn after setup_model so model init keeps its key. Action/update PRNG keys and the
        # update counter stay on device and are carried through the compiled calls.
        with jax.default_device(self.memory_device):
            self._action_key = next(self.key_seq)
            self._train_key = next(self.key_seq)
            self._update_count = jnp.zeros((), dtype=jnp.int32)
        if self._init_setup_model:
            # Updates return arrays committed to the replay's device. Starting committed keeps
            # the first update from changing the signature of every compiled call.
            (
                self._train_state,
                self._action_key,
                self._train_key,
                self._update_count,
            ) = jax.device_put(
                (self._train_state, self._action_key, self._train_key, self._update_count),
                self.memory_device,
            )
        self._compiled_actions = jax.jit(self._get_actions)
        self._compiled_eval_actions = jax.jit(self._get_eval_actions)
        self._compiled_sample_update = jax.jit(self._update_from_sample, static_argnums=4)
        # A host rollout queues this many reward rows between two regular pulses.
        self._reward_rows = steps_per_update_group(self.worker_size, self.train_freq)

        self.eval_snapshot = None
        if self.obs_rms_norm:
            with jax.default_device(self.memory_device):
                self.obs_rms = RunningMeanStd(shapes=self.observation_space)
            self.action_obs_rms = None
            self.checkpoint_obs_rms = None
        if self.offline_data is not None and self.offline_ratio > 0:
            with jax.default_device(self.memory_device):
                self.replay_buffer.seed_normalizers(
                    self.reward_normalizer, self.obs_rms if self.obs_rms_norm else None
                )

        # Generic checkpointing scaffolding (used by algorithms that opt-in)
        self.use_checkpointing = use_checkpointing
        self.checkpoint_start_fraction = float(checkpoint_start_fraction)
        self.max_eps_before_checkpointing = int(max_eps_before_checkpointing)
        self.initial_checkpoint_window = int(initial_checkpoint_window)

        self.rollout_tracker = None
        self._ckpt_update_residual = 0
        self._ckpt_baseline_mode = ckpt_baseline_mode
        self._ckpt_baseline_q = ckpt_baseline_q
        self.ckpt = self._make_checkpoint_controller()
        self.baseline_mode = self.ckpt.baseline_mode
        self.baseline_q = self.ckpt.baseline_q

        # Logging throttle based on last log step
        self._last_log_step = 0
        self.training_lifecycle = DPGTrainingLifecycle(self)

        if self._init_setup_model and (
            self.init_params is not None or self.init_actor_params is not None
        ):
            try:
                if self.init_params is not None:
                    self._apply_init_params(self.init_params)
                else:
                    self.load_actor_params(self.init_actor_params)
            except BaseException:
                self._close_envs_quietly()
                raise

    def _make_checkpoint_controller(self):
        return make_checkpoint_scaffold(
            use_checkpointing=self.use_checkpointing,
            checkpoint_start_fraction=self.checkpoint_start_fraction,
            max_eps_before_checkpointing=self.max_eps_before_checkpointing,
            initial_checkpoint_window=self.initial_checkpoint_window,
            ckpt_baseline_mode=self._ckpt_baseline_mode,
            ckpt_baseline_q=self._ckpt_baseline_q,
            snapshot=self._checkpoint_update_snapshot,
        )

    def _close_envs_quietly(self):
        seen = set()
        for name in ("env", "eval_env"):
            env = getattr(self, name, None)
            if env is None or id(env) in seen:
                continue
            seen.add(id(env))
            close = getattr(env, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _restore_raw_checkpoint(self, path):
        resolved = resolve_checkpoint_path(path)
        try:
            return self.checkpoint_store.restore(resolved)
        except FileNotFoundError as exc:
            if isinstance(self.checkpoint_store, NoOpCheckpointStore):
                raise
            raise FileNotFoundError(
                f"Checkpoint not found at {os.fspath(path)!r} "
                "(expected tree.pkl and arrays.npy in directory or its 'params/' subdirectory)"
            ) from exc

    def save_params(self, path):
        self.checkpoint_store.save(path, self._build_checkpoint_state())

    def load_params(self, path):
        """Warm-start saved model, schedule, and normalization state.

        Optimizer, PRNG, replay, and environment state start fresh; this method
        does not reproduce an interrupted execution exactly.
        """
        self._restore_checkpoint_state(self._restore_raw_checkpoint(path))

    def _apply_init_params(self, path):
        """Warm-start all model/normalizer weights for a fresh fine-tuning run."""
        state = self._restore_raw_checkpoint(path)
        if not isinstance(state, CheckpointState):
            raise ValueError(
                f"Expected CheckpointState from {os.fspath(path)!r}, got {type(state).__name__}"
            )
        if getattr(state.params, "critic_params", "MISSING") is None:
            raise ValueError(
                "Checkpoint has critic_params=None (actor-only checkpoint); "
                "use init_actor_params instead of init_params"
            )
        validated_params = validate_checkpoint_pytree(
            state.params,
            self.checkpoint_params(),
            name="checkpoint params",
            device=self.memory_device,
        )
        self._restore_checkpoint_state(replace(state, params=validated_params))
        self.train_steps_count = 0
        self._update_count = jax.device_put(jnp.zeros((), dtype=jnp.int32), self.memory_device)
        self._ckpt_update_residual = 0
        self.eval_snapshot = None
        self.ckpt = self._make_checkpoint_controller()
        self._warm_started = True

    def load_actor_params(self, path):
        """Warm-start only actor parameters (and obs_rms if enabled) from a checkpoint.

        Accepts both full checkpoints and actor-only checkpoints (e.g. DAgger exports with
        ``critic_params=None``). Critics, target critics, entropy temperature, optimizer
        states, and reward normalizer stay freshly initialized.
        """
        state = self._restore_raw_checkpoint(path)
        bundle = state.params if isinstance(state, CheckpointState) else state
        self.load_actor_checkpoint_params(bundle)
        self._train_state = jax.device_put(self._train_state, self.memory_device)
        if (
            self.obs_rms_norm
            and isinstance(state, CheckpointState)
            and state.obs_rms_state is not None
        ):
            self._restore_actor_obs_rms(state.obs_rms_state)
        self._warm_started = True

    def _restore_actor_obs_rms(self, obs_rms_state: dict):
        means = obs_rms_state.get("means", obs_rms_state.get("mean"))
        vars_ = obs_rms_state.get("vars", obs_rms_state.get("var"))
        if not isinstance(means, dict) or not isinstance(vars_, dict):
            raise ValueError("Checkpoint obs_rms_state must provide dict 'means' and 'vars'")
        if means.keys() != vars_.keys():
            raise ValueError("Checkpoint obs_rms_state means and vars must have matching keys")
        expected_keys = set(self.obs_rms.means.keys())
        loaded_keys = set(means.keys())
        matched_keys = expected_keys & loaded_keys
        if not matched_keys:
            raise ValueError(
                f"Checkpoint obs_rms_state keys {sorted(loaded_keys)} do not overlap with "
                f"observation keys {sorted(expected_keys)}"
            )
        new_means = dict(self.obs_rms.means)
        new_vars = dict(self.obs_rms.vars)
        for key in matched_keys:
            expected_shape = tuple(self.obs_rms.means[key].shape)
            mean_arr = np.asarray(means[key], dtype=np.float32)
            var_arr = np.asarray(vars_[key], dtype=np.float32)
            if mean_arr.shape != expected_shape or var_arr.shape != expected_shape:
                raise ValueError(
                    f"Checkpoint obs_rms_state[{key!r}] shape mismatch: "
                    f"loaded mean={mean_arr.shape}, var={var_arr.shape} vs expected={expected_shape}"
                )
            new_means[key] = jax.device_put(mean_arr, self.memory_device)
            new_vars[key] = jax.device_put(var_arr, self.memory_device)
        count = jax.device_put(
            np.asarray(obs_rms_state["count"], dtype=np.float32), self.memory_device
        )
        self.obs_rms = RunningMeanStd._of(new_means, new_vars, count)
        self.action_obs_rms = None
        self.checkpoint_obs_rms = None

    def _make_optimizer(self, learning_rate):
        return self.optimizer_factory(learning_rate)

    # -------------------------------
    # Checkpoint contract (per-algorithm bundle = the real seam)
    # -------------------------------
    def checkpoint_params(self):
        """Return this algorithm's typed checkpoint param bundle (a flax.struct).

        Each concrete algorithm owns the bundle type and the fields it carries;
        the base composes the family-wide spine around it without naming them.
        """
        raise NotImplementedError

    def load_checkpoint_params(self, bundle):
        """Restore this algorithm's network params from its bundle."""
        raise NotImplementedError

    def load_actor_checkpoint_params(self, bundle):
        """Restore only this algorithm's actor params from a checkpoint bundle.

        Subclasses with target actors, actor encoders, or nested optimizer param
        pytrees override this hook to keep those aligned.
        """
        if not hasattr(bundle, "policy_params"):
            raise ValueError(
                f"Checkpoint bundle of type {type(bundle).__name__} has no 'policy_params' attribute"
            )
        self.policy_params = validate_checkpoint_pytree(
            bundle.policy_params,
            self.policy_params,
            name="policy_params",
            device=self.memory_device,
        )
        self.opt_policy_state = jax.device_put(
            self.optimizer.init(self.policy_params), self.memory_device
        )

    def _build_checkpoint_state(self) -> CheckpointState:
        return CheckpointState(
            params=self.checkpoint_params(),
            train_steps_count=np.asarray(self.train_steps_count, dtype=np.int64),
            ckpt_residual=np.asarray(self._ckpt_update_residual, dtype=np.float32),
            controller_state=self.ckpt.to_state(),
            eval_snapshot=self.eval_snapshot,
            obs_rms_state=self.obs_rms.to_state() if self.obs_rms_norm else None,
            action_obs_rms_state=(
                self.action_obs_rms.to_state()
                if (self.obs_rms_norm and self.action_obs_rms is not None)
                else None
            ),
            checkpoint_obs_rms_state=(
                self.checkpoint_obs_rms.to_state()
                if (self.obs_rms_norm and self.checkpoint_obs_rms is not None)
                else None
            ),
            reward_rms_state=(
                self.reward_normalizer.to_state() if self.reward_normalizer is not None else None
            ),
        )

    def _restore_checkpoint_state(self, state: CheckpointState):
        self.load_checkpoint_params(jax.device_put(state.params, self.memory_device))
        # Fresh optimizer states are not committed to a device yet; see __init__.
        self._train_state = jax.device_put(self._train_state, self.memory_device)
        self.train_steps_count = int(np.asarray(state.train_steps_count).item())
        self._update_count = jax.device_put(np.int32(self.train_steps_count), self.memory_device)
        self._ckpt_update_residual = float(np.asarray(state.ckpt_residual).item())
        self.ckpt.from_state(state.controller_state)
        self.eval_snapshot = jax.device_put(state.eval_snapshot, self.memory_device)

        with jax.default_device(self.memory_device):
            if self.obs_rms_norm:
                if state.obs_rms_state is not None:
                    self.obs_rms = RunningMeanStd.from_state(state.obs_rms_state)
                self.action_obs_rms = (
                    RunningMeanStd.from_state(state.action_obs_rms_state)
                    if state.action_obs_rms_state is not None
                    else None
                )
                self.checkpoint_obs_rms = (
                    RunningMeanStd.from_state(state.checkpoint_obs_rms_state)
                    if state.checkpoint_obs_rms_state is not None
                    else None
                )

            if self.reward_normalizer is not None:
                self.reward_normalizer.reset()
                if state.reward_rms_state is not None:
                    self.reward_normalizer.restore(state.reward_rms_state)

    def get_env_setup(self):
        # Use common helper to standardize environment info
        (
            self.env,
            self.eval_env,
            self.observation_space,
            self.action_size,
            self.worker_size,
            self.env_type,
        ) = get_local_env_info(self.env_builder, self.num_workers, seed=self.seed)
        self.autoreset_steps = True
        if self.env_type == "VectorizedEnv":
            env_info = self.env.get_info()
            if "autoreset_steps" in env_info:
                self.autoreset_steps = env_info["autoreset_steps"]
        if not isinstance(self.autoreset_steps, bool):
            raise TypeError("Environment autoreset_steps must be a bool")
        print("observation size : ", self.observation_space)
        print("action size : ", self.action_size)
        print("worker_size : ", self.worker_size)
        print("-------------------------------------------------")

    def _make_reward_normalizer(self):
        return RewardNormalizer(self.worker_size, self.gamma)

    def get_memory_setup(self):
        replay_factory = require_replay_factory(self.replay_factory, "ReplayBufferFactory")
        priority = (
            PriorityNeed(alpha=self.prioritized_replay_alpha, eps=self.prioritized_replay_eps)
            if self.prioritized_replay
            else None
        )
        self.replay_buffer = replay_factory(
            LocalReplayNeed(
                buffer_size=self.buffer_size,
                offline_data=self.offline_data,
                offline_ratio=self.offline_ratio if self.offline_data is not None else 0.0,
                batch_size=self.batch_size,
                observation_space=self.observation_space,
                action_shape_or_n=self.action_size,
                worker_size=self.worker_size,
                n_step=self.n_step if self.n_step_method else 1,
                gamma=self.gamma,
                priority=priority,
                memory_backend=self.memory_backend,
                device=self.memory_device,
                seed=self.seed,
            )
        )
        self._series_spec = transition_spec(self.replay_buffer)

    def setup_model(self):
        pass

    def _setup_entropy_coef(self):
        """Initialize log_ent_coef and auto_entropy from self._ent_coef.

        Shared by the SAC-style stochastic actors (SAC, TQC, CrossQ). An
        "auto" coef enables automatic temperature tuning; an "auto_<x>" suffix
        seeds the initial value, and a numeric coef pins a fixed temperature.
        """
        if isinstance(self._ent_coef, str) and self._ent_coef.startswith("auto"):
            init_value = math.log(1e-1)
            if "_" in self._ent_coef:
                initial_alpha = float(self._ent_coef.split("_")[1])
                assert initial_alpha > 0.0, "The initial value of ent_coef must be greater than 0"
                init_value = math.log(initial_alpha)
            self.auto_entropy = True
        else:
            try:
                init_value = jnp.log(float(self._ent_coef))
            except ValueError as err:
                raise ValueError(f"Invalid value for ent_coef: {self._ent_coef}") from err
            self.auto_entropy = False
        # Updates return a strongly typed scalar. A weakly typed start (a Python float) would
        # compile every update program a second time.
        self.log_ent_coef = jnp.asarray(init_value, dtype=jnp.float32)

        self.ent_coef_optimizer = track_optimizer(
            optax.adam(self.ent_coef_learning_rate), self.ent_coef_learning_rate
        )
        self.opt_ent_coef_state = self.ent_coef_optimizer.init(self.log_ent_coef)

    def _train_ent_coef(self, log_coef, opt_state, log_prob, diagnostics):
        def loss(log_ent_coef):
            entropy = -jax.lax.stop_gradient(log_prob)
            return jnp.mean(jnp.exp(log_ent_coef) * (entropy - self.target_entropy))

        ent_coef_loss, grad = jax.value_and_grad(loss)(log_coef)
        updates, opt_state = self.ent_coef_optimizer.update(
            grad, opt_state, log_coef, diagnostics=diagnostics
        )
        metrics = (
            {"loss/ent_coef_loss": ent_coef_loss, **optimizer_metrics(opt_state, "ent_coef")}
            if diagnostics
            else {}
        )
        return optax.apply_updates(log_coef, updates), opt_state, metrics

    def _skipped_actor_metrics(self, ent_coef, opt_policy_state, opt_ent_coef_state):
        """Zero placeholders (count 0) so skipped actor steps keep the metric structure."""
        names = (
            "loss/actor_loss",
            *stochastic_actor_metrics(
                jnp.zeros(1), jnp.zeros(1), 0.0, ent_coef, self.target_entropy
            ),
            *optimizer_metrics(opt_policy_state, "actor"),
        )
        if self.auto_entropy:
            names += ("loss/ent_coef_loss", *optimizer_metrics(opt_ent_coef_state, "ent_coef"))
        return dict.fromkeys(names, jnp.asarray(0.0))

    def train_step(self, steps, gradient_steps, logger_run=None, log_interval=None):
        return self.training_lifecycle.train(steps, gradient_steps, logger_run, log_interval)

    def prepare_run(self, total_timesteps):
        self.ckpt.schedule(total_timesteps)

    def run_training_loop(self, ctx):
        off_policy_loop(self, ctx)

    @property
    def _train_state(self):
        """Tuple of learner state threaded through `_train_step`; subclasses define both parts."""
        raise NotImplementedError

    @_train_state.setter
    def _train_state(self, value):
        raise NotImplementedError

    @property
    def _schedule_period(self):
        """Updates after which the static flags repeat, apart from resets."""
        return self._actor_schedule[0]

    @property
    def _reset_period(self):
        """Shrink-and-perturb period, or ``None`` without resets."""
        return self.reset_freq if self.scaled_by_reset else None

    def _update_flags(self, step, diagnostics):
        period, offset = self._actor_schedule
        return UpdateFlags(
            actor=step > self.actor_warmup_updates and (step - offset) % period == 0,
            reset=self._reset_period is not None and step % self._reset_period == 0,
            diagnostics=diagnostics,
        )

    def _update_plan(self, flags):
        """Run-length encode a chunk's per-update flags into `(pattern, repeats)` segments.

        Patterns are one actor period long, so a chunk becomes a scan over the phase-rotated
        pattern plus a tail of `len(flags) % period` updates; a reset is its own segment.
        """
        period, _ = self._actor_schedule
        plan = []
        for start in range(0, len(flags), period):
            pattern = tuple(flags[start : start + period])
            if plan and plan[-1][0] == pattern:
                plan[-1] = (pattern, plan[-1][1] + 1)
            else:
                plan.append((pattern, 1))
        return tuple(plan)

    def _counted_update(self, carry, batch, flags):
        state, key, count = carry
        key, update_key = jax.random.split(key)
        count = count + 1
        state, outputs = self._train_step(state, update_key, count, flags, **batch)
        return (state, key, count), outputs

    def _update_group(self, carry, batches, pattern, update):
        outputs = []
        for index, flags in enumerate(pattern):
            carry, output = update(
                carry, jax.tree.map(lambda value, index=index: value[index], batches), flags
            )
            outputs.append(output)
        return carry, jax.tree.map(lambda *values: jnp.stack(values), *outputs)

    def _planned_updates(self, carry, batches, plan, update):
        """Run a chunk in update order: each segment scans `repeats` groups of its pattern.

        An update that draws its own minibatch takes no `batches`.
        """
        outputs = []
        start = 0
        for pattern, repeats in plan:
            size = len(pattern) * repeats
            segment = jax.tree.map(
                lambda value, start=start, size=size: value[start : start + size], batches
            )
            group = partial(self._update_group, pattern=pattern, update=update)
            if repeats == 1:
                # No loop: it would hide which leaves the updates pass through.
                carry, output = group(carry, segment)
            else:
                carry, output = jax.lax.scan(
                    group,
                    carry,
                    jax.tree.map(
                        lambda value, groups=(repeats, len(pattern)): value.reshape(
                            *groups, *value.shape[1:]
                        ),
                        segment,
                    ),
                    length=repeats,
                    unroll=min(repeats, max(1, SCAN_UNROLL // len(pattern))),
                )
                output = jax.tree.map(
                    lambda value, size=size: value.reshape(size, *value.shape[2:]), output
                )
            outputs.append(output)
            start += size
        priorities, metrics, metric_counts = jax.tree.map(
            lambda *values: jnp.concatenate(values), *outputs
        )
        if priorities is not None:
            priorities = priorities.reshape(-1)
        return carry, (priorities, *reduce_metrics(metrics, metric_counts))

    @property
    def _learner(self):
        """Device state that every compiled update takes: training state, PRNG key, update count."""
        return self._train_state, self._train_key, self._update_count

    def _adopt_updates(self, changes, updates):
        """Take over what the last ``updates`` updates changed; other leaves keep their arrays."""
        self._train_state, self._train_key, self._update_count = jax.tree.map(
            lambda old, new: old if new is None else new, self._learner, changes
        )

    def _obs_stats(self):
        return self._policy_update_obs_rms().stats if self.obs_rms_norm else None

    def _update_from_sample(self, learner, reward_state, inputs, obs_stats, plan):
        batches, pending_rewards = inputs
        reward_stats = None
        if self.reward_normalizer is not None:
            reward_state = self.reward_normalizer.fold(reward_state, pending_rewards)
            reward_stats = self.reward_normalizer.stats_of(reward_state)
        batches = learner_batches(
            batches,
            agent=self,
            chunk_size=len(batches["rewards"]),
            reward_stats=reward_stats,
        )

        def update(carry, batch, flags):
            batch = unpack_minibatch(
                batch,
                obs_apply=None if obs_stats is None else self.obs_rms.apply,
                obs_stats=obs_stats,
            )
            return self._counted_update(carry, batch, flags)

        old_leaves = jax.tree.leaves(learner)
        learner, outputs = self._planned_updates(learner, batches, plan, update)
        return changed_leaves(learner, old_leaves), reward_state, outputs

    def _train_chunk(self, batches, plan):
        """Train on host ``(chunk, batch, ...)`` arrays with one upload and one compiled call."""
        normalizer = self.reward_normalizer
        inputs = (
            batches,
            None if normalizer is None else normalizer.take_pending(self._reward_rows),
        )
        changes, reward_state, (priorities, metrics, counts) = self._compiled_sample_update(
            self._learner,
            None if normalizer is None else normalizer.rollout_state,
            jax.device_put(inputs),
            self._obs_stats(),
            plan,
        )
        self._adopt_updates(changes, len(batches["rewards"]))
        if normalizer is not None:
            normalizer.rollout_state = reward_state
        return DPGTrainReport(metrics, counts, priorities)

    def _aggregate_train_reports(self, reports):
        if len(reports) == 1:
            return reports[-1]
        # Counts are device arrays, so folding the reports needs no transfer.
        totals = MetricTotals()
        for report in reports:
            totals.add(report.metrics, report.metric_counts)
        return DPGTrainReport(*totals.means())

    def get_behavior_state(self):
        """Get state dict to use for behavior (training-time actions).

        The DPG family acts from a deterministic/stochastic policy network only;
        the encoder slot is unused here and TD7 overrides to fill it.
        """
        return {
            "encoder": None,
            "policy": self.policy_params,
        }

    def get_eval_state(self):
        """Get state dict to use for evaluation (eval-time actions)."""
        return self.get_behavior_state()

    def actions(self, obs, steps, eval=False):
        # Actions stay on device only for envs that return device observations; a host env
        # gets them through one explicit download.
        device_env = isinstance(next(iter(obs.values())), jax.Array)
        obs = self._normalize_action_observation(obs, eval, steps)
        if not eval and not self._warm_started and steps <= self.learning_starts:
            actions = self._random_warmup_actions()
        else:
            state = self._select_action_state(eval, steps)
            obs = jax.device_put(obs, self.memory_device)
            actions = self._policy_action_from_state(state, obs, eval, steps)
        return actions if device_env else jax.device_get(actions)

    def _random_warmup_actions(self):
        shape = (self.worker_size, self.action_size[0])
        if self.memory_backend == "cpu":
            return np.random.uniform(-1.0, 1.0, size=shape)
        actions, self._action_key = _uniform_actions(self._action_key, shape)
        return actions

    def _select_action_state(self, eval, steps):
        if eval and self.use_checkpointing and self.ckpt.enabled and self.eval_snapshot is not None:
            return self.eval_snapshot
        return self.get_behavior_state()

    def _policy_action_from_state(self, state, obs, eval, steps):
        """Final env action: inference, exploration noise and clipping in one compiled call."""
        if eval:
            return self._compiled_eval_actions(state, obs)
        actions, self._action_key = self._compiled_actions(state, obs, self._action_key)
        return actions

    def description(self, eval_result=None):
        description = ""
        if eval_result is not None:
            for k, v in eval_result.items():
                description += f"{k} : {v:8.2f}, "

        losses = [float(x) for x in jax.device_get(tuple(self.lossque))]
        description += f"loss : {statistics.fmean(losses):.3f}"
        if self.use_checkpointing and (self.ckpt.last_update_step is not None):
            description += f", ckpt_upd_step : {int(self.ckpt.last_update_step)}"
        description += self._rollout_pbar_suffix()
        return description

    def _rollout_pbar_suffix(self):
        """Pbar fragment with the rollout window-mean reward (empty until the
        first training episode completes)."""
        if self.rollout_tracker is None:
            return ""
        fragment = self.rollout_tracker.describe()
        return f", {fragment}" if fragment else ""

    def run_name_update(self, run_name):
        if self.obs_rms_norm:
            run_name = "ObsRMS_" + run_name
        if self.n_step_method:
            run_name = f"{self.n_step}Step_" + run_name
        if self.prioritized_replay:
            run_name = run_name + "+PER"
        return run_name

    def _normalize_action_observation(self, obs, eval, steps):
        if not self.obs_rms_norm:
            return obs
        rms = (
            self.checkpoint_obs_rms
            if (
                eval
                and self.use_checkpointing
                and self.ckpt.enabled
                and self.checkpoint_obs_rms is not None
            )
            else self._policy_update_obs_rms()
        )
        if eval or steps == math.inf:
            return rms.normalize(obs)
        # Update and normalize in one compiled call; a snapshot keeps its frozen statistics.
        return self.obs_rms.observe(obs, None if rms is self.obs_rms else rms)

    def _policy_update_obs_rms(self):
        return self.action_obs_rms if self.action_obs_rms is not None else self.obs_rms

    def learn(
        self,
        total_timesteps,
        callback=None,
        log_interval=1000,
        experiment_name=None,
        run_name=None,
        eval_num=100,
        logger_factory=None,
        progress_factory=None,
        record_test_fn=None,
        save_eval_checkpoint=False,
    ):
        if experiment_name is None:
            experiment_name = self._run_name
        if run_name is None:
            run_name = self._run_name
        return TrainingSession().run(
            self,
            total_timesteps,
            callback,
            log_interval,
            experiment_name,
            run_name,
            eval_num,
            logger_factory=logger_factory,
            progress_factory=progress_factory,
            record_test_fn=record_test_fn,
            save_eval_checkpoint=save_eval_checkpoint,
        )

    # -------------------------------
    # Rollout seam (RolloutSpec wiring)
    # -------------------------------
    def _bind_loss_window(self, window):
        self.lossque = window

    def _single_action_selection(self, obs, steps):
        actions = self.actions(obs, steps)
        return ActionSelection(env_action=actions[0], store_action=actions[0])

    def _vector_action_selection(self, obs, steps):
        actions = self.actions(obs, steps)
        return ActionSelection(env_action=actions, store_action=actions)

    def _snapshot_action_normalizer(self):
        """Freeze the live observation statistics before a pulse.

        The pulse normalizes replay batches with this snapshot and the next window acts with
        it, so the parameters always meet inputs normalized the way they were trained on.
        """
        if self.obs_rms_norm:
            self.action_obs_rms = self.obs_rms.snapshot()

    def _write_ckpt_residual(self, value):
        self._ckpt_update_residual = value

    def make_rollout_spec(self, ctx):
        self.rollout_tracker = EpisodeTracker(ctx.logger_run.log_metric, ctx.log_interval)

        def train(steps, gradient_steps):
            loss = self.train_step(steps, gradient_steps, ctx.logger_run, ctx.log_interval)
            ctx.progress.update_steps += gradient_steps
            return loss

        pulse = CheckpointTrainPulse(
            train_freq=self.train_freq,
            gradient_steps=self.gradient_steps,
            worker_size=self.worker_size,
            train=train,
            record_loss=lambda loss: self.lossque.append(loss),
            read_residual=lambda: self._ckpt_update_residual,
            write_residual=self._write_ckpt_residual,
            pre_pulse=self._snapshot_action_normalizer,
        )
        spec = RolloutSpec(
            env=self.env,
            progress=ctx.progress,
            logger_run=ctx.logger_run,
            replay_buffer=self.replay_buffer,
            learning_starts=self.learning_starts,
            train_freq=self.train_freq,
            gradient_steps=self.gradient_steps,
            eval_freq=ctx.eval_freq,
            worker_size=self.worker_size,
            single_action=self._single_action_selection,
            vector_action=self._vector_action_selection,
            force_reset=None,
            train=train,
            evaluate=lambda steps: ctx.run_eval(self, steps),
            describe=self.description,
            bind_loss_window=self._bind_loss_window,
            record_rollout_episode=self.rollout_tracker.record,
            checkpoint_on_episode_end=lambda *args, **kwargs: self.ckpt.on_episode_end(
                *args, log_metric=ctx.logger_run.log_metric, **kwargs
            ),
            checkpoint_pulse=pulse,
            reward_normalization=self.reward_normalization,
            record_transition=(
                self.reward_normalizer.record if self.reward_normalizer is not None else None
            ),
            record_device_step=(
                self.training_lifecycle.record_device_step
                if isinstance(self.replay_buffer, DeviceReplayBuffer)
                else None
            ),
            memory_device=self.memory_device,
            autoreset_steps=self.autoreset_steps,
            initial_reset=self._initial_reset,
        )
        self._initial_reset = None
        return spec

    def eval(self, ctx, steps):
        return evaluate_policy(
            self.eval_env,
            self.eval_eps,
            lambda obs: self.actions(obs, steps, eval=True),
            logger_run=ctx.logger_run,
            steps=steps,
        )

    def test(self, episode=10, run_name=None):
        with self.logger as logger_run:
            self.test_eval_env(logger_run, episode)

    def test_action(self, obs):
        return self.actions(obs, math.inf, eval=True)

    def test_eval_env(self, logger_run, episode):
        # Use common test helper: (env_builder, logger_run, actions_eval_fn, episode, conv_action=None)
        record_test_fn = getattr(self, "record_test_fn", record_and_test)
        return record_test_fn(
            self.env_builder,
            logger_run,
            self.test_action,
            episode,
            conv_action=None,
        )

    # -------------------------------
    # Checkpointing scaffolding hooks
    # -------------------------------
    def _checkpoint_update_snapshot(self):
        """Default checkpoint snapshot strategy for DPG family.

        Snapshots the eval behaviour-state (mirrors eval action selection).
        Subclasses can override for custom snapshot strategies.
        """
        self.eval_snapshot = snapshot_pytree(self.get_eval_state())

        # If using observation RMS normalization, snapshot obs_rms for eval-time consistency.
        if self.obs_rms_norm:
            self.checkpoint_obs_rms = self._policy_update_obs_rms().snapshot()
