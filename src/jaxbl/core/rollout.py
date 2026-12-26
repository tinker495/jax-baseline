"""Unified environment-rollout engine for the off-policy local training families.

Hosts the four ``learn_*`` loops shared by the Q-Net and DPG families behind a
narrow :class:`RolloutSpec` contract, replacing the per-family
``*RolloutLifecycle`` / ``*CheckpointingAdapter`` collaborators that previously
duplicated this control flow.

The engine never touches a training agent directly: every interaction goes
through the injected ``RolloutSpec``. Family-specific behavior is supplied as
spec callbacks:

- ``single_action`` / ``vector_action`` produce an :class:`ActionSelection`
  (the Q-Net family double-indexes discrete actions, the DPG family does not);
- ``force_reset`` optionally supplies the adapter's checkpoint-failure reset.

The per-episode checkpoint training pulse is shared via
:class:`CheckpointTrainPulse`. Its residual counter is kept on the agent
(through ``read_residual`` / ``write_residual`` accessors) because the DPG
family serializes it as part of the checkpoint state.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import numpy as np
from jax.profiler import TraceAnnotation

from jaxbl.core.bulk_training import update_group_iters
from jaxbl.core.env_protocols import (
    VectorizedEnv,
    batch_observation,
    log_environment_metrics,
    vector_autoreset_mask,
)
from jaxbl.core.eval import eval_due
from jaxbl.core.performance import TrainingProgress
from jaxbl.core.profiling import Stage
from jaxbl.core.replay_protocol import ReplayWriter
from jaxbl.core.rollout_stats import DeviceEpisodeReports, device_episode_step
from jaxbl.core.runtime_adapters import MetricLogger


@dataclass(frozen=True)
class ActionSelection:
    """One rollout step's action, split into the env-step and stored forms.

    ``env_action`` is passed to ``env.step``; ``store_action`` is the action
    written to the replay buffer. They differ for the Q-Net family in
    single-env loops (discrete actions are double-indexed for ``env.step``).
    """

    env_action: object
    store_action: object


class CheckpointTrainPulse:
    """Episode-boundary training pulse shared by the local families.

    Converts accumulated episode timesteps into gradient pulses of whole update
    groups (see ``update_group_iters``; TD7-style checkpoint training). The
    residual counter lives on the agent and is reached through ``read_residual`` /
    ``write_residual`` because the DPG family persists it in its serialized
    checkpoint state.
    """

    def __init__(
        self,
        *,
        train_freq: int,
        gradient_steps: int,
        worker_size: int,
        train: Callable[[int, int], object],
        record_loss: Callable[[object], None],
        read_residual: Callable[[], int],
        write_residual: Callable[[int], None],
        pre_pulse: Callable[[], None] | None = None,
    ):
        self._train_freq = train_freq
        self._gradient_steps = gradient_steps
        self._group_iters = update_group_iters(worker_size, train_freq)
        self._train = train
        self._record_loss = record_loss
        self._read_residual = read_residual
        self._write_residual = write_residual
        self._pre_pulse = pre_pulse

    def __call__(self, steps, accumulated_timesteps):
        groups, residual = divmod(
            self._read_residual() + int(accumulated_timesteps),
            self._train_freq * self._group_iters,
        )
        num_update_iters = groups * self._group_iters
        self._write_residual(residual)

        if num_update_iters > 0:
            # Runs first so the pulse trains on the state the next window will act with.
            if self._pre_pulse is not None:
                self._pre_pulse()
            loss = self._train(steps, num_update_iters * self._gradient_steps)
            self._record_loss(loss)


@dataclass
class RolloutSpec:
    """Narrow contract the :class:`RolloutEngine` needs from a training agent."""

    env: object
    replay_buffer: ReplayWriter
    learning_starts: int
    train_freq: int
    gradient_steps: int
    # None: the run never evaluates.
    eval_freq: int | None
    worker_size: int
    # policy seam (family-specific)
    single_action: Callable[[object, int], ActionSelection]
    vector_action: Callable[[object, int], ActionSelection]
    force_reset: Callable[[], object] | None
    # agent operations
    train: Callable[[int, int], object]
    evaluate: Callable[[int], object]
    describe: Callable[[object], str]
    bind_loss_window: Callable[[deque], None]
    # Algorithm-level episode statistics remain separate from environment metrics.
    record_rollout_episode: Callable[..., None]
    # checkpoint seam
    checkpoint_on_episode_end: Callable[..., bool]
    checkpoint_pulse: Callable[[int, int], None]
    checkpoint_monitor_worker: int = 0
    reward_normalization: bool = False
    record_transition: Callable[..., None] | None = None
    record_device_step: Callable[..., tuple] | None = None
    memory_device: jax.Device | None = None
    autoreset_steps: bool = True
    initial_reset: tuple | None = None
    logger_run: MetricLogger | None = None
    progress: TrainingProgress = field(default_factory=TrainingProgress)


class RolloutEngine:
    """Replay-driven environment rollout loops for the local off-policy families."""

    def __init__(self, spec: RolloutSpec):
        self.spec = spec

    def _begin(self):
        lossque = deque(maxlen=10)
        self.spec.bind_loss_window(lossque)
        return lossque

    def _store_single_step(self, *transition):
        # A device simulator with one worker returns a host reward and flags beside device
        # observations. A host replay takes the whole row through one explicit download.
        if self.spec.memory_device is None and isinstance(
            next(iter(transition[0].values())), jax.Array
        ):
            transition = jax.device_get(transition)
        self.spec.replay_buffer.add(*transition)

    def _collect_vector_step(self, obs, action):
        """Collect the pending vector step as host arrays for the host loops and their replay.

        A device simulator's step leaves the device here, in one explicit download. Returns
        ``(obs, action, rewards, next_obses, terminateds, truncateds, autoreset)``.
        """
        env = self.spec.env
        next_obses, rewards, terminateds, truncateds, infos = env.get_result()
        autoreset = vector_autoreset_mask(env, terminateds, truncateds, infos)
        step = (obs, action, rewards, next_obses, terminateds, truncateds, autoreset)
        return jax.device_get(step) if isinstance(rewards, jax.Array) else step

    def learn_single_env(self, pbar, callback=None, log_interval=1000):
        spec = self.spec
        obs, _ = spec.env.reset() if spec.initial_reset is None else spec.initial_reset
        obs = batch_observation(obs)
        lossque = self._begin()
        eval_result = None

        score = 0.0
        eplen = 0
        steps = 0
        last_log_step = 0

        for steps in pbar:
            spec.progress.begin_step(steps)
            with TraceAnnotation(Stage.ACTION):
                sel = spec.single_action(obs, steps)
            with TraceAnnotation(Stage.ENV):
                next_obs, reward, terminated, truncated, _ = spec.env.step(sel.env_action)
            spec.progress.env_steps += 1
            log_due = steps - last_log_step >= log_interval
            log_environment_metrics(spec.env, spec.logger_run, steps, flush=log_due)
            if log_due:
                last_log_step = steps
            with TraceAnnotation(Stage.RECORD):
                next_obs = batch_observation(next_obs)
                if spec.reward_normalization and spec.record_transition is not None:
                    spec.record_transition(reward, terminated, truncated)
                self._store_single_step(
                    obs, sel.store_action, reward, next_obs, terminated, truncated
                )
            score += float(reward)
            eplen += 1
            obs = next_obs

            if terminated or truncated:
                spec.record_rollout_episode(
                    steps,
                    episode_reward=score,
                    episode_length=eplen,
                    timeout=float(truncated),
                )
                score = 0.0
                eplen = 0
                with TraceAnnotation(Stage.ENV):
                    obs, _ = spec.env.reset()
                obs = batch_observation(obs)

            if steps > spec.learning_starts and steps % spec.train_freq == 0:
                loss = spec.train(steps, spec.gradient_steps)
                lossque.append(loss)

            if eval_due(steps, spec.eval_freq):
                eval_result = spec.evaluate(steps)

            if log_due and len(lossque) > 0:
                pbar.set_description(spec.describe(eval_result))
            if log_due:
                spec.progress.log(spec.logger_run, steps)
        log_environment_metrics(spec.env, spec.logger_run, steps)
        spec.progress.log(spec.logger_run, steps)

    def learn_vectorized_env(self, pbar, callback=None, log_interval=1000):
        spec = self.spec
        if spec.memory_device is not None and not spec.autoreset_steps:
            return self._learn_vectorized_device(pbar, log_interval, checkpointing=False)
        lossque = self._begin()
        eval_result = None
        scores = np.zeros([spec.worker_size], dtype=np.float64)
        eplens = np.zeros([spec.worker_size], dtype=np.int32)
        # Only adapters know which done rows are followed by an autoreset dummy.
        prev_done = None
        train_residual = 0
        group_iters = update_group_iters(spec.worker_size, spec.train_freq)
        steps = 0
        last_log_step = 0

        for steps in pbar:
            spec.progress.begin_step(steps)
            with TraceAnnotation(Stage.ACTION):
                obs = spec.env.current_obs()
                sel = spec.vector_action(obs, steps)
            with TraceAnnotation(Stage.ENV):
                spec.env.step(sel.env_action)

            with TraceAnnotation(Stage.ENV):
                (
                    obs,
                    action,
                    rewards,
                    next_obses,
                    terminateds,
                    truncateds,
                    autoreset,
                ) = self._collect_vector_step(obs, sel.store_action)
            done = np.logical_or(terminateds, truncateds)
            active = np.ones(spec.worker_size, dtype=bool) if prev_done is None else ~prev_done
            spec.progress.env_steps += int(active.sum())
            log_due = steps - last_log_step >= log_interval
            log_environment_metrics(spec.env, spec.logger_run, steps, flush=log_due)
            if log_due:
                last_log_step = steps
            if spec.reward_normalization and spec.record_transition is not None:
                with TraceAnnotation(Stage.RECORD):
                    spec.record_transition(rewards, terminateds, truncateds, active)
            scores[active] += rewards[active]
            eplens[active] += 1

            if steps > spec.learning_starts:
                train_residual += int(active.sum())
                groups, train_residual = divmod(train_residual, spec.train_freq * group_iters)
                if groups > 0:
                    loss = spec.train(steps, groups * group_iters * spec.gradient_steps)
                    lossque.append(loss)

            store_mask = None if prev_done is None or not prev_done.any() else ~prev_done
            with TraceAnnotation(Stage.RECORD):
                spec.replay_buffer.add(
                    obs,
                    action,
                    rewards,
                    next_obses,
                    terminateds,
                    truncateds,
                    store_mask=store_mask,
                )

            for idx in np.where(done & active)[0]:
                spec.record_rollout_episode(
                    steps,
                    episode_reward=float(scores[idx]),
                    episode_length=int(eplens[idx]),
                    timeout=float(truncateds[idx]),
                )
                scores[idx] = 0.0
                eplens[idx] = 0

            prev_done = done & autoreset & active

            if eval_due(steps, spec.eval_freq):
                eval_result = spec.evaluate(steps)

            if log_due and len(lossque) > 0:
                pbar.set_description(spec.describe(eval_result))
            if log_due:
                spec.progress.log(spec.logger_run, steps)
        log_environment_metrics(spec.env, spec.logger_run, steps)
        spec.progress.log(spec.logger_run, steps)

    def learn_single_env_checkpointing(self, pbar, callback=None, log_interval=1000, obs=None):
        spec = self.spec
        if obs is None:
            obs, _ = spec.env.reset() if spec.initial_reset is None else spec.initial_reset
            obs = batch_observation(obs)
        lossque = self._begin()
        eval_result = None

        score = 0.0
        eplen = 0
        steps = 0
        last_log_step = 0

        for steps in pbar:
            spec.progress.begin_step(steps)
            eplen += 1
            with TraceAnnotation(Stage.ACTION):
                sel = spec.single_action(obs, steps)
            with TraceAnnotation(Stage.ENV):
                next_obs, reward, terminated, truncated, _ = spec.env.step(sel.env_action)
            spec.progress.env_steps += 1
            log_due = steps - last_log_step >= log_interval
            log_environment_metrics(spec.env, spec.logger_run, steps, flush=log_due)
            if log_due:
                last_log_step = steps
            with TraceAnnotation(Stage.RECORD):
                next_obs = batch_observation(next_obs)
                if spec.reward_normalization and spec.record_transition is not None:
                    spec.record_transition(reward, terminated, truncated)
                self._store_single_step(
                    obs, sel.store_action, reward, next_obs, terminated, truncated
                )
            score += float(reward)
            obs = next_obs

            if terminated or truncated:
                if steps > spec.learning_starts:
                    ckpt_success = spec.checkpoint_on_episode_end(
                        steps,
                        score,
                        eplen,
                        train_and_reset_callback=spec.checkpoint_pulse,
                    )
                    spec.record_rollout_episode(
                        steps,
                        episode_reward=score,
                        episode_length=eplen,
                        timeout=float(truncated),
                    )
                else:
                    ckpt_success = True
                score = 0.0
                eplen = 0

                with TraceAnnotation(Stage.ENV):
                    if not ckpt_success and spec.force_reset is not None:
                        obs, _ = spec.force_reset()
                    else:
                        obs, _ = spec.env.reset()
                obs = batch_observation(obs)

            if eval_due(steps, spec.eval_freq):
                eval_result = spec.evaluate(steps)

            if log_due and len(lossque) > 0:
                pbar.set_description(spec.describe(eval_result))
            if log_due:
                spec.progress.log(spec.logger_run, steps)
        log_environment_metrics(spec.env, spec.logger_run, steps)
        spec.progress.log(spec.logger_run, steps)

    def learn_vectorized_env_checkpointing(self, pbar, callback=None, log_interval=1000):
        spec = self.spec
        if spec.memory_device is not None and not spec.autoreset_steps:
            return self._learn_vectorized_device(pbar, log_interval, checkpointing=True)
        lossque = self._begin()
        eval_result = None

        scores = np.zeros([spec.worker_size], dtype=np.float64)
        eplens = np.zeros([spec.worker_size], dtype=np.int32)
        # Only adapters know which done rows are followed by an autoreset dummy.
        prev_done = None
        defer_checkpoint_pulses = spec.force_reset is None
        pending_checkpoint_pulses = deque()
        pending_eval_steps = deque()
        steps = 0
        last_log_step = 0

        def checkpoint_pulse_callback(pulse_steps, accumulated_timesteps):
            if defer_checkpoint_pulses:
                pending_checkpoint_pulses.append((pulse_steps, accumulated_timesteps))
            else:
                spec.checkpoint_pulse(pulse_steps, accumulated_timesteps)

        def run_eval(eval_steps):
            nonlocal eval_result
            eval_result = spec.evaluate(eval_steps)

        def schedule_eval(eval_steps):
            if pending_checkpoint_pulses:
                pending_eval_steps.append(eval_steps)
            else:
                run_eval(eval_steps)

        def flush_checkpoint_pulses():
            while pending_checkpoint_pulses:
                pulse_steps, accumulated_timesteps = pending_checkpoint_pulses.popleft()
                spec.checkpoint_pulse(pulse_steps, accumulated_timesteps)

        for steps in pbar:
            spec.progress.begin_step(steps)
            with TraceAnnotation(Stage.ACTION):
                obs = spec.env.current_obs()
                sel = spec.vector_action(obs, steps)
            with TraceAnnotation(Stage.ENV):
                spec.env.step(sel.env_action)
            flush_checkpoint_pulses()

            with TraceAnnotation(Stage.ENV):
                (
                    obs,
                    action,
                    rewards,
                    next_obses,
                    terminateds,
                    truncateds,
                    autoreset,
                ) = self._collect_vector_step(obs, sel.store_action)
            done = np.logical_or(terminateds, truncateds)
            active = np.ones(spec.worker_size, dtype=bool) if prev_done is None else ~prev_done
            spec.progress.env_steps += int(active.sum())
            log_due = steps - last_log_step >= log_interval
            log_environment_metrics(spec.env, spec.logger_run, steps, flush=log_due)
            if log_due:
                last_log_step = steps
            while pending_eval_steps:
                run_eval(pending_eval_steps.popleft())
            if spec.reward_normalization and spec.record_transition is not None:
                with TraceAnnotation(Stage.RECORD):
                    spec.record_transition(rewards, terminateds, truncateds, active)
            scores[active] += rewards[active]
            eplens[active] += 1

            store_mask = None if prev_done is None or not prev_done.any() else ~prev_done
            with TraceAnnotation(Stage.RECORD):
                spec.replay_buffer.add(
                    obs,
                    action,
                    rewards,
                    next_obses,
                    terminateds,
                    truncateds,
                    store_mask=store_mask,
                )
            if steps > spec.learning_starts:
                done_idx = np.where(done & active)[0]
                monitor_worker = spec.checkpoint_monitor_worker
                # Only the monitor worker advances the checkpoint criterion, so the
                # assessment sees a clean single-policy episode stream; every
                # finished episode still feeds its timesteps into the pulse volume.
                monitor_failed = False
                checkpoint_order = [idx for idx in done_idx if idx != monitor_worker]
                if monitor_worker in done_idx:
                    checkpoint_order.append(monitor_worker)
                for idx in checkpoint_order:
                    advance = idx == monitor_worker
                    ckpt_success = spec.checkpoint_on_episode_end(
                        steps,
                        float(scores[idx]),
                        int(eplens[idx]),
                        checkpoint_pulse_callback,
                        advance_criterion=advance,
                    )
                    if advance and not ckpt_success:
                        monitor_failed = True
                    spec.record_rollout_episode(
                        steps,
                        episode_reward=float(scores[idx]),
                        episode_length=int(eplens[idx]),
                        timeout=float(truncateds[idx]),
                    )
                    scores[idx] = 0.0
                    eplens[idx] = 0

                if spec.force_reset is not None and monitor_failed:
                    with TraceAnnotation(Stage.ENV):
                        spec.force_reset()

            prev_done = done & autoreset & active

            if eval_due(steps, spec.eval_freq):
                schedule_eval(steps)

            if log_due and len(lossque) > 0:
                pbar.set_description(spec.describe(eval_result))
            if log_due:
                spec.progress.log(spec.logger_run, steps)

        flush_checkpoint_pulses()
        log_environment_metrics(spec.env, spec.logger_run, steps)
        while pending_eval_steps:
            run_eval(pending_eval_steps.popleft())
        spec.progress.log(spec.logger_run, steps)

    def _learn_vectorized_device(self, pbar, log_interval, *, checkpointing):
        """Keep same-step autoreset rollouts resident; copy only episode reports."""
        spec = self.spec
        env = spec.env
        if not isinstance(env, VectorizedEnv):
            raise TypeError("Device rollouts require a VectorizedEnv")
        if checkpointing and spec.force_reset is not None:
            raise ValueError("Device checkpoint rollouts require same-step environment resets")
        lossque = self._begin()
        eval_result = None
        train_residual = 0
        group_iters = update_group_iters(spec.worker_size, spec.train_freq)
        # Episode state stays on device; it enters once, explicitly.
        false, state = jax.device_put(
            (
                np.zeros(spec.worker_size, dtype=bool),
                (
                    np.zeros(spec.worker_size, dtype=np.float32),
                    np.zeros(spec.worker_size, dtype=np.int32),
                    np.zeros(spec.worker_size, dtype=bool),
                ),
            ),
            spec.memory_device,
        )
        reports = DeviceEpisodeReports(
            spec.record_rollout_episode, spec.worker_size, log_interval, spec.memory_device
        )
        pending_pulses = deque()
        pending_evals = deque()
        steps = 0
        last_log_step = 0

        def flush_checkpoint_pulses():
            while pending_pulses:
                spec.checkpoint_pulse(*pending_pulses.popleft())

        for steps in pbar:
            spec.progress.begin_step(steps)
            with TraceAnnotation(Stage.ACTION):
                obs = env.current_obs()
                sel = spec.vector_action(obs, steps)
            # The pulse reads only replay rows already added, so dispatching it between the
            # action and the simulator step lets the GPU run both at once; the reward
            # normalizer it reads therefore lags this step's rewards by one vector step.
            if not checkpointing and steps > spec.learning_starts:
                train_residual += spec.worker_size
                groups, train_residual = divmod(train_residual, spec.train_freq * group_iters)
                if groups:
                    lossque.append(spec.train(steps, groups * group_iters * spec.gradient_steps))
            # Checkpoint pulses queued at the last episode ends go out here for the same
            # overlap; this step's action was chosen before them, as when they ran after it.
            flush_checkpoint_pulses()
            with TraceAnnotation(Stage.ENV):
                env.step(sel.env_action)
                next_obs, rewards, terminated, truncated, _ = env.get_result()
            spec.progress.env_steps += spec.worker_size
            log_due = steps - last_log_step >= log_interval
            log_environment_metrics(env, spec.logger_run, steps, flush=log_due)
            if log_due:
                last_log_step = steps
            while pending_evals:
                eval_result = spec.evaluate(pending_evals.popleft())
            with TraceAnnotation(Stage.RECORD):
                if spec.record_device_step is not None:
                    state, completed = spec.record_device_step(
                        state,
                        obs,
                        sel.store_action,
                        rewards,
                        next_obs,
                        terminated,
                        truncated,
                        not checkpointing or steps > spec.learning_starts,
                    )
                else:
                    if spec.reward_normalization and spec.record_transition is not None:
                        spec.record_transition(rewards, terminated, truncated)
                    state, _, _, completed = device_episode_step(
                        state,
                        rewards,
                        terminated if not checkpointing or steps > spec.learning_starts else false,
                        truncated if not checkpointing or steps > spec.learning_starts else false,
                        false,
                    )
                    spec.replay_buffer.add(
                        obs, sel.store_action, rewards, next_obs, terminated, truncated
                    )

            if checkpointing and steps > spec.learning_starts:
                # The checkpoint controller changes the policy at episode boundaries.
                # Only this compact payload must synchronize on every step.
                with TraceAnnotation(Stage.METRICS):
                    rows = np.asarray(jax.device_get(completed))
                ended = np.flatnonzero(rows[:, 0]).tolist()
                monitor = spec.checkpoint_monitor_worker
                for worker in [idx for idx in ended if idx != monitor] + (
                    [monitor] if monitor in ended else []
                ):
                    spec.checkpoint_on_episode_end(
                        steps,
                        float(rows[worker, 1]),
                        int(rows[worker, 2]),
                        lambda pulse_steps, count: pending_pulses.append((pulse_steps, count)),
                        advance_criterion=worker == monitor,
                    )
                    spec.record_rollout_episode(
                        steps,
                        episode_reward=float(rows[worker, 1]),
                        episode_length=int(rows[worker, 2]),
                        timeout=float(rows[worker, 3]),
                    )
            if not checkpointing:
                reports.add(steps, completed)
            if eval_due(steps, spec.eval_freq):
                reports.flush()
                if pending_pulses:
                    pending_evals.append(steps)
                else:
                    eval_result = spec.evaluate(steps)
            if log_due:
                reports.flush()
                spec.progress.log(spec.logger_run, steps)
                if lossque:
                    pbar.set_description(spec.describe(eval_result))
        flush_checkpoint_pulses()
        reports.flush()
        log_environment_metrics(env, spec.logger_run, steps)
        while pending_evals:
            eval_result = spec.evaluate(pending_evals.popleft())
        spec.progress.log(spec.logger_run, steps)
