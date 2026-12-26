"""Local Q-Net training lifecycle.

Centralises replay sampling, reward normalization, PER priority updates, and metric/histogram logging
behind a single training-lifecycle object. Algorithms keep their JIT-compiled
tuple returns and translate them into a lifecycle result on the Python side via
`_train_on_batch`. With a device replay, one compiled call (`_update_from_replay`) draws,
trains on and reprioritises a minibatch per update. Every update program but the scheduled
resets is compiled before the first update that can need it. Environment rollout and the
checkpoint training pulse live in `jaxbl.core.rollout`.
"""

from dataclasses import dataclass, field, replace
from functools import partial

import jax
import jax.numpy as jnp

from jaxbl.core.bulk_training import (
    SCAN_UNROLL,
    bulk_chunk_schedule,
    bulk_chunk_sizes,
    host_priority_values,
    prepare_replay_batch,
    rehearsal,
    resize_batch,
    update_from_replay,
    uses_bulk_pulse,
    zeros_like_outputs,
)
from jaxbl.core.replay_protocol import DeviceReplayBuffer


@dataclass(frozen=True)
class QNetTrainContext:
    """Host-side schedule of one update, passed to the algorithm-specific train step."""

    train_steps_count: int
    # True for every update of a pulse whose report is logged: diagnostic-only metrics are
    # compiled out of the others.
    diagnostics: bool = False
    # True only for the last train call of a logged pulse (SPR action-churn probe).
    collect_diagnostics: bool = False
    # Shrink-and-perturb the parameters after this update (SPR family).
    reset: bool = False


@dataclass
class QNetTrainReport:
    """Normalised metric report from a local Q-Net train step."""

    loss: object
    target: object = None
    metrics: dict = field(default_factory=dict)
    histograms: dict = field(default_factory=dict)
    update_count: int = 1

    def __post_init__(self):
        metrics = dict(self.metrics)
        metrics.setdefault("loss/qloss", self.loss)
        if self.target is not None:
            metrics.setdefault("loss/targets", self.target)
        self.metrics = metrics
        self.histograms = dict(self.histograms)


@dataclass(frozen=True)
class QNetTrainResult:
    """Lifecycle-internal train result.

    `report` is the logging/return surface. `replay_priorities` is consumed
    immediately by the lifecycle when PER is enabled and is not part of the
    public metric report.
    """

    report: QNetTrainReport
    replay_priorities: object = None

    @classmethod
    def from_values(
        cls,
        loss,
        target=None,
        replay_priorities=None,
        metrics=None,
        histograms=None,
        update_count=1,
    ):
        return cls(
            report=QNetTrainReport(
                loss=loss,
                target=target,
                metrics={} if metrics is None else metrics,
                histograms={} if histograms is None else histograms,
                update_count=update_count,
            ),
            replay_priorities=replay_priorities,
        )


class QNetTrainingLifecycle:
    """Replay-driven local Q-Net training lifecycle."""

    def __init__(self, agent):
        self.agent = agent
        # Return horizons whose update programs are compiled.
        self._compiled_horizons: set[int] = set()
        self._compiled_replay_update = jax.jit(
            self._update_from_replay, static_argnums=4, donate_argnums=(1,)
        )

    def _update_from_replay(self, learner, replay_state, replay_key, reward_stats, plan):
        agent = self.agent

        def update(carry, _, flags):
            def train(learner, batch):
                *learner, (loss, target, priorities, metrics, histograms) = agent._update(
                    *learner, batch, **dict(flags)
                )
                return tuple(learner), priorities, (loss, target, metrics, histograms)

            return update_from_replay(
                carry, train, agent=agent, obs_stats=None, reward_stats=reward_stats
            )

        carry = learner, replay_state, replay_key
        outputs = []
        for flags, repeats in plan:
            carry, output = jax.lax.scan(
                partial(update, flags=flags), carry, length=repeats, unroll=SCAN_UNROLL
            )
            outputs.append(output)
        return *carry, jax.tree.map(
            lambda *values: jnp.mean(jnp.concatenate(values), axis=0), *outputs
        )

    def train(self, steps, gradient_steps, logger_run=None, log_interval=None):
        if gradient_steps <= 0:
            raise ValueError("gradient_steps must be greater than 0")

        interval = self.agent.log_interval if log_interval is None else log_interval
        # Same gate as _log_report, decided once per pulse before any update runs.
        log_due = bool(logger_run and steps - self.agent._last_log_step >= interval)
        chunk_sizes = (
            bulk_chunk_schedule(self.agent, gradient_steps)
            if uses_bulk_pulse(self.agent)
            else (None,) * gradient_steps
        )
        last = len(chunk_sizes) - 1
        report = self.agent._aggregate_train_reports(
            [
                self._train_one_chunk(chunk_size, log_due, log_due and index == last)
                for index, chunk_size in enumerate(chunk_sizes)
            ]
        )

        self._log_report(report, steps, logger_run, log_interval)
        return report.loss

    def _train_one_chunk(self, chunk_size, diagnostics, collect_diagnostics):
        """Train one chunk; ``None`` stands for a single update outside bulk mode.

        A host replay gives one sample per chunk, which is split into minibatches and whose
        priorities are written back once. A device replay gives one sample per update.
        """
        agent = self.agent
        on_device = isinstance(agent.replay_buffer, DeviceReplayBuffer)
        first = agent.train_steps_count + 1
        agent.train_steps_count += chunk_size or 1
        reset_period = agent._reset_period
        contexts = [
            QNetTrainContext(
                train_steps_count=step,
                diagnostics=diagnostics,
                collect_diagnostics=collect_diagnostics and step == agent.train_steps_count,
                reset=reset_period is not None and step % reset_period == 0,
            )
            for step in range(first, agent.train_steps_count + 1)
        ]
        # A device replay anneals the return per update, so its longest one sets the program.
        longest = (
            max(range(first, agent.train_steps_count + 1), key=agent._return_horizon)
            if on_device
            else first
        )
        horizon = agent._return_horizon(longest)
        data = None if on_device else agent._sample_batch(len(contexts) * agent.batch_size)
        if horizon not in self._compiled_horizons:
            # After the first update, only the annealed horizon of BBF brings in new programs.
            self._compile_updates(data, longest)
            self._compiled_horizons.add(horizon)
        if on_device:
            return agent._train_from_replay(contexts, self._run_from_replay).report
        data = self._prepare_batch(data, chunk_size)
        result = self._run_update(data, contexts, chunk_size)
        self._update_priorities(data, result)
        return result.report

    def _run_update(self, data, contexts, chunk_size):
        return self._normalise_train_result(
            self.agent._train_on_batch(data, contexts[0])
            if chunk_size is None
            else self.agent._train_on_bulk(data, contexts)
        )

    def _replay_inputs(self):
        agent = self.agent
        return (
            (agent._train_state, agent._train_key, agent._update_count),
            agent.replay_buffer.state,
            agent.replay_buffer._key,
            None if agent.reward_normalizer is None else agent.reward_normalizer.stats,
        )

    def _run_from_replay(self, contexts):
        agent, replay = self.agent, self.agent.replay_buffer
        (
            (agent._train_state, agent._train_key, agent._update_count),
            replay.state,
            replay._key,
            outputs,
        ) = self._compiled_replay_update(*self._replay_inputs(), agent._update_plan(contexts))
        return self._replay_result(outputs, contexts)

    def _compile_from_replay(self, contexts):
        """Stand in for ``_run_from_replay``: compile the call, which would consume the replay."""
        lowered = self._compiled_replay_update.lower(
            *self._replay_inputs(), self.agent._update_plan(contexts)
        )
        lowered.compile()
        outputs = zeros_like_outputs(lowered.out_info[-1], self.agent._update_count.sharding)
        return self._replay_result(outputs, contexts)

    def _replay_result(self, outputs, contexts):
        loss, target, metrics, histograms = outputs
        return QNetTrainResult.from_values(
            loss, target, None, metrics, histograms, update_count=len(contexts)
        )

    def _compile_updates(self, data, first_update):
        """Compile every program that updates from ``first_update`` on can run.

        Updates of a host replay are rehearsed on ``data``; ``None`` stands for a device replay.

        Pulses vary in length, so the first use of a chunk size can come at any point of the
        run, long after warmup.
        """
        agent = self.agent
        chunk_sizes = bulk_chunk_sizes(agent) if uses_bulk_pulse(agent) else (None,)
        if data is None:
            agent.replay_buffer.require_sampleable(agent.prioritized_replay_beta0)

        def rehearse(chunk_size, context):
            contexts = [context] * (chunk_size or 1)
            if data is None:
                return agent._train_from_replay(contexts, self._compile_from_replay).report
            batch = self._prepare_batch(
                resize_batch(data, len(contexts) * agent.batch_size), chunk_size
            )
            return self._run_update(batch, contexts, chunk_size).report

        with rehearsal(agent):
            for diagnostics in (False, True):
                for chunk_size in chunk_sizes:
                    context = QNetTrainContext(first_update, diagnostics)
                    report = last = rehearse(chunk_size, context)
                    if diagnostics:
                        last = rehearse(chunk_size, replace(context, collect_diagnostics=True))
                # The last report of a logged pulse can carry metrics that the others lack.
                agent._aggregate_train_reports([report, report, last])

    def _prepare_batch(self, data, chunk_size=None):
        return prepare_replay_batch(
            data,
            chunk_size=chunk_size,
            batch_size=self.agent.batch_size,
            flat=self.agent.flat_bulk_batches,
            rewards=self.agent.reward_normalizer,
        )

    def _normalise_train_result(self, result):
        if isinstance(result, QNetTrainResult):
            return result
        if isinstance(result, QNetTrainReport):
            return QNetTrainResult(report=result)
        raise TypeError(
            "_train_on_batch must return QNetTrainResult "
            f"or QNetTrainReport, got {type(result).__name__}"
        )

    def _update_priorities(self, data, result):
        if not self.agent.prioritized_replay:
            return

        if data is None:
            raise ValueError("PER priority update requires sampled replay data")
        if "indexes" not in data:
            raise KeyError("PER priority update requires sampled data to include 'indexes'")
        if result.replay_priorities is None:
            raise ValueError(
                "_train_on_batch must return QNetTrainResult with replay_priorities "
                "when prioritized_replay is enabled"
            )

        self.agent.replay_buffer.update_priorities(
            data["indexes"], host_priority_values(result.replay_priorities)
        )

    def _log_report(self, report, steps, logger_run, log_interval):
        interval = self.agent.log_interval if log_interval is None else log_interval
        if not (logger_run and steps - self.agent._last_log_step >= interval):
            return
        self.agent._last_log_step = steps
        metrics = report.metrics
        if self.agent.reward_normalizer is not None:
            metrics = {**metrics, "rollout/reward_scale": self.agent.reward_normalizer.scale}
        metrics, histograms = jax.device_get((metrics, report.histograms))
        for metric_name, metric_value in metrics.items():
            logger_run.log_metric(metric_name, metric_value, steps)
        for histogram_name, histogram_value in histograms.items():
            logger_run.log_histogram(histogram_name, histogram_value, steps)
