"""Local Q-Net training lifecycle.

Centralises replay sampling, reward normalization, PER priority updates, and metric/histogram logging
behind a single training-lifecycle object. Algorithms keep their JIT-compiled
tuple returns and translate them into a lifecycle result on the Python side via
`_train_on_batch`. Every update program but the scheduled resets is compiled before the
first update that can need it. Environment rollout and the checkpoint training pulse live
in `jaxbl.core.rollout`.
"""

from dataclasses import dataclass, field, replace

import jax

from jaxbl.core.bulk_training import (
    bulk_chunk_schedule,
    bulk_chunk_sizes,
    host_priority_values,
    prepare_replay_batch,
    rehearsal,
    resize_batch,
    uses_bulk_pulse,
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
        """Train on one replay sample; ``None`` stands for a single update outside bulk mode.

        Bulk mode is a throughput path: one replay sample is split into mini-updates,
        then PER priorities are written back once for the sampled chunk.
        """
        agent = self.agent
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
        data = agent._sample_batch(len(contexts) * agent.batch_size)
        horizon = agent._return_horizon(first)
        if horizon not in self._compiled_horizons:
            # After the first update, only the annealed horizon of BBF brings in new programs.
            self._compile_updates(data, first)
            self._compiled_horizons.add(horizon)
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

    def _compile_updates(self, data, first_update):
        """Rehearse, on a replay sample, every program that updates from ``first_update`` can run.

        Pulses vary in length, so the first use of a chunk size can come at any point of the
        run, long after warmup.
        """
        agent = self.agent
        chunk_sizes = bulk_chunk_sizes(agent) if uses_bulk_pulse(agent) else (None,)
        if isinstance(agent.replay_buffer, DeviceReplayBuffer):
            agent.replay_buffer.compile_batch_sizes(
                [(chunk_size or 1) * agent.batch_size for chunk_size in chunk_sizes],
                *((agent.prioritized_replay_beta0,) if agent.prioritized_replay else ()),
            )
        with rehearsal(agent):
            for diagnostics in (False, True):
                for chunk_size in chunk_sizes:
                    updates = chunk_size or 1
                    batch = self._prepare_batch(
                        resize_batch(data, updates * agent.batch_size), chunk_size
                    )
                    context = QNetTrainContext(first_update, diagnostics)
                    report = self._run_update(batch, [context] * updates, chunk_size).report
                    last = report
                    if diagnostics:
                        context = replace(context, collect_diagnostics=True)
                        last = self._run_update(batch, [context] * updates, chunk_size).report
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

        priorities = result.replay_priorities
        if not isinstance(data["indexes"], jax.Array):
            priorities = host_priority_values(priorities)
        self.agent.replay_buffer.update_priorities(data["indexes"], priorities)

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
