"""Local Q-Net training lifecycle.

Centralises replay sampling, reward normalization, PER priority updates, and metric/histogram logging
behind a single training-lifecycle object. Algorithms keep their JIT-compiled
tuple returns and translate them into a lifecycle result on the Python side via
`_train_on_batch`. Environment rollout and the checkpoint training pulse live in
`jaxbl.core.rollout`.
"""

from dataclasses import dataclass, field, replace

import jax
from jax.profiler import TraceAnnotation

from jaxbl.core.bulk_training import (
    bulk_chunk_schedule,
    bulk_train_hook,
    host_priority_values,
    make_train_contexts,
    prepare_replay_batch,
    uses_bulk_pulse,
)
from jaxbl.core.profiling import Stage


@dataclass(frozen=True)
class QNetTrainContext:
    """Context passed to an algorithm-specific Q-Net train step."""

    steps: int
    train_steps_count: int
    gradient_steps: int
    # True for every update of a pulse whose report is logged: diagnostic-only metrics are
    # compiled out of the others.
    diagnostics: bool = False
    # True only for the last train call of a logged pulse (SPR action-churn probe).
    collect_diagnostics: bool = False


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

    def train(self, steps, gradient_steps, logger_run=None, log_interval=None):
        if gradient_steps <= 0:
            raise ValueError("gradient_steps must be greater than 0")

        interval = self.agent.log_interval if log_interval is None else log_interval
        # Same gate as _log_report, decided once per pulse before any update runs.
        log_due = bool(logger_run and steps - self.agent._last_log_step >= interval)
        if self._uses_bulk_pulse(gradient_steps):
            report = self._train_one_pulse(steps, gradient_steps, log_due)
        else:
            reports = []
            for index in range(gradient_steps):
                reports.append(
                    self._train_one_batch(
                        steps, gradient_steps, log_due, log_due and index == gradient_steps - 1
                    )
                )

            report = self.agent._aggregate_train_reports(reports)

        self._log_report(report, steps, logger_run, log_interval)
        return report.loss

    def _uses_bulk_pulse(self, gradient_steps):
        return uses_bulk_pulse(self.agent, gradient_steps)

    def _train_one_batch(self, steps, gradient_steps, diagnostics, collect_diagnostics):
        self.agent.train_steps_count += 1
        with TraceAnnotation(Stage.SAMPLE):
            data = self._prepare_batch(self.agent._sample_batch())
        context = QNetTrainContext(
            steps=steps,
            train_steps_count=self.agent.train_steps_count,
            gradient_steps=gradient_steps,
            diagnostics=diagnostics,
            collect_diagnostics=collect_diagnostics,
        )
        with TraceAnnotation(Stage.UPDATE):
            result = self._normalise_train_result(self.agent._train_on_batch(data, context))
            self._update_priorities(data, result)
        return result.report

    def _train_one_pulse(self, steps, gradient_steps, log_due):
        """Run chunked bulk updates.

        Bulk mode is a throughput path: one replay sample is split into mini-updates,
        then PER priorities are written back once for the sampled chunk.
        """
        train_on_bulk = bulk_train_hook(self.agent)

        reports = []
        remaining = int(gradient_steps)
        for chunk_size in bulk_chunk_schedule(self.agent, gradient_steps):
            contexts = make_train_contexts(
                self.agent,
                QNetTrainContext,
                steps,
                chunk_size,
                gradient_steps=chunk_size,
                diagnostics=log_due,
            )
            contexts = (
                *contexts[:-1],
                replace(contexts[-1], collect_diagnostics=log_due and remaining == chunk_size),
            )
            with TraceAnnotation(Stage.SAMPLE):
                data = self._prepare_batch(
                    self.agent._sample_batch(chunk_size * self.agent.batch_size), chunk_size
                )
            with TraceAnnotation(Stage.UPDATE):
                result = self._normalise_train_result(train_on_bulk(data, contexts))
                self._update_priorities(data, result)
            reports.append(result.report)
            remaining -= chunk_size

        while remaining > 0:
            reports.append(
                self._train_one_batch(steps, gradient_steps, log_due, log_due and remaining == 1)
            )
            remaining -= 1

        return self.agent._aggregate_train_reports(reports)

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
