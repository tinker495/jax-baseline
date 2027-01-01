"""Shared ``learn()`` lifecycle for the training families.

The session sits one seam *above* the rollout loop. Where
:mod:`jaxbl.core.rollout` owns the per-step environment loop, the
session owns the run *lifecycle* that wrapped it: run-name tagging, schedule
setup, ``eval_freq``, the ``pbar``, the logger lifecycle, and the closing
eval + save.

The session is **loop-agnostic** — :meth:`TrainingSession.run` never touches a
:class:`~jaxbl.core.rollout.RolloutEngine`; it only calls
``agent.run_training_loop(ctx)``. The coupling to the rollout engine lives
solely in :func:`off_policy_loop`, the off-policy rollout dispatch that the
Q-Net and DPG families delegate to from their ``run_training_loop``. That keeps
the door open for the on-policy A2C family to reuse the same session through its
own (non-``RolloutEngine``) ``run_training_loop`` later.

Per-run state travels to the agent explicitly in a :class:`RunContext`, never
read back off ``self``. ``ctx.logger_run`` is valid only inside the session's
``with logger`` block; the agent must not retain ``ctx`` past ``run()``.
"""

from dataclasses import dataclass, field

from jaxbl.core.replay_protocol import DeviceReplayBuffer
from jaxbl.core.rollout import RolloutEngine
from jaxbl.core.rollout_stats import TrainingProgress
from jaxbl.core.runtime_adapters import LoggerRun, NoOpLogger, make_progress


@dataclass(frozen=True)
class RunContext:
    """Per-run state the session threads to the agent as an argument.

    ``logger_run`` is valid only inside the session's ``with logger`` block.
    """

    logger_run: LoggerRun
    # None: the run never evaluates.
    eval_freq: int | None
    pbar: object
    log_interval: int
    progress: TrainingProgress = field(default_factory=TrainingProgress)
    save_eval_checkpoint: bool = False

    def run_eval(self, agent, steps):
        """Run one periodic evaluation and optionally persist an atomic checkpoint."""
        result = agent.eval(self, steps)
        if self.save_eval_checkpoint:
            self.progress.log(self.logger_run, steps)
            agent.save_params(self.logger_run.get_local_path("params"))
        return result


def eval_freq_from_count(eval_num, total_timesteps, worker_size):
    """Convert a target number of evaluations over the whole run into an eval
    cadence in env steps, rounded up to a ``worker_size`` multiple so the
    vectorized step counter lands on it and floored at ``worker_size``.

    Rounding up keeps the last in-loop evaluation from landing just before the
    final one: a run evaluates at step 0, ``eval_num - 1`` intervals, and the end.
    The default of 100 evals keeps the ``total_timesteps // 100`` cadence when it
    divides evenly. ``eval_num=0`` returns ``None``: no evaluation, not even the final one.
    """
    if eval_num < 0:
        raise ValueError("eval_num must be nonnegative")
    if eval_num == 0:
        return None
    return max(worker_size, -(-total_timesteps // (eval_num * worker_size)) * worker_size)


class TrainingSession:
    """Owns the ``learn()`` lifecycle shared across the training families."""

    def run(
        self,
        agent,
        total_timesteps,
        callback,
        log_interval,
        experiment_name,
        run_name,
        eval_num=100,
        logger_factory=None,
        progress_factory=None,
        record_test_fn=None,
        save_eval_checkpoint=False,
    ):
        run_name = agent.run_name_update(run_name)
        agent.prepare_run(total_timesteps)
        eval_freq = eval_freq_from_count(eval_num, total_timesteps, agent.worker_size)
        logger_factory = logger_factory or NoOpLogger
        progress_factory = progress_factory or make_progress
        # The bar iterates vector steps; log_interval counts transitions over all workers.
        pbar = progress_factory(
            0,
            total_timesteps,
            agent.worker_size,
            miniters=max(1, log_interval // agent.worker_size),
        )
        logger = logger_factory(run_name, experiment_name, agent.log_dir, agent)
        # ``test()`` is a separate entry point that re-enters the run's logger, so the
        # agent keeps a reference to it (matching the pre-refactor learn() contract).
        agent.logger = logger
        if record_test_fn is not None:
            agent.record_test_fn = record_test_fn
        elif hasattr(agent, "record_test_fn"):
            delattr(agent, "record_test_fn")
        try:
            with logger as logger_run:
                ctx = RunContext(
                    logger_run,
                    eval_freq,
                    pbar,
                    log_interval,
                    save_eval_checkpoint=save_eval_checkpoint,
                )
                agent.run_training_loop(ctx)
                if eval_freq is not None:
                    agent.eval(ctx, total_timesteps)
                ctx.progress.log(logger_run, total_timesteps)
                agent.save_params(logger_run.get_local_path("params"))
        finally:
            if hasattr(agent, "rollout_tracker"):
                agent.rollout_tracker = None


def off_policy_loop(agent, ctx):
    """Off-policy rollout dispatch: the seam between the session and the engine.

    Owns the 4-way ``env_type`` x ``use_checkpointing`` dispatch for the Q-Net
    and DPG families; each family's ``run_training_loop`` delegates here.
    """
    engine = RolloutEngine(agent.make_rollout_spec(ctx))
    single = agent.env_type == "SingleEnv"
    ckpt = agent.use_checkpointing
    if single and ckpt:
        engine.learn_single_env_checkpointing(ctx.pbar, log_interval=ctx.log_interval)
    elif single:
        engine.learn_single_env(ctx.pbar, log_interval=ctx.log_interval)
    elif ckpt:
        engine.learn_vectorized_env_checkpointing(ctx.pbar, log_interval=ctx.log_interval)
    else:
        engine.learn_vectorized_env(ctx.pbar, log_interval=ctx.log_interval)
    if isinstance(agent.replay_buffer, DeviceReplayBuffer):
        agent.replay_buffer.flush()
