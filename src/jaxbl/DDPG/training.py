"""Local DPG training lifecycle.

Owns replay sampling, SIMBA/reward normalization, PER priority updates, and metric
logging. Algorithm subclasses only provide `_train_state` and the pure update
`_train_step`. One compiled call runs a whole chunk of updates. With a host replay
(`_update_from_sample`) it records the queued rewards, prepares the minibatches that were
sampled together and trains on them. With a device replay (`_update_from_replay`) it draws,
trains on and reprioritises a minibatch per update. The
host owns the update schedule: every update runs a compiled variant specialised on static
flags (actor update, reset, diagnostics), and diagnostics are computed only for pulses
whose report will be logged. Every variant but the reset is compiled before the
first update. Environment rollout and the checkpoint training pulse live in `jaxbl.core.rollout`.
"""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from jaxbl.core.replay_batching import (
    host_priority_values,
    learner_batches,
    resize_batch,
    update_from_replay,
    zeros_like_outputs,
)
from jaxbl.core.replay_protocol import DeviceReplayBuffer
from jaxbl.core.rollout_stats import device_episode_step
from jaxbl.core.update_schedule import (
    chunk_phases,
    rehearsal,
    steps_per_update_group,
    update_chunk_sizes,
    update_chunks,
)


@dataclass
class DPGTrainReport:
    """Update outputs: `loss/qloss` always, diagnostics only on logged pulses."""

    metrics: dict[str, jax.Array]
    metric_counts: dict[str, jax.Array]
    new_priorities: jax.Array | None = None

    def __post_init__(self):
        if self.metric_counts.keys() != self.metrics.keys():
            raise ValueError("Every reported metric needs a count")

    @property
    def loss(self):
        return self.metrics["loss/qloss"]


def changed_leaves(new, old_leaves):
    """``new`` with None in place of every leaf that an update passed through untouched.

    An array that a compiled call returns is always a new one: an untouched leaf would cost a
    copy, and an untouched actor a download to the CPU acting mirror.
    """
    leaves, treedef = jax.tree.flatten(new)
    return treedef.unflatten(
        [None if leaf is old else leaf for leaf, old in zip(leaves, old_leaves, strict=True)]
    )


def _updates_in(plan):
    return sum(len(pattern) * repeats for pattern, repeats in plan)


class DPGTrainingLifecycle:
    """Replay-driven local DPG training lifecycle."""

    def __init__(self, agent):
        self.agent = agent
        self._updates_compiled = False
        # A host rollout queues this many reward rows between two regular pulses.
        self._reward_rows = steps_per_update_group(agent.worker_size, agent.train_freq)
        self._compiled_sample_update = jax.jit(self._update_from_sample, static_argnums=4)
        self._compiled_replay_update = jax.jit(
            self._update_from_replay, static_argnums=5, donate_argnums=(1,)
        )
        self._compiled_record_step = jax.jit(
            self._record_device_step, static_argnums=5, donate_argnums=(0, 1)
        )

    def _update_from_sample(self, learner, reward_state, inputs, obs_stats, plan):
        agent, normalizer = self.agent, self.agent.reward_normalizer
        data, pending_rewards = inputs
        reward_stats = None
        if normalizer is not None:
            reward_state = normalizer.fold(reward_state, pending_rewards)
            reward_stats = normalizer.stats_of(reward_state)
        batches = learner_batches(
            data,
            agent=agent,
            chunk_size=_updates_in(plan),
            obs_stats=obs_stats,
            reward_stats=reward_stats,
        )
        old_leaves = jax.tree.leaves(learner)
        learner, outputs = agent._planned_updates(learner, batches, plan)
        return changed_leaves(learner, old_leaves), reward_state, outputs

    def _update_from_replay(self, learner, replay_state, replay_key, obs_stats, reward_stats, plan):
        agent = self.agent

        def update(carry, _, flags):
            def train(learner, batch):
                learner, (priorities, metrics, counts) = agent._counted_update(
                    learner, batch, flags
                )
                return learner, priorities, (None, metrics, counts)

            return update_from_replay(
                carry, train, agent=agent, obs_stats=obs_stats, reward_stats=reward_stats
            )

        old_leaves = jax.tree.leaves(learner)
        (learner, *replay_carry), (_, metrics, counts) = agent._planned_updates(
            (learner, replay_state, replay_key), None, plan, update
        )
        return changed_leaves(learner, old_leaves), *replay_carry, (metrics, counts)

    def _record_device_step(
        self,
        replay_state,
        pending,
        episode_state,
        reward_state,
        inputs,
        track_terminations,
    ):
        batch, truncated, active = inputs
        terminated = batch["terminateds"]
        rewards = batch["rewards"]
        if self.agent.reward_normalizer is not None:
            reward_state = self.agent.reward_normalizer.record_state(
                reward_state, (rewards, terminated, truncated, active)
            )
        # Built inside the trace: a closed-over device array is downloaded at compilation.
        no_flags = jnp.zeros(terminated.shape, dtype=bool)
        episode_state, _, _, completed = device_episode_step(
            episode_state,
            rewards,
            terminated if track_terminations else no_flags,
            truncated if track_terminations else no_flags,
            no_flags,
        )
        replay_state, pending = self.agent.replay_buffer._add(
            replay_state, pending, batch, truncated, active
        )
        return replay_state, pending, episode_state, reward_state, completed

    def record_device_step(
        self,
        episode_state,
        obs,
        action,
        rewards,
        next_obs,
        terminated,
        truncated,
        track_terminations,
    ):
        replay = self.agent.replay_buffer
        normalizer = self.agent.reward_normalizer
        if any(
            value.shape != (self.agent.worker_size,) for value in (rewards, terminated, truncated)
        ):
            raise ValueError("Device rollout rewards and done flags must match the worker shape")
        (
            replay.state,
            replay._pending,
            episode_state,
            reward_state,
            completed,
        ) = self._compiled_record_step(
            replay.state,
            replay._pending,
            episode_state,
            None if normalizer is None else normalizer.rollout_state,
            replay.prepare_add(obs, action, rewards, next_obs, terminated, truncated),
            track_terminations,
        )
        if normalizer is not None:
            normalizer.rollout_state = reward_state
        return episode_state, completed

    def train(self, steps, gradient_steps, logger_run=None, log_interval=None):
        if gradient_steps <= 0:
            raise ValueError("gradient_steps must be greater than 0")

        # One decision per pulse, before running: diagnostics only when the report is logged.
        interval = self.agent.log_interval if log_interval is None else log_interval
        diagnostics = bool(logger_run) and steps - self.agent._last_log_step >= interval
        report = self._train_pulse(gradient_steps, diagnostics)
        if diagnostics:
            self._log_report(report, steps, logger_run)
        return report.loss

    def _train_pulse(self, gradient_steps, diagnostics):
        """Run the updates in compiled chunks.

        A host replay gives one sample per chunk, which is split into minibatches and whose
        priorities are written back once. A device replay gives one sample per update.
        """
        reports = []
        for chunk_size in update_chunks(self.agent, gradient_steps):
            report = self._train_one_chunk(chunk_size, diagnostics)
            # Priorities are already written back; drop them so a long pulse does not hold them.
            reports.append(replace(report, new_priorities=None))
        return self.agent._aggregate_train_reports(reports)

    # The host train_steps_count schedules the static update flags (and logging/checkpoints);
    # the device counter carried through the compiled update mirrors it for in-jit use.
    def _train_from_replay(self, chunk_size, diagnostics):
        """Run a chunk of any length, one update included, inside one call."""
        agent, replay = self.agent, self.agent.replay_buffer
        if not self._updates_compiled:
            replay.require_sampleable(agent.prioritized_replay_beta0)
            self._compile_replay_updates()
        plan = agent._update_plan(
            self._chunk_flags(agent.train_steps_count, chunk_size, diagnostics)
        )
        agent.train_steps_count += chunk_size
        changes, replay.state, replay._key, outputs = self._compiled_replay_update(
            *self._replay_inputs(), plan
        )
        agent._adopt_updates(changes, chunk_size)
        return DPGTrainReport(*outputs)

    def _train_one_chunk(self, chunk_size, diagnostics):
        if isinstance(self.agent.replay_buffer, DeviceReplayBuffer):
            return self._train_from_replay(chunk_size, diagnostics)
        flags = self._chunk_flags(self.agent.train_steps_count, chunk_size, diagnostics)
        plan = self.agent._update_plan(flags)
        self.agent.train_steps_count += chunk_size
        data = self._sample_batch(chunk_size * self.agent.batch_size)
        if not self._updates_compiled:
            self._compile_updates(data)
        report = self._train_on_sample(data, plan)
        self._update_priorities(data, report)
        return report

    def _train_on_sample(self, data, plan):
        """Run a chunk on a host replay sample with one upload and one compiled call."""
        agent, normalizer = self.agent, self.agent.reward_normalizer
        inputs = (
            # `indexes` stays on the host for the priority write-back.
            {name: value for name, value in data.items() if name != "indexes"},
            None if normalizer is None else normalizer.take_pending(self._reward_rows),
        )
        changes, reward_state, (priorities, metrics, counts) = self._compiled_sample_update(
            agent._learner,
            None if normalizer is None else normalizer.rollout_state,
            jax.device_put(inputs),
            self._obs_stats(),
            plan,
        )
        agent._adopt_updates(changes, _updates_in(plan))
        if normalizer is not None:
            normalizer.rollout_state = reward_state
        return DPGTrainReport(metrics, counts, priorities)

    def _chunk_flags(self, updates_done, chunk_size, diagnostics):
        first = updates_done + 1
        return [
            self.agent._update_flags(step, diagnostics) for step in range(first, first + chunk_size)
        ]

    def _reachable_flags(self, chunk_size, diagnostics):
        """Flags of every chunk of this size that the schedule can reach, apart from resets."""
        for phase in chunk_phases(self.agent, chunk_size):
            yield [
                update._replace(reset=False)
                for update in self._chunk_flags(phase, chunk_size, diagnostics)
            ]

    # Pulses vary in length and start anywhere in the actor schedule, so the first use of a
    # program can come at any point of the run. All of them are compiled before the first update.
    def _compile_updates(self, data):
        """Rehearse the updates on a host replay sample."""
        agent = self.agent
        if agent.reward_normalizer is not None:
            # Records the queued rewards, so that the rehearsals below find none, and compiles the
            # program that a longer queue than usual needs later.
            agent.reward_normalizer.flush()
        with rehearsal(agent):
            for diagnostics in (False, True):
                for chunk_size in update_chunk_sizes(agent):
                    sample = resize_batch(data, chunk_size * agent.batch_size)
                    for flags in self._reachable_flags(chunk_size, diagnostics):
                        report = self._train_on_sample(sample, agent._update_plan(flags))
                agent._aggregate_train_reports([report, report])
        self._updates_compiled = True

    def _compile_replay_updates(self):
        """Compile the updates that sample a device replay.

        They consume the replay state, so they are lowered instead of called.
        """
        agent = self.agent
        inputs = self._replay_inputs()
        for diagnostics in (False, True):
            for chunk_size in update_chunk_sizes(agent):
                for flags in self._reachable_flags(chunk_size, diagnostics):
                    lowered = self._compiled_replay_update.lower(*inputs, agent._update_plan(flags))
                    lowered.compile()
            report = DPGTrainReport(
                *zeros_like_outputs(lowered.out_info[-1], agent._update_count.sharding)
            )
            agent._aggregate_train_reports([report, report])
        self._updates_compiled = True

    def _obs_stats(self):
        return self.agent._policy_update_obs_rms().stats if self.agent.obs_rms_norm else None

    def _replay_inputs(self):
        agent = self.agent
        return (
            agent._learner,
            agent.replay_buffer.state,
            agent.replay_buffer._key,
            self._obs_stats(),
            None if agent.reward_normalizer is None else agent.reward_normalizer.stats,
        )

    def _sample_batch(self, batch_size):
        if self.agent.prioritized_replay:
            return self.agent.replay_buffer.sample(
                batch_size,
                self.agent.prioritized_replay_beta0,
            )
        return self.agent.replay_buffer.sample(batch_size)

    def _update_priorities(self, data, report):
        if not self.agent.prioritized_replay:
            return
        self.agent.replay_buffer.update_priorities(
            data["indexes"], host_priority_values(report.new_priorities)
        )

    def _log_report(self, report, steps, logger_run):
        self.agent._last_log_step = steps
        metrics = report.metrics
        if self.agent.reward_normalizer is not None:
            metrics = {
                **metrics,
                "rollout/reward_scale": self.agent.reward_normalizer.scale,
            }
        metrics, counts = jax.device_get((metrics, report.metric_counts))
        for metric_name, metric_value in metrics.items():
            if metric_name in counts and counts[metric_name] == 0:
                continue
            logger_run.log_metric(metric_name, metric_value, steps)
