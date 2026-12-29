"""Contract of the off-policy update hot path, on CPU.

Author: ksjung (tinker495)
Why: issue #167 found that critic-only updates copied the unchanged actor and downloaded it to the
CPU acting mirror again. Issue #168 found that recording one reward scanned 256 rows and that every
update of a host replay took a second compiled call to prepare its batch.
What: each test names the behavior that it specifies. Expected values come from the published update
schedules (delayed policy updates of TD3, periodic fixed encoders of TD7), from NumPy versions of the
normalization formulas and from plain sequential applications of an algorithm's own pure update rule,
never from the output of the compiled path.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.optimizers import make_optimizer_factory
from jaxbl.core.env_protocols import PreparedEnvSpec, make_env_info
from jaxbl.core.normalization import FlashSACRewardNormalizer, RewardNormalizer
from jaxbl.DDPG import base_class
from jaxbl.DDPG.base_class import UpdateFlags
from model_builder.model_config import LayerConfig, MLPConfig, ResidualConfig
from replay_memory.flashbax_buffer import FlashbaxReplayBuffer

CPU = jax.devices("cpu")[0]
SPACE = {"unified_obs": [3]}
BATCH = 8
OBS = {"unified_obs": np.array([[0.1, -0.2, 0.3]], np.float32)}
MLP = MLPConfig((LayerConfig(8),))
FLASH = ResidualConfig("flashsac", (8,))
MODULES = {
    "DDPG": "DDPG.ddpg",
    "TD3": "TD3.td3",
    "SAC": "SAC.sac",
    "TQC": "TQC.tqc",
    "CrossQ": "CrossQ.crossq",
    "XQC": "XQC.xqc",
    "FlashSAC": "FlashSAC.flashsac",
    "TD7": "TD7.td7",
}


class IdleEnv:
    """Only describes itself: these tests feed the replay directly."""

    observation_space = SPACE
    action_space = SimpleNamespace(shape=(2,))

    def reset(self, **_):
        return {"unified_obs": np.zeros(3, np.float32)}, {}

    def step(self, action):
        raise AssertionError("the test does not roll out")

    def close(self):
        pass


class Builder:
    def prepare_envs(self, *, num_workers=1, seed=None):
        info = make_env_info(SPACE, [2], "continuous")
        return PreparedEnvSpec(IdleEnv(), IdleEnv(), info)


def transitions(rng, rows):
    obs = rng.normal(size=(rows, 3)).astype(np.float32)
    return {
        "actions": rng.uniform(-1, 1, (rows, 2)).astype(np.float32),
        "rewards": rng.normal(size=(rows, 1)).astype(np.float32),
        "obs_series": {
            "unified_obs": np.stack((obs, rng.normal(size=(rows, 3)).astype(np.float32)), axis=1)
        },
        "terminateds": (rng.random((rows, 1)) < 0.2).astype(np.float32),
    }


def update_inputs(batch):
    """The pure algorithm update takes each endpoint separately."""
    series = batch.pop("obs_series")
    batch["obses"] = jax.tree.map(lambda x: x[:, 0], series)
    batch["nxtobses"] = jax.tree.map(lambda x: x[:, 1], series)
    return batch


class ScriptedReplay:
    """Host replay that hands out a fixed random stream and remembers every sample."""

    def __init__(self, need):
        self.rng = np.random.default_rng(need.seed)
        self.prioritized = need.priority is not None
        self.samples = []

    def __len__(self):
        return 1000

    def add(self, *_, **__):
        pass

    def series_spec(self):
        return {"unified_obs": (1, 1)}

    def sample_series(self, rows, *_):
        data = transitions(self.rng, rows)
        if self.prioritized:
            data["weights"] = self.rng.uniform(0.1, 1, (rows, 1)).astype(np.float32)
            data["indexes"] = np.arange(rows)
        self.samples.append(data)
        return data

    def update_priorities(self, indexes, priorities):
        self.priorities = np.asarray(priorities)


def device_replay(need):
    """The GPU replay, stored on the CPU backend."""
    replay = FlashbaxReplayBuffer(replace(need, device=CPU, memory_backend="gpu"))
    rows = update_inputs(transitions(np.random.default_rng(0), 64))
    for row in range(64):
        obs, action, reward, next_obs, terminated = (
            jax.tree.map(lambda value, row=row: value[row : row + 1], rows[name])
            for name in ("obses", "actions", "rewards", "nxtobses", "terminateds")
        )
        replay.add(obs, action, reward[:, 0], next_obs, terminated[:, 0])
    return replay


def make_agent(name, *, compiled=True, replay=ScriptedReplay, **options):
    """A small agent. ``compiled`` skips compiling the update programs ahead of time."""
    cls = getattr(import_module(f"jaxbl.{MODULES[name]}"), name)
    maker = import_module(f"model_builder.flax.dpg.{name.lower()}_builder").model_builder_maker
    network = FLASH if name == "FlashSAC" else MLP
    defaults = {
        "policy_kwargs": {"actor_model": network, "critic_model": network},
        "batch_size": BATCH,
        "buffer_size": 128,
        "learning_starts": 0,
        "learning_rate": 1e-2,
        "seed": 5,
        "memory_backend": "gpu" if replay is device_replay else "cpu",
        "use_checkpointing": False,
        # The epsilon keeps rounding noise in gradients that are zero from becoming whole steps.
        "optimizer_factory": make_optimizer_factory("adam", eps=1e-3),
        "replay_factory": replay,
    }
    if name == "TD7":
        defaults["prioritized_replay"] = replay is ScriptedReplay
    with mock.patch.object(base_class, "select_replay_device", lambda *_, **__: CPU):
        agent = cls(Builder(), maker, **{**defaults, **options})
    agent.prepare_run(1000)
    agent.training_lifecycle._updates_compiled = compiled
    return agent


def assert_same(actual, expected):
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


def assert_close(actual, expected, rtol=1e-4, atol=1e-6):
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=rtol, atol=atol), actual, expected
    )


def leaves_changed(before, after):
    return any(
        old is not new
        for old, new in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True)
    )


def assert_live_action(agent, step):
    # Replay the same key and noise carries on a shallow copy, bypassing state selection.
    state = agent.get_behavior_state()
    with jax.transfer_guard("disallow"):
        obs = jax.device_put(OBS, agent.memory_device)
        expected = copy(agent)._policy_action_from_state(state, obs, False, step)
        actual = agent.actions(OBS, step, eval=False)
    assert isinstance(actual, np.ndarray)
    assert_same(actual, jax.device_get(expected))
    assert not leaves_changed(state, agent.get_behavior_state())
    return actual


# Author: ksjung (tinker495), adapted by Codex for #202. Acting arrays keep their identity between
# scheduled updates. TD7 switches its fixed encoder independently of its delayed policy.
@pytest.mark.parametrize(
    "name, options, updates_actor",
    [
        ("DDPG", {}, lambda step: True),
        ("TD3", {"policy_delay": 2}, lambda step: step % 2 == 0),
        ("CrossQ", {"policy_delay": 3}, lambda step: step % 3 == 0),
        ("SAC", {"actor_update_period": 2}, lambda step: step % 2 == 1),
        ("TQC", {"actor_update_period": 2}, lambda step: step % 2 == 1),
        ("FlashSAC", {"actor_update_period": 2}, lambda step: step % 2 == 1),
        ("XQC", {"policy_delay": 3}, lambda step: step % 3 == 1),
        ("TD7", {"policy_delay": 2, "target_network_update_freq": 5}, lambda step: step % 2 == 0),
    ],
)
def test_behavior_state_changes_only_on_scheduled_updates(name, options, updates_actor):
    agent = make_agent(name, **options)
    assert_live_action(agent, 1)
    for step in range(1, 11):
        before = agent.get_behavior_state()
        agent.train_step(step, 1)
        after = agent.get_behavior_state()
        assert leaves_changed(before["policy"], after["policy"]) == updates_actor(step)
        if name == "TD7":
            assert leaves_changed(before["actor_encoder"], after["actor_encoder"]) == (
                step % 5 == 0
            )
        assert_live_action(agent, step + 1)
        assert_live_action(agent, step + 1)


# Author: ksjung (tinker495), adapted by Codex for #202. A pulse replaces the acting arrays
# exactly when it contains at least one actor update.
@pytest.mark.parametrize(
    "period, pulse, expected",
    [(2, 4, [1, 2, 3, 4]), (4, 2, [1, 3]), (6, 4, [1, 2, 4])],
)
def test_behavior_state_follows_the_actor_schedule_across_pulses(period, pulse, expected):
    # Actor updates are 1, 1 + period, ...: with period 6 and pulses of 4, pulse 3 (9..12) has none.
    agent = make_agent("SAC", actor_update_period=period, gradient_steps=pulse, train_freq=pulse)
    assert_live_action(agent, 1)
    changed = []
    for index in range(1, 5):
        before = agent.get_behavior_state()
        agent.train_step(index, pulse)
        if leaves_changed(before, agent.get_behavior_state()):
            changed.append(index)
        assert_live_action(agent, index + 1)
    assert changed == expected


class Store:
    def save(self, path, state):
        self.state = jax.device_get(state)

    def restore(self, path):
        return self.state


# Author: ksjung (tinker495), adapted by Codex for #202. A shrink-and-perturb reset on a
# critic-only update and a checkpoint load must both affect the very next behavior action.
def test_actions_follow_resets_and_loads():
    agent = make_agent(
        "TD3", policy_delay=4, action_noise=0.0, scaled_by_reset=True, checkpoint_store=Store()
    )
    agent.reset_freq = 3
    agent.save_params("start")
    initial = agent.get_behavior_state()
    first = previous = assert_live_action(agent, 1)
    for step in range(1, 8):
        before = agent.get_behavior_state()
        agent.train_step(step, 1)
        changed = step in (3, 4, 6)
        assert leaves_changed(before, agent.get_behavior_state()) == changed
        action = assert_live_action(agent, step + 1)
        assert np.array_equal(action, previous) != changed
        previous = action
    agent.load_params("start")
    assert_same(agent.get_behavior_state(), initial)
    assert_same(assert_live_action(agent, 1), first)


# Author: Codex. Re-preparing DDPG and restoring FlashSAC used to strand their new counters
# on a different device from the action key and noise carried over from the previous action.
@pytest.mark.parametrize("name", ["DDPG", "FlashSAC"])
@pytest.mark.parametrize("replay", [ScriptedReplay, device_replay])
def test_action_carries_stay_together_after_prepare_or_restore(name, replay):
    agent = make_agent(name, replay=replay, checkpoint_store=Store())
    assert_live_action(agent, 1)
    if name == "DDPG":
        agent.prepare_run(2000)
        carries = (agent._ou_noise, agent._exploration_step, agent._exploration_steps)
    else:
        agent.save_params("start")
        agent.train_step(1, 1)
        agent.load_params("start")
        carries = (agent._noise, agent._noise_count, agent._noise_period)
    devices = jax.device_put(OBS, agent.memory_device)["unified_obs"].devices()
    assert all(value.devices() == devices for value in (agent._action_key, *carries))
    assert_live_action(agent, 2)


# Author: ksjung (tinker495), adapted by Codex for #202. Evaluation acts from the checkpoint
# snapshot and training from the live policy, and later updates leave the snapshot's values alone.
@pytest.mark.parametrize("name", ["TD3", "FlashSAC", "TD7"])
@pytest.mark.parametrize("replay", [ScriptedReplay, device_replay])
def test_snapshot_keeps_its_values_through_later_updates(name, replay):
    options = {"target_network_update_freq": 3} if name == "TD7" else {}
    agent = make_agent(name, replay=replay, use_checkpointing=True, **options)
    agent.train_step(1, 1)
    agent._checkpoint_update_snapshot()
    agent.ckpt._enabled = True
    frozen = jax.tree.map(np.array, agent.eval_snapshot)
    for step in range(2, 8):
        agent.train_step(step, 1)
    assert_same(agent.eval_snapshot, frozen)
    obs = jax.device_put(OBS, agent.memory_device)
    expected = agent._compiled_eval_actions(jax.device_put(frozen, agent.memory_device), obs)
    live = agent._compiled_eval_actions(agent.get_behavior_state(), obs)
    assert not np.array_equal(expected, live)
    with jax.transfer_guard("disallow"):
        evaluation = agent.actions(OBS, 8, eval=True)
    assert_same(evaluation, jax.device_get(expected))
    assert_live_action(agent, 8)
    with jax.transfer_guard("disallow"):
        evaluation = agent.actions(obs, 9, eval=True)
    assert isinstance(evaluation, jax.Array)
    assert_same(evaluation, expected)


# Author: ksjung (tinker495). Specifies TD7's fixed encoder: it holds the online encoder as it was at
# the last multiple of the target period, whatever the pulses in between.
@pytest.mark.parametrize("replay", [ScriptedReplay, device_replay])
def test_td7_fixed_encoder_holds_the_encoder_of_the_last_switch(replay):
    agent = make_agent("TD7", replay=replay, target_network_update_freq=4, policy_delay=3)
    expected = jax.tree.map(np.array, agent.fixed_actor_encoder_params)
    for step in range(1, 10):
        agent.train_step(step, 1)
        if step % 4 == 0:
            expected = jax.tree.map(np.array, agent.actor_encoder_params)
        assert_same(agent.fixed_actor_encoder_params, expected)


# Author: ksjung (tinker495). Specifies that a critic-only update hands back the very arrays of the
# policy and its optimizer (nothing is copied on the device), on host and device replay alike.
@pytest.mark.parametrize("replay", [ScriptedReplay, device_replay])
@pytest.mark.parametrize("name", ["TD3", "SAC", "TQC", "FlashSAC", "CrossQ", "XQC", "TD7"])
def test_critic_only_update_returns_no_copy_of_the_actor(name, replay):
    agent = make_agent(name, replay=replay)
    period, offset = agent._actor_schedule
    step = 1
    while (step - offset) % period == 0:
        agent.train_step(step, 1)
        step += 1
    actor = jax.tree.leaves((agent.policy_params, agent.opt_policy_state))
    critic = jax.tree.leaves(agent.critic_params)
    agent.train_step(step, 1)
    kept = jax.tree.leaves((agent.policy_params, agent.opt_policy_state))
    assert all(new is old for new, old in zip(kept, actor, strict=True))
    assert any(
        not np.array_equal(new, old)
        for new, old in zip(jax.tree.leaves(agent.critic_params), critic)
    )


# Author: ksjung (tinker495). Specifies the training semantics that the hot path must keep: a pulse
# equals the algorithm's pure update rule applied once per minibatch, in order, with one key split
# per update and the static flags of its 1-based step. The reference is that plain loop.
@pytest.mark.parametrize("pulses", [[1] * 4, [4]], ids=["1/1", "chunk"])
@pytest.mark.parametrize("name", MODULES)
def test_pulses_equal_sequential_updates(name, pulses):
    options = {"target_network_update_freq": 3} if name == "TD7" else {}
    if name in ("XQC", "FlashSAC"):
        options["reward_normalization"] = False
    agent = make_agent(name, gradient_steps=pulses[0], train_freq=pulses[0], **options)
    period, offset = agent._actor_schedule
    state, key = agent._train_state, agent._train_key
    update = jax.jit(agent._train_step, static_argnums=3)
    for index, updates in enumerate(pulses, start=1):
        agent.train_step(index, updates)
    rows = jax.tree.map(lambda *values: np.concatenate(values), *agent.replay_buffer.samples)
    rows.pop("indexes", None)
    rows = update_inputs(rows)
    for step in range(1, 5):
        batch = jax.tree.map(
            lambda value, step=step: value[(step - 1) * BATCH : step * BATCH], rows
        )
        if "weights" in batch:
            batch["weights"] = batch["weights"] / batch["weights"].max()
        key, update_key = jax.random.split(key)
        flags = UpdateFlags(actor=(step - offset) % period == 0, reset=False, diagnostics=False)
        state, _ = update(state, update_key, np.int32(step), flags, **batch)
    assert_close(agent._train_state, state)
    assert_same(agent._train_key, key)
    assert int(agent._update_count) == agent.train_steps_count == 4


def reference_returns(gamma, steps, workers):
    """Discounted returns per recorded step, for normalizers that clear them after an episode end."""
    returns, seen = np.zeros(workers), []
    for reward, terminated, truncated, active in steps:
        returns = np.where(active, gamma * returns + reward, returns)
        seen += list(returns[active])
        returns = np.where(active & (terminated | truncated), 0, returns)
    return returns, np.array(seen)


def reference_flashsac(gamma, steps, workers):
    """FlashSAC's published rule: a done drops the old return, and 1e-4 joins the variance weight."""
    returns, mean, variance, count, maximum = np.zeros(workers), 0.0, 1.0, 0.0, 0.0
    for reward, terminated, truncated, active in steps:
        keep = 1.0 - (terminated | truncated)
        returns = np.where(active, gamma * keep * returns + reward, returns)
        batch = returns[active]
        if not batch.size:
            continue
        total, delta = count + batch.size, batch.mean() - mean
        variance = (
            variance * (count + 1e-4)
            + batch.var() * batch.size
            + delta**2 * count * batch.size / total
        ) / total
        mean += delta * batch.size / total
        count, maximum = total, max(maximum, np.abs(batch).max())
    return returns, mean, variance, count, maximum


def recorded_steps(rng, steps, workers):
    """Rewards, episode ends and, for vector environments, inactive autoreset rows."""
    done = rng.random((2, steps, workers)) < 0.1
    active = rng.random((steps, workers)) > (0.2 if workers > 1 else 0)
    if workers > 1 and steps > 2:
        active[2] = False
    return [
        (reward, *flags, row)
        for reward, flags, row in zip(
            rng.normal(1, 2, (steps, workers)).astype(np.float32), done.swapaxes(0, 1), active
        )
    ]


def record_in_updates(normalizer, steps, size):
    """Record as a learner does: fold what is queued after every ``size`` steps."""
    fold = jax.jit(normalizer.fold)
    for start in range(0, len(steps), size):
        for step in steps[start : start + size]:
            normalizer.record(*step)
        pending = normalizer.take_pending(size)
        assert pending[0].shape[0] == size
        normalizer.rollout_state = fold(normalizer.rollout_state, pending)


# Author: ksjung (tinker495). Specifies the reward statistics for every way that a learner reads them:
# after each step, after 32, after a pulse with a partly filled queue (steps not divisible by the
# size) and through the long queue only (0). The reference computes float64 returns step by step;
# the moments of the base normalizer equal those of all returns pooled with its 1e-4 prior count.
@pytest.mark.parametrize("size", [1, 32, 0])
@pytest.mark.parametrize("workers", [1, 4])
def test_reward_statistics_match_the_formulas(workers, size):
    gamma, steps = 0.97, recorded_steps(np.random.default_rng(workers), 300, workers)
    base = RewardNormalizer(workers, gamma)
    flash = FlashSACRewardNormalizer(workers, gamma, normalized_G_max=5.0)
    for normalizer in (base, flash):
        if size:
            record_in_updates(normalizer, steps, size)
        else:
            for step in steps:
                normalizer.record(*step)

    returns, seen = reference_returns(gamma, steps, workers)
    prior, total = 1e-4, len(seen) + 1e-4
    mean = seen.sum() / total
    variance = (prior * (1 + mean**2) + ((seen - mean) ** 2).sum()) / total
    assert_close(base.rollout_state, (returns, mean, variance, total), rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(base.normalize(np.float32(3)), 3 / np.sqrt(variance), rtol=1e-3)

    expected = reference_flashsac(gamma, steps, workers)
    assert_close(flash.rollout_state, expected, rtol=1e-3, atol=1e-4)
    scale = max(np.sqrt(expected[2]), expected[4] / 5.0)
    np.testing.assert_allclose(flash.normalize(np.float32(3)), 3 / scale, rtol=1e-3)


# Author: ksjung (tinker495). Specifies #168's bitwise criterion: the statistics do not depend on how
# many steps a learner folds at once, whichever program records them. The reference records every
# step on its own, as a rollout with device rewards does.
@pytest.mark.parametrize("workers", [1, 4, 64])
@pytest.mark.parametrize("cls", [RewardNormalizer, FlashSACRewardNormalizer])
def test_reward_statistics_do_not_depend_on_the_queue_length(cls, workers):
    steps = recorded_steps(np.random.default_rng(7), 300, workers)
    single = cls(workers, 0.99)
    for step in steps:
        single.record(*map(jnp.asarray, step))
    for size in (1, 8, 32):
        folded = cls(workers, 0.99)
        record_in_updates(folded, steps, size)
        assert_same(folded.rollout_state, single.rollout_state)
    queued = cls(workers, 0.99)
    for step in steps:
        queued.record(*step)
    assert_same(queued.rollout_state, single.rollout_state)


# Author: ksjung (tinker495). Specifies that G_max is the largest absolute return ever seen and takes
# over the divisor once it exceeds normalized_G_max standard deviations.
def test_flashsac_divisor_is_clipped_by_the_largest_return():
    normalizer = FlashSACRewardNormalizer(1, 0.0, normalized_G_max=2.0)
    steps = [
        (np.float32([value]), *np.zeros((2, 1), bool), np.ones(1, bool)) for value in [0.0] * 99
    ]
    record_in_updates(normalizer, [*steps, (np.float32([-10.0]), *steps[0][1:])], 1)
    # Ninety-nine zeros and one -10 have a standard deviation just below 1; 10 / 2 is larger.
    np.testing.assert_allclose(normalizer.scale, 5.0, rtol=1e-6)


# Author: ksjung (tinker495). Specifies that steps which do not fit into the learner's fixed length
# are recorded before the others, and that a padded or empty queue records nothing else.
def test_a_longer_queue_keeps_its_order_and_padding_is_inert():
    steps = recorded_steps(np.random.default_rng(3), 40, 2)
    normalizer = FlashSACRewardNormalizer(2, 0.9)
    for step in steps:
        normalizer.record(*step)
    rows, valid = normalizer.take_pending(16)
    assert valid.all()
    assert_same(rows[:, 0], np.stack([step[0] for step in steps[-16:]]))
    state = normalizer.fold(normalizer.rollout_state, (rows, valid))
    assert_close(state, reference_flashsac(0.9, steps, 2), rtol=1e-3, atol=1e-4)
    empty = normalizer.take_pending(16)
    assert not empty[1].any()
    assert_same(normalizer.fold(state, empty), state)


# Author: ksjung (tinker495). Specifies that one pulse records the queued rewards, normalizes the
# minibatches with the statistics that include them, and trains, exactly as these steps do one after
# another. Five rewards are queued where a regular pulse has four, so one takes the longer route.
@pytest.mark.parametrize("replay", [ScriptedReplay, device_replay])
@pytest.mark.parametrize(
    "name, options",
    [
        ("FlashSAC", {}),
        ("XQC", {"prioritized_replay": True}),
        ("TD3", {"prioritized_replay": True, "obs_rms_norm": True, "reward_normalization": True}),
        ("SAC", {"obs_rms_norm": True}),
    ],
)
def test_pulse_records_normalizes_and_trains_in_order(name, options, replay):
    agent = make_agent(name, replay=replay, gradient_steps=4, train_freq=4, gamma=0.9, **options)
    buffer, rewards = agent.replay_buffer, [1.0, -2.0, 0.5, 3.0, 1.5]
    if agent.obs_rms_norm:
        seen = np.random.default_rng(1).normal(2, 3, (50, 3)).astype(np.float32)
        agent.obs_rms.update({"unified_obs": seen})
        agent._snapshot_action_normalizer()
    none, every = np.zeros(1, bool), np.ones(1, bool)
    if agent.reward_normalizer is not None:
        for reward in rewards:
            agent.reward_normalizer.record(np.float32([reward]), none, none)
    steps = [(np.array([reward]), none, none, every) for reward in rewards]
    if name == "FlashSAC":
        _, _, variance, _, maximum = reference_flashsac(0.9, steps, 1)
        scale = max(np.sqrt(variance), maximum / 5.0)
    else:
        returns = np.append(reference_returns(0.9, steps, 1)[1], 0)
        # The prior: mean 0, variance 1, weight 1e-4.
        weight = np.array([1.0] * 5 + [1e-4])
        mean = np.average(returns, weights=weight)
        scale = np.sqrt((weight @ (returns - mean) ** 2 + 1e-4) / weight.sum())

    # A device replay draws one minibatch per update; its new priorities steer the next draw.
    state, replay_key = getattr(buffer, "state", None), getattr(buffer, "_key", None)
    learner, key = agent._train_state, agent._train_key
    if replay is device_replay:
        state = jax.tree.map(jnp.copy, state)  # the pulse consumes the replay's own arrays
    agent.train_step(1, 4)

    update = jax.jit(agent._train_step, static_argnums=3)
    period, offset = agent._actor_schedule
    for step in range(1, 5):
        if replay is device_replay:
            replay_key, data = buffer._sample_series(state, replay_key, BATCH, 0.4)
        else:
            [sample] = buffer.samples
            data = jax.tree.map(lambda v, step=step: v[(step - 1) * BATCH : step * BATCH], sample)
        batch = update_inputs({field: value for field, value in data.items() if field != "indexes"})
        if "weights" in batch:
            batch["weights"] = batch["weights"] / batch["weights"].max()
        if agent.obs_rms_norm:
            # Fifty observations outweigh the 1e-4 prior by far; the tolerance covers it.
            for field in ("obses", "nxtobses"):
                value = np.asarray(batch[field]["unified_obs"])
                batch[field] = {"unified_obs": (value - seen.mean(0)) / seen.std(0)}
        if agent.reward_normalizer is not None:
            batch["rewards"] = np.asarray(batch["rewards"]) / np.float32(scale)
        key, update_key = jax.random.split(key)
        flags = UpdateFlags(actor=(step - offset) % period == 0, reset=False, diagnostics=False)
        learner, (priorities, *_) = update(learner, update_key, np.int32(step), flags, **batch)
        if agent.prioritized_replay and replay is device_replay:
            state = buffer._update_priorities(state, data["indexes"], priorities)
    assert_close(agent._train_state, learner, rtol=2e-3, atol=2e-4)


def compiled_calls(directory, run):
    """The functions that ``run`` calls compiled, in order; eager operations count as well."""
    with jax.profiler.trace(directory):
        run()
    [trace] = directory.rglob("*.xplane.pb")
    events = [
        event
        for plane in jax.profiler.ProfileData.from_file(str(trace)).planes
        for line in plane.lines
        for event in line.events
        if event.name.startswith("PjitFunction(")
    ]
    # JAX records every call as a pair of nested events.
    calls, end = [], 0.0
    for event in sorted(events, key=lambda event: event.start_ns):
        if event.start_ns >= end:
            calls.append(event.name.removeprefix("PjitFunction(").removesuffix(")"))
            end = event.start_ns + event.duration_ns
    return calls


# Author: ksjung (tinker495). Specifies the compilation boundary of AGENTS.md: recording a reward
# costs no compiled call, and an update takes exactly one, with every kind of batch preparation.
@pytest.mark.parametrize(
    "name, options",
    [
        ("FlashSAC", {}),
        ("XQC", {}),
        ("SAC", {}),
        ("TD3", {"prioritized_replay": True, "obs_rms_norm": True, "reward_normalization": True}),
    ],
)
def test_an_update_is_one_compiled_call(tmp_path, name, options):
    agent = make_agent(name, compiled=False, **options)

    def step(index):
        if agent.reward_normalizer is not None:
            agent.reward_normalizer.record(1.0, False, False)
        agent.train_step(index, 1)

    step(1)

    def steps():
        for index in range(2, 8):
            step(index)

    assert compiled_calls(tmp_path, steps) == ["_update_from_sample"] * 6


# Author: ksjung (tinker495). Specifies the bound of the reward queue: a regular pulse of up to 256
# steps, a full queue included, is recorded inside its one update call, and only a longer queue takes
# a second call first. The statistics equal those of recording every step on its own.
@pytest.mark.parametrize(
    "rows, expected",
    [
        (255, ["_update_from_sample"]),
        (256, ["_update_from_sample"]),
        (257, ["fold", "_update_from_sample"]),
    ],
)
def test_a_full_reward_queue_still_fits_into_the_update(tmp_path, rows, expected):
    agent = make_agent("FlashSAC", compiled=False, train_freq=256, gamma=0.99)
    first, *steps = recorded_steps(np.random.default_rng(rows), 1 + rows, 1)
    agent.reward_normalizer.record(*first)
    agent.train_step(1, 1)

    def pulse():
        for step in steps:
            agent.reward_normalizer.record(*step)
        agent.train_step(2, 1)

    assert compiled_calls(tmp_path, pulse) == expected
    single = FlashSACRewardNormalizer(1, 0.99)
    for step in [first, *steps]:
        single.record(*map(jnp.asarray, step))
    assert_same(agent.reward_normalizer.rollout_state, single.rollout_state)


# Author: ksjung (tinker495). Specifies that every program is compiled before the first update:
# nothing compiles later, whatever the phase of the actor schedule, the length of the reward queue
# or whether the pulse is logged, for a fresh agent as for one that continues from a checkpoint
# whose next update leaves the actor alone.
@pytest.mark.parametrize("loaded", [False, True])
@pytest.mark.parametrize("replay", [ScriptedReplay, device_replay])
def test_no_program_compiles_after_the_first_update(replay, loaded):
    compiles = []

    def listen(event, *_, **__):
        if event == "/jax/core/compile/backend_compile_duration":
            compiles.append(event)

    agent = make_agent("FlashSAC", compiled=False, replay=replay, log_interval=1)
    logger = SimpleNamespace(log_metric=lambda *_: None)
    if loaded:
        agent.train_steps_count = 1
        agent._restore_checkpoint_state(jax.device_get(agent._build_checkpoint_state()))
    agent.reward_normalizer.record(1.0, False, False)
    agent.train_step(1, 1, logger)
    jax.monitoring.register_event_duration_secs_listener(listen)
    try:
        for index in range(2, 9):
            for _ in range(index):
                agent.reward_normalizer.record(1.0, False, True)
            agent.train_step(index, 1, logger if index % 3 else None)
        seen = len(compiles)
        jax.jit(lambda value: value * 3 + seen)(np.float32(1))
    finally:
        jax.monitoring.unregister_event_duration_listener(listen)
    assert len(compiles) > seen, "the listener must see compiles"
    assert seen == 0
