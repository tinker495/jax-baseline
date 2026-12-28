"""Contract of the off-policy update hot path, on CPU.

Author: ksjung (tinker495)
Why: issue #167 found that critic-only updates copied the unchanged actor and downloaded it to the
CPU acting mirror again.
What: each test names the behavior that it specifies. Expected values come from the published update
schedules (delayed policy updates of TD3, periodic fixed encoders of TD7) and from plain sequential
applications of an algorithm's own pure update rule, never from the output of the compiled path.
"""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from experiments.optimizers import make_optimizer_factory
from jaxbl.core.env_protocols import PreparedEnvSpec, make_env_info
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
    return {
        "obses": {"unified_obs": rng.normal(size=(rows, 3)).astype(np.float32)},
        "actions": rng.uniform(-1, 1, (rows, 2)).astype(np.float32),
        "rewards": rng.normal(size=(rows, 1)).astype(np.float32),
        "nxtobses": {"unified_obs": rng.normal(size=(rows, 3)).astype(np.float32)},
        "terminateds": (rng.random((rows, 1)) < 0.2).astype(np.float32),
    }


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

    def sample(self, rows, *_):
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
    rows = transitions(np.random.default_rng(0), 64)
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
        "memory_backend": "cpu",
        "use_checkpointing": False,
        "optimizer_factory": make_optimizer_factory("adam", eps=1e-8),
        "replay_factory": replay,
    }
    if name == "TD7":
        defaults["prioritized_replay"] = replay is ScriptedReplay
    agent = cls(Builder(), maker, **{**defaults, **options})
    agent.prepare_run(1000)
    agent.training_lifecycle._updates_compiled = compiled
    return agent


@pytest.fixture
def mirror(monkeypatch):
    """Acting on the CPU as beside an accelerator; counts the downloads of acting parameters."""
    copies = []
    copy = base_class.copy_to_host_device

    def counted(tree, device):
        if isinstance(tree, dict):  # the acting state; PRNG keys and noise carries are not dicts
            copies.append(jax.tree.map(np.array, tree))
        return copy(tree, device)

    monkeypatch.setattr(base_class, "host_acting_device", lambda: CPU)
    monkeypatch.setattr(base_class, "copy_to_host_device", counted)
    return copies


def assert_same(actual, expected):
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


def assert_close(actual, expected, rtol=1e-4, atol=1e-6):
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=rtol, atol=atol), actual, expected
    )


# Author: ksjung (tinker495). Specifies #167: the CPU mirror is downloaded after an update that
# changed the acting parameters and never otherwise, and always holds the live values. TD3, CrossQ
# and TD7 delay the policy to every d-th update; the SAC family and XQC start with an actor update.
# TD7 also acts through a fixed encoder that switches on its own period (here 5, with d = 2).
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
        (
            "TD7",
            {"policy_delay": 2, "target_network_update_freq": 5},
            lambda step: step % 2 == 0 or step % 5 == 0,
        ),
    ],
)
def test_mirror_is_refreshed_only_when_acting_parameters_changed(
    mirror, name, options, updates_actor
):
    agent = make_agent(name, **options)
    agent.actions(OBS, 1)
    assert len(mirror) == 1  # the initial parameters
    refreshed = []
    for step in range(1, 11):
        agent.train_step(step, 1)
        before = len(mirror)
        agent.actions(OBS, step + 1)
        agent.actions(OBS, step + 1)
        assert len(mirror) - before <= 1
        if len(mirror) > before:
            refreshed.append(step)
        assert_same(mirror[-1], jax.device_get(agent.get_behavior_state()))
    assert refreshed == [step for step in range(1, 11) if updates_actor(step)]


# Author: ksjung (tinker495). Specifies #167 for pulses of several updates: one download follows a
# pulse that holds an actor update, however many it holds, and none follows a pulse without one.
@pytest.mark.parametrize(
    "period, pulse, expected",
    [(2, 4, [1, 2, 3, 4]), (4, 2, [1, 3]), (6, 4, [1, 2, 4])],
)
def test_mirror_follows_the_actor_schedule_across_pulses(mirror, period, pulse, expected):
    # Actor updates are 1, 1 + period, ...: with period 6 and pulses of 4, pulse 3 (9..12) has none.
    agent = make_agent("SAC", actor_update_period=period, gradient_steps=pulse, train_freq=pulse)
    agent.actions(OBS, 1)
    refreshed = []
    for index in range(1, 5):
        agent.train_step(index, pulse)
        before = len(mirror)
        agent.actions(OBS, index + 1)
        refreshed += [index] * (len(mirror) - before)
    assert refreshed == expected


# Author: ksjung (tinker495). Specifies that a shrink-and-perturb reset, which rewrites the policy on
# a critic-only update, and a checkpoint load both reach the mirror.
def test_mirror_follows_resets_and_loads(mirror):
    class Store:
        def save(self, path, state):
            self.state = jax.device_get(state)

        def restore(self, path):
            return self.state

    agent = make_agent("TD3", policy_delay=4, scaled_by_reset=True, checkpoint_store=Store())
    agent.reset_freq = 3
    agent.save_params("start")
    agent.actions(OBS, 1)
    refreshed = []
    for step in range(1, 8):
        agent.train_step(step, 1)
        before = len(mirror)
        agent.actions(OBS, step + 1)
        refreshed += [step] * (len(mirror) - before)
    assert refreshed == [3, 4, 6]
    agent.load_params("start")
    agent.actions(OBS, 1)
    assert len(mirror) == 5
    assert_same(mirror[-1], mirror[0])


# Author: ksjung (tinker495). Specifies that evaluation acts from the checkpoint snapshot and training
# from the live policy, and that later updates leave the snapshot's values alone.
@pytest.mark.parametrize("name", ["TD3", "FlashSAC", "TD7"])
@pytest.mark.parametrize("replay", [ScriptedReplay, device_replay])
def test_snapshot_keeps_its_values_through_later_updates(mirror, name, replay):
    options = {"target_network_update_freq": 3} if name == "TD7" else {}
    agent = make_agent(name, replay=replay, use_checkpointing=True, **options)
    agent.train_step(1, 1)
    agent._checkpoint_update_snapshot()
    agent.ckpt._enabled = True
    frozen = jax.tree.map(np.array, agent.eval_snapshot)
    for step in range(2, 8):
        agent.train_step(step, 1)
    assert_same(agent.eval_snapshot, frozen)
    agent.actions(OBS, 8, eval=True)
    assert_same(mirror[-1], frozen)
    agent.actions(OBS, 8)
    assert_same(mirror[-1], jax.device_get(agent.get_behavior_state()))
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(jax.tree.leaves(mirror[-1]), jax.tree.leaves(frozen))
    )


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
