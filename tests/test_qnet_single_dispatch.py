"""An update of a Q-Net on a host replay is one compiled call.

Author: ksjung (tinker495)
Why: every update of a host replay took a second compiled call that prepared its batch, and a third
one with reward normalization, although the device had almost nothing to do in them. DPG learners do
all of it inside the update call since #168.
What: each test names the behavior that it specifies. The expected batch comes from the definitions:
weights over the largest weight of their minibatch, and rewards over the standard deviation of the
returns, recorded one step at a time. The expected update is the algorithm's own pure chunk function
on that batch, compiled on its own. The replays are the real host ones, compressed or not.
"""

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_ferrb_series_integration import FRAMES, ROOMY, fill
from test_offpolicy_hotpath import MLP, assert_same, compiled_calls
from test_offpolicy_series import Builder, SeriesOnly
from test_spr_bbf_series import Log, ShortCycleBBF

from experiments.optimizers import make_optimizer_factory
from jaxbl.core.normalization import RewardNormalizer
from replay_memory.replay_factory import make_replay_buffer

ROOT = Path(__file__).parents[1]
NAMES = ["DQN", "C51", "QRDQN", "IQN", "FQF", "SPR", "BBF"]
SEQUENCES = ("SPR", "BBF")
BATCH, SIDE, GAMMA = 4, 36, 0.9
OPTIONS = {
    "plain": {},
    "per": {"prioritized_replay": True, "compress_memory": True},
    "reward_norm": {"reward_normalization": True, "compress_memory": True},
    "per+reward_norm": {"prioritized_replay": True, "reward_normalization": True},
}


class Recorder(SeriesOnly):
    """The real host replay; remembers what it hands out and what is written back."""

    def __init__(self, need):
        super().__init__(make_replay_buffer(need))
        self.samples, self.written = [], []

    def sample_series(self, *args, **kwargs):
        self.samples.append(super().sample_series(*args, **kwargs))
        return self.samples[-1]

    def update_priorities(self, indexes, priorities):
        self.written.append((indexes, np.array(priorities)))
        super().update_priorities(indexes, priorities)


def make_agent(name, *, cls=None, **options):
    module = name.lower()
    maker = import_module(f"model_builder.flax.qnet.{module}_builder").model_builder_maker
    adam = make_optimizer_factory("adam", eps=1e-3)
    own = {
        "C51": {"categorial_bar_n": 7},
        "QRDQN": {"n_support": 8},
        "IQN": {"n_support": 8},
        "FQF": {"n_support": 8, "fqf_optimizer_factory": adam},
        "SPR": {"categorial_bar_n": 7, "param_noise": False},
        "BBF": {"categorial_bar_n": 7, "param_noise": False},
    }
    agent = (cls or getattr(import_module(f"jaxbl.{name}.{module}"), name))(
        Builder((SIDE, SIDE, FRAMES)),
        maker,
        **{
            "policy_kwargs": {"model": MLP},
            "batch_size": BATCH,
            "buffer_size": ROOMY,
            "gradient_steps": 2,
            "gamma": GAMMA,
            # SPR and BBF prioritize by default.
            "prioritized_replay": False,
            "memory_backend": "cpu",
            "use_checkpointing": False,
            "optimizer_factory": adam,
            "replay_factory": Recorder,
            **own.get(name, {}),
            **options,
        },
    )
    fill(agent.replay_buffer, SIDE, actions=2)
    return agent


def record(agent, steps, rng):
    """Record host steps, if the agent keeps reward statistics; returns them."""
    made = [
        (np.float32([rng.normal()]), np.array([step % 5 == 4]), np.array([step % 7 == 6]))
        for step in range(steps)
    ]
    if agent.reward_normalizer is not None:
        for step in made:
            agent.reward_normalizer.record(*step)
    return made


def prepared(agent, sample, updates, variance):
    """The batch of ``_chunk_scan``, by definition."""
    batch = {name: value for name, value in sample.items() if name != "indexes"}
    if "weights" in batch:
        rows = np.split(batch["weights"], updates)
        batch["weights"] = np.concatenate([weights / weights.max() for weights in rows])
    if variance is not None:
        batch["rewards"] = batch["rewards"].astype(np.float32) / np.sqrt(
            variance + np.float32(1e-8)
        )
    if not agent.flat_chunks:
        batch = jax.tree.map(lambda value: value.reshape(updates, BATCH, *value.shape[1:]), batch)
    return {**batch, "series_spec": agent._series_spec}


# Author: ksjung (tinker495). Specifies that moving the preparation into the update call changes no
# bit of what is learned, written back, logged or kept as reward statistics. Three rewards are queued
# where a regular pulse has one, so the older ones are recorded ahead of the call. DQN also compiles
# ahead of time as in a real run, which must leave no trace in any of these.
@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS)
@pytest.mark.parametrize("name", NAMES)
def test_an_update_equals_preparing_first(name, options):
    agent = make_agent(name, log_interval=1, **options)
    replay, updates = agent.replay_buffer, 2
    if name != "DQN":
        agent.training_lifecycle._compiled_horizons.add(agent._return_horizon(1))
    static = {"diagnostics": True}
    if name in SEQUENCES:
        static |= {"resets": (), "horizon": agent.n_step}
    chunk = jax.jit(agent._chunk_scan, static_argnames=tuple(static))
    learner = agent._train_state, agent._train_key, agent._update_count
    single, variance = RewardNormalizer(1, GAMMA), None
    rng = np.random.default_rng(3)

    for pulse in (1, 2):
        for step in record(agent, 3, rng):
            single.record(*map(jnp.asarray, step))
        log = Log()
        loss = agent.train_step(pulse, updates, log, 1)

        if agent.reward_normalizer is not None:
            variance = np.asarray(single.rms.vars["return"])
            assert_same(agent.reward_normalizer.rollout_state, single.rollout_state)
        batch = prepared(agent, replay.samples[-1], updates, variance)
        *learner, (qloss, target, priorities, metrics, _) = chunk(*learner, batch, **static)
        assert_same([agent._train_state, agent._train_key, agent._update_count], learner)
        assert_same(loss, qloss)
        logged = {metric: value for (metric, _), value in log.metrics.items()}
        expected = {"loss/qloss": qloss, "loss/targets": target, **metrics}
        assert_same({metric: logged[metric] for metric in expected}, expected)
        if agent.prioritized_replay:
            indexes, written = replay.written[-1]
            assert indexes is replay.samples[-1]["indexes"], "indexes never leave the host"
            assert_same(written, np.asarray(priorities).reshape(-1))
        assert len(replay.written) == (pulse if agent.prioritized_replay else 0)


# Author: ksjung (tinker495). Specifies the compilation and transfer boundaries of AGENTS.md: a pulse
# is one upload and one compiled call, with every kind of batch preparation, plus one download for
# the priorities if there are any. Nothing else crosses, and nothing compiles after the first pulse.
@pytest.mark.parametrize(
    "name, options",
    [(name, "per+reward_norm") for name in NAMES] + [("DQN", "plain"), ("SPR", "plain")],
)
def test_a_pulse_is_one_compiled_call(tmp_path, caplog, name, options):
    agent = make_agent(name, **OPTIONS[options])
    rng = np.random.default_rng(4)

    def pulse(index):
        record(agent, 1, rng)
        agent.train_step(index, 2)

    pulse(1)

    def pulses():
        for index in range(2, 7):
            pulse(index)

    with (
        mock.patch.object(jax, "device_put", wraps=jax.device_put) as put,
        mock.patch.object(jax, "device_get", wraps=jax.device_get) as get,
        jax.transfer_guard("disallow"),
        jax.log_compiles(),
    ):
        caplog.clear()
        assert compiled_calls(tmp_path, pulses) == ["_update_from_sample"] * 5
    assert not [entry for entry in caplog.records if "Compiling" in entry.getMessage()]
    assert put.call_count == 5
    assert get.call_count == (5 if agent.prioritized_replay else 0)


# Author: ksjung (tinker495). Specifies that every program is compiled before the first update that
# can need it: afterwards nothing compiles or transfers implicitly, whatever the length of the pulse
# or of the reward queue (257 steps are one more than it holds), and whether the pulse is logged.
@pytest.mark.parametrize("name", ["DQN", "FQF", "SPR"])
def test_pulses_of_any_length_compile_nothing_late(name, caplog):
    agent = make_agent(
        name,
        gradient_steps=1,
        max_updates_per_chunk=8,
        use_checkpointing=True,
        **OPTIONS["per+reward_norm"],
    )
    rng = np.random.default_rng(5)
    record(agent, 1, rng)
    agent.train_step(1, 1, Log(), 1)
    done = 1
    with jax.log_compiles(), jax.transfer_guard("disallow"):
        caplog.clear()
        for index, (updates, steps) in enumerate([(8, 5), (1, 1), (3, 0), (19, 257), (9, 2)], 2):
            record(agent, steps, rng)
            agent.train_step(index, updates, Log() if index % 2 else None, 1)
            done += updates
    assert not [entry for entry in caplog.records if "Compiling" in entry.getMessage()]
    assert int(agent._update_count) == done


# Author: ksjung (tinker495). BBF shortens its return bound at update 7 of a cycle of 40 (see
# ShortCycleBBF) and resets at update 40. Those two bring in new programs, once each: no other pulse
# compiles, neither with the short bound nor when the next cycle goes back to the long one.
def test_bbf_compiles_only_at_its_first_horizon_switch_and_reset(caplog):
    agent = make_agent(
        "BBF",
        cls=type("BBF", (ShortCycleBBF,), {}),
        gradient_steps=1,
        max_updates_per_chunk=4,
        use_checkpointing=True,
        **OPTIONS["per+reward_norm"],
    )
    rng = np.random.default_rng(6)
    compiled = []
    # Updates 1-6 have the long bound, 7-39 the short one, 40-46 the long one again.
    pulses = [1, 5, 1, 4, 3, 25, 1, 1, 5, 1, 9]
    with jax.log_compiles(), jax.transfer_guard("disallow"):
        for index, updates in enumerate(pulses, 1):
            record(agent, 2, rng)
            caplog.clear()
            agent.train_step(index, updates, Log() if index in (1, 4, 9) else None, 1)
            if any("Compiling" in entry.getMessage() for entry in caplog.records):
                compiled.append(int(agent._update_count))
    assert compiled == [1, 7, 40]
    assert int(agent._update_count) == sum(pulses)


# Author: ksjung (tinker495). The audit that found the second call must find none in a real run.
def test_the_audit_finds_one_dispatch_per_update(tmp_path):
    report = tmp_path / "report.json"
    command = (
        ".agents/skills/perf-audit/scripts/perf_audit.py qnet --algo DQN --env CartPole-v1"
        " --steps 700 --learning_starts 100 --batch 32 --per --reward_normalization --log_interval 100"
        " --logger none --eval_num 0 --skip_test --strict_transfers --strict_compiles --profile_steps 500:600"
    )
    subprocess.run(
        [sys.executable, *command.split(), "--profile_dir", tmp_path, "--json", report],
        cwd=ROOT,
        env={**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
    result = json.loads(report.read_text())
    calls = {item["function"]: item["calls"] for item in result["profile"]["functions"]}
    assert "_prepare_batch" not in calls
    assert calls["_update_from_sample"] == result["profile"]["update_steps"] > 0
    assert "multi_dispatch_per_update" not in result["diagnostics_not_checked"]
    assert "multi_dispatch_per_update" not in {item["code"] for item in result["diagnostics"]}
