"""Regression coverage for #210. Author: ksjung (tinker495).

The recorded transitions and sequential algorithm updates specify the samples and training results.
The series layout, gather count and scan dtypes come from the contract in #207.
"""

import re
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_offpolicy_hotpath import (
    BATCH,
    CPU,
    MLP,
    IdleEnv,
    assert_close,
    assert_same,
    make_agent,
    update_inputs,
)

from experiments.optimizers import make_optimizer_factory
from jaxbl.core.env_protocols import PreparedEnvSpec, make_env_info
from jaxbl.core.replay_batching import split_batch, transition_spec
from jaxbl.core.replay_protocol import (
    DeviceSeriesReplay,
    LocalReplayNeed,
    PriorityNeed,
    SelfPredictionReplayNeed,
    SeriesReplay,
)
from jaxbl.core.timeseries import LeafView, SeriesSpec, extract_obs_pair
from jaxbl.DDPG.ddpg import DDPG
from jaxbl.DQN.base_class import Q_Network_Family
from jaxbl.DQN.dqn import DQN
from model_builder.flax.dpg import ddpg_builder
from model_builder.flax.qnet import dqn_builder
from replay_memory.flashbax_buffer import FlashbaxReplayBuffer
from replay_memory.replay_factory import make_replay_buffer


def ring(n_step, prioritized, *, prediction_depth=None):
    need = dict(
        buffer_size=7,
        observation_space={"policy": (3,), "pixels": (3, 4, 1)},
        action_shape_or_n=1,
        n_step=n_step,
        priority=PriorityNeed(0.6, 0.0) if prioritized else None,
        memory_backend="gpu",
        device=CPU,
    )
    if prediction_depth is not None:
        return FlashbaxReplayBuffer(
            SelfPredictionReplayNeed(**need, prediction_depth=prediction_depth)
        )
    return FlashbaxReplayBuffer(LocalReplayNeed(**need))


def ring_obs(i):
    return {
        "policy": np.full((1, 3), i, np.float32),
        "pixels": np.full((1, 3, 4, 1), i, np.uint8),
    }


def fill_ring(replay):
    # Wrap twice. The observation after a timeout or termination differs from the reset.
    for t in range(24):
        end = t % 5 in (1, 4)
        replay.add(
            ring_obs(t), [t], [t], ring_obs(t + (100 if end else 1)), [t % 5 == 4], [t % 5 == 1]
        )
    if replay.priority is not None:
        rows = np.flatnonzero(replay.state.live)
        replay.update_priorities(rows, np.arange(1, len(rows) + 1, dtype=np.float32))


# Author: ksjung (tinker495). A new layout must preserve the RNG stream, PER metadata,
# returns and exact terminal observations even when the sampled window wraps around.
@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("n_step", [1, 3])
def test_series_matches_recorded_transitions(n_step, prioritized):
    replay = ring(n_step, prioritized)
    fill_ring(replay)
    assert isinstance(replay, SeriesReplay)
    spec = SeriesSpec.from_mapping(replay.series_spec())
    assert dict(spec) == {"policy": LeafView(), "pixels": LeafView()}
    sample = jax.jit(replay._sample_series, static_argnums=(2, 3))
    draw = jax.jit(replay._draw_rows, static_argnums=(2, 3))
    with jax.transfer_guard("disallow"):
        key, rows, info = draw(replay.state, replay._key, 128, 0.7)
        series_key, data = sample(replay.state, replay._key, 128, 0.7)
    assert_same(series_key, key)
    series = data["obs_series"]
    assert series["pixels"].shape == (128, 2, 3, 4, 1)
    assert series["pixels"].dtype == jnp.uint8
    # Row t % capacity contains the latest step t written to that slot.
    starts = 23 - (23 - np.asarray(rows)) % replay._times
    ends = starts.copy()
    for _ in range(n_step - 1):
        ends += ~np.isin(ends % 5, [1, 4])
    successors = ends + np.where(np.isin(ends % 5, [1, 4]), 100, 1)
    for states, times in zip(extract_obs_pair(series, spec), (starts, successors)):
        expected = jax.tree.map(lambda *x: np.concatenate(x), *map(ring_obs, times))
        assert_same(states, expected)
    steps = np.arange(n_step)
    rewards = np.where(steps <= (ends - starts)[:, None], starts[:, None] + steps, 0)
    expected = jnp.sum(jnp.asarray(rewards, jnp.float32) * 0.99 ** jnp.arange(n_step), axis=1)
    assert_same(
        {k: v for k, v in data.items() if k != "obs_series"},
        {
            **info,
            "actions": starts[:, None],
            "rewards": expected[:, None],
            "terminateds": (ends % 5 == 4)[:, None],
        },
    )
    # A truncated endpoint is exact even though the learner will bootstrap from it.
    assert np.any((successors >= 100) & (np.asarray(data["terminateds"][:, 0]) == 0))
    assert_same(replay.sample_series(128, 0.7), data)
    assert_same(replay._key, key)


# Author: ksjung (tinker495). Sequence padding repeats the last state, with K steps and K+1
# states. A uniform override on prioritized storage must omit both PER fields.
@pytest.mark.parametrize("prioritized", [False, True])
def test_series_sequences_and_uniform_override(prioritized):
    replay = ring(5, prioritized, prediction_depth=5)
    fill_ring(replay)
    _, expected = replay._sample_series_compiled(
        replay.state, replay._key, 32, 0.4, sequence_length=5
    )
    assert replay.series_spec(sequence_length=5) == {"policy": (1, None), "pixels": (1, None)}
    assert_same(replay.sample_series(32, sequence_length=5), expected)
    batch = replay.sample_series(32, uniform=True, sequence_length=3)
    assert set(batch) == {"obs_series", "filled", "actions", "rewards", "terminateds"}
    assert batch["obs_series"]["policy"].shape == (32, 4, 3)
    assert batch["filled"].shape == (32, 3)
    start = np.asarray(batch["actions"][:, 0, 0])
    for i, t in enumerate(start):
        values = [t]
        while len(values) <= 3:
            if values[-1] % 5 in (1, 4):
                values.extend([values[-1] + 100] * (4 - len(values)))
            else:
                values.append(values[-1] + 1)
        np.testing.assert_array_equal(batch["obs_series"]["policy"][i, :, 0], values)


# Author: ksjung (tinker495). A sequence replay can also supply transitions. Their return
# and successor must use n_step, even when the prediction window is longer.
def test_self_prediction_transition_uses_n_step():
    replay = ring(3, False, prediction_depth=5)
    for t in range(6):
        replay.add(ring_obs(t), [0], [1], ring_obs(t + 1), [False])
    # Exactly one complete window, so all draws start at state 0.
    data = replay.sample_series(1)
    np.testing.assert_allclose(data["rewards"], [[1 + 0.99 + 0.99**2]])
    np.testing.assert_array_equal(data["obs_series"]["policy"][0, :, 0], [0, 3])
    sequence = replay.sample_series(1, sequence_length=5)
    np.testing.assert_array_equal(sequence["obs_series"]["policy"][0, :, 0], np.arange(6))


# Author: ksjung (tinker495). A short prediction window cannot guarantee a longer
# transition. Reject such draws without sacrificing the original sequence warmup.
def test_self_prediction_rejects_transition_beyond_window():
    replay = ring(10, False, prediction_depth=5)
    fill_ring(replay)
    with pytest.raises(ValueError, match="n_step=10 exceeds prediction_depth=5"):
        replay.sample_series(1)
    assert replay.sample_series(1, sequence_length=5)["filled"].shape == (1, 5)


# Author: ksjung (tinker495). A device replay advertising series must have a pure sampler
# before the first update is traced, even if the instance shadows a class method.
def test_device_series_requires_compiled_sampler():
    replay = ring(1, False)
    assert isinstance(replay, DeviceSeriesReplay)
    with patch.object(replay, "_sample_series", None):
        with pytest.raises(TypeError, match="callable _sample_series"):
            transition_spec(replay)


# Author: ksjung (tinker495). #194: neither a traced input nor its bitcast may be copied
# unchanged. #210 also requires exactly one two-endpoint observation gather per key.
@pytest.mark.parametrize("prioritized", [False, True])
def test_series_gathers_once_without_copying_inputs(prioritized):
    replay = ring(3, prioritized)
    lowered = replay._sample_series_compiled.lower(replay.state, replay._key, 32, 0.4)
    for shape in ("3xf32", "3x4x1xui8"):
        pattern = rf"stablehlo.gather.*\(tensor<1x10x{shape}>, .*\) -> tensor<(.+)x{shape}>"
        assert re.findall(pattern, lowered.as_text()) == ["32x2"]
    entry = lowered.compile().as_text().split("\nENTRY ")[1]
    views = set(re.findall(r"(%\S+) = \S+ parameter\(", entry))
    assert views
    for name, operation, source in re.findall(r"(%\S+) = \S+ (bitcast|copy)\((%[^,)]+)", entry):
        if source in views:
            assert operation == "bitcast", f"{source} is copied"
            views.add(name)


class Builder:
    def __init__(self, shape=(3,), action_type="discrete"):
        self.action_type = action_type
        self.shape = shape

    def prepare_envs(self, **kwargs):
        info = make_env_info({"unified_obs": self.shape}, [2], self.action_type)
        return PreparedEnvSpec(IdleEnv(), IdleEnv(), info)


def device_replay(need):
    return FlashbaxReplayBuffer(replace(need, device=CPU, memory_backend="gpu"))


def fill_agent(agent):
    replay = agent.replay_buffer
    shape = agent.observation_space["unified_obs"]
    rng = np.random.default_rng(70)

    def obs():
        if len(shape) == 3:
            x = rng.integers(0, 256, (1, *shape), dtype=np.uint8)
        else:
            x = rng.normal(size=(1, *shape)).astype(np.float32)
        return {"unified_obs": x}

    now = obs()
    for i in range(32):
        nxt = obs()
        action = [[i % 2]] if isinstance(agent, Q_Network_Family) else [[0.2, -0.4]]
        replay.add(now, np.float32(action), np.float32([i % 3]), nxt, [False], [i % 7 == 0])
        now = nxt


def q_agent(replay):
    return DQN(
        Builder(),
        dqn_builder.model_builder_maker,
        policy_kwargs={"model": MLP},
        batch_size=BATCH,
        buffer_size=64,
        gradient_steps=2,
        n_step=3,
        memory_backend="cpu",
        use_checkpointing=False,
        optimizer_factory=make_optimizer_factory("adam", eps=1e-3),
        replay_factory=replay,
    )


class SeriesOnly:
    """Forwards to a host replay and fails on ``sample``. Methods of ferrb itself are read-only."""

    def __init__(self, replay):
        self.replay = replay
        self.series_drawn = 0

    def __getattr__(self, name):
        return getattr(self.replay, name)

    # Protocol checks do not see what ``__getattr__`` forwards.
    def __len__(self):
        return len(self.replay)

    def add(self, *args, **kwargs):
        return self.replay.add(*args, **kwargs)

    def update_priorities(self, *args, **kwargs):
        return self.replay.update_priorities(*args, **kwargs)

    def series_spec(self, **kwargs):
        return self.replay.series_spec(**kwargs)

    def sample_series(self, *args, **kwargs):
        self.series_drawn += 1
        return self.replay.sample_series(*args, **kwargs)

    def sample(self, *_, **__):
        raise AssertionError("legacy sample")


@contextmanager
def no_legacy_sample(agent):
    """Training inside may draw series only, and must draw some."""
    replay = agent.replay_buffer
    if isinstance(replay, DeviceSeriesReplay):
        assert not any(hasattr(replay, name) for name in ("sample", "_sample", "peek"))
        key = np.asarray(replay._key)
        yield
        assert not np.array_equal(key, replay._key)
        return
    spy = SeriesOnly(replay)
    with patch.object(agent, "replay_buffer", spy):
        yield
    assert spy.series_drawn > 0


# Author: ksjung (tinker495). Two actual DQN updates must equal sequential applications of
# the unchanged update rule on the legacy sample, including the device replay's second draw.
@pytest.mark.parametrize("factory", [make_replay_buffer, device_replay])
def test_dqn_trains_on_series(factory):
    agent = q_agent(factory)
    fill_agent(agent)
    replay = agent.replay_buffer
    assert agent._series_spec == SeriesSpec.from_mapping({"unified_obs": (1, 1)})
    if factory is device_replay:
        key = replay._key
        batches = []
        for _ in range(2):
            key, batch = replay._sample_series_compiled(replay.state, key, BATCH, 0.4)
            batches.append(update_inputs(batch))
    else:
        reference = q_agent(factory)
        fill_agent(reference)
        rows = reference.replay_buffer.sample(2 * BATCH)
        batches = [jax.tree.map(lambda x, i=i: x[i : i + BATCH], rows) for i in (0, BATCH)]
    state = agent._train_state
    update = jax.jit(agent._train_step, static_argnames="diagnostics")
    for step, batch in enumerate(batches, 1):
        state = update(*state, np.int32(step), None, **batch, diagnostics=False)[:3]
    with no_legacy_sample(agent):
        assert np.isfinite(agent.train_step(1, 2))
    assert_close(agent._train_state, state)
    if factory is device_replay:
        assert_same(replay._key, key)


# Author: ksjung (tinker495). Compare real host series against the same seeded legacy ferrb
# draws and sequential pure updates, including the delayed policy and PRNG schedules.
@pytest.mark.parametrize("name", ["TD3", "SAC", "TQC", "FlashSAC", "TD7"])
def test_dpg_trains_on_series(name):
    def build():
        agent = make_agent(
            name, replay=make_replay_buffer, gradient_steps=2, reward_normalization=False
        )
        fill_agent(agent)
        return agent

    agent, reference = build(), build()
    assert agent._series_spec == SeriesSpec.from_mapping({"unified_obs": (1, 1)})
    rows = reference.replay_buffer.sample(2 * BATCH)
    state, key = agent._train_state, agent._train_key
    update = jax.jit(agent._train_step, static_argnums=3)
    for step in (1, 2):
        batch = jax.tree.map(lambda x, step=step: x[(step - 1) * BATCH : step * BATCH], rows)
        key, subkey = jax.random.split(key)
        state, _ = update(state, subkey, np.int32(step), agent._update_flags(step, False), **batch)
    with no_legacy_sample(agent):
        assert np.isfinite(agent.train_step(1, 2))
    assert_same(agent._train_key, key)
    assert_close(agent._train_state, state)


class FrameReplay:
    def __init__(self, shift):
        self.shift = shift

    def series_spec(self, *, sequence_length=None):
        return {"unified_obs": (4, self.shift)}

    def sample_series(self, batch_size, beta=0.4, *, sequence_length=None, uniform=False):
        rng = np.random.default_rng(17)
        shape = (batch_size, 4 + self.shift, 36, 36, 1)
        return {
            "obs_series": {"unified_obs": rng.integers(256, size=shape, dtype=np.uint8)},
            "actions": np.zeros((batch_size, 1), np.float32),
            "rewards": np.ones((batch_size, 1), np.float32),
            "terminateds": np.zeros((batch_size, 1), np.float32),
        }


# Author: ksjung (tinker495). #207 requires raw frames in the scan, including with RMS.
# NumPy concatenation independently specifies both windows and the oldest-first order.
@pytest.mark.parametrize("shift", [1, 4])
@pytest.mark.parametrize("cls", [DQN, DDPG])
def test_compressed_frames_enter_the_scan_unchanged(cls, shift):
    replay = FrameReplay(shift)
    options = dict(
        batch_size=2,
        buffer_size=32,
        gradient_steps=2,
        use_checkpointing=False,
        optimizer_factory=make_optimizer_factory("adam"),
        memory_backend="cpu",
        replay_factory=lambda need: replay,
    )
    if cls is DQN:
        agent = DQN(
            Builder((36, 36, 4)),
            dqn_builder.model_builder_maker,
            policy_kwargs={"model": MLP},
            **options,
        )

        # Positive weights keep the ReLUs active and make different successors visible
        # in the mean target even at initialization.
        agent.target_params = jax.tree.map(lambda x: jnp.full_like(x, 0.01), agent.target_params)

        def run(data):
            batch = agent.training_lifecycle._prepare_batch(data, 2)
            return agent._chunk_scan(
                agent._train_state, agent._train_key, agent._update_count, batch, False
            )

    else:
        agent = DDPG(
            Builder((36, 36, 4), "continuous"),
            ddpg_builder.model_builder_maker,
            obs_rms_norm=True,
            policy_kwargs={"actor_model": MLP, "critic_model": MLP},
            **options,
        )
        seen = np.zeros((2, 36, 36, 4), np.float32)
        seen[1] = 200
        agent.obs_rms.update({"unified_obs": seen})
        plan = agent._update_plan([agent._update_flags(i, False) for i in (1, 2)])

        def run(data):
            return agent._update_from_sample(
                agent._learner, None, (split_batch(data, 2), None), agent._obs_stats(), plan
            )

    assert agent._series_spec["unified_obs"] == LeafView(4, shift)
    data = replay.sample_series(4)
    if cls is DDPG:
        data["actions"] = np.zeros((4, 2), np.float32)
    jaxpr = jax.make_jaxpr(run)(data).jaxpr
    [scan] = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == "scan"]
    [frames] = [v.aval for v in scan.invars if v.aval.ndim >= 6]
    assert frames.dtype == jnp.uint8
    assert frames.shape == ((2, 2) if cls is DQN else (2, 1, 2)) + (4 + shift, 36, 36, 1)
    pixels = data["obs_series"]["unified_obs"]

    def stack(start):
        return np.concatenate([pixels[:, start + i] for i in range(4)], -1)

    def whole(start):
        return {**data, "obs_series": {"unified_obs": np.stack((stack(0), stack(start)), axis=1)}}

    actual = jax.jit(run)(data)
    with patch.object(agent, "_series_spec", SeriesSpec.from_mapping({"unified_obs": (1, 1)})):
        compiled = jax.jit(lambda batch: run(batch))
        expected = compiled(whole(shift))
        assert_close(actual, expected)
        if cls is DQN:
            # Negative controls: a repeated state and an incorrectly overlapping successor.
            for start in (0,) if shift == 1 else (0, 1):
                changed = compiled(whole(start))
                assert not np.isclose(expected[-1][1], changed[-1][1], rtol=1e-4, atol=1e-6)


# Author: ksjung (tinker495). Until #214 the two self-prediction learners must receive
# flat (B, K+1, ...) sequences from both shared sampling paths and complete an update.
@pytest.mark.parametrize("name,factory", [("SPR", make_replay_buffer), ("BBF", device_replay)])
def test_self_prediction_still_trains_on_sequences(name, factory):
    cls = getattr(import_module(f"jaxbl.{name}.{name.lower()}"), name)
    maker = import_module(f"model_builder.flax.qnet.{name.lower()}_builder").model_builder_maker
    agent = cls(
        Builder((36, 36, 1)),
        maker,
        batch_size=2,
        buffer_size=64,
        categorial_bar_n=7,
        param_noise=False,
        policy_kwargs={"model": MLP},
        use_checkpointing=False,
        memory_backend="cpu",
        optimizer_factory=make_optimizer_factory("adam"),
        replay_factory=factory,
    )
    fill_agent(agent)
    assert np.isfinite(agent.train_step(1, 1))
    assert int(agent._update_count) == 1
