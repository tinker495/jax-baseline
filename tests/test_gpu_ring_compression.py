"""Single-frame device replay (#217), exercised entirely on CPU.

Author: ksjung (tinker495). Full input stacks and independent NumPy slices specify the
bytes, including channel order, reset padding and the successor at an episode boundary.
"""

import re
from dataclasses import replace
from unittest.mock import patch

import ferrb
import jax
import numpy as np
import pytest
from test_gpu_ring_replay import primitives
from test_offpolicy_hotpath import MLP, assert_same
from test_offpolicy_series import Builder

from experiments.optimizers import make_optimizer_factory
from jaxbl.BBF.bbf import BBF
from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PriorityNeed,
    SelfPredictionReplayNeed,
)
from jaxbl.core.timeseries import LeafView, SeriesSpec
from jaxbl.DQN.dqn import DQN
from jaxbl.SPR.spr import SPR
from jaxbl.TD3.td3 import TD3
from model_builder.flax.dpg import td3_builder
from model_builder.flax.qnet import dqn_builder
from replay_memory.flashbax_buffer import FlashbaxReplayBuffer
from replay_memory.replay_factory import make_replay_buffer

CPU = jax.devices("cpu")[0]
SPACE = {"gray": (2, 3, 4), "rgb": (3, 2, 12), "state": (2,)}
CHANNELS = {"gray": 1, "rgb": 3}


def need(workers=1, horizon=1, length=None, prioritized=False, capacity=23, space=SPACE):
    options = dict(
        buffer_size=capacity * workers,
        observation_space=space,
        action_shape_or_n=2,
        worker_size=workers,
        n_step=horizon,
        gamma=0.5,
        priority=PriorityNeed(0.6, 1e-6) if prioritized else None,
        compress_observations=True,
        memory_backend="gpu",
        device=CPU,
    )
    if length is None:
        return LocalReplayNeed(**options)
    return SelfPredictionReplayNeed(**options, prediction_depth=length)


def stream(workers, count, *, plain_image=False):
    """Staggered episodes, including a life loss with and without a hidden no-op."""
    rng = np.random.default_rng(217)
    ids = np.arange(workers)

    def frame(key):
        return rng.integers(256, size=(workers, *SPACE[key][:2], CHANNELS[key]), dtype=np.uint8)

    def advance(key, pixels):
        return np.concatenate((pixels[..., CHANNELS[key] :], frame(key)), axis=-1)

    def state(t, stacks):
        result = {**stacks, "state": np.stack((ids, ids * 1000 + t), axis=1).astype(np.float32)}
        if plain_image:
            result["camera"] = frame("rgb")
        return result

    obs = state(0, {key: np.tile(frame(key), 4) for key in CHANNELS})
    for t in range(count):
        phase = (t + 3 * ids) % 19
        nxt = state(t + 1, {key: advance(key, obs[key]) for key in CHANNELS})
        action = np.stack((ids, np.full(workers, t)), axis=1).astype(np.float32)
        yield obs, action, np.float32((t + ids) % 5), nxt, np.isin(phase, [3, 9, 15]), phase == 17
        obs = {key: value.copy() for key, value in nxt.items()}
        for key in CHANNELS:
            reset = np.isin(phase, [3, 17])
            obs[key][reset] = np.tile(frame(key)[reset], 4)
            obs[key][phase == 15] = advance(key, nxt[key])[phase == 15]


def expected_series(history, worker, start, horizon, length):
    steps = []
    for transition in history[start : start + (length or horizon)]:
        steps.append(transition)
        if transition[4][worker] or transition[5][worker]:
            break
    expected = {}
    for key, obs in steps[0][0].items():
        frames = 4 if key in CHANNELS else 1
        prefix = np.split(obs[worker], frames, axis=-1)
        if length is None:
            tail = np.split(steps[-1][3][key][worker], frames, axis=-1)
            if horizon == 1:
                tail = tail[-1:]
        else:
            tail = [
                step[3][key][worker][..., -CHANNELS.get(key, obs.shape[-1]) :] for step in steps
            ]
            tail.extend([tail[-1]] * (length - len(steps)))
        expected[key] = np.stack(prefix + tail)
    return expected


# Author: ksjung (tinker495). Wrap both workers and time independently. Compare at the
# same start because overwritten history changes which starts remain eligible.
@pytest.mark.parametrize("workers,prioritized", [(1, False), (4, True)])
@pytest.mark.parametrize(
    "horizon,length", [(n, None) for n in (1, 2, 3, 4, 10)] + [(1, 5), (1, 10)]
)
def test_series_and_legacy_parity(workers, prioritized, horizon, length):
    request = need(workers, horizon, length, prioritized)
    replay = FlashbaxReplayBuffer(request)
    plain = FlashbaxReplayBuffer(replace(request, compress_observations=False))
    reference = ferrb.ReplayBuffer(
        48 * workers,
        SPACE,
        (2,),
        worker_size=workers,
        n_step=horizon,
        horizon=length,
        gamma=0.5,
        compress_observations=True,
        seed=217,
    )
    history = list(stream(workers, 76))
    for inputs in history:
        reference.add(*inputs)
        for ring in (replay, plain):
            ring.add(*jax.device_put(inputs, CPU))

    spec = replay.series_spec(sequence_length=length)
    assert spec == {
        "gray": (4, None if length else (1 if horizon == 1 else 4)),
        "rgb": (4, None if length else (1 if horizon == 1 else 4)),
        "state": (1, None if length else 1),
    }
    if hasattr(reference, "sample_series"):
        assert spec == reference.series_spec(sequence_length=length)
        reference_batch = reference.sample_series(8192, sequence_length=length)
    else:
        # ferrb 0.2 ships only the reconstructed stacks.
        reference_batch = (
            reference.sample_sequences(8192, length) if length else reference.sample(8192)
        )
    reference_rows = {
        tuple(action.reshape(-1)[:2]): i for i, action in enumerate(reference_batch["actions"])
    }
    legacy = jax.device_get(replay.peek(512))
    data = jax.device_get(replay.sample_series(512, sequence_length=length))
    assert "offsets" not in data
    actions = data["actions"].reshape(512, -1)[:, :2].astype(int)
    workers_drawn, starts = actions.T
    assert set(workers_drawn) == set(range(workers))
    rows = workers_drawn * plain._times + starts % plain._times
    whole = jax.jit(plain._read, static_argnums=2)(plain.state, jax.device_put(rows, CPU), length)
    assert_same({key: legacy[key] for key in whole}, whole)
    assert_same(
        {key: data[key] for key in data if key != "obs_series"},
        {key: legacy[key] for key in legacy if key not in ("obses", "nxtobses")},
    )
    selected = [reference_rows[tuple(a)] for a in actions]
    for key in reference_batch:
        if key in ("obses", "nxtobses", "obs_series"):
            expected = {k: v[selected] for k, v in reference_batch[key].items()}
            assert_same((data if key == "obs_series" else legacy)[key], expected)
        else:
            np.testing.assert_array_equal(data[key], reference_batch[key][selected])
    for worker, start in set(map(tuple, actions)):
        row = np.flatnonzero((workers_drawn == worker) & (starts == start))[0]
        expected = expected_series(history, worker, start, horizon, length)
        for key, frames in expected.items():
            np.testing.assert_array_equal(data["obs_series"][key][row], frames, strict=True)


# Author: ksjung (tinker495). A short ring must retire exactly the starts whose
# oldest frames were overwritten. Their PER leaves must lose their mass too.
@pytest.mark.parametrize("prioritized", [False, True])
def test_retire_overwritten_history_and_saturate(prioritized):
    request = replace(
        need(capacity=520, prioritized=prioritized, space={"pixels": (1, 1, 255)}), n_frames=255
    )
    replay = FlashbaxReplayBuffer(request)
    pixels = np.arange(850, dtype=np.uint8)
    stacks = np.lib.stride_tricks.sliding_window_view(np.pad(pixels, (254, 0), mode="edge"), 255)
    for t in range(840):
        obs, nxt = ({"pixels": stacks[i].reshape(1, 1, 1, 255)} for i in (t, t + 1))
        replay.add(obs, np.array([[0, t]]), np.ones(1), nxt, np.zeros(1, bool))
    state = jax.device_get(replay.state)
    np.testing.assert_array_equal(
        state.buf.experience["stack_depth"], np.full((1, 521), 255, np.uint8), strict=True
    )
    expected = np.arange(840 - 521 + 254, 839)
    np.testing.assert_array_equal(np.flatnonzero(state.live), np.sort(expected % 521))
    if prioritized:
        tree = state.buf.sum_tree_state
        np.testing.assert_array_equal(
            np.flatnonzero(tree.nodes[2**tree.tree_depth - 1 :]), np.flatnonzero(state.live)
        )
    batch = jax.device_get(replay.sample(512))
    times = batch["actions"][:, 1].astype(int)
    assert set(times) <= set(expected)
    np.testing.assert_array_equal(batch["obses"]["pixels"][:, 0, 0], stacks[times])
    np.testing.assert_array_equal(batch["nxtobses"]["pixels"][:, 0, 0], stacks[times + 1])


# Author: ksjung (tinker495). Both image rings must consume exactly one byte per
# grayscale pixel and slot. An unstacked camera and a vector keep their own layout.
def test_storage_and_mixed_keys():
    request = need(4, 3, capacity=64, space={"pixels": (84, 84, 4)})
    compact, plain = [
        FlashbaxReplayBuffer(replace(request, compress_observations=value)).state
        for value in (True, False)
    ]
    for ring, full, slots in (
        (compact.buf.experience, plain.buf.experience, 4 * 67),
        (compact.terminal, plain.terminal, 256),
    ):
        assert ring["obses"]["pixels"].nbytes == slots * 84 * 84
        assert full["obses"]["pixels"].nbytes == slots * 84 * 84 * 4
    mixed = FlashbaxReplayBuffer(need(space={**SPACE, "camera": (3, 2, 3)}))
    assert mixed.series_spec()["camera"] == (1, 1)
    history = list(stream(1, 18, plain_image=True))
    for inputs in history:
        mixed.add(*inputs)
    batch = jax.device_get(mixed.sample_series(64))
    for row, t in enumerate(batch["actions"][:, 1].astype(int)):
        assert_same(
            {k: v[row] for k, v in batch["obs_series"].items()},
            expected_series(history, 0, t, 1, None),
        )


# Author: ksjung (tinker495). #194 forbids standalone input copies, host control
# flow and extra compiles as masks, terminals and the ring cursor change.
@pytest.mark.parametrize("workers,prioritized", [(1, False), (4, True)])
def test_compiled_replay(workers, prioritized):
    replay = FlashbaxReplayBuffer(need(workers, 3, prioritized=prioritized))
    steps = [jax.device_put(inputs, CPU) for inputs in stream(workers, 50)]
    inputs = replay.prepare_add(*steps[0])
    calls = [
        (replay._add_compiled, (replay.state, (), *inputs)),
        (replay._sample_series_compiled, (replay.state, replay._key, 16, 0.4)),
        (replay._sample_compiled, (replay.state, replay._key, 16, 0.4)),
    ]
    for program, args in calls:
        lowered = program.lower(*args)
        entry = lowered.compile().as_text().split("\nENTRY ")[1]
        views = set(re.findall(r"(%\S+) = \S+ parameter\(", entry))
        assert views
        for name, op, source in re.findall(r"(%\S+) = \S+ (bitcast|copy)\((%[^,)]+)", entry):
            if source in views:
                assert op == "bitcast", f"{source} is copied"
                views.add(name)
    for program in (
        jax.make_jaxpr(replay._add)(replay.state, (), *inputs),
        jax.make_jaxpr(lambda s, k: replay._sample_series(s, k, 16, 0.4))(
            replay.state, replay._key
        ),
        jax.make_jaxpr(lambda s, k: replay._sample(s, k, 16, 0.4))(replay.state, replay._key),
    ):
        assert not {"while", "scan", "cond"} & primitives(program.jaxpr)
    with jax.transfer_guard("disallow"):
        for t, inputs in enumerate(steps):
            replay.add(*inputs)
            if t > 3:
                replay.sample_series(16)
                replay.sample(16)
    for program, _ in calls:
        assert program._cache_size() == 1


# Author: ksjung (tinker495). A masked dummy must not become a frame, even when
# the next real stack continues after life loss. Check staged and single inserts.
def test_masked_rows_and_flushes():
    request = need(4, 3, prioritized=True)
    staged, single = FlashbaxReplayBuffer(request), FlashbaxReplayBuffer(request)
    history = list(stream(4, 57))
    for t, step in enumerate(history):
        for ring in (staged, single):
            ring.add(*step)
            if t % 19 == 9:
                ring.add(*history[0], store_mask=np.zeros(4, bool))
        single.flush()
    assert_same(staged.state, single.state)
    batch = jax.device_get(staged.sample(256))
    for row, (worker, start) in enumerate(batch["actions"].astype(int)):
        assert start > 0
        for key, value in batch["obses"].items():
            np.testing.assert_array_equal(value[row], history[start][0][key][worker])


# Author: ksjung (tinker495). Both learner families must consume device series in
# a real compiled update, including TD3's delayed policy update on the second step.
@pytest.mark.parametrize("cls", [DQN, TD3])
def test_compressed_train_step(cls):
    def factory(request):
        return FlashbaxReplayBuffer(
            replace(request, memory_backend="gpu", device=CPU, compress_observations=True)
        )

    options = dict(
        batch_size=2,
        buffer_size=32,
        gradient_steps=2,
        use_checkpointing=False,
        optimizer_factory=make_optimizer_factory("adam"),
        memory_backend="cpu",
        replay_factory=factory,
    )
    shape = (36, 36, 4)
    if cls is DQN:
        agent = cls(
            Builder(shape),
            dqn_builder.model_builder_maker,
            policy_kwargs={"model": MLP},
            n_step=1,
            compress_memory=True,
            **options,
        )
    else:
        agent = cls(
            Builder(shape, "continuous"),
            td3_builder.model_builder_maker,
            policy_kwargs={"actor_model": MLP, "critic_model": MLP},
            n_step=3,
            **options,
        )
    replay = agent.replay_buffer
    spec = SeriesSpec.from_mapping(replay.series_spec())
    assert agent._series_spec == spec
    assert spec["unified_obs"] == LeafView(4, 1 if cls is DQN else 4)
    pixels = np.zeros((1, *shape), np.uint8)
    for i in range(16):
        nxt = np.concatenate((pixels[..., 1:], np.full_like(pixels[..., :1], i + 1)), -1)
        action = [[i % 2]] if cls is DQN else [[0.1, -0.2]]
        replay.add(
            {"unified_obs": pixels},
            np.float32(action),
            np.float32([i % 3]),
            {"unified_obs": nxt},
            np.array([i == 11]),
        )
        pixels = nxt
    assert np.isfinite(agent.train_step(1, 2))
    assert int(agent._update_count) == 2


# Author: ksjung (tinker495). A hidden no-op makes a terminal frame part of
# later stacks. Evicting its slot must retire those starts in both samplers.
def test_terminal_eviction_across_life_losses():
    workers, count, horizon = 16, 61, 3
    request = need(workers, horizon, capacity=48, prioritized=True, space={"pixels": (1, 1, 4)})
    replay = FlashbaxReplayBuffer(request)
    ids = np.arange(workers)

    def obs(t):
        frames = np.maximum(0, 2 * t + np.arange(-3, 1)) + ids[:, None]
        return {"pixels": frames.astype(np.uint8)[:, None, None, :]}

    for t in range(count):
        actions = np.stack((ids, np.full(workers, t)), axis=1)
        replay.add(obs(t), actions, ids, obs(t + 0.5), np.ones(workers, bool))
    # The oldest retained terminal is at 61 - 256/16 = 45. A four-frame
    # stack after two consecutive no-ops still uses the terminal two steps ago.
    expected = np.arange(47, count - horizon)
    starts = np.flatnonzero(replay.state.live)
    np.testing.assert_array_equal(np.sort(starts % 51), np.repeat(np.sort(expected % 51), workers))
    for uniform in (False, True):
        batch = jax.device_get(replay.sample_series(512, uniform=uniform))
        worker, t = batch["actions"].astype(int).T
        assert set(t) <= set(expected)
        expected_frames = 2 * t[:, None] + worker[:, None] + np.r_[-3:1, -2:2]
        np.testing.assert_array_equal(
            batch["obs_series"]["pixels"].reshape(512, 8), expected_frames
        )


def pixel_step(current, successor, done=False):
    def obs(values):
        return {"pixels": np.array(values, np.uint8).reshape(1, 1, 1, 4)}

    return (
        obs(current),
        np.zeros((1, 2), np.float32),
        np.ones(1, np.float32),
        obs(successor),
        np.array([done]),
    )


# Author: ksjung (tinker495). ferrb requires RepeatFirst at a fresh start and
# three shared frames at each shift, even for a terminal successor. Arbitrary
# four-channel data must never silently pass as a stack.
@pytest.mark.parametrize(
    "prior,obs,nxt",
    [
        (False, [1, 1, 1, 1], [7, 8, 9, 10]),
        (False, [1, 2, 3, 4], [2, 3, 4, 5]),
        (True, [6, 7, 8, 9], [7, 8, 9, 10]),
        (False, [0, 0, 0, 1], [0, 0, 1, 2]),
        (False, [1, 2, 3, 4], [5, 6, 7, 8]),
    ],
    ids=["terminal", "first", "jump", "zero-pad", "rgba"],
)
def test_reject_broken_frame_stream(prior, obs, nxt):
    replay = FlashbaxReplayBuffer(need(space={"pixels": (1, 1, 4)}))
    good = pixel_step([1, 1, 1, 1], [1, 1, 1, 2])
    if prior:
        replay.add(*good)
    replay.add(*pixel_step(obs, nxt, done=True))
    replay.add(*good)
    message = "frame stack neither continues the previous step nor repeats its reset frame"
    with pytest.raises(ValueError, match=message):
        replay.sample(1)
    with pytest.raises(ValueError, match=message):
        replay.sample_series(1)


# Author: ksjung (tinker495). A late violation must survive later valid additions
# until a host size check. Masked rows are ignored and clear starts a new stream.
def test_frame_validation_stays_on_device_between_size_checks():
    replay = FlashbaxReplayBuffer(need(space={"pixels": (1, 1, 4)}))
    good = jax.device_put(pixel_step([1, 1, 1, 1], [1, 1, 1, 2], done=True), CPU)
    bad = jax.device_put(pixel_step([1, 1, 1, 1], [9, 9, 9, 9]), CPU)
    replay.add(*good)
    replay.add(*bad, store_mask=jax.device_put(np.array([False]), CPU))
    replay.sample(1)
    replay.sample_series(1)
    with jax.transfer_guard("disallow"), patch("jax.device_get", side_effect=AssertionError):
        replay.add(*good)
        replay.sample(1)
        replay.sample_series(1)
        replay.add(*bad)
        replay.add(*good)
    with pytest.raises(ValueError, match="frame stack"):
        len(replay)
    with pytest.raises(ValueError, match="frame stack"):
        replay.sample(1)
    replay.clear()
    assert len(replay) == 0


# Author: ksjung (tinker495). Each of 32 workers can write a terminal per
# step. Retain the full window, two reserve steps and six possible history
# rows (three previous frames, each separated by a reset-only step).
def test_terminal_capacity_reserves_stack_history():
    request = need(32, 3, capacity=64, space={"pixels": (1, 1, 4)})
    replay = FlashbaxReplayBuffer(request)
    assert replay.state.terminal["obses"]["pixels"].shape == (32 * (4 + 2 + 6), 1, 1, 1)


# Author: ksjung (tinker495). Device replay supports multi-worker compressed
# requests for transitions and self-prediction. Substitute CPU only at allocation.
@pytest.mark.parametrize("length", [None, 5])
def test_factory_routes_compressed_device_replay(length):
    request = replace(need(4, length=length, space={"pixels": (2, 2, 9)}), n_frames=3, device=None)
    with patch(
        "replay_memory.flashbax_buffer.FlashbaxReplayBuffer",
        side_effect=lambda config: FlashbaxReplayBuffer(replace(config, device=CPU)),
    ):
        replay = make_replay_buffer(request)
    assert replay.series_spec(sequence_length=length) == {"pixels": (3, None if length else 1)}
    assert replay.state.buf.experience["obses"]["pixels"].shape == (4, 23 + (length or 1), 2, 2, 3)


# Author: ksjung (tinker495). Use each learner's own replay request. SPR's
# five-step prediction and BBF's ten-step return must both include the full
# first stack and one new frame per subsequent observation.
@pytest.mark.parametrize("learner,length", [(SPR, 5), (BBF, 10)])
def test_self_prediction_compressed_replay(learner, length):
    agent = learner(
        Builder((36, 36, 4)),
        None,
        _init_setup_model=False,
        compress_memory=True,
        batch_size=2,
        buffer_size=32,
        memory_backend="cpu",
        use_checkpointing=False,
        optimizer_factory=make_optimizer_factory("adam"),
        replay_factory=lambda request: FlashbaxReplayBuffer(
            replace(request, memory_backend="gpu", device=CPU)
        ),
    )
    replay = agent.replay_buffer

    def obs(t):
        channels = np.maximum(0, t + np.arange(-3, 1)).astype(np.uint8)
        return {"unified_obs": np.broadcast_to(channels, (1, 36, 36, 4))}

    for t in range(length + 1):
        replay.add(obs(t), np.zeros((1, 1)), np.ones(1), obs(t + 1), np.zeros(1, bool))
    # Only the first start is complete.
    data = replay.sample_series(2, sequence_length=length)
    series = np.asarray(data["obs_series"]["unified_obs"])
    assert series.shape == (2, length + 4, 36, 36, 1)
    np.testing.assert_array_equal(series[0, :, 0, 0, 0], np.maximum(0, np.arange(-3, length + 1)))
    whole = np.asarray(replay.sample(2)["obses"]["unified_obs"])
    np.testing.assert_array_equal(
        whole[0], np.concatenate([obs(t)["unified_obs"] for t in range(length + 1)])
    )
