"""SPR and BBF read their sequences from ``obs_series`` (#214, part of #173).

Author: ksjung (tinker495)
Why: both learners expanded a whole chunk of stacked sequences to float32 and augmented every step of
it before their scan, although an update of BBF reads 6 or 7 of its 11 steps.
What: each test names the behavior that it specifies. The expected observations come from a NumPy
version of the augmentation (random shift by zero padding and cropping, then a random intensity) that
looks at one image at a time. It fixes the random stream: a key per sequence, split into shifts and
intensities, each split over all K + 1 steps. The two layouts of a sequence are built by hand from the
same frames, so that an update must not tell them apart.
"""

import inspect
from importlib import import_module
from itertools import pairwise
from unittest.mock import Mock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_offpolicy_hotpath import CPU, MLP, assert_close, assert_same
from test_offpolicy_series import Builder, device_replay, fill_agent, q_agent

from experiments.optimizers import make_optimizer_factory
from jaxbl.BBF.bbf import BBF
from jaxbl.core.replay_batching import transition_spec
from jaxbl.core.replay_protocol import DeviceSeriesReplay, SeriesReplay
from jaxbl.core.timeseries import LeafView, SeriesSpec
from jaxbl.DQN import base_class
from replay_memory.flashbax_buffer import FlashbaxReplayBuffer
from replay_memory.replay_factory import make_replay_buffer

BATCH, SIZE, FRAMES, DEPTH = 3, 36, 4, 5
KEY = "unified_obs"
COMPRESSED = SeriesSpec.from_mapping({KEY: (FRAMES, None)})
STACKED = SeriesSpec.from_mapping({KEY: (1, None)})


def frame_batch(rows, steps):
    """Random sequences as single frames, and the same as whole stacks padded the legacy way."""
    rng = np.random.default_rng(rows * 100 + steps)
    frames = rng.integers(0, 256, (rows, steps + FRAMES, SIZE, SIZE, 1), dtype=np.uint8)
    # Ends after the first step, around the prediction depth, and not at all.
    lengths = np.resize([1, DEPTH - 1, steps, 2, DEPTH, steps - 1], rows)
    states = np.minimum(np.arange(steps + 1), lengths[:, None])
    stacks = np.stack(
        [
            [np.concatenate([row[p + i] for i in range(FRAMES)], axis=-1) for p in positions]
            for row, positions in zip(frames, states)
        ]
    )
    batch = {
        "actions": rng.integers(0, 2, (rows, steps, 1)).astype(np.float32),
        "rewards": rng.normal(size=(rows, steps)).astype(np.float32),
        "terminateds": (np.arange(steps) == lengths[:, None] - 1).astype(np.float32),
        "filled": np.arange(steps) < lengths[:, None],
        "weights": rng.uniform(0.1, 1, rows).astype(np.float32),
    }
    # Frames past the end of a sequence belong to nobody. Reading one must show.
    for row, length in zip(frames, lengths):
        row[length + FRAMES :] = 255
    return batch, frames, stacks


class FrameReplay:
    """Host replay that hands out ``frame_batch`` in one of the two layouts."""

    def __init__(self, window):
        self.window = window
        self.lengths = []
        self.priorities = []

    def __len__(self):
        return 1000

    def add(self, *_, **__):
        raise AssertionError("the test does not roll out")

    def sample(self, *_, **__):
        raise AssertionError("legacy sample")

    def series_spec(self, *, sequence_length=None):
        return {KEY: (self.window, 1 if sequence_length is None else None)}

    def sample_series(self, batch_size, beta=0.4, *, sequence_length=None, uniform=False):
        self.lengths.append(sequence_length)
        batch, frames, stacks = frame_batch(batch_size, sequence_length)
        series = stacks if self.window == 1 else frames
        return {**batch, "obs_series": {KEY: series}, "indexes": np.arange(batch_size)}

    def update_priorities(self, indexes, priorities):
        self.priorities.append(np.asarray(priorities))


class Log:
    def __init__(self):
        self.metrics = {}

    def log_metric(self, name, value, step):
        self.metrics[name, step] = np.asarray(value)

    def log_histogram(self, *_):
        pass


def make_agent(name, factory, *, cls=None, compute_dtype="float32", **options):
    module = name.lower()
    maker = import_module(f"model_builder.flax.qnet.{module}_builder").model_builder_maker
    cls = cls or getattr(import_module(f"jaxbl.{name}.{module}"), name)
    return cls(
        Builder((SIZE, SIZE, FRAMES)),
        maker,
        **{
            "batch_size": BATCH,
            "buffer_size": 64,
            "gradient_steps": 2,
            "categorial_bar_n": 7,
            "param_noise": False,
            "policy_kwargs": {"model": MLP, "compute_dtype": compute_dtype},
            "use_checkpointing": False,
            "log_interval": 1,
            "memory_backend": "cpu",
            "optimizer_factory": make_optimizer_factory("adam", eps=1e-3),
            "replay_factory": factory,
            **options,
        },
    )


@pytest.fixture(scope="module")
def agents():
    """One untrained agent per algorithm and return length; the pure tests only read it."""
    made = {}

    def get(name, n_step):
        if (name, n_step) not in made:
            made[name, n_step] = make_agent(name, lambda need: FrameReplay(FRAMES), n_step=n_step)
        return made[name, n_step]

    return get


def reference_image(image, shift_key, intensity_key):
    height, width, _ = image.shape
    padded = np.pad(image.astype(np.float32) / np.float32(255), ((4, 4), (4, 4), (0, 0)))
    top, left = (
        int(jax.random.randint(key, (), 0, 9)) for key in jax.random.split(shift_key, 3)[:2]
    )
    noise = np.clip(np.asarray(jax.random.normal(intensity_key, (1, 1, 1))), -2, 2)
    return padded[top : top + height, left : left + width] * (1 + np.float32(0.05) * noise)


# Author: ksjung (tinker495). Specifies which observations an update reads: step 0, the steps
# 1..prediction_depth, and the step after the last one of the return. Both layouts give the same
# bits. Steps past the end of a sequence show its last state, but keep a shift and an intensity of
# their own, as when the padded stacks were augmented. The random stream is the legacy one.
@pytest.mark.parametrize(
    "name, n_step, returned", [("SPR", 3, 3), ("SPR", 10, 10), ("BBF", 10, 3), ("BBF", 10, 10)]
)
def test_used_observations_match_the_reference(agents, name, n_step, returned):
    agent = agents(name, n_step)
    steps = max(DEPTH, n_step)
    batch, frames, stacks = frame_batch(6, steps)
    row_keys = jax.random.split(jax.random.PRNGKey(7), 6)
    last = np.minimum(batch["filled"].sum(axis=1), returned)[:, None] - 1
    assert_same(agent.get_last_idx(batch["filled"], returned)[0], last)

    read = jax.jit(agent._augment_used_steps, static_argnums=5)
    horizon = DEPTH if returned <= DEPTH else returned
    actual = read({KEY: frames}, COMPRESSED, batch["filled"], last, row_keys, horizon)
    assert_same(actual, read({KEY: stacks}, STACKED, batch["filled"], last, row_keys, horizon))

    first, targets, bootstrap = (np.asarray(value[KEY]) for value in actual)
    assert first.dtype == targets.dtype == bootstrap.dtype == np.float32
    assert targets.shape == (6, DEPTH, SIZE, SIZE, FRAMES)
    for row in range(6):
        shift, intensity = jax.random.split(row_keys[row])
        shifts = jax.random.split(shift, steps + 1)
        intensities = jax.random.split(intensity, steps + 1)
        read_steps = [0, *range(1, DEPTH + 1), int(last[row, 0]) + 1]
        for step, image in zip(read_steps, [first[row], *targets[row], bootstrap[row]]):
            expected = reference_image(stacks[row, step], shifts[step], intensities[step])
            np.testing.assert_allclose(image, expected, rtol=1e-6)


# Author: ksjung (tinker495). The same extraction reads vector observations beside images. They have
# nothing to shift, so they arrive as stored, clamped to the last state of their sequence.
def test_vector_observations_are_clamped_but_not_augmented(agents):
    agent = agents("SPR", 10)
    batch, frames, _ = frame_batch(6, 10)
    vectors = np.random.default_rng(1).normal(size=(6, 11, 2)).astype(np.float32)
    lengths = batch["filled"].sum(axis=1)
    last = lengths[:, None] - 1
    spec = SeriesSpec.from_mapping({KEY: (FRAMES, None), "vector": (1, None)})
    first, targets, bootstrap = agent._augment_used_steps(
        {KEY: frames, "vector": vectors},
        spec,
        batch["filled"],
        last,
        jax.random.split(jax.random.PRNGKey(0), 6),
        10,
    )
    for row, length in enumerate(lengths):
        np.testing.assert_array_equal(first["vector"][row], vectors[row, 0])
        expected = [vectors[row, min(step, length)] for step in range(1, DEPTH + 1)]
        np.testing.assert_array_equal(targets["vector"][row], expected)
        np.testing.assert_array_equal(bootstrap["vector"][row], vectors[row, length])


def step_inputs(agent, rows):
    batch, frames, stacks = frame_batch(rows, agent._sequence_length)
    state = (*agent._train_state, np.int32(1), jax.random.PRNGKey(3))
    layouts = [
        {**batch, "obs_series": {KEY: frames}, "series_spec": COMPRESSED},
        {**batch, "obs_series": {KEY: stacks}, "series_spec": STACKED},
    ]
    return state, layouts


def equations(jaxpr):
    """The equations of a jaxpr and of every jaxpr inside of it."""
    for equation in jaxpr.eqns:
        yield equation
        for value in jax.tree.leaves(
            equation.params, is_leaf=lambda leaf: hasattr(leaf, "eqns") or hasattr(leaf, "jaxpr")
        ):
            inner = getattr(value, "jaxpr", value)
            if hasattr(inner, "eqns"):
                yield from equations(inner)


def float_images(eqns):
    """Shapes of the float arrays that hold whole images, padded or not."""
    results = [out.aval for eqn in eqns for out in eqn.outvars]
    return {
        value.shape
        for value in results
        if jnp.issubdtype(value.dtype, jnp.floating)
        and any(pair in ((SIZE, SIZE), (SIZE + 8, SIZE + 8)) for pair in pairwise(value.shape))
    }


# Author: ksjung (tinker495). Specifies #173: the chunk enters the scan over its updates as the raw
# uint8 frames, no observation is float32 outside of that scan, and within it an update converts and
# shifts 6 images per sequence if its return ends within the prediction depth of 5, and else 7.
# Sequences of BBF hold 11.
@pytest.mark.parametrize("name, n_step, horizon", [("SPR", 3, 3), ("BBF", 10, 5), ("BBF", 10, 10)])
def test_only_used_steps_become_float_and_only_inside_the_scan(agents, name, n_step, horizon):
    agent = agents(name, n_step)
    state, (compressed, _) = step_inputs(agent, 2 * BATCH)

    def run(state, data):
        return agent._train_step(*state, **data, resets=(), horizon=horizon, diagnostics=False)

    jaxpr = jax.make_jaxpr(run)(state, compressed).jaxpr
    scans = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == "scan"]
    [scan] = [eqn for eqn in scans if any(v.aval.dtype == jnp.uint8 for v in eqn.invars)]
    [frames] = [v.aval for v in scan.invars if v.aval.dtype == jnp.uint8]
    assert frames.shape == (2, BATCH, agent._sequence_length + FRAMES, SIZE, SIZE, 1)

    assert not float_images(eqn for eqn in jaxpr.eqns if eqn is not scan)
    inside = float_images(equations(scan.params["jaxpr"].jaxpr))
    read = 6 if horizon <= DEPTH else 7
    assert (BATCH, read, SIZE + 8, SIZE + 8, FRAMES) in inside
    assert {shape[1] for shape in inside if len(shape) == 5} <= {read, DEPTH, 1}


# Author: ksjung (tinker495). An update must not depend on the layout of its sequences, in either
# compute dtype. An equal spec must not compile again, and another layout exactly once more.
@pytest.mark.parametrize("name, n_step", [("SPR", 3), ("BBF", 10)])
@pytest.mark.parametrize("compute_dtype", ["float32", "bfloat16"])
def test_layouts_train_alike_and_compile_once_each(name, n_step, compute_dtype):
    agent = make_agent(
        name, lambda need: FrameReplay(FRAMES), n_step=n_step, compute_dtype=compute_dtype
    )
    state, layouts = step_inputs(agent, 2 * BATCH)
    state, layouts = jax.device_put((state, layouts))
    update = jax.jit(agent._train_step, static_argnames=("resets", "horizon", "diagnostics"))
    static = {"resets": (), "horizon": n_step, "diagnostics": True}
    with jax.transfer_guard("disallow"):
        compressed, stacked = (update(*state, **data, **static) for data in layouts)
        assert update._cache_size() == 2
        again = SeriesSpec.from_mapping({KEY: LeafView(FRAMES, None)})
        update(*state, **{**layouts[0], "series_spec": again}, **static)
    assert update._cache_size() == 2
    assert_same(compressed, stacked)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(compressed))
    changed = jax.tree.map(lambda a, b: bool((a != b).any()), compressed[0], agent.params)
    assert any(jax.tree.leaves(changed))


# Author: ksjung (tinker495). The whole training call, with its logged diagnostics and priorities:
# it asks a host replay for sequences of max(prediction_depth, n_step) steps and never for legacy
# samples, and learns the same from frames as from stacks.
@pytest.mark.parametrize("name, n_step", [("SPR", 3), ("BBF", 10)])
def test_training_call_reads_sequences_in_either_layout(name, n_step):
    results = []
    for window in (FRAMES, 1):
        replay = FrameReplay(window)
        agent = make_agent(name, lambda need, replay=replay: replay, n_step=n_step)
        assert agent._series_spec == SeriesSpec.from_mapping({KEY: (window, None)})
        log = Log()
        agent.train_step(1, 2, log, 1)
        assert set(replay.lengths) == {max(DEPTH, n_step)}
        assert "loss/online_action_churn" in {metric for metric, _ in log.metrics}
        results.append((agent._train_state, log.metrics, replay.priorities))
    assert_same(*results)


# Author: ksjung (tinker495). Real replays, in host memory and as the device ring (on the CPU
# backend): sequences come from the series methods alone. After the first training call, further
# ones neither transfer implicitly nor compile.
@pytest.mark.parametrize("name", ["SPR", "BBF"])
@pytest.mark.parametrize("factory", [make_replay_buffer, device_replay])
def test_real_replays_train_without_late_compiles(name, factory, caplog):
    on_device = factory is device_replay
    with patch.object(base_class, "select_replay_device", lambda *_, **__: CPU):
        backend = "gpu" if on_device else "cpu"
        agent = make_agent(name, factory, n_step=10, memory_backend=backend)
    fill_agent(agent)
    assert agent._series_spec == STACKED
    legacy = Mock(side_effect=AssertionError("legacy sample"))
    methods = ("sample", "_sample", "peek") if on_device else ("sample",)
    with patch.multiple(agent.replay_buffer, **dict.fromkeys(methods, legacy)):
        agent.train_step(1, 2, Log(), 1)
        log = Log()
        with jax.log_compiles(), jax.transfer_guard("disallow"):
            caplog.clear()
            agent.train_step(2, 2, log, 1)
    assert not [record for record in caplog.records if "Compiling" in record.getMessage()]
    assert np.isfinite(list(log.metrics.values())).all()
    assert int(agent._update_count) == 4


# Author: ksjung (tinker495). The replays pad a sequence that ends early with its last state, which
# is also what clamping to ``filled`` reads. So clamping leaves their stacked sequences unchanged.
@pytest.mark.parametrize("factory", [make_replay_buffer, device_replay])
def test_replay_padding_is_the_clamped_state(factory):
    agent = make_agent("SPR", factory, n_step=10)
    fill_agent(agent)
    batch = jax.device_get(agent.replay_buffer.sample_series(64, sequence_length=10))
    states, lengths = batch["obs_series"][KEY], batch["filled"].sum(axis=1).astype(int)
    assert states.shape == (64, 11, SIZE, SIZE, FRAMES) and states.dtype == np.uint8
    assert lengths.min() < 10
    for row, length in zip(states, lengths):
        np.testing.assert_array_equal(
            row[length:], np.broadcast_to(row[length], row[length:].shape)
        )


# Author: ksjung (tinker495). A learner of sequences cannot fall back to pairs.
def test_replay_without_series_is_rejected():
    class PairReplay:
        def sample(self, *_):
            raise AssertionError("legacy sample")

    assert transition_spec(PairReplay(), sequence_length=5) is None
    with pytest.raises(TypeError, match="SPR requires a replay that implements SeriesReplay"):
        make_agent("SPR", lambda need: PairReplay())


class TransitionReplay:
    """Host replay of transitions whose series methods do not know of sequences."""

    def __init__(self, need):
        self.replay = make_replay_buffer(need)

    def __len__(self):
        return len(self.replay)

    def add(self, *args, **kwargs):
        self.replay.add(*args, **kwargs)

    def sample(self, *_):
        raise AssertionError("legacy sample")

    def series_spec(self):
        return self.replay.series_spec()

    def sample_series(self, batch_size):
        return self.replay.sample_series(batch_size)


def transition_ring(need):
    """The device ring with equally narrow series methods."""
    ring = device_replay(need)
    spec, sample = ring.series_spec, ring._sample_series
    ring.series_spec = lambda: spec()
    ring._sample_series = lambda state, key, batch_size, beta: sample(state, key, batch_size, beta)
    return ring


# Author: ksjung (tinker495). Regression from the review of #214: only learners of sequences pass a
# sequence length. A custom replay of transitions that has no such parameter must train as before,
# with the same result as the replay that it wraps.
@pytest.mark.parametrize(
    "narrow, full", [(TransitionReplay, make_replay_buffer), (transition_ring, device_replay)]
)
def test_transition_replays_need_no_sequence_length(narrow, full):
    states = []
    for factory in (narrow, full):
        agent = q_agent(factory)
        fill_agent(agent)
        agent.train_step(1, 2)
        assert int(agent._update_count) == 2
        states.append(agent._train_state)
    assert agent._series_spec == SeriesSpec.from_mapping({KEY: (1, 1)})
    assert_same(*states)


# Author: ksjung (tinker495). The protocols declare all that the learners pass, so a replay written
# against them can serve sequences. The device ring must accept every declared parameter by the same
# name, in the same way and with the same default.
@pytest.mark.parametrize(
    "protocol, method",
    [
        (DeviceSeriesReplay, "_sample_series"),
        (SeriesReplay, "sample_series"),
        (SeriesReplay, "series_spec"),
    ],
)
def test_protocols_declare_the_sequence_length(protocol, method):
    declared = inspect.signature(getattr(protocol, method)).parameters
    length = declared["sequence_length"]
    assert length.kind is inspect.Parameter.KEYWORD_ONLY and length.default is None
    implemented = inspect.signature(getattr(FlashbaxReplayBuffer, method)).parameters
    for name, parameter in declared.items():
        assert implemented[name].kind is parameter.kind
        assert implemented[name].default == parameter.default
    extra = [implemented[name] for name in implemented.keys() - declared.keys()]
    assert all(parameter.default is not inspect.Parameter.empty for parameter in extra)


class ShortCycleBBF(BBF):
    """BBF that resets every 40 updates instead of 40,000."""

    def _compile_common_functions(self):
        self.soft_reset_freq = 40
        super()._compile_common_functions()


# Author: ksjung (tinker495). BBF anneals its return from 10 steps to 3 over the first quarter of a
# reset period: by hand, round(10 - 0.7 * update) first is 5 at update 7 of 40. From there on an
# update reads only the prediction depth. That bound is no more than a saving: training across the
# switch must give what the bound of 10 gives. The update that resets perturbs the online parameters
# after the target network has followed them, so against no reset only the former may differ.
@pytest.mark.parametrize("factory", [lambda need: FrameReplay(FRAMES), device_replay])
def test_bbf_trains_across_the_horizon_switch_and_a_reset(factory):
    def train(updates_done, pulses, **changes):
        agent = make_agent("BBF", factory, cls=type("BBF", (ShortCycleBBF,), changes))
        if factory is device_replay:
            fill_agent(agent)
        agent.train_steps_count = updates_done
        agent._update_count = jax.device_put(np.int32(updates_done))
        for pulse in range(1, pulses + 1):
            assert np.isfinite(agent.train_step(pulse, 2))
        assert int(agent._update_count) == updates_done + 2 * pulses
        return agent

    annealed = train(5, 2)  # updates 6 and 7, then 8 and 9
    assert [annealed._return_horizon(update) for update in (6, 7, 39, 40)] == [10, 5, 5, 10]
    assert_close(
        annealed._train_state, train(5, 2, _return_horizon=lambda self, _: 10)._train_state
    )

    reset, kept = train(38, 1), train(38, 1, _reset_period=None)  # updates 39 and 40
    assert_close(reset.target_params, kept.target_params)
    changed = jax.tree.map(lambda a, b: not np.allclose(a, b, rtol=1e-3), reset.params, kept.params)
    assert any(jax.tree.leaves(changed))
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(reset._train_state))
