"""Contract of APE-X updates on timeseries observations (#213, part of #173 and #207), on CPU.

Author: ksjung (tinker495)
Why: APE-X converted a whole batch of ``batch_num`` minibatches to float32 before its scan (#173),
and read stacked pairs of states, which hold most frames of a transition twice (#207).
What: each test names the behavior that it specifies. Expected values come from frame stacks joined
in plain NumPy, from the definition of an APE-X update as ``batch_num`` successive updates in row
order, and from a second ferrb replay with the same contents and draws, never from the output of
the path under test. Priorities of DQN come from the definition of the TD error, evaluated in NumPy on the
outputs of the networks.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jaxbl.core.env_protocols import make_env_info
from jaxbl.core.replay_protocol import LocalReplayNeed, PriorityNeed, SeriesReplay
from jaxbl.core.timeseries import LeafView, SeriesSpec
from model_builder.model_config import LayerConfig, MLPConfig
from replay_memory import replay_factory

ALGORITHMS = {
    "DQN": ("DQN.apex_dqn", "qnet.dqn", {}),
    "C51": ("C51.apex_c51", "qnet.c51", {"categorial_bar_n": 7}),
    "QRDQN": ("QRDQN.apex_qrdqn", "qnet.qrdqn", {"n_support": 5}),
    "IQN": ("IQN.apex_iqn", "qnet.iqn", {"n_support": 5}),
    "DDPG": ("DDPG.apex_ddpg", "dpg.ddpg", {}),
    "TD3": ("TD3.apex_td3", "dpg.td3", {}),
}
# IQN makes one update on the whole batch: it has no minibatches.
SCANNING = [name for name in ALGORITHMS if name != "IQN"]
PIXELS, VECTOR = "unified_pixels", "unified_vector"
SIDE = 36  # the smallest square image that the convolutions accept, up to rounding
FRAMES = 4
IMAGES = {PIXELS: (SIDE, SIDE, FRAMES)}
VECTORS = {VECTOR: (3,)}
WHOLE = LeafView(1, 1)


def spec_of(**views):
    return SeriesSpec.from_mapping(views)


# --- Agents ------------------------------------------------------------------------------------


class IdleEnv:
    """Only describes itself: these tests feed the replay or the update directly."""

    env_info = None

    def __init__(self, space, discrete, workers):
        self.info = make_env_info(
            space,
            [3] if discrete else [2],
            "discrete" if discrete else "continuous",
            worker_num=workers,
            core_env_type="VectorizedEnv",
        )

    def prepare_actor_env(self, **_):
        return self

    def get_info(self):
        return self.info

    def _idle(self, *_, **__):
        raise AssertionError("the test does not roll out")

    current_obs = step = get_result = _idle

    def close(self):
        pass


def is_discrete(name):
    return ALGORITHMS[name][1].startswith("qnet")


def make_agent(name, space, replay_factory=None, compute_dtype="float32", **options):
    module, builder, small = ALGORITHMS[name]
    discrete = is_discrete(name)
    network = MLPConfig((LayerConfig(8),), compute_dtype=compute_dtype)
    roles = ("model",) if discrete else ("actor_model", "critic_model")
    options = {
        "batch_num": 3,
        "mini_batch_size": 4,
        "optimizer_factory": optax.adam,
        "learning_rate": 1e-2,
        **small,
        **options,
    }
    return getattr(import_module(f"jaxbl.{module}"), f"APE_X_{name}")(
        IdleEnv(space, discrete, options.get("num_workers", 1)),
        import_module(f"model_builder.flax.{builder}_builder").model_builder_maker,
        replay_factory=replay_factory or WholeReplay,
        policy_kwargs={role: network for role in roles},
        seed=5,
        **options,
    )


@lru_cache(maxsize=None)
def image_agent(name, compute_dtype="float32"):
    """Shared by the tests that only call its compiled update, which has no side effects."""
    return make_agent(name, IMAGES, compute_dtype=compute_dtype)


def columns(name, rows, seed=0):
    """Everything of a batch except its observations."""
    rng = np.random.default_rng(seed)
    if is_discrete(name):
        actions = rng.integers(0, 3, (rows, 1)).astype(np.float32)
    else:
        actions = rng.uniform(-1, 1, (rows, 2)).astype(np.float32)
    return {
        "actions": actions,
        "rewards": rng.normal(size=(rows, 1)).astype(np.float32),
        "terminateds": (rng.random((rows, 1)) < 0.3).astype(np.float32),
        "weights": rng.uniform(0.1, 1, rows).astype(np.float32),
    }


def vector_series(rows, seed=1):
    values = np.random.default_rng(seed).normal(size=(rows, 2, *VECTORS[VECTOR]))
    return {VECTOR: values.astype(np.float32)}


def states_of(series, spec):
    """``(obses, nxtobses)``: frames joined oldest first, successors ``next_offset`` later."""

    def join(key, start):
        window = range(start, start + spec[key][0])
        return np.concatenate([series[key][:, position] for position in window], axis=-1)

    return (
        {key: join(key, 0) for key in series},
        {key: join(key, spec[key][1]) for key in series},
    )


def update(agent, batch, spec, state=None, count=1):
    """``(state, loss, target, priorities)`` of one compiled update."""
    state, _, _, outputs = agent._compiled_update(
        agent._train_state if state is None else state,
        jax.random.key(3),
        jnp.asarray(count, jnp.int32),
        batch,
        spec,
    )
    return state, *outputs


def assert_same(left, right, compare=np.testing.assert_array_equal):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        compare(np.asarray(a), np.asarray(b))


# --- The compiled update -----------------------------------------------------------------------


def compressed_and_whole(name, agent, next_offset):
    """Outputs of an update on single frames, and on the states that NumPy joins from them."""
    rows = agent.batch_size
    batch = columns(name, rows)
    frames = np.random.default_rng(next_offset).integers(
        0, 256, (rows, FRAMES + next_offset, SIDE, SIDE, 1), np.uint8
    )
    view = (FRAMES, next_offset)
    obses, nxtobses = states_of({PIXELS: frames}, {PIXELS: view})
    whole = np.stack((obses[PIXELS], nxtobses[PIXELS]), axis=1)
    return (
        update(agent, {**batch, "obs_series": {PIXELS: frames}}, spec_of(**{PIXELS: view})),
        update(agent, {**batch, "obs_series": {PIXELS: whole}}, spec_of(**{PIXELS: WHOLE})),
    )


@pytest.mark.parametrize("name", ALGORITHMS)
def test_compressed_frames_train_exactly_as_whole_states(name):
    """n_step=1 shares three of four frames, n_step=3 stores both states: LeafView(4, 1 or 4)."""
    agent = image_agent(name)
    for next_offset in (1, 4):
        compressed, whole = compressed_and_whole(name, agent, next_offset)
        assert_same(compressed, whole)
        assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(compressed))
        assert compressed[-1].shape == (agent.batch_size,)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_bfloat16_networks_train_on_compressed_frames(name):
    """bfloat16 is for the products inside the networks: training state and priorities stay float32."""
    agent = image_agent(name, "bfloat16")
    compressed, whole = compressed_and_whole(name, agent, 1)
    assert_same(compressed, whole)
    for leaf in jax.tree.leaves(compressed):
        assert np.isfinite(leaf).all()
        assert leaf.dtype != jnp.bfloat16
    # The option has an effect: the same batch gives other priorities in float32.
    full, _ = compressed_and_whole(name, image_agent(name), 1)
    assert not np.array_equal(compressed[-1], full[-1])
    np.testing.assert_allclose(compressed[-1], full[-1], rtol=0.2, atol=0.2)


# Weights that mean the same as a vector with one weight per row.
SAME_WEIGHTS = {
    "column": (lambda weights: weights[:, None], lambda weights: weights),
    "omitted": (lambda weights: None, np.ones_like),
    "scalar": (lambda weights: np.float32(0.5), lambda weights: np.full_like(weights, 0.5)),
    "one": (
        lambda weights: np.full(1, 0.5, np.float32),
        lambda weights: np.full_like(weights, 0.5),
    ),
}


@pytest.mark.parametrize("name", ALGORITHMS)
def test_weights_mean_the_same_in_every_shape(name):
    agent = make_agent(name, VECTORS)
    rows, spec = agent.batch_size, spec_of(**{VECTOR: WHOLE})
    batch = {**columns(name, rows), "obs_series": vector_series(rows)}
    weights = batch.pop("weights")
    losses = []
    for given, per_row in SAME_WEIGHTS.values():
        given = given(weights)
        actual = update(agent, batch if given is None else {**batch, "weights": given}, spec)
        expected = update(agent, {**batch, "weights": per_row(weights)}, spec)
        assert_same(actual, expected, lambda a, b: np.testing.assert_allclose(a, b, 1e-5, 1e-6))
        losses.append(float(actual[1]))
    assert len(set(losses[:3])) == 3  # the loss does depend on the weights


@pytest.mark.parametrize("shape", [(12,), (12, 1), (1,), ()])
def test_ddpg_weights_the_squared_error_of_its_own_row(shape):
    """Without learning, priorities are the errors of the critic and give the loss by hand."""
    agent = make_agent("DDPG", VECTORS, learning_rate=0.0)
    batch = {**columns("DDPG", 12), "obs_series": vector_series(12)}
    weights = batch["weights"] if 12 in shape else np.full(1, 0.3, np.float32)
    batch["weights"] = weights.reshape(shape)
    _, loss, _, priorities = update(agent, batch, spec_of(**{VECTOR: WHOLE}))
    np.testing.assert_allclose(loss, np.mean(weights * np.square(priorities)), rtol=1e-5)


@pytest.mark.parametrize("shape", [(0,), (11,), (12, 2), (1, 12), (12, 1, 1)])
@pytest.mark.parametrize("name", ["DQN", "IQN", "DDPG"])
def test_weights_that_do_not_belong_to_the_rows_are_rejected(name, shape):
    agent = image_agent(name)
    batch = {**columns(name, 12), "weights": np.ones(shape, np.float32)}
    batch["obs_series"] = {PIXELS: np.zeros((12, 5, SIDE, SIDE, 1), np.uint8)}
    with pytest.raises(ValueError, match="weights must be"):
        update(agent, batch, spec_of(**{PIXELS: (FRAMES, 1)}))


@pytest.mark.parametrize("name", SCANNING)
def test_an_update_is_one_update_per_minibatch_in_row_order(name):
    """Vectors: ``batch_num`` minibatches equal as many successive calls with one minibatch each.

    The oracle holds without randomness in the loss and with fixed target networks.
    """
    batch_num, size = 3, 4
    fixed = (
        {"target_network_update_freq": 1000}
        if is_discrete(name)
        else {"target_network_update_tau": 0.0}
    )
    if name == "TD3":
        fixed["target_action_noise_mul"] = 0.0
    spec = spec_of(**{VECTOR: WHOLE})
    agent = make_agent(name, VECTORS, batch_num=batch_num, mini_batch_size=size, **fixed)
    single = make_agent(name, VECTORS, batch_num=1, mini_batch_size=size, **fixed)
    batch = {**columns(name, batch_num * size), "obs_series": vector_series(batch_num * size)}

    state, losses, targets, priorities = agent._train_state, [], [], []
    for i in range(batch_num):
        minibatch = jax.tree.map(lambda x: x[i * size : (i + 1) * size], batch)
        # TD3 counts minibatches from the step of the call to delay its policy.
        state, loss, target, priority = update(single, minibatch, spec, state, count=1 + i)
        losses.append(loss)
        targets.append(target)
        priorities.append(priority)
    expected = state, np.mean(losses), np.mean(targets), np.concatenate(priorities)

    actual = update(agent, batch, spec)
    assert_same(actual, expected, lambda a, b: np.testing.assert_allclose(a, b, 1e-4, 1e-6))
    before, after = jax.tree.leaves(agent._train_state), jax.tree.leaves(actual[0])
    assert any(not np.array_equal(a, b) for a, b in zip(before, after))


def test_iqn_makes_one_update_on_the_whole_batch():
    agent = make_agent("IQN", VECTORS)
    batch = {**columns("IQN", agent.batch_size), "obs_series": vector_series(agent.batch_size)}
    (_, _, opt_state), _, _, priorities = update(agent, batch, spec_of(**{VECTOR: WHOLE}))
    assert optax.tree_utils.tree_get(opt_state, "count") == 1
    assert priorities.shape == (agent.batch_size,)


def subjaxprs(eqn):
    for param in jax.tree.leaves(tuple(eqn.params.values())):
        inner = getattr(param, "jaxpr", param)
        if hasattr(inner, "eqns"):
            yield inner


def equations(jaxpr, scanned=False):
    """``(equation, scanned)`` of a jaxpr; ``scanned`` marks those that run inside a scan."""
    for eqn in jaxpr.eqns:
        yield eqn, scanned
        for inner in subjaxprs(eqn):
            yield from equations(inner, scanned or eqn.primitive.name == "scan")


def is_image(aval):
    shape = getattr(aval, "shape", ())
    return (SIDE, SIDE) in zip(shape, shape[1:])


@pytest.mark.parametrize("next_offset", [1, 4])
@pytest.mark.parametrize("name", SCANNING)
def test_images_enter_the_scan_as_stored_and_are_converted_per_minibatch(name, next_offset):
    agent = image_agent(name)
    series = (FRAMES + next_offset, SIDE, SIDE, 1)
    traced = jax.make_jaxpr(agent._update)(
        agent._train_state,
        jax.random.key(0),
        jnp.asarray(0, jnp.int32),
        {
            **columns(name, agent.batch_size),
            "obs_series": {PIXELS: jax.ShapeDtypeStruct((agent.batch_size, *series), jnp.uint8)},
        },
        spec_of(**{PIXELS: LeafView(FRAMES, next_offset)}),
    )
    eqns = list(equations(traced.jaxpr))

    scans = [eqn for eqn, _ in eqns if eqn.primitive.name == "scan"]
    operands = [var.aval for eqn in scans for var in eqn.invars if is_image(var.aval)]
    assert [(aval.shape, aval.dtype) for aval in operands] == [
        ((agent.batch_num, agent.mini_batch_size, *series), jnp.uint8)
    ]
    floats = [
        (var.aval.shape, scanned)
        for eqn, scanned in eqns
        for var in eqn.outvars
        if is_image(var.aval) and var.aval.dtype != jnp.uint8
    ]
    assert floats
    assert set(floats) == {((agent.mini_batch_size, SIDE, SIDE, FRAMES), True)}


def test_each_series_spec_compiles_once_and_adds_no_arrays():
    agent = make_agent("DQN", VECTORS, batch_num=1)
    rows = agent.batch_size
    batch = {**columns("DQN", rows), "obs_series": vector_series(rows)}
    pair, longer = spec_of(**{VECTOR: (1, 1)}), spec_of(**{VECTOR: (1, 2)})
    assert jax.tree.leaves(pair) == []
    # A longer series can be read with another successor, which is another program.
    long_batch = {**batch, "obs_series": {VECTOR: np.repeat(batch["obs_series"][VECTOR], 2, 1)}}
    for _ in range(2):
        update(agent, batch, pair)
        update(agent, batch, spec_of(**{VECTOR: (1, 1)}))
    assert agent._compiled_update._cache_size() == 1
    update(agent, long_batch, pair)
    update(agent, long_batch, longer)
    assert agent._compiled_update._cache_size() == 3


# --- The learner and its replay ----------------------------------------------------------------


class CompressedReplay:
    """A replay that samples single frames itself, as ferrb v0.3.0 does."""

    def __init__(self, need):
        self.batch = {
            **columns("DQN", 12),
            "indexes": np.arange(12),
            "obs_series": {
                PIXELS: np.random.default_rng(0).integers(0, 256, (12, 5, SIDE, SIDE, 1), np.uint8)
            },
        }
        self.calls = []

    def series_spec(self, *, sequence_length=None):
        return {PIXELS: (FRAMES, 1)}

    def sample_series(self, batch_size, beta=0.4, *, sequence_length=None, uniform=False):
        self.calls.append((batch_size, beta))
        return dict(self.batch)

    def update_priorities(self, indexes, priorities):
        self.updated = indexes, priorities


class WholeReplay:
    """Two consecutive whole observations per transition."""

    def __init__(self, need):
        self.space = need.observation_space

    def series_spec(self):
        return {name: (1, 1) for name in self.space}

    def sample_series(self, batch_size, beta):
        return {
            **columns("DQN", batch_size),
            "indexes": np.arange(batch_size),
            "obs_series": vector_series(batch_size),
        }

    def update_priorities(self, indexes, priorities):
        self.updated = indexes, priorities


@pytest.fixture
def uploads(monkeypatch):
    """Trees that ``jax.device_put`` received."""
    seen, device_put = [], jax.device_put

    def record(tree, *args, **kwargs):
        seen.append(tree)
        return device_put(tree, *args, **kwargs)

    monkeypatch.setattr(jax, "device_put", record)
    return seen


def td_errors(agent, batch, spec):
    """Priorities of DQN by definition: ``|Q(s, a) - (r + gamma^n * (1 - d) * max Q'(s', .))|``.

    The agent only provides the outputs of its networks on states that NumPy builds. The errors
    hold for all minibatches of an agent that does not learn.
    """
    q, next_q = (
        np.asarray(
            agent.get_q(
                agent.params,
                {
                    key: np.float32(state) / (255 if state.dtype == np.uint8 else 1)
                    for key, state in states.items()
                },
            )
        )
        for states in states_of(batch["obs_series"], spec)
    )
    rows = np.arange(len(q))
    returns = batch["rewards"][:, 0] + agent.gamma**agent.n_step * (
        1 - batch["terminateds"][:, 0]
    ) * next_q.max(axis=1)
    return np.abs(q[rows, batch["actions"][:, 0].astype(int)] - returns)


def assert_priorities(priorities, expected):
    assert isinstance(priorities, np.ndarray)
    np.testing.assert_allclose(priorities, expected, rtol=1e-4, atol=1e-5)


def test_the_learner_reads_compressed_series_with_the_spec_of_its_replay(uploads):
    agent = make_agent(
        "DQN", IMAGES, CompressedReplay, prioritized_replay_beta0=0.7, learning_rate=0.0
    )
    replay = agent.replay_buffer
    assert isinstance(replay, SeriesReplay)
    assert agent._series_spec == spec_of(**{PIXELS: LeafView(FRAMES, 1)})
    batch = {name: value for name, value in replay.batch.items() if name != "indexes"}
    uploads.clear()

    agent.train_step(1)

    assert replay.calls == [(12, 0.7)]
    # One upload, in the stored dtype. The indexes stay on the host.
    (uploaded,) = uploads
    assert set(uploaded) == set(batch)
    assert uploaded["obs_series"][PIXELS] is replay.batch["obs_series"][PIXELS]
    indexes, priorities = replay.updated
    assert indexes is replay.batch["indexes"]
    assert_priorities(priorities, td_errors(agent, batch, {PIXELS: (FRAMES, 1)}))


def test_a_replay_of_whole_states_supplies_a_series(uploads):
    agent = make_agent("DQN", VECTORS, WholeReplay, learning_rate=0.0)
    assert agent._series_spec == spec_of(**{VECTOR: WHOLE})
    batch = {**columns("DQN", 12), "obs_series": vector_series(12)}
    uploads.clear()
    agent.train_step(1)
    (uploaded,) = uploads
    np.testing.assert_array_equal(uploaded["obs_series"][VECTOR], batch["obs_series"][VECTOR])
    assert_priorities(agent.replay_buffer.updated[1], td_errors(agent, batch, {VECTOR: (1, 1)}))


class RecordingReplay:
    """Forwards to a ferrb replay, whose attributes may be read-only, and records its use."""

    def __init__(self, replay):
        self.replay = replay
        self.updated = []

    def add(self, *args, **kwargs):
        return self.replay.add(*args, **kwargs)

    def series_spec(self, **kwargs):
        return self.replay.series_spec(**kwargs)

    def sample_series(self, *args, **kwargs):
        return self.replay.sample_series(*args, **kwargs)

    def update_priorities(self, indexes, priorities):
        self.updated.append((indexes, priorities))
        self.replay.update_priorities(indexes, priorities)


def fill(replay, workers, steps=40):
    """Frame-stacked episodes of ten steps next to a vector."""
    rng = np.random.default_rng(3)

    def frame():
        return rng.integers(0, 256, (workers, SIDE, SIDE, 1), np.uint8)

    def vector():
        return rng.normal(size=(workers, 3)).astype(np.float32)

    for step in range(steps):
        if step % 10 == 0:
            obs = {PIXELS: np.concatenate([frame()] * FRAMES, axis=-1), VECTOR: vector()}
        stack = np.concatenate([obs[PIXELS][..., 1:], frame()], axis=-1)
        nxtobs = {PIXELS: stack, VECTOR: vector()}
        replay.add(
            obs,
            rng.integers(0, 3, (workers, 1)).astype(np.float32),
            rng.normal(size=workers).astype(np.float32),
            nxtobs,
            np.full(workers, step % 20 == 19),
            np.full(workers, step % 20 == 9),
        )
        obs = nxtobs


@pytest.mark.parametrize("n_step, compress", [(1, True), (3, True), (3, False)])
def test_training_on_ferrb_samples_series_and_returns_priorities(n_step, compress, uploads):
    """Two updates, compared with a twin replay that samples whole states with the same draws."""
    workers, space = 2, {**IMAGES, **VECTORS}
    agent = make_agent(
        "DQN",
        space,
        lambda need: RecordingReplay(replay_factory.make_apex_replay(need)),
        learning_rate=0.0,
        num_workers=workers,
        buffer_size=128,
        n_step=n_step,
        compress_memory=compress,
        gradient_steps=2,
    )
    replay = agent.replay_buffer
    twin = replay_factory.make_apex_replay(
        LocalReplayNeed(
            buffer_size=128,
            observation_space=space,
            action_shape_or_n=1,
            worker_size=workers,
            n_step=n_step,
            gamma=agent.gamma,
            priority=PriorityNeed(
                alpha=agent.prioritized_replay_alpha, eps=agent.prioritized_replay_eps
            ),
            compress_observations=compress,
            seed=agent.seed,
        )
    )
    assert isinstance(replay, SeriesReplay)
    fill(replay, workers)
    fill(twin, workers)

    spec = replay.series_spec()
    uploads.clear()
    loss, target = agent.train_step(2)

    assert np.isfinite(loss) and np.isfinite(target)
    assert len(uploads) == len(replay.updated) == 2
    for uploaded, (indexes, priorities) in zip(uploads, replay.updated):
        whole = twin.sample(agent.batch_size, agent.prioritized_replay_beta0)
        np.testing.assert_array_equal(indexes, whole.pop("indexes"))
        assert_priorities(priorities, td_errors(agent, uploaded, spec))
        assert uploaded["obs_series"].keys() == space.keys()
        obses, nxtobses = states_of(uploaded["obs_series"], spec)
        for key, series in uploaded["obs_series"].items():
            assert isinstance(series, np.ndarray) and series.dtype == whole["obses"][key].dtype
            np.testing.assert_array_equal(obses[key], whole["obses"][key])
            np.testing.assert_array_equal(nxtobses[key], whole["nxtobses"][key])
        for name in ("actions", "rewards", "terminateds", "weights"):
            np.testing.assert_array_equal(uploaded[name], whole[name])
        # The second draw only agrees if the priorities reached the replay.
        twin.update_priorities(indexes, priorities)
