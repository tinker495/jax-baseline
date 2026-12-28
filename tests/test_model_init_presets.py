"""Contract of the ``init`` field of the model JSON, on CPU.

Author: ksjung (tinker495)
Why: issue #185 found that the Flax builders fix their initial kernels and draw random biases, while
CleanRL, SBX and RSL-RL scale orthogonal kernels by the role of the layer and start with zero biases.
What: ``init`` sets the kernels of the convolutions, hidden layers, policy heads and value heads, and
the biases, when a model is built. Without it nothing changes, and a model that cannot apply it
rejects it. Expected values come from the definitions of the initializers, from layer counts made by
hand, from the numbers in #185, or from the parent commit ``6d0cf4ba``; none from this implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import FrozenInstanceError, asdict, replace
from importlib import import_module
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from test_compute_dtype import (
    ACTIONS,
    CASES,
    HAIKU_BUILDERS,
    IMAGES,
    KEY,
    QUANTILES,
    VECTORS,
    _actor_critic,
    _dtypes,
    _loss,
    _maker,
    _model,
    _on_policy,
    _products,
    _qnet,
)

from experiments.cli import exp
from experiments.cli._validation import parse_runner_args
from model_builder.flax.initializers import clip_factorized_uniform, layer_init
from model_builder.flax.layers import network_body
from model_builder.flax.qnet.dqn_builder import make_qnet_builder
from model_builder.flax.qnet.spr_modules import Transition
from model_builder.model_config import (
    INIT_PRESETS,
    InitConfig,
    LayerConfig,
    MLPConfig,
    ResidualConfig,
    load_model_config,
    model_config_dict,
    parse_model_config,
)

MODELS = Path(__file__).resolve().parents[1] / "experiments" / "configs" / "models"
MLP = {"type": "mlp", "layers": [16, 16]}
PROJECTED = {"type": "mlp", "layers": [], "visual_projection": {"units": 16, "activation": "tanh"}}
ORTHOGONAL = INIT_PRESETS["orthogonal"]
# A different scale for each role, so that a kernel tells which one it got.
SCALES = {"conv": 1.5, "hidden": 1.25, "policy": 0.5, "value": 0.75}
DISTINCT = InitConfig("orthogonal", "zeros", *SCALES.values())


def _named_leaves(tree: object) -> list[tuple[str, np.ndarray]]:
    return [
        (path[-1].key, np.asarray(leaf)) for path, leaf in jax.tree_util.tree_leaves_with_path(tree)
    ]


def _kernels(tree: object) -> list[np.ndarray]:
    """All kernels, with those of a critic ensemble apart, as matrices from inputs to outputs."""
    kernels = []
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        if path[-1].key in ("kernel", "kernel_mu"):
            # The first convolution of a resnet block also has three axes, but no ensemble axis.
            ensemble = leaf.ndim == 3 and "critic" in jax.tree_util.keystr(path)
            members = np.asarray(leaf if ensemble else leaf[None])
            kernels += [member.reshape(-1, member.shape[-1]) for member in members]
    return kernels


def _orthogonal_scale(kernel: np.ndarray) -> float:
    """The scale of a kernel with W^T W = scale^2 I, or W W^T for more outputs than inputs."""
    gram = kernel.T @ kernel if kernel.shape[0] >= kernel.shape[1] else kernel @ kernel.T
    scale = math.sqrt(np.trace(gram) / len(gram))
    np.testing.assert_allclose(gram, scale**2 * np.eye(len(gram)), atol=1e-5 * scale**2)
    return scale


# --- Without an init ----------------------------------------------------------------------------


def _fingerprint(tree: object) -> tuple[str, float]:
    """A digest of the paths and shapes, and a number that depends on every value of every leaf.

    Each leaf adds its magnitude and a random projection, both of order 1. A hash of the values would
    depend on the rounding of the QR decomposition, which differs between CPUs.
    """
    random = np.random.default_rng(0)
    structure, total = "", 0.0
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        values = np.asarray(leaf, np.float64).ravel()
        structure += f"{jax.tree_util.keystr(path)}{leaf.shape}{leaf.dtype};"
        weights = random.uniform(0.5, 1.5, 2), random.uniform(-1, 1, values.size)
        magnitude = np.abs(values).max()
        if magnitude:
            projection = weights[1] @ values / (magnitude * math.sqrt(values.size))
            total += weights[0] @ [math.log(magnitude), projection]
    return hashlib.sha256(structure.encode()).hexdigest()[:12], total


# Of the parameters and of the outputs of each model, computed with the builders of 6d0cf4ba.
PARENT_COMMIT = {
    "DQN": ("cd89fbd89013", -13.6009, "21e10026c77c", -0.8195),
    "DQN dueling": ("b4aade0612de", -23.3729, "21e10026c77c", -0.0188),
    "DQN dueling noisy": ("a75a90aa93c3", -47.4594, "21e10026c77c", -0.7939),
    "DQN image": ("1fc4809ad4a0", -15.9541, "f7007386dedd", -0.7646),
    "DQN image without MLP": ("02e3bebf9aaf", -11.6199, "f7007386dedd", -1.3715),
    "C51": ("d9299439c0e5", -11.1750, "c5237c6fbadd", -2.4576),
    "C51 dueling noisy": ("f58caf080867", -47.2314, "c5237c6fbadd", -2.1132),
    "QRDQN": ("0ef376e40a74", -8.5092, "1789e15d146a", -1.9657),
    "QRDQN dueling": ("e825adfe643a", -17.2187, "1789e15d146a", -1.5050),
    "IQN": ("ff0ce0ccbf02", -12.9915, "cbb4e52a785d", 1.0523),
    "IQN dueling noisy": ("7182d26a23f6", -53.4830, "cbb4e52a785d", 0.6273),
    "FQF": ("e435b015f5ca", -22.9073, "26a739443dcd", 0.0458),
    "SPR": ("9042c44779d0", -51.6666, "9ae65e0d39c6", -6.1666),
    "BBF": ("7cf65a50b93b", -72.0274, "3d51b5aa8414", -2.5433),
    "DDPG": ("8646342a42be", -14.1830, "51cc1691c07c", -2.5546),
    "TD3": ("62aa0649d8f4", -11.9535, "ad00b1118146", -3.0988),
    "TD3 simba": ("1002236f3829", -42.5326, "ad00b1118146", 1.0168),
    "TD3 simbav2": ("44e31a487d44", -14.0047, "ad00b1118146", -3.2313),
    "SAC": ("82d1c7716132", -11.3783, "071e3504c779", -1.5675),
    "SAC image": ("fc9d9ee4d21b", -13.5048, "071e3504c779", -1.2800),
    "SAC simba": ("71a4f74114c5", -40.5471, "071e3504c779", 0.9179),
    "SAC simbav2": ("57763f5e4055", -9.0493, "071e3504c779", -0.1155),
    "TQC": ("17638fd6f41d", -13.3139, "ec6fbefa84c5", -2.0165),
    "TQC simbav2": ("5b83dc774590", -8.5290, "ec6fbefa84c5", 0.2989),
    "CrossQ": ("cba55d58cf58", -8.9796, "d4799d74a960", -25.4823),
    "CrossQ simba": ("f25a01e9d0ca", -39.7028, "9a5eb4530f52", -7.7800),
    "CrossQ simbav2": ("975701106f85", -2.5728, "071e3504c779", -3.3951),
    "XQC": ("90acd6c1b501", 2.9556, "4320b6f2b748", -65.7362),
    "TD7": ("e3aa1a827372", -50.9260, "ca5a98643172", 0.0879),
    "TD7 simbav2": ("23cb15007b9e", -48.2205, "746b0cc88eb1", -5.3602),
    "FlashSAC": ("c3db0bc252cd", -19.3668, "f1678c19111b", -71.2948),
    "FlashSAC projection": ("cd994e6571ac", -6.0700, "ff6aee379416", -79.1795),
    "A2C and PPO discrete": ("1b3c8d3c02fa", -24.5632, "51cc1691c07c", -2.0817),
    "A2C and PPO continuous": ("56261051f3ce", -31.6539, "9e0dcfc34215", -2.2494),
    "A2C and PPO image": ("564a0aa1cf2e", -30.6359, "51cc1691c07c", -2.0837),
}


@pytest.mark.parametrize("name", CASES)
def test_models_without_init_are_those_of_the_parent_commit(name):
    """Seeds and checkpoints from before #185 stay valid."""
    variables, forward = _model(CASES[name], None)
    outputs = jax.jit(forward)(variables)

    parameters, results = _fingerprint(variables), _fingerprint(outputs)

    expected = PARENT_COMMIT[name]
    assert (parameters[0], results[0]) == (expected[0], expected[2])
    np.testing.assert_allclose((parameters[1], results[1]), (expected[1], expected[3]), atol=1e-3)


def test_model_files_without_init_keep_their_description():
    """The metadata of a run does not mention an init that the model file does not have."""
    files = sorted(MODELS.glob("*.json"))
    assert files
    for file in files:
        config = load_model_config(file)
        assert config.init is None
        keys = {"type", "activation", "embedding_mode"}
        keys.add("blocks" if isinstance(config, ResidualConfig) else "layers")
        if isinstance(config, MLPConfig) and config.visual_projection is not None:
            keys.add("visual_projection")
        assert model_config_dict(config).keys() == keys
        assert parse_model_config({**model_config_dict(config), "init": None}) == config


# --- With an init -------------------------------------------------------------------------------

# Kernels by role in each parameter tree, counted from the architectures as in CASES. The twin
# critics count twice. "hidden" includes everything that is neither a convolution nor a head.
KERNELS = {
    "DQN": [{"hidden": 2, "value": 1}],
    "DQN dueling": [{"hidden": 4, "value": 2}],
    "DQN dueling noisy": [{"hidden": 4, "value": 2}],
    "DQN image": [{"conv": 3, "hidden": 2, "value": 1}],
    "DQN image without MLP": [{"conv": 3, "value": 1}],
    "C51": [{"hidden": 2, "value": 1}],
    "C51 dueling noisy": [{"hidden": 4, "value": 2}],
    "QRDQN": [{"hidden": 2, "value": 1}],
    "QRDQN dueling": [{"hidden": 4, "value": 2}],
    "IQN": [{"hidden": 4, "value": 1}],
    "IQN dueling noisy": [{"hidden": 6, "value": 2}],
    # The head that proposes the quantile fractions is a distribution, like a policy.
    "FQF": [{"hidden": 4, "value": 1}, {"hidden": 1, "policy": 1}],
    # The embeddings that the projection and the prediction return are hidden layers.
    "SPR": [{"conv": 6, "hidden": 7, "value": 1}],
    "BBF": [{"conv": 18, "hidden": 7, "value": 1}],
    "DDPG": [{"hidden": 2, "policy": 1}, {"hidden": 2, "value": 1}],
    "TD3": [{"hidden": 2, "policy": 1}, {"hidden": 4, "value": 2}],
    "TD3 simba": [{"hidden": 6, "policy": 1}, {"hidden": 12, "value": 2}],
    # The mean and the standard deviation.
    "SAC": [{"hidden": 2, "policy": 2}, {"hidden": 4, "value": 2}],
    "SAC image": [{"conv": 3, "hidden": 2, "policy": 2}, {"hidden": 4, "value": 2}],
    "SAC simba": [{"hidden": 6, "policy": 2}, {"hidden": 12, "value": 2}],
    "TQC": [{"hidden": 2, "policy": 2}, {"hidden": 4, "value": 2}],
    "CrossQ": [{"hidden": 2, "policy": 2}, {"hidden": 4, "value": 2}],
    "CrossQ simba": [{"hidden": 6, "policy": 2}, {"hidden": 12, "value": 2}],
    # Two encoders, the policy and the critics, which have an input layer before their MLP.
    "TD7": [{"hidden": 6}, {"hidden": 6}, {"hidden": 3, "policy": 1}, {"hidden": 6, "value": 2}],
    "A2C and PPO discrete": [{"hidden": 2, "policy": 1}, {"hidden": 2, "value": 1}],
    "A2C and PPO continuous": [{"hidden": 2, "policy": 1}, {"hidden": 2, "value": 1}],
    "A2C and PPO image": [{"conv": 3, "hidden": 2, "policy": 1}, {"hidden": 2, "value": 1}],
}
# These normalize their kernels to unit norm, at every step or in the forward pass.
NORMALIZED = {
    "TD3 simbav2",
    "SAC simbav2",
    "TQC simbav2",
    "CrossQ simbav2",
    "TD7 simbav2",
    "XQC",
    "FlashSAC",
    "FlashSAC projection",
}


def test_every_flax_model_applies_or_rejects_init():
    assert KERNELS.keys() | NORMALIZED == CASES.keys()
    assert not KERNELS.keys() & NORMALIZED


@pytest.mark.parametrize("name", KERNELS)
def test_every_kernel_is_orthogonal_with_the_scale_of_its_role_and_biases_are_zero(name):
    """The definition of the orthogonal initializer, for each layer of each builder."""
    case = CASES[name]
    trees, _ = case.build(replace(case.network, init=DISTINCT), {})

    roles = {scale: role for role, scale in SCALES.items()}
    counts = [
        Counter(roles[round(_orthogonal_scale(kernel), 4)] for kernel in _kernels(tree))
        for tree in trees
    ]
    assert counts == KERNELS[name]

    # A Gaussian policy with a state-dependent deviation starts it with a bias, not with noise.
    gaussian = name.startswith(("SAC", "TQC", "CrossQ"))
    offsets = 0
    for leaf_name, leaf in _named_leaves(trees):
        if leaf_name in ("bias", "bias_mu"):
            offsets += bool(np.all(leaf == 10.0))
            assert np.all(leaf == 0.0) or np.all(leaf == 10.0)
        elif leaf_name.endswith("_sigma"):
            # The noise of a noisy layer is not an initial weight.
            assert len(np.unique(leaf)) == 1 and leaf.flat[0] > 0
    assert offsets == gaussian


@pytest.mark.parametrize("name", ["DQN image", "SAC image", "A2C and PPO image", "TD3 simba"])
def test_default_biases_stay_those_of_the_builder(name):
    """``"bias": "default"`` changes only the kernels: dense biases are random, others are zero."""
    case = CASES[name]
    trees, _ = case.build(replace(case.network, init=replace(DISTINCT, bias="default")), {})
    original, _ = _model(case, None)

    checked = 0
    for (leaf_name, leaf), (_, before) in zip(
        _named_leaves(trees), _named_leaves(original), strict=True
    ):
        if leaf_name == "bias":
            checked += 1
            np.testing.assert_array_equal(leaf, before)
        elif leaf_name == "kernel":
            assert not np.array_equal(leaf, before)
    assert checked


def test_lecun_normal_has_the_deviation_of_its_scale():
    """The definition of LeCun: a variance of scale^2 / inputs. The bound is 4 standard errors."""
    init = replace(INIT_PRESETS["lecun_normal"], hidden_scale=2.0)
    network = MLPConfig((LayerConfig(256),) * 2, init=init)
    (params,), _ = CASES["DQN"].build(network, {})

    _, hidden, _ = _kernels(params)
    assert hidden.shape == (256, 256)
    assert np.std(hidden) == pytest.approx(2.0 / math.sqrt(256), rel=4 / math.sqrt(2 * 256**2))


@pytest.mark.parametrize("scale", [1e-24, 0.5, 1e21])
def test_lecun_normal_keeps_scales_whose_square_is_not_a_float32(scale):
    """float32 represents the scaled kernel, but neither 1e-48 nor 1e42 as its variance."""
    init = replace(INIT_PRESETS["lecun_normal"], hidden_scale=scale)
    kernel = layer_init(init, "hidden")["kernel_init"](KEY, (256, 256), jnp.float32)

    assert kernel.dtype == jnp.float32
    # In float64, because the test must not square the values in float32 either.
    # Relative to the scale, because approx accepts any difference below 1e-12.
    deviation = np.std(np.asarray(kernel, np.float64)) / scale
    assert deviation == pytest.approx(1 / math.sqrt(256), rel=4 / math.sqrt(2 * 256**2))


def test_lecun_normal_accepts_integers_beyond_int32():
    """JSON has integers of any size, and 2**31 is the first one that JAX rejects as an int32."""
    init = parse_model_config(
        {**MLP, "init": {"kernel": "lecun_normal", "hidden_scale": 2147483648}}
    ).init
    kernel = layer_init(init, "hidden")["kernel_init"](KEY, (8, 8), jnp.float32)
    unit = jax.nn.initializers.lecun_normal()(KEY, (8, 8), jnp.float32)
    # Exact, because the scale is a power of 2.
    np.testing.assert_array_equal(kernel, np.asarray(unit) * np.float32(2**31))


# --- The two measurements of #185 ---------------------------------------------------------------


def _breakout_frames(count: int) -> jax.Array:
    """Frames of 84x84 with walls, six rows of bricks, and a random paddle and ball, stacked by 4."""
    random = np.random.default_rng(0)
    frames = np.zeros((count, 84, 84, 4), np.float32)
    frames[:, 6:12] = frames[:, :, :4] = frames[:, :, -4:] = 0.56
    for row, gray in enumerate((0.45, 0.5, 0.48, 0.52, 0.43, 0.33)):
        frames[:, 23 + 3 * row : 26 + 3 * row, 4:-4] = gray
    for frame in frames:
        paddle, x, y = random.integers(4, 70), random.integers(6, 70), random.integers(44, 70)
        frame[78:80, paddle : paddle + 9] = 0.45
        for step in range(4):
            frame[y + 2 * step : y + 2 * step + 2, x + step : x + step + 2, step] = 0.45
    return jnp.asarray(frames)


@pytest.mark.parametrize("compute_dtype", ["float32", "bfloat16"])
def test_breakout_policy_starts_uniform_and_values_differ_between_frames(compute_dtype):
    """#185 measured an entropy of 1.3863 = ln(4) and a deviation of 0.011 for CleanRL.

    The defaults had 1.3503, because of their random biases, and 0.000006.
    """
    space = {"unified_image": (84, 84, 4)}
    observations = {"unified_image": _breakout_frames(160)}

    def measure(init):
        network = MLPConfig((LayerConfig(512),), init=init)
        options = {"actor_model": network, "critic_model": network, "compute_dtype": compute_dtype}
        make = _maker("ac.ac")(space, (4,), "discrete", options)
        actor, critic, policy, values = make(KEY)
        log_probs = jax.nn.log_softmax(jax.jit(actor)(policy, None, observations))
        value = jax.jit(critic)(values, policy, None, observations)
        entropy = -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)
        return jnp.exp(log_probs), entropy, float(jnp.std(value))

    probabilities, entropy, deviation = measure(ORTHOGONAL)
    _, default_entropy, default_deviation = measure(None)

    np.testing.assert_allclose(probabilities, 0.25, atol=0.01)
    np.testing.assert_allclose(entropy, math.log(4), atol=1e-3)
    assert deviation > 1e-3
    assert default_entropy.max() < 1.38
    assert default_deviation < 1e-4


@pytest.mark.parametrize("support", [QUANTILES, 25])
def test_tqc_critic_head_depends_on_the_quantiles_only_without_init(support):
    """Its default bound is 3 / quantiles / sqrt(inputs); a scale does not depend on either."""

    def heads(init):
        network = MLPConfig((LayerConfig(256),) * 2, init=init)
        options = {"actor_model": network, "critic_model": network}
        *_, critics = _maker("dpg.tqc")(VECTORS, (ACTIONS,), support, options)(KEY)
        return [kernel for kernel in _kernels(critics) if kernel.shape == (256, support)]

    default = heads(None)
    assert len(default) == 2
    for kernel in default:
        assert np.abs(kernel).max() == pytest.approx(3 / support / math.sqrt(256), rel=0.02)

    for scale in (1.0, 0.3):
        scaled = heads(replace(ORTHOGONAL, value_scale=scale))
        assert [_orthogonal_scale(kernel) for kernel in scaled] == pytest.approx([scale] * 2)

    # SBX has 0.0625, 14 times the default for 25 quantiles.
    for kernel in heads(INIT_PRESETS["lecun_normal"]):
        assert np.std(kernel) == pytest.approx(0.0625, rel=4 / math.sqrt(2 * kernel.size))


# --- With the projection of #179 ----------------------------------------------------------------

SHARED = MLPConfig((), visual_projection=LayerConfig(512))


def _dense(units: int, magnitude: float, name: str) -> nn.Dense:
    """A layer as it was before #185, written without the layers of the builders."""
    kernel_init = clip_factorized_uniform(magnitude)
    return nn.Dense(units, kernel_init=kernel_init, bias_init=clip_factorized_uniform(), name=name)


class _Encoder(nn.Module):
    @nn.compact
    def __call__(self, image):
        for i, (width, size, stride) in enumerate(((32, 8, 4), (64, 4, 2), (64, 3, 1))):
            convolution = nn.Conv(
                width,
                (size, size),
                (stride, stride),
                "VALID",
                kernel_init=nn.initializers.orthogonal(),
                name=f"layers_{2 * i}",
            )
            image = nn.relu(convolution(image))
        return nn.relu(_dense(512, 1.0, "layers_7")(image.reshape(len(image), -1)))


class _Features(nn.Module):
    @nn.compact
    def __call__(self, image):
        return _Encoder(name="embedding_unified_image")(image)


class _Head(nn.Module):
    outputs: int

    @nn.compact
    def __call__(self, features):
        return _dense(self.outputs, 0.01, "Dense_0")(features)


class _Policy(nn.Module):
    @nn.compact
    def __call__(self, image):
        features = _Features(name="PreProcess_0")(image)
        return _Head(4, name="Actor_0")(features), features


class _Value(nn.Module):
    @nn.compact
    def __call__(self, features):
        return _Head(1, name="Critic_0")(features)


def test_projection_without_init_is_that_of_its_own_change():
    """Bit for bit #179: orthogonal convolutions, and uniform dense layers with random biases.

    The names of the modules are those of the builders, because they decide the initial values.
    """
    image = jax.random.uniform(KEY, (4, *IMAGES["unified_image"]))
    actor_key, critic_key = jax.random.split(KEY)
    (logits, features), policy = _Policy().init_with_output(actor_key, image)
    values, value = _Value().init_with_output(critic_key, features)

    options = {"actor_model": SHARED, "critic_model": SHARED}
    make = _maker("ac.ac")(IMAGES, (4,), "discrete", options)
    actor, critic, actor_params, critic_params = make(KEY)
    observations = {"unified_image": image}
    actual = (
        actor_params,
        critic_params,
        actor(actor_params, None, observations),
        critic(critic_params, actor_params, None, observations),
    )
    expected = (policy, value, logits, values)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert (a.dtype, a.shape) == (b.dtype, b.shape)
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


@pytest.mark.parametrize(
    ("build", "expected", "nonzero_biases"),
    [
        (_qnet("dqn", space=IMAGES), [{"conv": 3, "hidden": 1, "value": 1}], 0),
        (
            _actor_critic("sac", space=IMAGES),
            [{"conv": 3, "hidden": 1, "policy": 2}, {"value": 2}],
            # That of the standard deviation.
            1,
        ),
        # The critic owns the encoder of an image that only it sees, and the init of that encoder.
        (
            _on_policy("discrete", {**IMAGES, "critic_image": (36, 36, 1)}),
            [{"conv": 3, "hidden": 1, "policy": 1}, {"conv": 3, "hidden": 1, "value": 1}],
            0,
        ),
    ],
    ids=["DQN", "SAC", "PPO"],
)
def test_projection_takes_the_hidden_scale_and_bias(build, expected, nonzero_biases):
    """The projection is a hidden layer; with no others, its kernel is the only hidden one."""
    trees, _ = build(replace(SHARED, init=DISTINCT), {})
    roles = {scale: role for role, scale in SCALES.items()}
    counts = [
        Counter(roles[round(_orthogonal_scale(kernel), 4)] for kernel in _kernels(tree))
        for tree in trees
    ]
    assert counts == expected
    biases = [leaf for name, leaf in _named_leaves(trees) if name == "bias"]
    assert sum(bool(np.any(leaf)) for leaf in biases) == nonzero_biases


@pytest.mark.parametrize("compute_dtype", ["float32", "bfloat16"])
def test_projection_and_orthogonal_init_are_the_atari_network_of_clean_rl(compute_dtype):
    """#185: sqrt(2) for the convolutions and the shared layer of 512, 0.01 and 1 for the heads."""
    space = {"unified_image": (84, 84, 4)}
    network = replace(SHARED, init=ORTHOGONAL)
    options = {"actor_model": network, "critic_model": network, "compute_dtype": compute_dtype}
    actor, critic, policy, value = _maker("ac.ac")(space, (4,), "discrete", options)(KEY)

    assert [kernel.shape for kernel in _kernels((policy, value))] == [
        (512, 4),
        (8 * 8 * 4, 32),
        (4 * 4 * 32, 64),
        (3 * 3 * 64, 64),
        (7 * 7 * 64, 512),
        (512, 1),
    ]
    scales = [_orthogonal_scale(kernel) for kernel in _kernels((policy, value))]
    assert scales == pytest.approx([0.01] + [math.sqrt(2)] * 4 + [1.0])
    biases = [leaf for name, leaf in _named_leaves((policy, value)) if name == "bias"]
    assert len(biases) == 6
    assert not any(np.any(leaf) for leaf in biases)
    assert _dtypes((policy, value)) == {"float32"}

    observations = {"unified_image": _breakout_frames(160)}
    log_probs = jax.nn.log_softmax(jax.jit(actor)(policy, None, observations))
    entropy = -jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)
    np.testing.assert_allclose(entropy, math.log(4), atol=1e-3)
    assert jnp.std(jax.jit(critic)(value, policy, None, observations)) > 1e-3


def test_projection_with_init_multiplies_in_bfloat16_and_adds_its_bias_in_float32():
    """As in #170, bfloat16 rounds 1.001 to 1 and a gradient of 257 to 256."""
    network = MLPConfig((), visual_projection=LayerConfig(1), init=ORTHOGONAL)
    options = {"actor_model": network, "critic_model": network, "compute_dtype": "bfloat16"}
    actor, _, params, _ = _maker("ac.ac")(IMAGES, (4,), "discrete", options)(KEY)
    observations = {"unified_image": jnp.zeros((257, *IMAGES["unified_image"]))}

    text = jax.jit(actor).lower(params, None, observations).as_text()
    assert _products(text) == {("bf16", "bf16"): 1, ("f32", "f32"): 1}

    # One feature of 1 after the convolutions, so that the projection computes 1 * 1 + 0.001.
    params = jax.tree.map(jnp.zeros_like, params)
    layers = params["params"]["PreProcess_0"]["embedding_unified_image"]
    layers["layers_4"]["bias"] = layers["layers_4"]["bias"].at[0].set(1)
    layers["layers_7"] = {"kernel": jnp.ones((64, 1)), "bias": jnp.full(1, 0.001)}
    params["params"]["Actor_0"]["Dense_0"]["kernel"] = jnp.ones((1, 4))

    def total(params):
        logits = actor(params, None, observations)
        return logits[:, 0].sum(), logits

    gradient, logits = jax.grad(total, has_aux=True)(params)
    np.testing.assert_array_equal(logits, np.full((257, 4), np.float32(1.001)))
    encoder = gradient["params"]["PreProcess_0"]["embedding_unified_image"]
    np.testing.assert_array_equal(encoder["layers_7"]["bias"], [np.float32(257)])


# --- With bfloat16 ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["DQN image", "TQC", "TD3 simba", "A2C and PPO image"])
def test_init_and_bfloat16_work_together(name):
    """The initial parameters and which products are reduced do not depend on each other."""
    case = CASES[name]
    network = replace(case.network, init=ORTHOGONAL)
    full, _ = case.build(network, {"compute_dtype": "float32"})
    reduced, forward = case.build(network, {"compute_dtype": "bfloat16"})

    assert _dtypes(reduced) == {"float32"}
    for (leaf_name, a), (_, b) in zip(_named_leaves(full), _named_leaves(reduced), strict=True):
        np.testing.assert_array_equal(a, b, err_msg=leaf_name)
    text = jax.jit(forward).lower(reduced).as_text()
    assert _products(text) == {("bf16", "bf16"): case.hidden, ("f32", "f32"): case.heads}
    gradient, (outputs, _) = jax.jit(jax.grad(lambda v: _loss(forward, v), has_aux=True))(reduced)
    for tree in (gradient, outputs):
        assert _dtypes(tree) == {"float32"}
        assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(tree))


def test_biases_of_a_bfloat16_layer_with_init_are_exact():
    """bfloat16 rounds 1.001 to 1, so 1 * 1 + 0.001 shows the dtype in which a bias is added."""
    config = MLPConfig((LayerConfig(1, "identity"),), compute_dtype="bfloat16", init=ORTHOGONAL)

    class Body(nn.Module):
        @nn.compact
        def __call__(self, inputs):
            return network_body(inputs, config)

    params = Body().init(KEY, jnp.ones((1, 1)))["params"]["Dense_0"]
    assert params["bias"].dtype == jnp.float32 and params["bias"] == 0
    trained = {"params": {"Dense_0": {"kernel": jnp.ones((1, 1)), "bias": jnp.full(1, 0.001)}}}
    output = Body().apply(trained, jnp.ones((1, 1)))
    np.testing.assert_array_equal(output, [[np.float32(1.001)]])


# --- Models that cannot apply an init -----------------------------------------------------------


@pytest.mark.parametrize("role", ["actor_model", "critic_model"])
def test_xqc_rejects_init(role):
    """XQC projects the kernels of its MLPs to unit norm, so a scale would do nothing."""
    with pytest.raises(ValueError, match="does not support init"):
        _maker("dpg.xqc")(VECTORS, (ACTIONS,), {role: MLPConfig(init=ORTHOGONAL)})


@pytest.mark.parametrize("kind", ["simbav2", "flashsac"])
def test_normalized_networks_reject_init(kind):
    """FlashSAC accepts no other type than its own, so this covers its builder as well."""
    with pytest.raises(ValueError, match=f"'{kind}' does not support init"):
        ResidualConfig(kind, init=ORTHOGONAL)
    with pytest.raises(ValueError, match=f"'{kind}' does not support init"):
        parse_model_config({"type": kind, "blocks": [16], "init": "orthogonal"})


@pytest.mark.parametrize("name", HAIKU_BUILDERS)
def test_haiku_builders_reject_init(name):
    pytest.importorskip("haiku")
    make = import_module(f"model_builder.haiku.{name}_builder").model_builder_maker
    roles = ("model",) if name.startswith("qnet.") else ("actor_model", "critic_model")
    for role in roles:
        with pytest.raises(ValueError, match="does not support init"):
            HAIKU_BUILDERS[name](make, {role: MLPConfig(init=ORTHOGONAL)})


def test_a_custom_q_network_has_to_opt_in():
    """``make_qnet_builder`` cannot know whether the class it is given reads the init."""

    class Custom(nn.Module):
        action_size: list[int]
        network: MLPConfig
        noisy: bool
        dueling: bool

        @nn.compact
        def __call__(self, feature):
            return nn.Dense(self.action_size[0])(feature)

    def make(init, **options):
        network = {"model": MLPConfig(init=init)}
        return make_qnet_builder(VECTORS, Custom, [ACTIONS], False, False, network, **options)

    with pytest.raises(ValueError, match="does not support init"):
        make(ORTHOGONAL)
    assert callable(make(None))
    assert callable(make(ORTHOGONAL, supports_init=True))


def test_transition_accepts_factories_without_an_init():
    """Factories of the width and the dtype, as before #185, work as long as there is no init."""
    calls = []

    def factory(width, compute_dtype):
        calls.append((width, compute_dtype))
        return nn.Conv(width, (1, 1))

    feature, action = jnp.ones((1, 4, 4, 8)), jnp.ones((1, 4, 4, ACTIONS))
    transition = Transition(node=16, layer=factory, last=factory, compute_dtype="bfloat16")
    output, _ = transition.init_with_output(KEY, feature, action)
    assert output.shape == feature.shape
    assert calls == [(16, "bfloat16"), (16, "bfloat16"), (8, "bfloat16")]

    # They cannot apply an init, and must not drop it silently.
    with pytest.raises(TypeError):
        transition.clone(init_config=ORTHOGONAL).init(KEY, feature, action)


# --- Command line -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("runner", "algo", "library", "model", "supported"),
    [
        ("pg", "PPO", "flax", MLP, True),
        ("pg", "PPO", "flax", PROJECTED, True),
        ("dpg", "SAC", "flax", MLP, True),
        ("dpg", "SAC", "flax", {"type": "simba", "blocks": [16]}, True),
        ("dpg", "SAC", "flax", {"type": "simbav2", "blocks": [16]}, False),
        ("dpg", "FlashSAC", "flax", {"type": "flashsac", "blocks": [16]}, False),
        ("dpg", "XQC", "flax", MLP, False),
        ("dpg", "SAC", "haiku", MLP, False),
        ("pg", "PPO", "haiku", MLP, False),
        ("qnet", "DQN", "haiku", MLP, False),
    ],
)
def test_dry_run_rejects_models_that_cannot_apply_init(
    runner, algo, library, model, supported, tmp_path, capsys
):
    """A sweep must not start when one of its variants would fail while it builds its model."""
    name = "model" if runner == "qnet" else "critic_model"
    base = {"env": "CartPole-v1", "algo": algo, "model_lib": library, name: "model.json"}
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text(yaml.safe_dump({"runner": runner, "category": "test", "base": base}))

    (tmp_path / "model.json").write_text(json.dumps(model))
    assert exp.main([str(sweep), "--dry-run"]) == 0

    (tmp_path / "model.json").write_text(json.dumps({**model, "init": "orthogonal"}))
    capsys.readouterr()
    if supported:
        assert exp.main([str(sweep), "--dry-run"]) == 0
        return
    with pytest.raises(SystemExit) as error:
        exp.main([str(sweep), "--dry-run"])
    assert error.value.code == 2
    assert "does not support init" in capsys.readouterr().err


FLAX_ALGORITHMS = [
    (runner, algo, spec.builder)
    for runner, family in exp.RUNNERS.items()
    for algo, spec in family.algos.items()
    # FlashSAC takes no MLP, and its own network type rejects an init.
    if spec.builder != "flashsac"
]


@pytest.mark.parametrize(("runner", "algo", "builder"), FLAX_ALGORITHMS)
def test_command_line_and_flax_builders_agree_on_init(runner, algo, builder, tmp_path):
    """The command line checks the support without the builders, so the two could drift apart."""
    family = exp.RUNNERS[runner]
    names = ("model",) if family.maker_pkg.endswith(".qnet") else ("actor_model", "critic_model")
    path = tmp_path / "model.json"
    path.write_text(json.dumps({**MLP, "init": "orthogonal"}))

    def accepts(call, error):
        try:
            call()
        except error:
            return False
        return True

    argv = ["--env", "CartPole-v1", "--algo", algo]
    for name in names:
        argv += [f"--{name}", str(path)]
    package = family.maker_pkg.format(lib="flax").removeprefix("model_builder.flax.")
    make, options = _maker(f"{package}.{builder}"), {name: str(path) for name in names}
    if package == "ac":
        arguments = (VECTORS, (ACTIONS,), "discrete")
    elif package == "dpg":
        arguments = (VECTORS, (ACTIONS,)) + ((QUANTILES,) if builder == "tqc" else ())
    else:
        quantiles = (QUANTILES,) if builder in ("c51", "qrdqn", "fqf", "spr", "bbf") else ()
        arguments = (VECTORS, [ACTIONS], False, False, *quantiles)

    applied = accepts(lambda: make(*arguments, options), ValueError)
    assert accepts(lambda: parse_runner_args(family, argv), SystemExit) == applied
    assert applied == (builder != "xqc")


# --- Model JSON ---------------------------------------------------------------------------------


def test_presets_have_the_scales_of_their_references():
    """#185 lists those of CleanRL; those of Flax, which SBX uses for TQC, have no scale."""
    assert asdict(ORTHOGONAL) == {
        "kernel": "orthogonal",
        "bias": "zeros",
        "conv_scale": math.sqrt(2),
        "hidden_scale": math.sqrt(2),
        "policy_scale": 0.01,
        "value_scale": 1.0,
    }
    lecun = asdict(INIT_PRESETS["lecun_normal"])
    assert (lecun.pop("kernel"), lecun.pop("bias")) == ("lecun_normal", "zeros")
    assert set(lecun.values()) == {1.0}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("orthogonal", ORTHOGONAL),
        ("lecun_normal", INIT_PRESETS["lecun_normal"]),
        ({"kernel": "orthogonal"}, ORTHOGONAL),
        (
            {"kernel": "orthogonal", "bias": "default", "value_scale": 3},
            replace(ORTHOGONAL, bias="default", value_scale=3),
        ),
        (asdict(DISTINCT), DISTINCT),
    ],
)
@pytest.mark.parametrize("model", [MLP, PROJECTED, {"type": "simba", "blocks": [16]}])
def test_init_survives_a_round_trip_through_a_file(model, value, expected, tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({**model, "init": value}))
    config = load_model_config(path)
    assert config.init == expected

    description = model_config_dict(config)
    # The metadata of a run has the resolved values, not the name of a preset that may change.
    assert description["init"] == asdict(expected)
    path.write_text(json.dumps(description))
    assert load_model_config(path) == config


@pytest.mark.parametrize(
    "value",
    [
        "uniform",
        "",
        1,
        True,
        [],
        {},
        {"bias": "zeros"},
        {"kernel": "uniform"},
        {"kernel": ["orthogonal"]},
        {"kernel": "orthogonal", "bias": "ones"},
        {"kernel": "orthogonal", "bias": None},
        {"kernel": "orthogonal", "gain": 1.0},
        *(
            {"kernel": "orthogonal", f"{role}_scale": scale}
            for role in SCALES
            for scale in (0, -1.0, math.inf, math.nan, True, "1", None)
        ),
    ],
)
def test_invalid_init_is_rejected(value, tmp_path):
    with pytest.raises(ValueError, match="init"):
        parse_model_config({**MLP, "init": value})
    path = tmp_path / "model.json"
    path.write_text(json.dumps({**MLP, "init": value}))
    with pytest.raises(ValueError, match="Invalid model config"):
        load_model_config(path)


@pytest.mark.parametrize("config", [MLPConfig(), ResidualConfig("simba")])
def test_init_of_a_network_is_validated_and_immutable(config):
    assert config.init is None
    with pytest.raises(ValueError, match="InitConfig"):
        replace(config, init="orthogonal")
    with pytest.raises(FrozenInstanceError):
        config.init = ORTHOGONAL
    with pytest.raises(FrozenInstanceError):
        ORTHOGONAL.policy_scale = 1.0
