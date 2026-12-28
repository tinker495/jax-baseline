"""Issue #179. The shared image encoder may include a projection before the private heads.

Author: ksjung (tinker495)
The reference architecture and shapes below follow the original Nature CNN and linear heads.
"""

from pathlib import Path
from unittest.mock import Mock

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from experiments.cli import exp
from experiments.cli._validation import parse_runner_args
from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C import base_class
from jaxbl.core.epoch_buffer import encode_transition_flags
from jaxbl.PPO.ppo import PPO
from model_builder.flax.ac.ac_builder import model_builder_maker
from model_builder.flax.dpg import ddpg_builder, xqc_builder
from model_builder.flax.initializers import clip_factorized_uniform
from model_builder.flax.layers import Dense
from model_builder.flax.Module import PreProcess
from model_builder.flax.qnet import bbf_builder, dqn_builder, spr_builder
from model_builder.model_config import (
    LayerConfig,
    MLPConfig,
    load_model_config,
    model_config_dict,
    parse_model_config,
)

MODELS = Path(__file__).resolve().parents[1] / "experiments/configs/models"
KEY = jax.random.key(179)
ATARI = {"unified_img": (84, 84, 4)}
SMALL = {"unified_img": (36, 36, 1)}
SHARED = MLPConfig(layers=(), visual_projection=LayerConfig(512))


def _build(space, actor, critic):
    options = {"actor_model": actor, "critic_model": critic}
    return model_builder_maker(space, (4,), "discrete", options)(KEY)


# Author: ksjung (tinker495). Exports must preserve both old presets and the activation
# of a shared projection even when there are no private layers to carry it.
def test_projection_json_round_trip():
    linear = load_model_config(MODELS / "mlp_linear.json")
    assert model_config_dict(linear) == {
        "type": "mlp",
        "layers": [],
        "activation": [],
        "embedding_mode": "normal",
    }
    assert load_model_config(MODELS / "mlp_visual_512_relu.json") == SHARED
    config = parse_model_config(
        {"type": "mlp", "layers": [], "activation": "elu", "visual_projection": 32}
    )
    assert config == MLPConfig((), visual_projection=LayerConfig(32, "elu"))
    assert model_config_dict(config)["visual_projection"] == {"units": 32, "activation": "elu"}
    assert parse_model_config(model_config_dict(config)) == config


# Author: ksjung (tinker495). Widths and activations must obey the same rules as hidden layers.
@pytest.mark.parametrize(
    "value",
    [
        0,
        True,
        -1,
        1.5,
        [],
        {},
        {"units": 4, "activation": "unknown"},
        {"units": False, "activation": "relu"},
        {"units": 4, "activation": "relu", "extra": 1},
    ],
)
def test_invalid_projection(value):
    with pytest.raises(ValueError):
        parse_model_config({"type": "mlp", "layers": [], "visual_projection": value})


# Author: ksjung (tinker495). Never infer a projection activation from private layer indices.
def test_projection_requires_an_unambiguous_layer():
    with pytest.raises(ValueError, match="visual_projection"):
        MLPConfig(visual_projection=512)
    with pytest.raises(ValueError, match="visual_projection"):
        parse_model_config(
            {"type": "mlp", "layers": [4], "activation": ["elu"], "visual_projection": 8}
        )


class _OriginalEncoder(nn.Module):
    @nn.compact
    def __call__(self, image):
        for i, (width, size, stride) in enumerate(((32, 8, 4), (64, 4, 2), (64, 3, 1))):
            image = nn.relu(
                nn.Conv(
                    width,
                    (size, size),
                    strides=(stride, stride),
                    padding="VALID",
                    kernel_init=nn.initializers.orthogonal(),
                    name=f"layers_{2 * i}",
                )(image)
            )
        return image.reshape(image.shape[0], -1)


class _OriginalPreProcess(nn.Module):
    @nn.compact
    def __call__(self, image):
        return _OriginalEncoder(name="embedding_unified_img")(image)


class _OriginalHead(nn.Module):
    outputs: int

    @nn.compact
    def __call__(self, features):
        hidden = nn.relu(Dense(32)(features))
        return Dense(self.outputs, kernel_init=clip_factorized_uniform(0.01))(hidden)


class _OriginalActor(nn.Module):
    @nn.compact
    def __call__(self, image):
        features = _OriginalPreProcess(name="PreProcess_0")(image)
        return _OriginalHead(4, name="Actor_0")(features), features


class _OriginalCritic(nn.Module):
    @nn.compact
    def __call__(self, features):
        return _OriginalHead(1, name="Critic_0")(features)


# Author: ksjung (tinker495). Independent pre-#179 layout protects checkpoint names, seeds
# and exact results without relying on machine-specific snapshots of orthogonal initialization.
def test_unset_projection_matches_original_model():
    image = jax.random.uniform(KEY, (2, *SMALL["unified_img"]))
    obs = {"unified_img": image}
    actor_key, critic_key = jax.random.split(KEY)
    (logits, features), original_a = _OriginalActor().init_with_output(actor_key, image)
    values, original_c = _OriginalCritic().init_with_output(critic_key, features)
    actor, critic, a, c = _build(
        SMALL, {"type": "mlp", "layers": [32]}, MLPConfig((LayerConfig(32),))
    )
    expected = (original_a, original_c, logits, values)
    actual = (a, c, actor(a, None, obs), critic(c, a, None, obs))
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def _projection(params):
    return params["params"]["PreProcess_0"]["embedding_unified_img"]["layers_7"]


# Author: ksjung (tinker495). One 7x7x64 -> 512 matrix plus bias replaces two private layers.
# Both losses must reach those same actor-owned weights, even with linear heads.
def test_atari_projection_is_shared_and_trainable_from_both_losses():
    private = MODELS / "mlp_512x1_relu.json"
    _, _, old_a, old_c = _build(ATARI, private, private)
    actor, critic, a, c = _build(ATARI, SHARED, SHARED)
    width = 7 * 7 * 64
    assert _projection(a)["kernel"].shape == (width, 512)
    assert _projection(a)["bias"].shape == (512,)
    assert sum(x.shape == (width, 512) for x in jax.tree.leaves((a, c))) == 1
    assert a["params"]["Actor_0"]["Dense_0"]["kernel"].shape == (512, 4)
    assert c["params"]["Critic_0"]["Dense_0"]["kernel"].shape == (512, 1)

    def count(params):
        return sum(x.size for x in jax.tree.leaves(params))

    assert count((old_a, old_c)) - count((a, c)) == (width + 1) * 512
    obs = {"unified_img": jax.random.uniform(KEY, (2, 84, 84, 4))}

    def policy_loss(params):
        return -jax.nn.log_softmax(actor(params, None, obs))[:, 0].mean()

    def value_loss(params):
        return jnp.square(critic(c, params, None, obs) - 1).mean()

    for loss in (policy_loss, value_loss):
        gradient = _projection(jax.grad(loss)(a))
        for leaf in gradient.values():
            assert np.isfinite(leaf).all() and np.any(leaf)


# Author: ksjung (tinker495). The critic owns only its private images. The vector bypasses
# both projections and neither privileged input can influence the policy.
def test_asymmetric_image_and_vector_inputs():
    space = {**SMALL, "critic_state": (3,), "critic_img": (8, 8, 1)}
    private = MLPConfig((), embedding_mode="resnet", visual_projection=LayerConfig(7, "tanh"))
    actor, critic, a, c = _build(space, SHARED, private)
    assert set(a["params"]["PreProcess_0"]) == {"embedding_unified_img"}
    assert set(c["params"]["PreProcess_0"]) == {"embedding_critic_img"}
    assert c["params"]["Critic_0"]["Dense_0"]["kernel"].shape == (512 + 3 + 7, 1)
    obs = {k: jnp.zeros((2, *shape)) for k, shape in space.items()}
    for key in ("critic_state", "critic_img"):
        changed = {**obs, key: jax.random.uniform(KEY, obs[key].shape)}
        np.testing.assert_array_equal(actor(a, None, obs), actor(a, None, changed))
        assert np.any(critic(c, a, None, obs) != critic(c, a, None, changed))


# Author: ksjung (tinker495). Each camera needs its own projection and activation before
# concatenation. A vector between the two cameras must keep its original values and order.
def test_separate_camera_projections_and_vector_bypass():
    space = {**SMALL, "unified_state": (2,), "actor_img": (36, 36, 1)}
    encoder = PreProcess(space, visual_projection=LayerConfig(1, "tanh"))
    obs = {k: jnp.zeros((1, *shape)) for k, shape in space.items()}
    obs["unified_state"] = jnp.array([[2.0, -3.0]])
    params = jax.tree.map(jnp.zeros_like, encoder.init(KEY, obs))
    for key, bias in (("unified_img", 1.0), ("actor_img", -1.0)):
        params["params"][f"embedding_{key}"]["layers_7"]["bias"] = jnp.array([bias])
    expected = [[np.tanh(1.0), 2.0, -3.0, np.tanh(-1.0)]]
    np.testing.assert_allclose(encoder.apply(params, obs), expected, atol=1e-7)
    shared = encoder.apply(params, obs, method=encoder.shared_features)
    assert set(shared) == {"unified_img", "unified_state"}


# Author: ksjung (tinker495). As in #170, 1.001 and the gradient 257 would round in BF16.
def test_bfloat16_projection_keeps_bias_and_gradient_in_float32():
    network = MLPConfig((), visual_projection=LayerConfig(1), compute_dtype="bfloat16")
    actor, _, params, _ = _build(SMALL, network, network)
    obs = {"unified_img": jnp.zeros((257, 36, 36, 1))}
    params = jax.tree.map(jnp.zeros_like, params)
    layers = params["params"]["PreProcess_0"]["embedding_unified_img"]
    # One nonzero feature at the final convolution gives exactly 1 * 1 + 0.001.
    layers["layers_4"]["bias"] = layers["layers_4"]["bias"].at[0].set(1)
    projection = layers["layers_7"]
    projection["kernel"] = jnp.ones_like(projection["kernel"])
    projection["bias"] = jnp.array([0.001], jnp.float32)
    params["params"]["Actor_0"]["Dense_0"]["kernel"] = jnp.ones((1, 4))

    def total(params):
        logits = actor(params, None, obs)
        return logits[:, 0].sum(), logits

    text = jax.jit(total).lower(params).as_text()
    product, head = [line for line in text.splitlines() if "stablehlo.dot_general" in line]
    assert "tensor<257x64xbf16>, tensor<64x1xbf16>" in product
    assert "tensor<257x1xf32>, tensor<1x4xf32>" in head
    gradient, logits = jax.grad(total, has_aux=True)(params)
    assert logits.dtype == jnp.float32
    np.testing.assert_array_equal(logits, np.full((257, 4), np.float32(1.001)))
    np.testing.assert_array_equal(_projection(gradient)["bias"], [257])


# Author: ksjung (tinker495). Builders with spatial latent states must reject a flat projection.
@pytest.mark.parametrize("builder", [spr_builder, bbf_builder])
def test_spatial_qnets_reject_projection(builder):
    with pytest.raises(ValueError, match="visual_projection"):
        builder.model_builder_maker(SMALL, [4], False, False, 7, {"model": SHARED})


# Author: ksjung (tinker495). XQC's unit-norm update only visits Dense_* kernels,
# so neither role may add a projection inside a Sequential image encoder.
@pytest.mark.parametrize("role", ["actor_model", "critic_model"])
def test_xqc_rejects_projection(role):
    with pytest.raises(ValueError, match="visual_projection"):
        xqc_builder.model_builder_maker(SMALL, (2,), {role: SHARED})


# Author: ksjung (tinker495). Sweep dry runs and direct runs must reject unsupported
# presets during argument validation, before creating an environment or a model.
@pytest.mark.parametrize(
    "runner, backend, algo, option",
    [
        ("qnet", "flax", "SPR", "model"),
        ("qnet", "flax", "BBF", "model"),
        ("dpg", "flax", "XQC", "actor_model"),
        ("dpg", "flax", "XQC", "critic_model"),
        ("qnet", "haiku", "DQN", "model"),
        ("pg", "haiku", "PPO", "actor_model"),
        ("dpg", "haiku", "SAC", "critic_model"),
    ],
)
def test_projection_preflight_rejects_unsupported_builders(
    runner, backend, algo, option, capsys, tmp_path, monkeypatch
):
    base = {
        "env": "BreakoutNoFrameskip-v4",
        "algo": algo,
        "model_lib": backend,
        option: str(MODELS / "mlp_visual_512_relu.json"),
    }
    config = tmp_path / "sweep.yaml"
    config.write_text(yaml.safe_dump({"category": "atari", "runner": runner, "base": base}))
    # Keep the CLI's process-wide setup out of the test runner.
    monkeypatch.setattr(exp, "signal", Mock())
    monkeypatch.setattr(exp, "load_runtime_env", Mock())
    with pytest.raises(SystemExit) as error:
        exp.main([str(config), "--dry-run"])
    assert error.value.code == 2
    assert "visual_projection" in capsys.readouterr().err


# Author: ksjung (tinker495). Supported Flax PPO runs must still accept the shared preset.
def test_projection_preflight_accepts_flax_ppo():
    preset = str(MODELS / "mlp_visual_512_relu.json")
    args = ["--env", "BreakoutNoFrameskip-v4", "--algo", "PPO", "--model_lib", "flax"]
    parse_runner_args(exp.RUNNERS["pg"], [*args, "--actor_model", preset, "--critic_model", preset])


# Author: ksjung (tinker495). Flax flattened Q and DPG inputs share the same encoder semantics.
def test_other_flax_builders_use_projection():
    preprocess, _, params = dqn_builder.model_builder_maker(
        SMALL, [4], False, False, {"model": SHARED}
    )(KEY)
    obs = {"unified_img": jnp.ones((1, 36, 36, 1))}
    assert preprocess(params, None, obs).shape == (1, 512)
    options = {"actor_model": SHARED, "critic_model": SHARED}
    _, critic, a, c = ddpg_builder.model_builder_maker(SMALL, (2,), options)(KEY)
    assert a["params"]["act"]["Dense_0"]["kernel"].shape == (512, 2)
    assert c["params"]["critic"]["Dense_0"]["kernel"].shape == (512 + 2, 1)
    grad = jax.grad(lambda p: critic(c, p, None, obs, jnp.ones((1, 2))).sum())(a)
    assert all(not np.any(x) for x in jax.tree.leaves(grad))


# Author: ksjung (tinker495). Neither policy role nor a Q model may silently ignore the setting.
def test_haiku_rejects_projection_at_construction():
    pytest.importorskip("haiku")
    from model_builder.haiku.ac import ac_builder
    from model_builder.haiku.dpg import ddpg_builder
    from model_builder.haiku.qnet import dqn_builder

    for role in ("actor_model", "critic_model"):
        with pytest.raises(ValueError, match="visual_projection"):
            ac_builder.model_builder_maker(SMALL, (4,), "discrete", {role: SHARED})
        with pytest.raises(ValueError, match="visual_projection"):
            ddpg_builder.model_builder_maker(SMALL, (2,), {role: SHARED})
    with pytest.raises(ValueError, match="visual_projection"):
        dqn_builder.model_builder_maker(SMALL, [4], False, False, {"model": SHARED})


# Author: ksjung (tinker495). A real PPO minibatch must update the shared kernel with finite losses.
def test_ppo_train_step(monkeypatch):
    info = (None, None, ATARI, [4], 1, "SingleEnv", "discrete")
    monkeypatch.setattr(base_class, "get_local_env_info", lambda *a, **kw: info)
    agent = PPO(
        None,
        model_builder_maker,
        memory_backend="cpu",
        policy_kwargs={"actor_model": SHARED, "critic_model": SHARED},
        optimizer_factory=make_optimizer_factory("adam", eps=1e-5, grad_max=0.5),
        batch_size=2,
        minibatch_size=2,
        epoch_num=1,
    )
    rng = np.random.default_rng(179)
    images = rng.integers(256, size=(3, 1, 84, 84, 4), dtype=np.uint8)
    flags = encode_transition_flags(np.array([False]), np.array([False]), True)
    for i in range(2):
        obs = {"unified_img": images[i]}
        actions, _, policy = agent.sample_actions(obs, device_env=False)
        agent.buffer.add(
            obs, actions, [1.0], {"unified_img": images[i + 1]}, flags, old_policy=policy
        )
    initial = _projection(agent.actor_params)["kernel"]
    logger = Mock()
    loss = agent.train_step(steps=2, logger_run=logger, log_interval=1)
    metrics = {name: value for (name, value, _), _ in logger.log_metric.call_args_list}
    assert np.isfinite(loss) and np.isfinite(metrics["loss/actor_loss"])
    updated = _projection(agent.actor_params)["kernel"]
    assert np.isfinite(updated).all() and np.any(initial != updated)
