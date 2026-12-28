"""Contract of ``--compute_dtype {float32,bfloat16}``, on CPU.

Author: ksjung (tinker495)
Why: issue #170 found that ``--matmul_precision bfloat16`` leaves every matrix product in float32, and
asked for mixed precision in the model builders of all runners instead.
What: with ``bfloat16``, the hidden dense and convolution layers compute in bfloat16. Everything that
training stores or that the algorithms read stays float32: parameters, batch statistics, gradients,
optimizer state, normalization, output heads and model outputs. The parameter trees do not depend on
the option, so checkpoints work with both dtypes.
The expected numbers of products are counted by hand from the architectures, as explained at ``CASES``.
None of them comes from the output of the builders.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass, replace
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.checkpoint_store import FileCheckpointStore
from experiments.cli._run import _build_agent
from experiments.cli._validation import parse_runner_args
from experiments.cli.exp import RUNNERS
from jaxbl.math.param_updates import project_dense_kernels, project_unit_norm_params
from model_builder.model_config import (
    LayerConfig,
    MLPConfig,
    ResidualConfig,
    load_model_config,
    model_config_dict,
    parse_model_config,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "perf-audit" / "scripts"))

import audit_diagnostics  # noqa: E402
import audit_trace  # noqa: E402
import perf_audit  # noqa: E402

BATCH = 4
ACTIONS = 2
QUANTILES = 5
KEY = jax.random.key(0)
VECTORS = {"unified_state": (6,), "critic_state": (3,)}
# The smallest image that the three convolutions of the normal encoder accept.
IMAGES = {"unified_image": (36, 36, 3)}

# --- Models under test --------------------------------------------------------------------------

# A forward pass returns everything that the algorithms get from a model: its outputs, and the
# updated batch statistics.
Forward = Callable[[tuple], tuple[object, object]]
Network = MLPConfig | ResidualConfig | None
# Takes the network and the other policy options; returns the variables and a forward pass.
Build = Callable[[Network, dict], tuple[tuple, Forward]]


def _observations(space: dict) -> dict[str, jax.Array]:
    keys = jax.random.split(KEY, len(space))
    return {
        name: jax.random.uniform(key, (BATCH, *shape))
        for key, (name, shape) in zip(keys, space.items(), strict=True)
    }


def _maker(module: str):
    return import_module(f"model_builder.flax.{module}_builder").model_builder_maker


def _qnet(
    builder: str, *head: int, space: dict = VECTORS, dueling: bool = False, noisy: bool = False
):
    def build(network: Network, options: dict) -> tuple[tuple, Forward]:
        options = options | {"model": network}
        space_ = {name: shape for name, shape in space.items() if name.startswith("unified_")}
        observations = _observations(space_)
        make = _maker(f"qnet.{builder}")(space_, [ACTIONS], dueling, noisy, *head, options)
        if builder in ("spr", "bbf"):
            preprocess, q, transition, project, predict, params = make(KEY)
            action = jax.nn.one_hot(jnp.zeros(BATCH, jnp.int32), ACTIONS)

            def forward(variables):
                feature = preprocess(variables[0], KEY, observations)
                moved = transition(variables[0], KEY, feature, action)
                projected = project(variables[0], KEY, moved)
                predicted = predict(variables[0], KEY, projected)
                return (feature, q(variables[0], KEY, feature), moved, projected, predicted), ()

            return (params,), forward
        if builder == "fqf":
            preprocess, q, propose, params, proposal_params = make(KEY)

            def forward(variables):
                feature = preprocess(variables[0], KEY, observations)
                fractions = propose(variables[1], KEY, feature)
                return (feature, fractions, q(variables[0], KEY, feature, fractions[1])), ()

            return (params, proposal_params), forward
        preprocess, q, params = make(KEY)
        taus = (jax.random.uniform(KEY, (BATCH, QUANTILES)),) if builder == "iqn" else ()

        def forward(variables):
            feature = preprocess(variables[0], KEY, observations)
            return (feature, q(variables[0], KEY, feature, *taus)), ()

        return (params,), forward

    return build


def _actor_critic(builder: str, *head: int, space: dict = VECTORS):
    """``head`` precedes the policy options of the maker, like the number of quantiles of TQC."""
    observations = _observations(space)
    actions = jax.random.uniform(KEY, (BATCH, ACTIONS), minval=-1.0)

    def build(network: Network, options: dict) -> tuple[tuple, Forward]:
        options = options | {"actor_model": network, "critic_model": network}
        actor, critic, *variables = _maker(f"dpg.{builder}")(space, (ACTIONS,), *head, options)(KEY)

        def forward(variables):
            policy, critics = variables
            if builder in ("xqc", "flashsac"):
                action, policy_state = actor(policy, None, observations, True)
            else:
                action, policy_state = actor(policy, None, observations), ()
            if builder in ("crossq", "xqc", "flashsac"):
                value, critic_state = critic(critics, policy, None, observations, actions, True)
            else:
                value, critic_state = critic(critics, policy, None, observations, actions), ()
            return (action, value), (policy_state, critic_state)

        return tuple(variables), forward

    return build


def _td7(network: Network, options: dict) -> tuple[tuple, Forward]:
    options = options | {"actor_model": network, "critic_model": network}
    observations = _observations(VECTORS)
    actions = jax.random.uniform(KEY, (BATCH, ACTIONS), minval=-1.0)
    functions = _maker("dpg.td7")(VECTORS, (ACTIONS,), options)(KEY)
    encode_actor, encode_critic, encode_action, encode_critic_action, policy, critic = functions[:6]

    def forward(variables):
        actor_encoder, critic_encoder, policy_params, critic_params = variables
        feature, zs = encode_actor(actor_encoder, None, observations)
        zsa = encode_action(actor_encoder, None, zs, actions)
        critic_feature, critic_zs = encode_critic(critic_encoder, actor_encoder, None, observations)
        critic_zsa = encode_critic_action(critic_encoder, None, critic_zs, actions)
        action = policy(policy_params, None, feature, zs)
        value = critic(critic_params, None, critic_feature, critic_zs, critic_zsa, actions)
        return (feature, zs, zsa, critic_feature, critic_zs, critic_zsa, action, value), ()

    return functions[6:], forward


def _on_policy(action_type: str, space: dict = VECTORS):
    def build(network: Network, options: dict) -> tuple[tuple, Forward]:
        options = options | {"actor_model": network, "critic_model": network}
        observations = _observations(space)
        make = _maker("ac.ac")(space, (ACTIONS,), action_type, options)
        actor, critic, *variables = make(KEY)

        def forward(variables):
            policy, critic_params = variables
            return (
                actor(policy, None, observations),
                critic(critic_params, policy, None, observations),
            ), ()

        return tuple(variables), forward

    return build


@dataclass(frozen=True)
class Case:
    build: Build
    # Matrix products of one forward pass of all models of the algorithm.
    hidden: int
    heads: int
    convolutions: int = 0
    # None is the default of the algorithm.
    network: Network = MLPConfig((LayerConfig(16),) * 2)


@lru_cache(maxsize=None)
def _model(case: Case, compute_dtype: str | None) -> tuple[tuple, Forward]:
    options = {} if compute_dtype is None else {"compute_dtype": compute_dtype}
    return case.build(case.network, options)


SIMBA = ResidualConfig("simba", (16, 24))
SIMBA_V2 = ResidualConfig("simbav2", (16, 24))
FLASHSAC = ResidualConfig("flashsac", (16, 24))

# The MLP under test has two hidden layers, so a model with one head has 2 hidden products + 1 head.
# The twin critics are one batched product. A residual body of blocks (16, 24) has an embedding, a
# projection from 16 to 24, and two products in each block: 6. A head of SimbaV2 adds a hidden one.
CASES = {
    "DQN": Case(_qnet("dqn"), 2, 1),
    # Two streams.
    "DQN dueling": Case(_qnet("dqn", dueling=True), 4, 2),
    "DQN dueling noisy": Case(_qnet("dqn", dueling=True, noisy=True), 4, 2),
    "DQN image": Case(_qnet("dqn", space=IMAGES), 2, 1, convolutions=3),
    "C51": Case(_qnet("c51", 7), 2, 1),
    "C51 dueling noisy": Case(_qnet("c51", 7, dueling=True, noisy=True), 4, 2),
    "QRDQN": Case(_qnet("qrdqn", QUANTILES), 2, 1),
    "QRDQN dueling": Case(_qnet("qrdqn", QUANTILES, dueling=True), 4, 2),
    # A layer after the preprocessing and one that embeds the quantiles.
    "IQN": Case(_qnet("iqn"), 4, 1),
    "IQN dueling noisy": Case(_qnet("iqn", dueling=True, noisy=True), 6, 2),
    # IQN, and a hidden layer and a head that propose the quantiles.
    "FQF": Case(_qnet("fqf", QUANTILES), 5, 2),
    # The Q-network (2 + 1), projection (2 + 1) and prediction (1 + 1). Three convolutions encode the
    # image and three make the transition.
    "SPR": Case(_qnet("spr", 7, space=IMAGES), 5, 3, convolutions=6),
    # Three blocks with one convolution and two residual blocks of two, and the transition.
    "BBF": Case(
        _qnet("bbf", 7, space=IMAGES),
        5,
        3,
        convolutions=18,
        network=MLPConfig((LayerConfig(16),) * 2, embedding_mode="resnet"),
    ),
    "DDPG": Case(_actor_critic("ddpg"), 4, 2),
    "TD3": Case(_actor_critic("td3"), 4, 2),
    "TD3 simba": Case(_actor_critic("td3"), 12, 2, network=SIMBA),
    "TD3 simbav2": Case(_actor_critic("td3"), 14, 2, network=SIMBA_V2),
    # A Gaussian policy has two heads.
    "SAC": Case(_actor_critic("sac"), 4, 3),
    # The critic runs the encoder of the actor for the image that they share.
    "SAC image": Case(_actor_critic("sac", space=IMAGES), 4, 3, convolutions=6),
    "SAC simba": Case(_actor_critic("sac"), 12, 3, network=SIMBA),
    "SAC simbav2": Case(_actor_critic("sac"), 15, 3, network=SIMBA_V2),
    "TQC": Case(_actor_critic("tqc", QUANTILES), 4, 3),
    "TQC simbav2": Case(_actor_critic("tqc", QUANTILES), 15, 3, network=SIMBA_V2),
    "CrossQ": Case(_actor_critic("crossq"), 4, 3),
    "CrossQ simba": Case(_actor_critic("crossq"), 12, 3, network=SIMBA),
    "CrossQ simbav2": Case(_actor_critic("crossq"), 15, 3, network=SIMBA_V2),
    "XQC": Case(_actor_critic("xqc"), 4, 3),
    # Two encoders with three layers for the state and three for the action. The policy and the
    # critic have an input layer before their MLP.
    "TD7": Case(_td7, 18, 2),
    # Two encoders that are two bodies each; the policy and the critic are two bodies and a head.
    "TD7 simbav2": Case(_td7, 50, 2, network=SIMBA_V2),
    # #170: 10 hidden products and 3 heads for the default network. Each of the two encoders has an
    # embedding and two blocks of the same width.
    "FlashSAC": Case(_actor_critic("flashsac"), 10, 3, network=None),
    "FlashSAC projection": Case(_actor_critic("flashsac"), 12, 3, network=FLASHSAC),
    "A2C and PPO discrete": Case(_on_policy("discrete"), 4, 2),
    "A2C and PPO continuous": Case(_on_policy("continuous"), 4, 2),
    "A2C and PPO image": Case(_on_policy("discrete", IMAGES), 4, 2, convolutions=6),
}


@pytest.fixture(params=CASES, scope="module")
def case(request) -> Case:
    return CASES[request.param]


def _dtypes(tree: object) -> set[str]:
    return {str(leaf.dtype) for leaf in jax.tree.leaves(tree)}


def _paths(tree: object) -> list[str]:
    return [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(tree)]


def _loss(forward: Forward, variables: tuple) -> tuple[jax.Array, object]:
    outputs, state = forward(variables)
    return sum(jnp.mean(jnp.square(leaf)) for leaf in jax.tree.leaves(outputs)), (outputs, state)


@lru_cache(maxsize=None)
def _lower(case: Case, compute_dtype: str | None) -> str:
    variables, forward = _model(case, compute_dtype)
    return jax.jit(forward).lower(variables).as_text()


def _products(text: str) -> dict[tuple[str, str], int]:
    """The matrix products of a StableHLO module by the dtypes of their operands."""
    found: dict[tuple[str, str], int] = {}
    for product, count in audit_trace.matmul_operands(text).items():
        operands = product.lhs_dtype, product.rhs_dtype
        found[operands] = found.get(operands, 0) + count
    return found


def _result_dtype(line: str) -> str:
    return re.findall(r"tensor<(?:\d+x)*(\w+)>", line)[-1]


# --- Builders -----------------------------------------------------------------------------------


def test_parameters_are_float32_and_do_not_depend_on_the_compute_dtype(case):
    """Same paths, shapes and initial values, so that neither checkpoints nor seeds change."""
    unset, _ = _model(case, None)
    full, _ = _model(case, "float32")
    reduced, _ = _model(case, "bfloat16")

    assert _dtypes(reduced) == {"float32"}
    for other in (unset, full):
        assert _paths(other) == _paths(reduced)
        assert all(
            np.array_equal(a, b)
            for a, b in zip(jax.tree.leaves(other), jax.tree.leaves(reduced), strict=True)
        )


def test_float32_is_the_default_and_has_no_reduced_operation(case):
    unset = _lower(case, None)
    full = _lower(case, "float32")

    assert unset == full
    assert "bf16" not in unset
    assert _products(unset) == {("f32", "f32"): case.hidden + case.heads}


def test_bfloat16_reduces_the_hidden_layers_and_not_the_heads(case):
    text = _lower(case, "bfloat16")

    assert _products(text) == {("bf16", "bf16"): case.hidden, ("f32", "f32"): case.heads}
    convolutions = [line for line in text.splitlines() if "stablehlo.convolution" in line]
    assert [_result_dtype(line) for line in convolutions] == ["bf16"] * case.convolutions


def test_normalization_and_distributions_compute_in_float32(case):
    """Means, norms, softmax, noise and the like have none of these operations in bfloat16.

    The hidden activations under test need none of them either.
    """
    text = _lower(case, "bfloat16")

    sensitive = r"stablehlo\.(sqrt|rsqrt|divide|exponential|log|tanh|cosine|reduce)\b(?!_)"
    lines = [line for line in text.splitlines() if re.search(sensitive, line)]
    assert not [line for line in lines if "bf16" in line]


def test_outputs_state_gradients_and_optimizer_stay_float32(case):
    variables, forward = _model(case, "bfloat16")
    optimizer = optax.adam(1e-3)

    @jax.jit
    def update(variables, optimizer_state):
        gradient, (outputs, state) = jax.grad(lambda v: _loss(forward, v), has_aux=True)(variables)
        updates, optimizer_state = optimizer.update(gradient, optimizer_state)
        return optax.apply_updates(variables, updates), optimizer_state, gradient, outputs, state

    updated, optimizer_state, gradient, outputs, state = update(
        variables, optimizer.init(variables)
    )

    for tree in (outputs, gradient, updated):
        assert _dtypes(tree) == {"float32"}
    # Adam also counts its steps.
    assert _dtypes(optimizer_state) == {"float32", "int32"}
    assert _dtypes(state) <= {"float32"}
    for leaf in jax.tree.leaves((outputs, state, gradient, optimizer_state, updated)):
        assert np.isfinite(leaf).all()
    assert any(np.any(leaf) for leaf in jax.tree.leaves(gradient))


def test_checkpoints_are_interchangeable(case, tmp_path):
    """A model of either dtype restores what the other saved and computes nearly the same.

    bfloat16 has 8 significant bits, so each rounding is off by at most 2**-9 = 0.2%. 5% leaves room
    for the dozen layers that the deepest model stacks.
    """
    full, full_forward = _model(case, "float32")
    reduced, reduced_forward = _model(case, "bfloat16")
    store = FileCheckpointStore()
    results = []
    for index, (saved, forward) in enumerate(((reduced, full_forward), (full, reduced_forward))):
        path = str(tmp_path / str(index))
        store.save(path, saved)
        restored = store.restore(path)
        assert _paths(restored) == _paths(saved)
        assert _dtypes(restored) == {"float32"}
        results.append(jax.jit(forward)(restored))

    for a, b in zip(*map(jax.tree.leaves, results), strict=True):
        assert np.max(np.abs(a - b)) <= 0.05 * max(1.0, np.max(np.abs(a)))


def test_batch_statistics_are_float32():
    """CrossQ, XQC and FlashSAC keep running statistics, which reduced inputs must not degrade."""
    for name in ("CrossQ", "XQC", "FlashSAC"):
        variables, forward = _model(CASES[name], "bfloat16")
        _, state = jax.jit(forward)(variables)
        statistics = [item["batch_stats"] for item in jax.tree.leaves(state, is_leaf=_has_stats)]
        assert statistics
        assert _dtypes(statistics) == {"float32"}


def _has_stats(tree: object) -> bool:
    return isinstance(tree, dict) and "batch_stats" in tree


def test_projected_layers_keep_their_names():
    """The weight projections of XQC and FlashSAC choose the kernels by their paths."""
    (policy, critics), _ = _model(CASES["XQC"], "bfloat16")
    assert {"Dense_0", "Dense_1", "Dense_2", "Dense_3"} <= policy["params"]["act"].keys()
    assert {"Dense_0", "Dense_1", "Dense_2"} <= critics["params"]["critics"].keys()
    projected = project_dense_kernels(policy)["params"]["act"]["Dense_0"]["kernel"]
    assert projected.dtype == jnp.float32

    (policy, critics), _ = _model(CASES["FlashSAC"], "bfloat16")
    layers = {"embed"} | {f"block_{i}_{part}" for i in (0, 1) for part in ("expand", "contract")}
    for encoder in (policy["params"]["act"], critics["params"]["critics"]):
        assert layers <= encoder["Encoder_0"].keys()
    # The builder has projected them already, and doing it again in float32 changes nothing.
    again = project_unit_norm_params(policy["params"])
    for a, b in zip(jax.tree.leaves(again), jax.tree.leaves(policy["params"]), strict=True):
        assert a.dtype == b.dtype == jnp.float32
        np.testing.assert_allclose(a, b, atol=1e-6)


# --- Configuration and command line --------------------------------------------------------------


@pytest.mark.parametrize("config", [MLPConfig(), ResidualConfig("simba")])
def test_compute_dtype_of_a_network_is_validated_and_immutable(config):
    assert config.compute_dtype == "float32"
    assert replace(config, compute_dtype="bfloat16").compute_dtype == "bfloat16"
    for invalid in ("float16", None, jnp.bfloat16):
        with pytest.raises(ValueError, match="compute dtype"):
            replace(config, compute_dtype=invalid)
    with pytest.raises(FrozenInstanceError):
        config.compute_dtype = "bfloat16"


def test_model_files_describe_the_architecture_only():
    """Existing files stay valid. The dtype is an option of the run, not of the model file."""
    files = sorted((ROOT / "experiments" / "configs" / "models").glob("*.json"))
    assert files
    for file in files:
        config = load_model_config(file)
        assert config.compute_dtype == "float32"
        description = model_config_dict(replace(config, compute_dtype="bfloat16"))
        assert description == model_config_dict(config)
        assert parse_model_config(json.loads(json.dumps(description))) == config


ENVIRONMENTS = {
    "qnet": "CartPole-v1",
    "dpg": "Pendulum-v1",
    "pg": "CartPole-v1",
    "impala": "CartPole-v1",
    "apex_qnet": "CartPole-v1",
    "apex_dpg": "Pendulum-v1",
}


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("compute_dtype", [None, "float32", "bfloat16"])
def test_every_runner_passes_the_option_to_its_networks(runner, compute_dtype):
    argv = ["--env", ENVIRONMENTS[runner]]
    if compute_dtype is not None:
        argv += ["--compute_dtype", compute_dtype]
    args = parse_runner_args(RUNNERS[runner], argv)
    _, options = RUNNERS[runner].build_env(args)
    space = {"unified_state": (4,)}
    roles = ("actor_model", "critic_model")
    if runner in ("qnet", "apex_qnet"):
        _maker("qnet.dqn")(space, [ACTIONS], False, False, options)
        roles = ("model",)
    elif runner in ("pg", "impala"):
        _maker("ac.ac")(space, (ACTIONS,), "discrete", options)
    else:
        _maker("dpg.ddpg")(space, (ACTIONS,), options)

    # The builder records the resolved networks for the metadata of the run.
    assert [options[role].compute_dtype for role in roles] == [compute_dtype or "float32"] * len(
        roles
    )


@pytest.mark.parametrize("runner", RUNNERS)
def test_haiku_is_rejected_before_the_environment_is_built(runner, capsys):
    """The Haiku builders compute in float32 only and must not ignore the option silently."""

    def build_env(args):
        raise AssertionError("built an environment")

    argv = ["--env", ENVIRONMENTS[runner], "--model_lib", "haiku", "--compute_dtype", "bfloat16"]
    with pytest.raises(SystemExit) as error:
        _build_agent(replace(RUNNERS[runner], build_env=build_env), argv)

    assert error.value.code == 2
    assert "--compute_dtype bfloat16 requires --model_lib flax" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["float16", "tensorfloat32"])
def test_other_dtypes_are_rejected(value):
    with pytest.raises(SystemExit):
        parse_runner_args(RUNNERS["qnet"], ["--compute_dtype", value])


# --- Performance audit --------------------------------------------------------------------------


def _precision_report(text: str, *runner_args: str, matmul_precision: str | None = None) -> dict:
    return {
        "runner_args": list(runner_args),
        "matmul_precision": {
            "requested": matmul_precision,
            "compiled": [
                {"function": "_train_step", **product._asdict(), "count": count}
                for product, count in audit_trace.matmul_operands(text).items()
            ],
        },
    }


@pytest.mark.parametrize("option", [("--compute_dtype", "bfloat16"), ("--compute_dtype=bfloat16",)])
def test_audit_tells_whether_flashsac_computes_in_bfloat16(option):
    """#170: 13 products, of which 10 are hidden ones."""
    flashsac = CASES["FlashSAC"]
    texts = {dtype: _lower(flashsac, dtype) for dtype in ("float32", "bfloat16")}
    assert _products(texts["bfloat16"]) == {("bf16", "bf16"): 10, ("f32", "f32"): 3}

    clean = _precision_report(texts["bfloat16"], *option)
    assert audit_diagnostics._matmul_precision_noop(clean) is None
    # The option was given, but had no effect.
    evidence = audit_diagnostics._matmul_precision_noop(
        _precision_report(texts["float32"], *option)
    )
    assert evidence is not None
    assert evidence["matmuls"] == 13


HIGH = "stablehlo.dot_general %a, %b, contracting_dims = [1] x [0], precision = [HIGH, HIGH] : "
PRODUCT = HIGH + "(tensor<8x4x{0}>, tensor<4x2x{0}>) -> tensor<8x2x{0}>"


def test_tensorfloat32_does_not_hide_a_compute_dtype_without_effect():
    """With both options, a product at a high precision proves only that the other one works."""
    both = {"matmul_precision": "tensorfloat32"}
    option = ("--compute_dtype", "bfloat16")
    f32, bf16 = PRODUCT.format("f32"), PRODUCT.format("bf16")

    noop = audit_diagnostics._matmul_precision_noop
    assert noop(_precision_report(f32, **both)) is None
    assert noop(_precision_report(f32, *option, **both))["matmuls"] == 1
    assert noop(_precision_report(f"{f32}\n{bf16}", *option, **both)) is None


@pytest.mark.parametrize(
    ("argv", "checks"),
    [
        (["qnet", "--compute_dtype", "bfloat16"], True),
        (["qnet", "--compute_dtype=bfloat16"], True),
        (["qnet", "--check_precision"], True),
        (["qnet", "--compute_dtype", "float32"], False),
        # As in argparse, the last one counts.
        (["qnet", "--compute_dtype", "bfloat16", "--compute_dtype", "float32"], False),
        (["qnet"], False),
    ],
)
def test_audit_checks_the_precision_whenever_bfloat16_is_requested(argv, checks, monkeypatch):
    class Stop(Exception):
        pass

    def audit(options):
        raise Stop(options.check_precision)

    monkeypatch.setattr(perf_audit, "Audit", audit)
    with pytest.raises(Stop) as stop:
        perf_audit.main(argv)
    assert stop.value.args == (checks,)
