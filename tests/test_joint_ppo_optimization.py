"""Joint PPO and SPO optimization (issue #180)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.checkpoint_store import FileCheckpointStore
from experiments.cli._validation import parse_runner_args
from experiments.cli.pg import ALGOS, PG_RUNNER
from experiments.optimizers import make_optimizer_factory
from jaxbl.A2C import base_class
from jaxbl.core.epoch_buffer import encode_transition_flags
from jaxbl.PPO.ppo import PPO
from jaxbl.SPO.spo import SPO
from model_builder.flax.ac.ac_builder import model_builder_maker
from model_builder.model_config import LayerConfig, MLPConfig

LR, EPS, LIMIT, WEIGHT = 3e-4, 1e-4, 0.5, 0.25


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def learner(
    monkeypatch,
    algo,
    action_type="continuous",
    *,
    size=4,
    mini=4,
    epochs=1,
    actions=2,
    network=MLPConfig(()),
    **kwargs,
):
    shape = (36, 36, 1) if action_type == "discrete" else (17,)
    info = (None, None, {"unified_obs": shape}, [actions], 1, "SingleEnv", action_type)
    monkeypatch.setattr(base_class, "get_local_env_info", lambda *a, **kw: info)
    return algo(
        None,
        model_builder_maker,
        memory_backend="cpu",
        policy_kwargs={"actor_model": network, "critic_model": network},
        optimizer_factory=make_optimizer_factory("adam", eps=EPS, grad_max=LIMIT),
        learning_rate=LR,
        val_coef=WEIGHT,
        batch_size=size,
        minibatch_size=mini,
        epoch_num=epochs,
        checkpoint_store=FileCheckpointStore(),
        **kwargs,
    )


def rollout(agent, valid=True, old_mean=0.01):
    # Terminal rows give a known target (the reward) without using the learner's GAE.
    n, d = agent.batch_size, agent.action_size[0]
    rng = np.random.default_rng(180)
    obs = {
        "unified_obs": rng.random((1, n, *agent.observation_space["unified_obs"]), dtype=np.float32)
        * 0.1
    }
    if agent.action_type == "discrete":
        actions = (np.arange(n) % 2).astype(np.int32).reshape(1, n, 1)
        policy = np.broadcast_to(np.log(np.float32([0.49, 0.51])), (1, n, 2))
        log_prob = np.take_along_axis(policy, actions, -1)
    else:
        actions = np.broadcast_to(np.tile(np.float32([1, -1]), n // 2)[None, :, None], (1, n, d))
        mu = np.full_like(actions, old_mean)
        policy = (mu, np.zeros_like(mu))
        log_prob = -0.5 * np.sum(
            ((actions - mu) / (1 + 1e-7)) ** 2 + np.log(2 * np.pi), -1, keepdims=True
        )
    terminal = np.ones((1, n), bool)
    return jax.device_put(
        dict(
            obs_series=jax.tree.map(lambda x: np.concatenate((x, x[:, -1:]), axis=1), obs),
            actions=actions,
            rewards=np.full((1, n), 2, np.float32),
            flags=encode_transition_flags(terminal, ~terminal, valid),
            old_policy=(log_prob.astype(np.float32), policy),
        )
    )


def inputs(agent):
    states = (
        (agent.joint_opt_state, None)
        if agent.joint_optimization
        else (agent.actor_opt_state, agent.critic_opt_state)
    )
    return (
        agent.actor_params,
        agent.critic_params,
        *states,
        agent._train_key,
        agent._skipped_updates,
    )


def close(actual, expected, atol=1e-6):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    jax.tree.map(
        lambda a, e: np.testing.assert_allclose(a, e, rtol=1e-5, atol=atol, equal_nan=False),
        actual,
        expected,
    )


def reference(agent, batch):
    """Differentiate the two terms independently at the rollout parameters."""
    obs = jax.tree.map(lambda x: x[0, :-1], batch["obs_series"])
    actions, (old_logp, _) = jax.tree.map(lambda x: x[0], (batch["actions"], batch["old_policy"]))
    target = batch["rewards"].T
    actor, critic = agent.actor_params, agent.critic_params
    baseline = agent.critic(critic, actor, None, obs)
    adv = target - baseline

    def policy_loss(params):
        output = agent.actor(params, None, obs)
        if agent.action_type == "discrete":
            p = jax.nn.softmax(output)
            logp = jnp.log(jnp.take_along_axis(p, actions, axis=1))
            entropy = -jnp.sum(p * jnp.log(p), axis=1)
        else:
            mu, log_std = output
            z = (actions - mu) / (jnp.exp(log_std) + 1e-7)
            logp = -jnp.sum(0.5 * z**2 + log_std + 0.5 * np.log(2 * np.pi), -1, keepdims=True)
            entropy = jnp.sum(log_std + 0.5 * np.log(2 * np.pi * np.e), axis=1)
        ratio = jnp.exp(logp - old_logp)
        if isinstance(agent, PPO):
            gain = jnp.minimum(adv * ratio, adv * jnp.clip(ratio, 0.8, 1.2))
        else:
            gain = adv * ratio - abs(adv) * (ratio - 1) ** 2 / 0.4
        return -gain.mean() - agent.ent_coef * entropy.mean()

    def mse(a, c):
        # At the rollout parameters the clipped and unclipped predictions coincide.
        return jnp.mean((agent.critic(c, a, None, obs) - target) ** 2)

    objective, policy_grad = jax.value_and_grad(policy_loss)(actor)
    loss, (shared, private) = jax.value_and_grad(mse, (0, 1))(actor, critic)
    if agent.action_type == "discrete":
        assert optax.tree.norm(shared["params"]["PreProcess_0"]) > 0
        assert optax.tree.norm(policy_grad["params"]["PreProcess_0"]) > 0
    return (
        objective,
        loss,
        (
            jax.tree.map(lambda g, v: g + WEIGHT * v, policy_grad, shared),
            jax.tree.map(lambda v: WEIGHT * v, private),
        ),
    )


# Author: ksjung (tinker495). Independent clipping would leave the smaller actor
# gradient untouched. Adam's first moment reveals the actual scale on every leaf.
@pytest.mark.parametrize("algo", [PPO, SPO])
@pytest.mark.parametrize("action_type", ["discrete", "continuous"])
def test_joint_objective_and_adam_step(monkeypatch, algo, action_type):
    agent = learner(monkeypatch, algo, action_type, joint_optimization=True)
    # Center the policy so balanced actions keep its gradient small while the critic errs.
    for tree, head in [(agent.actor_params, "Actor_0"), (agent.critic_params, "Critic_0")]:
        dense = tree["params"][head]["Dense_0"]
        dense["bias"] = jnp.zeros_like(dense["bias"])
    batch = rollout(agent)
    objective, loss, grads = reference(agent, batch)
    norm = optax.tree.norm(grads)
    assert 0 < optax.tree.norm(grads[0]) < LIMIT < optax.tree.norm(grads[1])
    clipped = jax.tree.map(lambda g: g * (LIMIT / norm), grads)
    params = (agent.actor_params, agent.critic_params)
    expected = jax.tree.map(lambda p, g: p - LR * g / (abs(g) + EPS), params, clipped)
    with jax.transfer_guard("disallow"):
        actor, critic, state, unused, _, skipped, metrics = agent._train_step(
            *inputs(agent), **batch, diagnostics=True
        )
    assert unused is None and skipped == 0 and state.count == 1
    close(metrics["loss/actor_objective"], objective)
    close(metrics["loss/critic_loss"], loss)
    close(metrics["loss/total_loss"], objective + WEIGHT * loss)
    close(metrics["optim/joint_grad_norm_pre_clip"], norm)
    assert metrics["optim/joint_grad_clip_fraction"] == 1
    first_moment = optax.tree.get(state.inner_state, "mu")
    applied = jax.tree.map(lambda m: m / 0.1, first_moment)
    close(applied, clipped)
    close(optax.tree.norm(applied), LIMIT)
    close(jax.tree.map(lambda g: g * norm / LIMIT, applied), grads)
    close((actor, critic), expected)


# Author: ksjung (tinker495). The default must retain two independent clips
# and an unweighted critic head, including the Adam moments and diagnostics.
@pytest.mark.parametrize("algo", [PPO, SPO])
def test_default_is_bitwise_split(monkeypatch, algo):
    default = learner(monkeypatch, algo)
    split = learner(monkeypatch, algo, joint_optimization=False)
    batch = rollout(default)
    result = default._train_step(*inputs(default), **batch, diagnostics=True)
    explicit = split._train_step(*inputs(split), **batch, diagnostics=True)
    jax.tree.map(np.testing.assert_array_equal, result, explicit)
    assert not hasattr(default, "joint_opt_state")
    assert result[2].count == result[3].count == 1
    assert "optim/joint_grad_norm_pre_clip" not in result[-1]
    _, _, (actor, weighted_critic) = reference(default, batch)
    for state, grad in zip(
        (result[2], result[3]),
        (actor, jax.tree.map(lambda g: g / WEIGHT, weighted_critic)),
        strict=True,
    ):
        norm = optax.tree.norm(grad)
        close(state.grad_norm_pre_clip, norm)
        close(
            optax.tree.get(state.inner_state, "mu"),
            jax.tree.map(lambda g: 0.1 * g * min(1, LIMIT / norm), grad),
        )


# Author: ksjung (tinker495). Empty minibatches must leave momentum, LR and
# schedule counters unchanged even between valid updates, with either logging mode.
@pytest.mark.parametrize("algo", [PPO, SPO])
@pytest.mark.parametrize("adaptive", [True, False])
def test_schedules_and_empty_updates(monkeypatch, algo, adaptive):
    schedule = {"desired_kl": 0.01} if adaptive else {"lr_annealing": True}
    agent = learner(monkeypatch, algo, joint_optimization=True, **schedule)
    batch = rollout(agent, old_mean=2)
    empty = rollout(agent, valid=False)
    monkeypatch.setattr(agent.buffer, "get_series", lambda: batch)
    with jax.transfer_guard("disallow"):
        agent.prepare_run(4 * agent.batch_size)
        agent.train_step(1)
    assert not hasattr(agent, "actor_opt_state") and not hasattr(agent, "critic_opt_state")
    state = inputs(agent)
    if adaptive:
        close(agent.joint_opt_state.hyperparams["learning_rate"], LR / 1.5, atol=1e-10)
    for diagnostics in (False, True):
        with jax.transfer_guard("disallow"):
            kept = agent._train_step(*state, **empty, diagnostics=diagnostics)
        jax.tree.map(np.testing.assert_array_equal, kept[:4], state[:4])
        assert kept[-2] == 1 and kept[-1]["loss/critic_loss"] == 0
    silent, logged = (agent._train_step(*state, **batch, diagnostics=d) for d in (False, True))
    assert set(silent[-1]) == {"loss/critic_loss"}
    close(silent[:2], logged[:2])
    close(silent[-1]["loss/critic_loss"], logged[-1]["loss/critic_loss"])
    expected = LR / 1.5**2 if adaptive else LR * 0.75
    close(logged[-1]["optim/joint_learning_rate"], expected, atol=1e-10)
    if adaptive:
        close(logged[2].hyperparams["learning_rate"], expected, atol=1e-10)


# Author: ksjung (tinker495). Parameter-only warm starts must work in either
# direction without requiring the source optimizer's tree or its schedule.
@pytest.mark.parametrize("joint", [True, False])
def test_checkpoint_across_modes(monkeypatch, tmp_path, joint):
    source = learner(monkeypatch, PPO, joint_optimization=joint)
    target = learner(monkeypatch, PPO, joint_optimization=not joint, seed=7)
    source.save_params(tmp_path)
    target.load_params(tmp_path)
    jax.tree.map(np.testing.assert_array_equal, inputs(target)[:2], inputs(source)[:2])
    result = target._train_step(*inputs(target), **rollout(target), diagnostics=False)
    assert result[2].count == 1


# Author: ksjung (tinker495). Keep #171's bounds at 32 minibatches and ten
# epochs so the outer scan cannot duplicate the unrolled learner across epochs.
@pytest.mark.parametrize("algo", [PPO, SPO])
def test_joint_stablehlo_size(monkeypatch, algo):
    agent = learner(
        monkeypatch,
        algo,
        joint_optimization=True,
        size=2048,
        mini=64,
        epochs=10,
        network=MLPConfig((LayerConfig(64, "tanh"),) * 2),
        actions=6,
        gae_normalize=True,
        gae_normalize_scope="minibatch",
    )
    lowered = agent._train_step.lower(*inputs(agent), **rollout(agent), diagnostics=False)
    ir = lowered.as_text(dialect="stablehlo")
    ops, dots = ir.count("stablehlo."), ir.count("stablehlo.dot_general")
    print(f"Joint {algo.__name__}: {ops} StableHLO ops, {dots} dot_general")
    assert 0 < ops < 10_000 and 0 < dots < 200


# Author: ksjung (tinker495). Joint training is opt-in only for algorithms
# that implement the surrogate objective.
@pytest.mark.parametrize("algo", ["PPO", "SPO"])
def test_cli_forwards_joint_flag(algo):
    for options in ([], ["--joint_optimization"]):
        args = parse_runner_args(PG_RUNNER, ["--algo", algo, *options])
        assert ALGOS[algo].build(args)["joint_optimization"] is bool(options)


# Author: ksjung (tinker495). Unsupported algorithms must reject the flag
# at argument validation time instead of silently training in split mode.
@pytest.mark.parametrize("algo", ["A2C", "TPPO"])
def test_cli_rejects_unused_joint_flag(algo, capsys):
    with pytest.raises(SystemExit) as error:
        parse_runner_args(PG_RUNNER, ["--algo", algo, "--joint_optimization"])
    assert error.value.code == 2
    assert "does not use --joint_optimization" in capsys.readouterr().err
