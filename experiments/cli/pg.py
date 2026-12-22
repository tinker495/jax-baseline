# isort: off
from experiments.cli._common import default_logdir
from env_builder.env_builder import get_env_builder

# isort: on
from experiments.cli._env import add_env_args, env_builder_kwargs
from experiments.cli._run import (
    AlgoSpec,
    FamilyRunner,
    actor_critic_policy_kwargs,
    run_family,
)
from experiments.optimizers import make_optimizer_factory
from jax_baselines.A2C.a2c import A2C
from jax_baselines.PPO.ppo import PPO
from jax_baselines.PPOPlus.ppo_plus import PPOPlus
from jax_baselines.SPO.spo import SPO
from jax_baselines.TPPO.tppo import TPPO


def add_args(parser):
    parser.add_argument("--experiment_name", type=str, default="PG", help="experiment name")
    parser.add_argument("--env", type=str, default="Pendulum-v1", help="environment")
    add_env_args(parser)
    parser.add_argument(
        "--memory_backend",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="rollout storage; auto follows the environment observation device",
    )
    parser.add_argument("--model_lib", type=str, default="flax", help="model lib")
    parser.add_argument("--worker", type=int, default=1, help="gym_worker_size")
    parser.add_argument("--algo", type=str, default="A2C", help="algo ID")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="learning rate")
    parser.add_argument(
        "--critic_learning_rate",
        type=float,
        default=None,
        help="PPOPlus critic learning rate (defaults to --learning_rate)",
    )
    parser.add_argument("--gamma", type=float, default=0.995, help="gamma")
    parser.add_argument("--lamda", type=float, default=0.95, help="gae lamda")
    parser.add_argument("--batch", type=int, default=32, help="batch size")
    parser.add_argument("--mini_batch", type=int, default=32, help="batch size")
    parser.add_argument(
        "--critic_batch",
        type=int,
        default=None,
        help="PPOPlus critic minibatch size (defaults to --mini_batch)",
    )
    parser.add_argument(
        "--buffer_size",
        type=float,
        default=50000,
        help="PPOPlus off-policy critic replay buffer capacity",
    )
    parser.add_argument(
        "--critic_updates_per_epoch",
        type=int,
        default=None,
        help="PPOPlus critic updates per epoch (default: one pass over valid replay buffer)",
    )
    parser.add_argument("--steps", type=float, default=1e6, help="step size")
    parser.add_argument(
        "--eval_num",
        type=int,
        default=100,
        help="number of evaluations over the whole training run (default 100)",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=1000,
        help="env transitions (summed over workers) between metric logs",
    )
    parser.add_argument("--eval_eps", type=int, default=20, help="episodes per evaluation")
    parser.add_argument("--logdir", type=str, default=default_logdir("pg"), help="log file dir")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--actor_model", type=str, help="actor network JSON file")
    parser.add_argument("--critic_model", type=str, help="critic network JSON file")
    parser.add_argument("--optimizer", type=str, default="adamw", help="optimaizer")
    parser.add_argument(
        "--optimizer_eps",
        type=float,
        default=1e-2 / 256.0,
        help="optimizer epsilon for Adam-like optimizers",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=None,
        help="global gradient norm clipping threshold (actor only in PPOPlus); omitted disables",
    )
    parser.add_argument(
        "--lr_annealing",
        action="store_true",
        help="linearly anneal learning rate from the configured value to 0",
    )
    parser.add_argument(
        "--ent_coef",
        type=str,
        default=None,
        help="entropy coefficient (default: 0.001 for PG, 'auto_1.0' for PPOPlus)",
    )
    parser.add_argument(
        "--target_entropy_scale",
        type=float,
        default=0.5,
        help="PPOPlus target entropy multiplier (-scale * action_dim)",
    )
    parser.add_argument(
        "--min_temperature",
        type=float,
        default=1e-3,
        help="PPOPlus lower floor for adaptive entropy temperature",
    )
    parser.add_argument("--critic_num", type=int, default=2, help="PPOPlus Q-critic ensemble size")
    parser.add_argument(
        "--num_value_samples",
        type=int,
        default=10,
        help="PPOPlus Monte Carlo action samples for soft V(s) estimation",
    )
    parser.add_argument(
        "--min_target",
        action="store_true",
        help="PPOPlus ablation: use minimum across critics as shared TD target",
    )
    parser.add_argument(
        "--on_policy_critic",
        action="store_true",
        help="PPOPlus ablation: reset critic replay buffer each rollout",
    )
    parser.add_argument(
        "--no_layer_norm",
        action="store_true",
        help="PPOPlus ablation: disable LayerNorm in actor and critic MLPs",
    )
    parser.add_argument(
        "--no_bound_actions",
        action="store_true",
        help="PPOPlus ablation: disable tanh action squashing",
    )
    parser.add_argument("--epoch_num", type=int, default=4, help="epoch number")
    parser.add_argument("--ppo_eps", type=float, default=0.2, help="PPO policy clip range")
    parser.add_argument(
        "--desired_kl",
        type=float,
        default=None,
        help="PPO exact KL target for adaptive learning rate; omitted disables adaptation",
    )
    parser.add_argument(
        "--value_clip",
        type=float,
        default=2.0,
        help="value-function clip range for PPO-like algorithms",
    )
    parser.add_argument("--gae_normalize", action="store_true")
    parser.add_argument(
        "--obs_rms_norm",
        action="store_true",
        help="normalize observations with running per-feature mean and standard deviation",
    )
    parser.add_argument(
        "--gae_normalize_scope",
        type=str,
        default="batch",
        choices=["batch", "minibatch"],
        help="advantage normalization scope when --gae_normalize is set "
        "(batch: whole rollout, once; minibatch: per-minibatch, PPO2-style)",
    )
    parser.add_argument("--use_entropy_adv_shaping", action="store_true")
    parser.set_defaults(gae_normalize=False)


def build_env(args):
    policy_kwargs = actor_critic_policy_kwargs(args)
    env_builder, _ = get_env_builder(
        args.env,
        **env_builder_kwargs(args),
    )
    return env_builder, policy_kwargs


def _common(a):
    return {
        "num_workers": a.worker,
        "eval_eps": a.eval_eps,
        "gamma": a.gamma,
        "learning_rate": a.learning_rate,
        "batch_size": a.batch,
        "ent_coef": 0.001 if a.ent_coef is None else float(a.ent_coef),
        "obs_rms_norm": a.obs_rms_norm,
        "memory_backend": a.memory_backend,
        "use_entropy_adv_shaping": a.use_entropy_adv_shaping,
        "log_dir": a.logdir,
        "optimizer_factory": make_optimizer_factory(
            a.optimizer,
            eps=a.optimizer_eps,
            grad_max=a.max_grad_norm,
        ),
        "lr_annealing": a.lr_annealing,
        "seed": a.seed,
    }


def _ppo_like(a):
    return {
        **_common(a),
        "lamda": a.lamda,
        "gae_normalize": a.gae_normalize,
        "gae_normalize_scope": a.gae_normalize_scope,
        "minibatch_size": a.mini_batch,
        "epoch_num": a.epoch_num,
    }


def _ppo_build(a):
    return {
        **_ppo_like(a),
        "ppo_eps": a.ppo_eps,
        "value_clip": a.value_clip,
        **({"desired_kl": a.desired_kl} if a.algo == "PPO" else {}),
    }


def _ppo_plus_build(a):
    return {
        "num_workers": a.worker,
        "eval_eps": a.eval_eps,
        "gamma": a.gamma,
        "lamda": a.lamda,
        "learning_rate": a.learning_rate,
        "critic_learning_rate": a.critic_learning_rate,
        "batch_size": a.batch,
        "minibatch_size": a.mini_batch,
        "critic_batch_size": a.critic_batch,
        "epoch_num": a.epoch_num,
        "ppo_eps": a.ppo_eps,
        "buffer_size": int(a.buffer_size),
        "critic_updates_per_epoch": a.critic_updates_per_epoch,
        "ent_coef": "auto_1.0" if a.ent_coef is None else a.ent_coef,
        "target_entropy_scale": a.target_entropy_scale,
        "min_temperature": a.min_temperature,
        "bound_actions": not a.no_bound_actions,
        "num_critics": a.critic_num,
        "min_target": a.min_target,
        "use_layer_norm": not a.no_layer_norm,
        "num_value_samples": a.num_value_samples,
        "on_policy_critic": a.on_policy_critic,
        "gae_normalize": a.gae_normalize,
        "gae_normalize_scope": a.gae_normalize_scope,
        "obs_rms_norm": a.obs_rms_norm,
        "memory_backend": a.memory_backend,
        "log_dir": a.logdir,
        "optimizer_factory": make_optimizer_factory(
            a.optimizer,
            eps=a.optimizer_eps,
            grad_max=a.max_grad_norm,
        ),
        # Paper clips actor gradients only so unnormalized Q-critic targets are not throttled.
        "critic_optimizer_factory": make_optimizer_factory(
            a.optimizer,
            eps=a.optimizer_eps,
            grad_max=None,
        ),
        "lr_annealing": a.lr_annealing,
        "seed": a.seed,
    }


def _tppo_build(a):
    return {
        **_ppo_like(a),
        "value_clip": a.value_clip,
    }


ALGOS = {
    "A2C": AlgoSpec(A2C, "ac", _common),
    "PPO": AlgoSpec(PPO, "ac", _ppo_build),
    "PPOPlus": AlgoSpec(PPOPlus, "ppo_plus", _ppo_plus_build),
    "TPPO": AlgoSpec(TPPO, "ac", _tppo_build),
    "SPO": AlgoSpec(SPO, "ac", _ppo_build),
}


PG_RUNNER = FamilyRunner(
    add_args=add_args,
    build_env=build_env,
    algos=ALGOS,
    maker_pkg="model_builder.{lib}.ac",
)


def main(argv=None):
    run_family(PG_RUNNER, argv)
    return 0


if __name__ == "__main__":
    main()
