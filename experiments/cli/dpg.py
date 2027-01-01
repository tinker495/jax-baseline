# isort: off
from experiments.cli._common import default_logdir
from env_builder.env_builder import get_env_builder

# isort: on
from experiments.cli._env import add_env_args, env_builder_kwargs
from experiments.cli._replay import add_replay_args, replay_kwargs
from experiments.cli._run import (
    AlgoSpec,
    FamilyRunner,
    actor_critic_policy_kwargs,
    run_family,
)
from experiments.optimizers import (
    make_batch_scaled_optimizer_factory,
    make_optimizer_factory,
)
from jaxbl.CrossQ.crossq import CrossQ
from jaxbl.DDPG.ddpg import DDPG
from jaxbl.FlashSAC.flashsac import FlashSAC
from jaxbl.SAC.sac import SAC
from jaxbl.TD3.td3 import TD3
from jaxbl.TD7.td7 import TD7
from jaxbl.TQC.tqc import TQC
from jaxbl.XQC.xqc import XQC


def add_args(parser):
    parser.add_argument("--experiment_name", type=str, default="DPG", help="experiment name")
    parser.add_argument("--learning_rate", type=float, default=0.0000625, help="learning rate")
    parser.add_argument(
        "--learning_rate_end",
        type=float,
        default=None,
        help="FlashSAC cosine schedule endpoint (default: half the initial rate)",
    )
    parser.add_argument("--model_lib", type=str, default="flax", help="model lib")
    parser.add_argument("--env", type=str, default="Pendulum-v1", help="environment")
    add_env_args(parser)
    parser.add_argument("--worker", type=int, default=1, help="gym_worker_size")
    parser.add_argument("--algo", type=str, default="DDPG", help="algo ID")
    parser.add_argument("--gamma", type=float, default=0.995, help="gamma")
    parser.add_argument(
        "--target_update_tau", type=float, default=2e-3, help="target update intervals"
    )
    parser.add_argument("--batch", type=int, default=32, help="batch size")
    add_replay_args(parser, buffer_size=100000)
    parser.add_argument("--per", action="store_true")
    parser.add_argument(
        "--n_step",
        type=int,
        default=1,
        help="n step setting when n > 1 is n step td method",
    )
    parser.add_argument("--scaled_by_reset", action="store_true")
    parser.add_argument(
        "--obs_rms_norm",
        action="store_true",
        help="normalize observations with running per-feature mean and standard deviation",
    )
    parser.add_argument("--steps", type=float, default=1e6, help="step size")
    parser.add_argument(
        "--eval_num",
        type=int,
        default=100,
        help="number of evaluations over the whole training run (default 100); 0 never evaluates",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=1000,
        help="env transitions (summed over workers) between metric logs",
    )
    parser.add_argument("--eval_eps", type=int, default=20, help="episodes per evaluation")
    parser.add_argument("--logdir", type=str, default=default_logdir("dpg"), help="log file dir")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--n_support", type=int, default=25, help="n_support for QRDQN,IQN,FQF")
    parser.add_argument("--mixture", type=str, default="truncated", help="mixture type")
    parser.add_argument("--quantile_drop", type=float, default=0.1, help="quantile_drop ratio")
    parser.add_argument("--actor_model", type=str, help="actor network JSON file")
    parser.add_argument("--critic_model", type=str, help="critic network JSON file")
    parser.add_argument("--action_noise", type=float, default=0.1, help="action_noise")
    parser.add_argument(
        "--actor_noise_zeta_mu",
        type=float,
        default=2.0,
        help="FlashSAC zeta exponent for correlated action-noise repeat length",
    )
    parser.add_argument(
        "--actor_noise_zeta_max",
        type=int,
        default=16,
        help="FlashSAC maximum action-noise repeat length in control steps",
    )
    parser.add_argument(
        "--actor_cvar_alpha",
        type=float,
        default=1.0,
        help="categorical DPG lower-tail CVaR fraction in (0, 1] for actor updates (1.0 = mean)",
    )
    parser.add_argument(
        "--actor_cvar_weight",
        type=float,
        default=1.0,
        help="blend weight in [0, 1] between mean (0.0) and CVaR_alpha (1.0) in actor updates",
    )
    parser.add_argument("--optimizer", type=str, default="adopt", help="optimaizer")
    parser.add_argument("--gradient_steps", type=int, default=1, help="gradient_steps")
    parser.add_argument("--max_updates_per_chunk", type=int, default=32)
    parser.add_argument("--train_freq", type=int, default=1, help="train_frequancy")
    parser.add_argument("--critic_num", type=int, default=2, help="tqc critic number")
    parser.add_argument(
        "--ent_coef",
        type=str,
        default=None,
        help="entropy coefficient (algorithm default if omitted)",
    )
    parser.add_argument("--sigma_target", type=float, default=0.15)
    parser.add_argument("--actor_update_period", type=int, default=2)
    parser.add_argument(
        "--actor_warmup_updates",
        type=int,
        default=0,
        help="number of initial critic gradient updates during which actor updates are frozen",
    )
    parser.add_argument(
        "--init_params",
        type=str,
        default=None,
        help="warm-start full model and normalizer state from a checkpoint directory (or run dir with params/)",
    )
    parser.add_argument(
        "--init_actor_params",
        type=str,
        default=None,
        help="warm-start only actor parameters (and obs_rms if enabled) from a checkpoint directory",
    )
    parser.add_argument("--learning_starts", type=int, default=5000, help="learning start")
    parser.add_argument("--use_checkpointing", action="store_true")
    reward_group = parser.add_mutually_exclusive_group()
    reward_group.add_argument(
        "--reward_normalization",
        dest="reward_normalization",
        action="store_true",
        help="normalize sampled rewards by discounted-return RMS",
    )
    reward_group.add_argument(
        "--no_reward_normalization",
        dest="reward_normalization",
        action="store_false",
        help="disable discounted-return reward normalization",
    )
    parser.set_defaults(reward_normalization=None)


def build_env(args):
    policy_kwargs = actor_critic_policy_kwargs(args)
    env_builder, _ = get_env_builder(
        args.env,
        **env_builder_kwargs(args),
    )
    return env_builder, policy_kwargs


def _reward_normalization(a, *, default):
    return default if a.reward_normalization is None else a.reward_normalization


def _common(a):
    return {
        "num_workers": a.worker,
        "eval_eps": a.eval_eps,
        "gamma": a.gamma,
        "learning_rate": a.learning_rate,
        "batch_size": a.batch,
        **replay_kwargs(a),
        "learning_starts": a.learning_starts,
        "prioritized_replay": a.per,
        "scaled_by_reset": a.scaled_by_reset,
        "obs_rms_norm": a.obs_rms_norm,
        "n_step": a.n_step,
        "train_freq": a.train_freq,
        "seed": a.seed,
        "gradient_steps": a.gradient_steps,
        "max_updates_per_chunk": a.max_updates_per_chunk,
        "log_dir": a.logdir,
        "optimizer_factory": make_batch_scaled_optimizer_factory(a.optimizer, a.batch),
        "use_checkpointing": a.use_checkpointing,
        "reward_normalization": _reward_normalization(a, default=False),
        "actor_warmup_updates": a.actor_warmup_updates,
        "init_params": a.init_params,
        "init_actor_params": a.init_actor_params,
    }


def _sac(a):
    return {
        **_common(a),
        "target_network_update_tau": a.target_update_tau,
        "ent_coef": a.ent_coef if a.ent_coef is not None else "auto_0.01",
        "sigma_target": a.sigma_target,
        "actor_update_period": a.actor_update_period,
    }


ALGOS = {
    "DDPG": AlgoSpec(
        DDPG,
        "ddpg",
        lambda a: {**_common(a), "target_network_update_tau": a.target_update_tau},
    ),
    "TD3": AlgoSpec(
        TD3,
        "td3",
        lambda a: {
            **_common(a),
            "target_network_update_tau": a.target_update_tau,
            "action_noise": a.action_noise,
        },
    ),
    "SAC": AlgoSpec(SAC, "sac", _sac),
    "FlashSAC": AlgoSpec(
        FlashSAC,
        "flashsac",
        lambda a: {
            **_sac(a),
            "actor_noise_zeta_mu": a.actor_noise_zeta_mu,
            "actor_noise_zeta_max": a.actor_noise_zeta_max,
            "actor_cvar_alpha": a.actor_cvar_alpha,
            "actor_cvar_weight": a.actor_cvar_weight,
            "learning_rate_end": (
                a.learning_rate / 2 if a.learning_rate_end is None else a.learning_rate_end
            ),
            "lr_transition_steps": max(1, int(a.steps) // a.train_freq * a.gradient_steps),
            "optimizer_factory": make_optimizer_factory(a.optimizer, eps=1e-8),
            "reward_normalization": _reward_normalization(a, default=True),
        },
    ),
    "CrossQ": AlgoSpec(
        CrossQ,
        "crossq",
        lambda a: {
            **_common(a),
            "ent_coef": a.ent_coef if a.ent_coef is not None else "auto",
            "sigma_target": a.sigma_target,
        },
    ),
    "XQC": AlgoSpec(
        XQC,
        "xqc",
        lambda a: {
            **_common(a),
            "target_network_update_tau": a.target_update_tau,
            "ent_coef": a.ent_coef if a.ent_coef is not None else "auto_0.01",
            "sigma_target": a.sigma_target,
            "actor_cvar_alpha": a.actor_cvar_alpha,
            "actor_cvar_weight": a.actor_cvar_weight,
            "reward_normalization": _reward_normalization(a, default=True),
        },
    ),
    "TQC": AlgoSpec(
        TQC,
        "tqc",
        lambda a: {
            **_sac(a),
            "ent_coef": a.ent_coef if a.ent_coef is not None else "auto",
            "quantile_drop": a.quantile_drop,
            "n_support": a.n_support,
            "critic_num": a.critic_num,
            "mixture_type": a.mixture,
        },
    ),
    # TD7 intentionally does NOT reuse _common(): TD7.__init__ forces
    # n_step=1, target_network_update_tau=0, prioritized_replay=True and
    # use_checkpointing=True via td7_kwargs, where caller kwargs win over those
    # defaults. Passing the CLI defaults that _common() carries would silently
    # override TD7's required settings, so this dict must omit those keys.
    "TD7": AlgoSpec(
        TD7,
        "td7",
        lambda a: {
            "num_workers": a.worker,
            "eval_eps": a.eval_eps,
            "gamma": a.gamma,
            "learning_rate": a.learning_rate,
            "batch_size": a.batch,
            **replay_kwargs(a),
            "target_network_update_freq": 250,
            "learning_starts": a.learning_starts,
            "action_noise": a.action_noise,
            "train_freq": a.train_freq,
            "scaled_by_reset": a.scaled_by_reset,
            "obs_rms_norm": a.obs_rms_norm,
            "seed": a.seed,
            "gradient_steps": a.gradient_steps,
            "max_updates_per_chunk": a.max_updates_per_chunk,
            "log_dir": a.logdir,
            "optimizer_factory": make_batch_scaled_optimizer_factory(a.optimizer, a.batch),
            "reward_normalization": _reward_normalization(a, default=False),
            "actor_warmup_updates": a.actor_warmup_updates,
            "init_params": a.init_params,
            "init_actor_params": a.init_actor_params,
        },
    ),
}


DPG_RUNNER = FamilyRunner(
    add_args=add_args,
    build_env=build_env,
    algos=ALGOS,
    maker_pkg="model_builder.{lib}.dpg",
)


def main(argv=None):
    run_family(DPG_RUNNER, argv)
    return 0


if __name__ == "__main__":
    main()
