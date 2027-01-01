# isort: off
from experiments.cli._common import default_logdir
from env_builder.env_builder import get_env_builder

# isort: on
from experiments.cli._env import add_env_module_arg
from experiments.cli._run import (
    AlgoSpec,
    FamilyRunner,
    actor_critic_policy_kwargs,
    run_sebulba_family,
)
from experiments.optimizers import make_batch_scaled_optimizer_factory
from jaxbl.A2C.impala import IMPALA
from jaxbl.PPO.impala_ppo import IMPALA_PPO
from jaxbl.SPO.impala_spo import IMPALA_SPO
from jaxbl.TPPO.impala_tppo import IMPALA_TPPO


def add_args(parser):
    add_env_module_arg(parser)
    parser.add_argument("--experiment_name", type=str, default="IMPALA", help="experiment name")
    parser.add_argument("--learning_rate", type=float, default=0.0002, help="learning rate")
    parser.add_argument("--model_lib", type=str, default="flax", help="model lib")
    parser.add_argument("--env", type=str, default="BreakoutNoFrameskip-v4", help="environment")
    parser.add_argument("--worker", type=int, default=16, help="gym_worker_size")
    parser.add_argument("--update_freq", type=int, default=100, help="update frequency")
    parser.add_argument("--algo", type=str, default="A2C", help="algo ID")
    parser.add_argument("--gamma", type=float, default=0.995, help="gamma")
    parser.add_argument("--lamda", type=float, default=1.0, help="lamda")
    parser.add_argument("--rho_max", type=float, default=1.0, help="rho max")
    parser.add_argument("--buffer_size", type=int, default=0, help="buffer size")
    parser.add_argument("--sample_size", type=int, default=1, help="sample_size")
    parser.add_argument("--batch", type=int, default=256, help="batch size")
    parser.add_argument("--steps", type=float, default=1e5, help="step size")
    parser.add_argument("--logdir", type=str, default=default_logdir("impala"), help="log file dir")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--actor_model", type=str, help="actor network JSON file")
    parser.add_argument("--critic_model", type=str, help="critic network JSON file")
    parser.add_argument("--optimizer", type=str, default="rmsprop", help="optimaizer")
    parser.add_argument("--ent_coef", type=float, default=0.01, help="entropy coefficient")
    parser.add_argument(
        "--val_coef",
        type=float,
        default=0.25,
        help="weight of the critic loss in the update of the CNN shared with the actor",
    )
    parser.add_argument("--use_entropy_adv_shaping", action="store_true")


def build_env(args):
    env_builder, _ = get_env_builder(args.env, env_module=args.env_module)
    return env_builder, actor_critic_policy_kwargs(args)


def _common(a):
    return {
        "num_workers": a.worker,
        "gamma": a.gamma,
        "lamda": a.lamda,
        "learning_rate": a.learning_rate,
        "update_freq": a.update_freq,
        "batch_size": a.batch,
        "sample_size": a.sample_size,
        "buffer_size": int(a.buffer_size),
        "optimizer_factory": make_batch_scaled_optimizer_factory(a.optimizer, a.batch),
        "ent_coef": a.ent_coef,
        "val_coef": a.val_coef,
        "use_entropy_adv_shaping": a.use_entropy_adv_shaping,
        "rho_max": a.rho_max,
        "log_dir": a.logdir,
        "seed": a.seed,
    }


ALGOS = {
    "A2C": AlgoSpec(IMPALA, "ac", _common),
    "PPO": AlgoSpec(IMPALA_PPO, "ac", _common),
    "TPPO": AlgoSpec(IMPALA_TPPO, "ac", _common),
    "SPO": AlgoSpec(IMPALA_SPO, "ac", _common),
}


IMPALA_RUNNER = FamilyRunner(
    add_args=add_args,
    build_env=build_env,
    algos=ALGOS,
    maker_pkg="model_builder.{lib}.ac",
)


def main(argv=None):
    run_sebulba_family(IMPALA_RUNNER, argv)
    return 0


if __name__ == "__main__":
    main()
