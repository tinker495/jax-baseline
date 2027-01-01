from env_builder.backends import ENV_BACKENDS


def add_env_module_arg(parser):
    parser.add_argument(
        "--env_module",
        action="append",
        help="external task module or module:callable (repeatable, comma-separated)",
    )


def add_env_args(parser, backends=ENV_BACKENDS):
    add_env_module_arg(parser)
    parser.add_argument(
        "--env_backend",
        default="gymnasium",
        choices=backends,
        help="environment runtime backend",
    )
    parser.add_argument("--env_observation_key", help="dotted observation path")
    parser.add_argument("--env_episode_length", type=int, help="episode length in steps")
    parser.add_argument("--env_device", default="cuda:0", help="simulator device")
    parser.add_argument(
        "--env_jax_arrays",
        action="store_true",
        help="exchange mjlab or Isaac Lab tensors with JAX via DLPack",
    )
    parser.add_argument(
        "--env_reuse_for_eval",
        action="store_true",
        help="reuse the training environment for evaluation (Gymnasium or mjlab)",
    )
    parser.add_argument(
        "--env_share_actor_obs",
        action="store_true",
        help="also feed the actor observation group to the critic (Gymnasium, mjlab or Isaac Lab)",
    )


def env_builder_kwargs(args):
    return {
        "env_backend": args.env_backend,
        "env_module": args.env_module,
        "observation_key": args.env_observation_key,
        "episode_length": args.env_episode_length,
        "device": args.env_device,
        "jax_arrays": args.env_jax_arrays,
        "reuse_for_eval": args.env_reuse_for_eval,
        "share_actor_obs": args.env_share_actor_obs,
    }
