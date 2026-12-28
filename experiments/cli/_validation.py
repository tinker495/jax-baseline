"""Shared, side-effect-free argument checks for direct runs and sweep preflight."""

from __future__ import annotations

import math
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from importlib.util import find_spec
from typing import TYPE_CHECKING

from env_builder.backends import TORCH_BACKENDS
from experiments.cli._loggers import add_logger_args
from experiments.optimizers import select_optimizer
from model_builder.model_config import (
    COMPUTE_DTYPES,
    DEFAULT_MLP,
    MLPConfig,
    load_model_config,
    resolve_model_config,
)

if TYPE_CHECKING:
    from experiments.cli._run import FamilyRunner


# Options that the runner applies to every algorithm, even when only some ``build`` functions
# also read them: FlashSAC derives the length of its learning-rate schedule from ``steps``.
_RUNNER_OPTIONS = frozenset(
    {"algo", "env", "model_lib", "experiment_name", "steps", "eval_num", "log_interval"}
)


def runner_parser(runner: FamilyRunner, *, prog: str | None = None) -> ArgumentParser:
    parser = ArgumentParser(prog=prog, allow_abbrev=False)
    runner.add_args(parser)
    add_logger_args(parser)
    parser.add_argument(
        "--skip_test",
        action="store_true",
        help="skip the test episodes after training (APE-X and IMPALA never run them)",
    )
    parser.add_argument(
        "--matmul_precision",
        choices=("bfloat16", "tensorfloat32", "float32"),
        help="sets jax_default_matmul_precision, the precision of matrix products with float32 "
        "operands (default: JAX's); tensorfloat32 speeds them up on recent NVIDIA GPUs, but the "
        "operands stay float32 with every value: for mixed precision, use --compute_dtype",
    )
    parser.add_argument(
        "--compute_dtype",
        choices=COMPUTE_DTYPES,
        default="float32",
        help="dtype in which the hidden dense and convolution layers compute (default: float32); "
        "bfloat16 is mixed precision: parameters, optimizer state, normalization and output heads "
        "stay float32 (flax only)",
    )
    return parser


def _options_read(build: Callable[[Namespace], dict], args: Namespace) -> set[str]:
    """Names of the options that ``build`` reads for these argument values."""
    reads: set[str] = set()

    class RecordingNamespace(Namespace):
        def __getattribute__(self, name):
            reads.add(name)
            return super().__getattribute__(name)

    build(RecordingNamespace(**vars(args)))
    return reads


def _unused_options(
    runner: FamilyRunner, parser: ArgumentParser, argv: list[str] | None, args: Namespace
) -> list[str]:
    """Options given in ``argv`` that other algorithms read and the selected one does not.

    The ``build`` functions are the only record of what each algorithm uses. An option that
    none of them reads, or that is in ``_RUNNER_OPTIONS``, applies to every algorithm.
    """
    unset = object()
    # Placeholders keep argparse from filling in defaults, so only given options replace them.
    given = vars(parser.parse_args(argv, Namespace(**dict.fromkeys(vars(args), unset))))
    algorithm_options = set().union(
        *(_options_read(spec.build, args) for spec in runner.algos.values())
    )
    unused = (
        algorithm_options - _RUNNER_OPTIONS - _options_read(runner.algos[args.algo].build, args)
    )
    return [f"--{name}" for name, value in given.items() if value is not unset and name in unused]


def parse_runner_args(
    runner: FamilyRunner,
    argv: list[str] | None = None,
    *,
    prog: str | None = None,
) -> Namespace:
    parser = runner_parser(runner, prog=prog)
    args = parser.parse_args(argv)
    if args.algo not in runner.algos:
        parser.error(f"unknown algo {args.algo!r}, expected one of {sorted(runner.algos)}")
    if args.model_lib not in ("flax", "haiku"):
        parser.error("--model_lib must be flax or haiku")
    if args.model_lib == "haiku" and args.compute_dtype != "float32":
        parser.error(f"--compute_dtype {args.compute_dtype} requires --model_lib flax")
    module = (
        f"{runner.maker_pkg.format(lib=args.model_lib)}.{runner.algos[args.algo].builder}_builder"
    )
    if find_spec(module) is None:
        parser.error(f"unsupported combo: algo={args.algo} model_lib={args.model_lib}")

    values = vars(args)
    for name, value in values.items():
        if isinstance(value, float) and not math.isfinite(value):
            parser.error(f"--{name} must be finite")
    for name in {
        "steps",
        "worker",
        "batch",
        "batch_size",
        "batch_num",
        "n_step",
        "mini_batch",
        "train_freq",
        "gradient_steps",
        "max_updates_per_chunk",
        "update_freq",
        "sample_size",
        "epoch_num",
        "n_support",
        "critic_num",
        "actor_update_period",
        "eval_eps",
        "log_interval",
        "target_update",
        "env_episode_length",
    } & values.keys():
        value = values[name]
        if value is not None and (value < 1 or int(value) != value):
            parser.error(f"--{name} must be a positive integer")
    for name in {"seed", "learning_starts", "eval_num", "buffer_size"} & values.keys():
        value = values[name]
        if value < 0 or int(value) != value:
            parser.error(f"--{name} must be a nonnegative integer")
    for name in {"learning_rate", "optimizer_eps", "max_grad_norm", "desired_kl"} & values.keys():
        if values[name] is not None and values[name] <= 0:
            parser.error(f"--{name} must be positive")
    if "desired_kl" in values and args.desired_kl is not None and args.lr_annealing:
        parser.error("--desired_kl cannot be combined with --lr_annealing")
    for name in {
        "gamma",
        "lamda",
        "target_update_tau",
        "final_eps",
        "initial_eps",
    } & values.keys():
        if not 0 <= values[name] <= 1:
            parser.error(f"--{name} must be between 0 and 1")
    if not args.env.strip():
        parser.error("--env must be nonempty")
    if "env_backend" in values:
        if args.env_jax_arrays and args.env_backend not in TORCH_BACKENDS:
            parser.error("--env_jax_arrays requires --env_backend mjlab or isaaclab")
        if args.env_reuse_for_eval and args.env_backend == "envpool":
            parser.error("--env_reuse_for_eval does not support EnvPool")
        if args.env_reuse_for_eval and args.env_backend == "isaaclab":
            parser.error("--env_reuse_for_eval does not support Isaac Lab, which evaluates apart")
        if args.env_backend == "isaaclab" and args.worker < 2:
            parser.error("--env_backend isaaclab requires --worker 2 or more")
        if args.env_share_actor_obs and (
            args.env_backend not in TORCH_BACKENDS or args.env_observation_key is not None
        ):
            parser.error(
                "--env_share_actor_obs requires --env_backend mjlab or isaaclab and no "
                "observation key"
            )

    try:
        select_optimizer(args.optimizer, args.learning_rate)
        for name in {"model", "actor_model", "critic_model"} & values.keys():
            if values[name] is not None:
                builder = runner.algos[args.algo].builder
                allowed_types = ("mlp",)
                if args.model_lib == "flax" and runner.maker_pkg.endswith(".dpg"):
                    if builder == "flashsac":
                        allowed_types = ("flashsac",)
                    elif builder != "xqc":
                        allowed_types = ("mlp", "simba", "simbav2")
                model = resolve_model_config(
                    load_model_config(values[name]),
                    DEFAULT_MLP,
                    allowed_types=allowed_types,
                    allowed_embeddings=("normal",)
                    if args.model_lib == "haiku" or builder == "flashsac"
                    else ("normal", "resnet"),
                )
                if model.init is not None and (args.model_lib == "haiku" or builder == "xqc"):
                    raise ValueError(
                        f"--{name}: --algo {args.algo} with --model_lib {args.model_lib} "
                        "does not support init in the model JSON"
                    )
                if builder == "td7" and isinstance(model, MLPConfig) and not model.layers:
                    raise ValueError("TD7 models require at least one hidden layer")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    unused = _unused_options(runner, parser, argv, args)
    if unused:
        parser.error(
            f"with the given arguments, --algo {args.algo} does not use {', '.join(unused)}"
        )
    args.steps = int(args.steps)
    if "buffer_size" in values:
        args.buffer_size = int(args.buffer_size)
    return args
