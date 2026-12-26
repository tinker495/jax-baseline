from __future__ import annotations

import sys
import warnings
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from pathlib import Path

import jax

from env_builder.env_builder import get_env_info, missing_video_groups
from experiments.checkpoint_store import FileCheckpointStore
from experiments.cli._common import load_runtime_env
from experiments.cli._loggers import resolve_logger_factory
from experiments.cli._validation import parse_runner_args
from experiments.run_metadata import collect_run_metadata
from experiments.runtime_adapters import headless_test, make_progress, record_and_test
from jaxbl.core.hparams import get_hyper_params
from jaxbl.core.profiling import ProfileWindow
from model_builder.model_config import load_model_config


@dataclass(frozen=True)
class AlgoSpec:
    cls: type  # agent class
    builder: str  # maker filename token, e.g. "ddpg"
    # args -> constructor kwargs. The options it reads are the ones the algorithm accepts, so
    # it must not branch on ``args.algo``: give an algorithm that differs its own ``build``.
    build: Callable[[Namespace], dict]
    # (must NOT include env_builder / model_builder_maker / policy_kwargs;
    #  those are threaded by run_family)


@dataclass(frozen=True)
class FamilyRunner:
    add_args: Callable[[ArgumentParser], None]
    build_env: Callable[[Namespace], tuple]  # args -> (env_builder, policy_kwargs)
    algos: dict[str, AlgoSpec]
    maker_pkg: str  # builder package with a "{lib}" placeholder, e.g. "model_builder.{lib}.dpg"


def resolve_maker(runner: FamilyRunner, spec: AlgoSpec, args: Namespace):
    module = f"{runner.maker_pkg.format(lib=args.model_lib)}.{spec.builder}_builder"
    try:
        mod = import_module(module)
    except ModuleNotFoundError as exc:
        # Convert to a clean "unsupported combo" only when the target builder
        # module itself is missing (an unsupported algo/lib). If a
        # different module is missing, the builder exists but a transitive
        # import failed, so re-raise to surface the real bug.
        if exc.name is None or not (module == exc.name or module.startswith(exc.name + ".")):
            raise
        raise SystemExit(
            f"unsupported combo: algo={args.algo} model_lib={args.model_lib} (no module {module})"
        ) from exc
    return mod.model_builder_maker


def default_policy_kwargs(args: Namespace) -> dict[str, object]:
    return {} if args.model is None else {"model": load_model_config(args.model)}


def actor_critic_policy_kwargs(args: Namespace) -> dict[str, object]:
    options: dict[str, object] = {}
    for name, path in (("actor_model", args.actor_model), ("critic_model", args.critic_model)):
        if path is not None:
            options[name] = load_model_config(path)
    return options


# Updating the aggregate also overwrites every direction, so it has to be restored first.
_TRANSFER_GUARDS = (
    "jax_transfer_guard",
    "jax_transfer_guard_host_to_device",
    "jax_transfer_guard_device_to_device",
    "jax_transfer_guard_device_to_host",
)


@contextmanager
def _transfer_guard(args: Namespace) -> Iterator[None]:
    """Training-loop scope where implicit host<->device transfers raise (AGENTS.md hot path)."""
    if not args.strict_transfers:
        yield
        return
    if jax.default_backend() == "cpu":
        warnings.warn(
            "--strict_transfers on the CPU backend catches implicit host-to-device transfers "
            "only. Implicit device-to-host reads such as float(x) and np.asarray(x) do not "
            "raise, because CPU arrays already are in host memory; check them on a GPU.",
            stacklevel=3,
        )
    # `jax.transfer_guard` only covers the calling thread, and actor threads need the check too.
    previous = {name: jax.config.values[name] for name in _TRANSFER_GUARDS}
    jax.config.update("jax_transfer_guard", "disallow")
    try:
        yield
    finally:
        for name, level in previous.items():
            jax.config.update(name, level)


def _profile_window(args: Namespace) -> ProfileWindow | None:
    if args.profile_steps is None:
        return None
    if args.profile_dir is not None:
        directory = str(Path(args.profile_dir).expanduser().resolve())
    else:
        # The run directory itself, which does not exist without a logger. TensorBoard's profile
        # plugin finds the trace there.
        directory = None if args.logger == "none" else ""
    return ProfileWindow(*args.profile_steps, directory=directory)


def _build_agent(runner: FamilyRunner, argv: list[str] | None):
    load_runtime_env()
    args = parse_runner_args(runner, argv)
    if args.matmul_precision is not None:
        jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    spec = runner.algos[args.algo]
    maker = resolve_maker(runner, spec, args)
    env_builder, policy_kwargs = runner.build_env(args)
    agent = spec.cls(
        env_builder,
        maker,
        policy_kwargs=policy_kwargs,
        # Without a logger there is no run directory to save the parameters in.
        checkpoint_store=None if args.logger == "none" else FileCheckpointStore(),
        **spec.build(args),
    )
    return args, env_builder, agent


def _command(runner: FamilyRunner, argv: list[str] | None) -> list[str]:
    return [
        runner.add_args.__module__.rsplit(".", 1)[-1].replace("_", "-"),
        *(sys.argv[1:] if argv is None else argv),
    ]


def run_family(runner: FamilyRunner, argv=None):
    args, env_builder, agent = _build_agent(runner, argv)
    # A video needs a run directory as well.
    test_fn = (
        record_and_test
        if args.logger != "none" and getattr(env_builder, "supports_render", True)
        else headless_test
    )
    try:
        run_metadata = collect_run_metadata(
            args,
            command=_command(runner, argv),
            policy_kwargs=agent.policy_kwargs,
            training_envs=[get_env_info(agent.env, args.env)],
            evaluation_env=get_env_info(agent.eval_env, args.env),
            shared_evaluation_env=agent.env is agent.eval_env,
            algorithm_parameters=get_hyper_params(agent),
        )
        if test_fn is record_and_test and not args.skip_test:
            missing = missing_video_groups(get_env_info(agent.eval_env, args.env))
            if missing:
                warnings.warn(
                    f"The final test will not record video: {', '.join(missing)} not installed. "
                    f"To record it, run: uv sync --group {' --group '.join(missing.values())}",
                    stacklevel=2,
                )
                test_fn = headless_test
        with _transfer_guard(args):
            agent.learn(
                int(args.steps),
                experiment_name=args.experiment_name,
                eval_num=args.eval_num,
                log_interval=args.log_interval,
                logger_factory=resolve_logger_factory(
                    args, policy_kwargs=agent.policy_kwargs, run_metadata=run_metadata
                ),
                progress_factory=make_progress,
                record_test_fn=partial(
                    test_fn, existing_env=agent.eval_env, training_env=agent.env
                ),
                strict_compiles=args.strict_compiles,
                profile=_profile_window(args),
            )
        if not args.skip_test:
            agent.test()
        # Finish the run before interpreter shutdown: W&B's exit hook tears its service
        # down first, and a later finish() then waits forever.
        agent.logger.close()
    finally:
        _close_agent_envs(agent)
    return agent


def run_sebulba_family(runner: FamilyRunner, argv=None):
    """Run a family whose actor thread supplies the training data and that never evaluates."""
    args, _, agent = _build_agent(runner, argv)
    try:
        run_metadata = collect_run_metadata(
            args,
            command=_command(runner, argv),
            policy_kwargs=agent.policy_kwargs,
            training_envs=[get_env_info(agent.env, args.env)],
            evaluation_env=None,
            shared_evaluation_env=False,
            algorithm_parameters=get_hyper_params(agent),
        )
        with _transfer_guard(args):
            agent.learn(
                int(args.steps),
                experiment_name=args.experiment_name,
                logger_factory=resolve_logger_factory(
                    args, policy_kwargs=agent.policy_kwargs, run_metadata=run_metadata
                ),
                progress_factory=make_progress,
                strict_compiles=args.strict_compiles,
                profile=_profile_window(args),
            )
    finally:
        # `learn` has joined the actor thread, so nothing steps the environment any more.
        agent.env.close()
    return agent


def _close_agent_envs(agent):
    seen = set()
    error = None
    for name in ("env", "eval_env"):
        env = getattr(agent, name, None)
        if env is None or id(env) in seen:
            continue
        seen.add(id(env))
        close = getattr(env, "close", None)
        if callable(close):
            try:
                close()
            except BaseException as exc:
                error = error or exc
    if error is not None:
        raise error
