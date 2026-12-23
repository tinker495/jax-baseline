from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from importlib import import_module

import jax

from env_builder.env_builder import get_env_info
from experiments.checkpoint_store import FileCheckpointStore
from experiments.cli._common import load_runtime_env
from experiments.cli._loggers import resolve_logger_factory
from experiments.cli._validation import parse_runner_args
from experiments.run_metadata import collect_run_metadata
from experiments.runtime_adapters import headless_test, make_progress, record_and_test
from jaxbl.core.distributed_runtime import DistributedRuntime
from jaxbl.core.hparams import get_hyper_params
from model_builder.model_config import load_model_config


@dataclass(frozen=True)
class AlgoSpec:
    cls: (
        type | Callable[[Namespace], type]
    )  # agent class, or args -> class (e.g. hl_gauss variants)
    builder: str  # maker filename token, e.g. "ddpg"
    build: Callable[[Namespace], dict]  # args -> constructor kwargs
    # (must NOT include env_builder / model_builder_maker / policy_kwargs;
    #  those are threaded by run_family)

    def resolve_cls(self, args: Namespace) -> type:
        return self.cls if isinstance(self.cls, type) else self.cls(args)


@dataclass(frozen=True)
class FamilyRunner:
    add_args: Callable[[ArgumentParser], None]
    build_env: Callable[[Namespace], tuple]  # args -> (env_builder, policy_kwargs)
    algos: dict[str, AlgoSpec]
    maker_pkg: str  # builder package with a "{lib}" placeholder, e.g. "model_builder.{lib}.dpg"


def resolve_maker(runner: FamilyRunner | DistributedFamilyRunner, spec: AlgoSpec, args: Namespace):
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


@contextmanager
def _transfer_guard(args: Namespace) -> Iterator[None]:
    """Training-loop scope where implicit host<->device transfers raise (AGENTS.md hot path)."""
    if not args.strict_transfers:
        yield
        return
    # `jax.transfer_guard` only covers the calling thread, and actor threads need the check too.
    previous = jax.config.values["jax_transfer_guard"]
    jax.config.update("jax_transfer_guard", "disallow")
    try:
        yield
    finally:
        jax.config.update("jax_transfer_guard", previous)


def _build_agent(runner: FamilyRunner, argv: list[str] | None):
    load_runtime_env()
    args = parse_runner_args(runner, argv)
    if args.matmul_precision is not None:
        jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    spec = runner.algos[args.algo]
    maker = resolve_maker(runner, spec, args)
    env_builder, policy_kwargs = runner.build_env(args)
    agent = spec.resolve_cls(args)(
        env_builder,
        maker,
        policy_kwargs=policy_kwargs,
        checkpoint_store=FileCheckpointStore(),
        **spec.build(args),
    )
    return args, env_builder, agent


def _command(runner: FamilyRunner | DistributedFamilyRunner, argv: list[str] | None) -> list[str]:
    return [
        runner.add_args.__module__.rsplit(".", 1)[-1].replace("_", "-"),
        *(sys.argv[1:] if argv is None else argv),
    ]


def run_family(runner: FamilyRunner, argv=None):
    args, env_builder, agent = _build_agent(runner, argv)
    test_fn = record_and_test if getattr(env_builder, "supports_render", True) else headless_test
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
            )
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


@dataclass(frozen=True)
class DistributedFamilyRunner:
    """Sibling of FamilyRunner for the Ray-based IMPALA family.

    The agent gets worker handles and the explicit ``DistributedRuntime`` adapter,
    then runs ``learn(steps)`` only (no experiment_name, no test()).
    """

    add_args: Callable[[ArgumentParser], None]
    make_workers: Callable[[Namespace, DistributedRuntime], list]
    policy_kwargs: Callable[[Namespace], dict]
    algos: dict[str, AlgoSpec]
    maker_pkg: str  # builder package with a "{lib}" placeholder
    ray_cpu_headroom: int  # extra CPUs reserved beyond --worker


def run_distributed_family(runner: DistributedFamilyRunner, argv=None):
    from experiments.distributed_runtime import RayDistributedRuntime

    load_runtime_env()
    args = parse_runner_args(runner, argv)
    if args.matmul_precision is not None:
        jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    spec = runner.algos[args.algo]
    maker = resolve_maker(runner, spec, args)
    policy_kwargs = runner.policy_kwargs(args)
    runtime = RayDistributedRuntime(num_cpus=args.worker + runner.ray_cpu_headroom, num_gpus=0)
    try:
        workers = runner.make_workers(args, runtime)
        agent = spec.resolve_cls(args)(
            workers,
            maker,
            runtime,
            policy_kwargs=policy_kwargs,
            checkpoint_store=FileCheckpointStore(),
            **spec.build(args),
        )
        run_metadata = collect_run_metadata(
            args,
            command=_command(runner, argv),
            policy_kwargs=agent.policy_kwargs,
            training_envs=[runtime.worker_info(worker) for worker in workers],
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
            )
        return agent
    finally:
        runtime.shutdown()
