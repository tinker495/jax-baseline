"""Load external tasks only when the selected backend is ready for registration."""

import os
from collections.abc import Sequence
from functools import cache
from importlib import import_module, metadata

from env_builder.backends import ENV_BACKENDS

EnvModules = str | Sequence[str] | None


def env_modules(env_module: EnvModules) -> tuple[str, ...]:
    """Combine environment defaults and repeated or comma-separated module names."""
    explicit = (env_module,) if isinstance(env_module, str) else env_module or ()
    sources = (os.environ.get("JAXBL_ENV_MODULES", ""), *explicit)
    names = (name.strip() for source in sources for name in source.split(","))
    return tuple(dict.fromkeys(name for name in names if name))


@cache
def _register(hook, backend: str) -> None:
    # Train and evaluation can share a process, and a package can also be named explicitly.
    # mjlab rejects duplicate registrations. A failed call must remain retryable.
    hook(backend)


def load_env_plugins(backend: str, env_module: EnvModules = None) -> None:
    """Run each registration hook once per backend in this process.

    Bare modules may register on import or expose register_all(backend). A module:callable
    names a hook explicitly. Entry points receive the same backend argument. Prefixing their
    name with e.g. "mjlab." avoids even importing them on other backends.
    """
    for name in env_modules(env_module):
        module, separator, attr = name.partition(":")
        package = import_module(module)
        if separator:
            _register(getattr(package, attr), backend)
        elif hasattr(package, "register_all"):
            _register(package.register_all, backend)

    for entry in metadata.entry_points(group="jaxbl.env_plugins"):
        scope = entry.name.partition(".")[0]
        if scope in ENV_BACKENDS and scope != backend:
            continue
        _register(entry.load(), backend)
