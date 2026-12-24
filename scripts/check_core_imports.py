"""Fail if ``src/jaxbl`` imports anything beyond the core's dependencies.

The core promises to run on the standard library, ``jax``, ``numpy`` and ``optax``
alone. The default environment also installs Flax, Gymnasium and ferrb, so running
the code there does not reveal a forbidden import; this check reads the sources.

Run from the repository root:  python scripts/check_core_imports.py
"""

import ast
import sys
from pathlib import Path

CORE = Path("src/jaxbl")
ALLOWED = sys.stdlib_module_names | {"jax", "numpy", "optax", "jaxbl"}


def imported_modules(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0:
        return [node.module]
    return []


def main() -> int:
    files = sorted(CORE.rglob("*.py"))
    if not files:
        print(f"no Python files under {CORE}; run from the repository root", file=sys.stderr)
        return 1
    violations = [
        f"{path}:{node.lineno}: forbidden import '{module}'"
        for path in files
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        for module in imported_modules(node)
        if module.partition(".")[0] not in ALLOWED
    ]
    print("\n".join(violations), end="\n" if violations else "")
    print(f"{len(files)} core files checked, {len(violations)} forbidden imports")
    return bool(violations)


if __name__ == "__main__":
    raise SystemExit(main())
