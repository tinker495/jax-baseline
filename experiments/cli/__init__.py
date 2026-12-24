"""Experiment adapter command-line entry points.

Each runner module (``qnet``, ``dpg``, ...) exposes ``main(argv=None)`` and runs
from the repository root via ``uv run python -m experiments.cli.<family> ...``.
"""
