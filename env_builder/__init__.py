"""Repo-local environment adapter package.

Concrete Gymnasium/EnvPool/Atari environment construction lives here.
The Algorithm Core consumes only the core-facing env contracts in
``jaxbl.core.env_protocols``.
"""

from env_builder.env_builder import (
    EnvPoolVectorizedEnv,
    GymVectorizedEnv,
    get_env_builder,
)
from env_builder.seeding import key_gen, seed_env, seed_prngs, set_global_seeds
from jaxbl.core.env_protocols import Env, PreparedEnvSpec, SingleEnv, VectorizedEnv

__all__ = [
    "Env",
    "SingleEnv",
    "VectorizedEnv",
    "PreparedEnvSpec",
    "EnvPoolVectorizedEnv",
    "GymVectorizedEnv",
    "get_env_builder",
    "key_gen",
    "seed_env",
    "seed_prngs",
    "set_global_seeds",
]
