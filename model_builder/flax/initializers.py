from collections.abc import Callable
from functools import lru_cache
from typing import Any, Literal

import jax
import jax.numpy as jnp

from model_builder.model_config import InitConfig

# "policy" and "value" are the output heads: the parameters of a distribution over actions, and the
# values, quantiles or logits of a return. "hidden" is every other dense layer.
Role = Literal["conv", "hidden", "policy", "value"]


def clip_factorized_uniform(magnitude: float = 1):
    def init(key, shape, dtype=jnp.float32):
        min_val = -magnitude / jnp.sqrt(shape[0])
        max_val = magnitude / jnp.sqrt(shape[0])
        return jax.random.uniform(key, shape, dtype, min_val, max_val)

    return init


# Cached, because Flax compares modules by their attributes.
@lru_cache(maxsize=None)
def _kernel_init(init: InitConfig, role: Role) -> Callable[..., jax.Array]:
    scale = getattr(init, f"{role}_scale")
    if init.kernel == "orthogonal":
        return jax.nn.initializers.orthogonal(scale)
    # With a scale of 1, the standard deviation is that of ``lecun_normal``.
    return jax.nn.initializers.variance_scaling(scale**2, "fan_in", "truncated_normal")


def layer_init(init: InitConfig | None, role: Role, **default: Any) -> dict[str, Any]:
    """The initializers of a layer, as keyword arguments.

    ``default`` has those of the builder. Without an ``init`` they are returned as they are, and
    layers without any keep the initializers of their class.
    """
    if init is None:
        return default
    resolved = {**default, "kernel_init": _kernel_init(init, role)}
    if init.bias == "zeros":
        resolved["bias_init"] = jax.nn.initializers.zeros
    return resolved
