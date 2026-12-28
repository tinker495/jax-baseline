"""Products of the hidden layers in a reduced dtype, as hooks for the layers of Flax.

Only the two operands are reduced. The product returns to float32 before anything is added to it, so
biases and the sums of their gradients stay exact, and activations and normalization see float32.
Setting the ``dtype`` of a Flax layer instead would also round its bias and add in that dtype.

The result is cast rather than requested with ``preferred_element_type=float32``: with that, JAX
computes the products of the backward pass in float32, which are two thirds of an update.
"""

from collections.abc import Callable
from functools import lru_cache

import jax
import jax.numpy as jnp


# Cached, because Flax compares modules by their attributes.
@lru_cache(maxsize=None)
def dot_general_in(compute_dtype: str) -> Callable[..., jax.Array]:
    """``jax.lax.dot_general`` with operands in ``compute_dtype`` and a float32 result."""

    def dot_general(lhs, rhs, *args, **kwargs):
        lhs, rhs = lhs.astype(compute_dtype), rhs.astype(compute_dtype)
        return jax.lax.dot_general(lhs, rhs, *args, **kwargs).astype(jnp.float32)

    return dot_general


@lru_cache(maxsize=None)
def conv_general_dilated_in(compute_dtype: str) -> Callable[..., jax.Array]:
    """``jax.lax.conv_general_dilated`` with the same dtypes as ``dot_general_in``."""

    def conv_general_dilated(lhs, rhs, *args, **kwargs):
        lhs, rhs = lhs.astype(compute_dtype), rhs.astype(compute_dtype)
        return jax.lax.conv_general_dilated(lhs, rhs, *args, **kwargs).astype(jnp.float32)

    return conv_general_dilated
