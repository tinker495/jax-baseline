"""Acting on the CPU backend beside an accelerator that learns.

A policy call on an accelerator waits for a full round trip, however small the network is. A
small network finishes sooner on the CPU, from a copy of the parameters.
"""

import jax


def host_acting_device() -> jax.Device | None:
    """The CPU backend for acting beside an accelerator, or None when acting stays on the default
    backend: it is already the CPU, or JAX_PLATFORMS excludes the CPU."""
    if jax.default_backend() == "cpu":
        return None
    try:
        return jax.devices("cpu")[0]
    except RuntimeError:
        return None


def copy_to_host_device(tree, device: jax.Device):
    """Copy a tree of arrays to the CPU backend ``device`` through one explicit download.

    ``jax.device_put(gpu_array, cpu)`` blocks on each leaf in turn and is an implicit
    device-to-host transfer to ``jax.transfer_guard``; ``jax.device_get`` starts every
    copy before waiting and is explicit.
    """
    return jax.device_put(jax.device_get(tree), device)
