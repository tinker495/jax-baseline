from collections.abc import Callable
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import optax

PyTree = Any
Params = TypeVar("Params")


def add_shared_critic_grad(actor_grad: PyTree, critic_loss_grad: PyTree, val_coef: float) -> PyTree:
    """Actor gradient plus ``val_coef`` times the critic-loss gradient of the actor parameters.

    The critic reads image features from the actor's CNN, so its loss trains that CNN as well.
    Every other actor parameter, and the whole actor on vector observations, gets a zero.
    """
    return jax.tree.map(lambda g, shared: g + val_coef * shared, actor_grad, critic_loss_grad)


def random_split_like_tree(rng_key: jax.Array, target: PyTree):
    treedef = jax.tree.structure(target)
    keys = jax.random.split(rng_key, treedef.num_leaves)
    return jax.tree.unflatten(treedef, keys)


def tree_random_normal_like(rng_key: jax.Array, target: PyTree, mul=1.2):
    keys_tree = random_split_like_tree(rng_key, target)
    return jax.tree_util.tree_map(
        lambda t, k: jax.random.normal(k, t.shape, t.dtype) * jnp.std(t) * mul,
        target,
        keys_tree,
    )


def scaled_by_reset(
    tensors: PyTree,
    optimizer_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    key: jax.Array,
    reset: bool,
    tau: float,
):
    """Shrink-and-perturb on a host-scheduled update.

    ``reset`` is a static flag from the host update schedule: a device predicate would make
    the GPU conditional copy it to the host on every update.
    """
    if not reset:
        return tensors, optimizer_state
    soft_reseted = jax.tree_util.tree_map(
        lambda new, old: tau * new + (1.0 - tau) * old,
        tree_random_normal_like(key, tensors),
        tensors,
    )
    return soft_reseted, optimizer.init(soft_reseted)


def scaled_by_reset_with_filter(
    tensors: PyTree,
    optimizer_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    key: jax.Array,
    reset: bool,
    taus: PyTree,
):
    """Per-leaf shrink-and-perturb on a host-scheduled update (``reset`` is static)."""
    if not reset:
        return tensors, optimizer_state
    soft_reseted = jax.tree_util.tree_map(
        lambda new, old, tau: tau * new + (1.0 - tau) * old,
        tree_random_normal_like(key, tensors),
        tensors,
        taus,
    )
    return soft_reseted, optimizer.init(soft_reseted)


def filter_like_tree(tensors: PyTree, name_filter: str, filter_fn: Callable):
    # name_filter: "qnet"
    # filter_fn: lambda x,filtered: jnp.ones_like(x) if filtered else jnp.ones_like(x) * 0.2
    # make a new tree with the same structure as the input tree, but with the values filtered by the filter_fn
    # for making tau = 1.0 for qnet and tau = 0.2 for the rest
    # this making hard_reset for qnet and scaled_by_reset for the rest
    def sigma_filter(x, sigma):
        return jnp.zeros_like(x) if sigma else x

    # noisynet's sigma is 0.0 for did not reset noisynet noise
    tensors = jax.tree_util.tree_map(lambda x: x, tensors)

    def _filter_like_tree(tensors, filtered: bool):
        for name, value in tensors.items():
            if isinstance(value, dict):
                tensors[name] = _filter_like_tree(value, filtered or name_filter in name)
            else:
                tensors[name] = sigma_filter(filter_fn(value, filtered), "sigma" in name)
        return tensors

    return _filter_like_tree(tensors, False)


def hard_update(new_tensors: PyTree, old_tensors: PyTree, steps: int, update_period: int):
    update = steps % update_period == 0
    return jax.tree_util.tree_map(
        lambda new, old: jax.lax.select(update, new, old), new_tensors, old_tensors
    )


def soft_update(new_tensors: PyTree, old_tensors: PyTree, tau: float):
    return jax.tree_util.tree_map(
        lambda new, old: tau * new + (1.0 - tau) * old, new_tensors, old_tensors
    )


def project_dense_kernels(tensors: PyTree, epsilon: float = 1e-8):
    """Project every Dense kernel column in a Flax variable tree to unit norm.

    Input features sit on axis -2, so stacked ensemble kernels project per member.
    """

    def project(path, value):
        keys = [getattr(entry, "key", None) for entry in path]
        if keys[-1] == "kernel" and any(
            isinstance(key, str) and key.startswith("Dense_") for key in keys[:-1]
        ):
            return value / jnp.maximum(jnp.linalg.norm(value, axis=-2, keepdims=True), epsilon)
        return value

    return jax.tree_util.tree_map_with_path(project, tensors)


def project_unit_norm_params(params: Params) -> Params:
    """Normalize dense kernels and affine normalization weights.

    Dense kernels store input features on axis -2 and normalization weights reduce
    over the last axis, so stacked ensemble members project independently. Normalization layers use
    ``scale`` and, for BatchNorm, ``bias`` in the same parameter mapping.
    Predictor biases remain unconstrained. Pass trainable parameters only;
    batch statistics are separate state.
    """
    leaves = dict(jax.tree_util.tree_flatten_with_path(params)[0])

    def project(path, value):
        if not isinstance(path[-1], jax.tree_util.DictKey):
            raise TypeError("Unit-normalized parameters must use named dictionary leaves")
        name = path[-1].key
        if name == "kernel":
            return value / jnp.maximum(jnp.linalg.norm(value, axis=-2, keepdims=True), 1e-8)
        scale_path = (*path[:-1], jax.tree_util.DictKey("scale"))
        if name not in ("scale", "bias") or scale_path not in leaves:
            return value
        squared_norm = jnp.sum(jnp.square(leaves[scale_path]), axis=-1, keepdims=True)
        bias_path = (*path[:-1], jax.tree_util.DictKey("bias"))
        if bias_path in leaves:
            squared_norm += jnp.sum(jnp.square(leaves[bias_path]), axis=-1, keepdims=True)
        return value * jnp.sqrt(value.shape[-1]) * jax.lax.rsqrt(squared_norm + 1e-8)

    return jax.tree_util.tree_map_with_path(project, params)
