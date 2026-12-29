from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import optax

from jaxbl.math.jax_utils import encode_shared

PyTree = Any
Params = TypeVar("Params")


def actor_critic_grads(actor, actor_loss, critic_loss, params, obs, key, val_coef, *, joint=False):
    """``(objective, value_loss, metrics), (actor_grad, critic_grad)`` from one pass of the encoder.

    ``actor_loss(actor_params, features)`` returns ``(objective, metrics)`` and
    ``critic_loss(critic_params, actor_params, features)`` the value loss. The critic reads image
    features from the actor's CNN, so its loss trains that CNN as well, always weighted by
    ``val_coef``. The private critic parameters see that weight only if ``joint``, where both
    networks descend on the single loss ``objective + val_coef * value_loss``.
    """

    def total_loss(params):
        actor_params, critic_params = params
        features = encode_shared(actor, actor_params, key, obs)
        objective, metrics = actor_loss(actor_params, features)
        if joint:
            value_loss = critic_loss(critic_params, actor_params, features)
            return objective + val_coef * value_loss, (objective, value_loss, metrics)
        shared = optax.scale_gradient((actor_params, features), val_coef)
        value_loss = critic_loss(critic_params, *shared)
        return objective + value_loss, (objective, value_loss, metrics)

    grads, aux = jax.grad(total_loss, has_aux=True)(params)
    return aux, grads


def select_update(applied: jax.Array, new: PyTree, old: PyTree) -> PyTree:
    """``new`` learner state if ``applied``, else ``old``.

    Zero gradients do not keep a state unchanged: momentum and weight decay still move it. A select,
    not ``lax.cond``: a GPU conditional copies its predicate to the host on every update.
    """
    return jax.tree.map(lambda new, old: jnp.where(applied, new, old), new, old)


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


def reset_tau_tree(tensors: PyTree, hard_reset_name: str, soft_tau: float) -> PyTree:
    """Per-leaf share of fresh weights that `scaled_by_reset_with_filter` mixes in.

    Leaves below a ``hard_reset_name`` module are fully redrawn (1.0), noisy-net sigmas are kept
    (0.0), and every other leaf takes ``soft_tau``. The shares are Python floats: a compiled
    update reads them from its closure, and embedding device arrays there copies them to the host.
    """

    def taus(tensors, tau):
        return {
            name: (
                taus(value, 1.0 if hard_reset_name in name else tau)
                if isinstance(value, dict)
                else 0.0
                if "sigma" in name
                else tau
            )
            for name, value in tensors.items()
        }

    return taus(tensors, soft_tau)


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
