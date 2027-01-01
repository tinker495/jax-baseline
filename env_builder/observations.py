"""Normalize backend observations to the core's flat dict contract."""

from collections.abc import Mapping

import numpy as np


def _to_numpy(value):
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        numpy = getattr(value, "numpy", None)
        if callable(numpy):
            value = numpy()
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Selected observation must be one numeric array") from exc


def _numeric_array(value, array_converter=_to_numpy):
    array = array_converter(value)
    if array.dtype == object or not np.issubdtype(array.dtype, np.number):
        raise ValueError("Selected observation must be one numeric array")
    return array


def _children(value):
    children = getattr(value, "spaces", value)
    if isinstance(children, Mapping):
        return children
    if isinstance(children, tuple):
        return {str(index): child for index, child in enumerate(children)}
    return None


def _select_path(value, path, kind="Observation"):
    for part in path.split("."):
        children = _children(value)
        if children is None:
            raise ValueError(f"{kind} path {path!r} crosses a non-mapping at {part!r}")
        if part not in children:
            keys = ", ".join(children) or "<none>"
            raise KeyError(
                f"{kind} key {part!r} not found while selecting {path!r}; available keys: {keys}"
            )
        value = children[part]
    return value


def _flatten(value, kind, prefix=""):
    children = _children(value)
    if children is None:
        return {prefix or "obs": value}

    leaves = {}
    for key, child in children.items():
        if not isinstance(key, str):
            raise TypeError(f"{kind} keys must be strings")
        path = f"{prefix}.{key}" if prefix else key
        for child_path, child_leaf in _flatten(child, kind, path).items():
            if child_path in leaves:
                raise ValueError(f"Duplicate {kind.lower()} path: {child_path!r}")
            leaves[child_path] = child_leaf
    return leaves


def _role_leaves(value, observation_key, share_actor_obs, kind):
    """Assign identical roles to space leaves and runtime arrays before any conversion."""
    if observation_key:
        if share_actor_obs:
            raise ValueError("share_actor_obs needs both observation groups; drop observation_key")
        value = _select_path(value, observation_key, kind)
    groups = None if observation_key else _children(value)
    actors = {"actor", "policy"} & groups.keys() if groups and "critic" in groups else set()
    if not actors:
        if share_actor_obs:
            raise ValueError("share_actor_obs requires actor and critic observation groups")
        leaves = _flatten(value, kind, observation_key or "")
        if not leaves:
            raise ValueError(f"{kind} must contain at least one leaf")
        return {f"unified_{key}": leaf for key, leaf in sorted(leaves.items())}

    if len(actors) != 1:
        raise ValueError("Ambiguous actor and policy groups; select an observation_key")
    roles = {actors.pop(): "unified" if share_actor_obs else "actor", "critic": "critic"}
    selected = {}
    for group, child in groups.items():
        role = roles.get(group, "unified")
        leaves = _flatten(child, kind, "" if group in roles else group)
        if not leaves:
            raise ValueError(f"{kind} group {group!r} must contain at least one leaf")
        for key, leaf in leaves.items():
            name = f"{role}_{key}"
            if name in selected:
                raise ValueError(f"Observation key {name!r} is produced twice")
            selected[name] = leaf
    return dict(sorted(selected.items()))


def normalize_observation(
    observation, observation_key=None, *, share_actor_obs=False, array_converter=_to_numpy
):
    """Flatten observations, preserving actor-only, critic-only and shared inputs."""
    leaves = _role_leaves(observation, observation_key, share_actor_obs, "Observation")
    # Keep simulator tensors native until the entire step is ready for transfer.
    if array_converter is None:
        return leaves
    return {key: _numeric_array(value, array_converter) for key, value in leaves.items()}


def normalize_observation_space(space, observation_key=None, *, share_actor_obs=False):
    """Return flattened observation shapes with the same keys as observations."""
    leaves = flatten_observation_space(space, observation_key, share_actor_obs=share_actor_obs)
    return {key: list(getattr(leaf, "shape", leaf)) for key, leaf in leaves.items()}


def flatten_observation_space(space, observation_key=None, *, share_actor_obs=False):
    """Return flattened leaf spaces keyed like :func:`normalize_observation`."""
    return _role_leaves(space, observation_key, share_actor_obs, "Observation-space")
