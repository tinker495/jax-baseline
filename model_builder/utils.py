from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

import jax
import numpy as np

from model_builder.model_config import (
    COMPUTE_DTYPES,
    DEFAULT_MLP,
    EMBEDDING_MODES,
    MLPConfig,
    ModelConfig,
    resolve_model_config,
)


def _with_compute_dtype(
    config: ModelConfig, compute_dtype: str | None, allowed: tuple[str, ...]
) -> ModelConfig:
    if compute_dtype is not None:
        config = replace(config, compute_dtype=compute_dtype)
    if config.compute_dtype not in allowed:
        raise ValueError(
            f"This builder supports compute dtypes {allowed}, received {config.compute_dtype!r}"
        )
    return config


def qnet_model_kwargs(
    policy_kwargs: dict | None,
    *,
    default: MLPConfig = DEFAULT_MLP,
    allowed_embeddings: tuple[str, ...] = EMBEDDING_MODES,
    allowed_compute_dtypes: tuple[str, ...] = COMPUTE_DTYPES,
    allow_visual_projection: bool = True,
    supports_init: bool = False,
) -> dict:
    options = {} if policy_kwargs is None else dict(policy_kwargs)
    if {"node", "hidden_n", "embedding_mode", "visual_projection"} & options.keys():
        raise ValueError("Use model JSON to configure the Q-network layers and image encoder")
    options["network"] = _with_compute_dtype(
        resolve_model_config(
            options.pop("model", None),
            default,
            allowed_embeddings=allowed_embeddings,
            allow_visual_projection=allow_visual_projection,
            allow_init=supports_init,
        ),
        options.pop("compute_dtype", None),
        allowed_compute_dtypes,
    )
    if policy_kwargs is not None:
        policy_kwargs["model"] = options["network"]
    return options


def dummy_observation(space):
    return {key: np.zeros((1, *shape), dtype=np.float32) for key, shape in space.items()}


def embed_unless_encoded(embed, value):
    """Images are rank 4. A rank 2 entry is a vector, or features that ``encode`` already computed."""
    return value if value.ndim == 2 else embed(value)


def with_shared_encoder(actor_apply, shared_preproc_apply):
    """Actor whose ``encode`` replaces the images it shares with the critic by their features.

    The actor and the critic of ``get_critic_apply_fn`` accept the result in place of the
    observations, so a caller that needs both of them runs the shared CNN once. ``encode`` also
    promises that the encoder and both heads are deterministic: a learner may call them without a
    PRNG key and reuse the results. Do not wrap an actor whose critic draws random numbers.
    """

    def apply_fn(actor_params, key, observations):
        return actor_apply(actor_params, key, observations)

    def encode(actor_params, key, observations):
        return {**observations, **shared_preproc_apply(actor_params, key, observations)}

    apply_fn.encode = encode
    return apply_fn


def get_critic_apply_fn(critic_apply, shared_preproc_apply, *, train_shared=False):
    """Critic that reads the image features of the actor's CNN.

    ``train_shared`` lets a critic loss reach that CNN through ``actor_params``. Otherwise the
    features are constants to every loss that calls the critic.
    """

    def apply_fn(critic_params, actor_params, key, observations, *args):
        shared_features = shared_preproc_apply(actor_params, key, observations)
        if not train_shared:
            shared_features = jax.lax.stop_gradient(shared_features)
        return critic_apply(critic_params, key, observations, shared_features, *args)

    return apply_fn


def print_flax_model_summary(enabled, key, *models):
    if not enabled:
        return

    for model, *inputs in models:
        print(model.tabulate(key, *inputs))


def print_haiku_model_summary(enabled, *models):
    if not enabled:
        return

    import haiku as hk

    for model, *inputs in models:
        print(hk.experimental.tabulate(model)(*inputs))


def observation_role_keys(
    space: Mapping[str, Sequence[int]], role: Literal["actor", "critic"] = "actor"
) -> tuple[str, ...]:
    """Resolve canonical observation roles before embedding and network construction."""
    if role not in ("actor", "critic"):
        raise ValueError(f"Unknown observation role: {role!r}")
    for key in space:
        prefix, separator, name = key.partition("_")
        if prefix not in ("unified", "actor", "critic") or not separator or not name:
            raise ValueError(f"Observation key requires unified_, actor_, or critic_: {key!r}")
    keys = tuple(key for key in space if key.startswith(("unified_", f"{role}_")))
    if not keys:
        raise ValueError(f"Observation space has no inputs for {role}")
    return keys


def split_actor_critic_kwargs(
    policy_kwargs: dict | None,
    *,
    actor_default: ModelConfig = DEFAULT_MLP,
    critic_default: ModelConfig = DEFAULT_MLP,
    allowed_types: tuple[str, ...] | None = None,
    allowed_embeddings: tuple[str, ...] = EMBEDDING_MODES,
    allowed_compute_dtypes: tuple[str, ...] = COMPUTE_DTYPES,
    allow_visual_projection: bool = True,
    supports_init: bool = False,
) -> tuple[dict, dict]:
    """Resolve independent actor/critic descriptions at the builder boundary.

    Builders that apply ``init`` to their layers opt in with ``supports_init``. The others reject it.
    """
    options = {} if policy_kwargs is None else dict(policy_kwargs)
    if set(options) & {
        "node",
        "actor_node",
        "critic_node",
        "hidden_n",
        "embedding_mode",
        "visual_projection",
    }:
        raise ValueError("Use actor_model and critic_model JSON descriptions for network settings")
    actor = resolve_model_config(
        options.pop("actor_model", None),
        actor_default,
        allowed_types=allowed_types,
        allowed_embeddings=allowed_embeddings,
        allow_visual_projection=allow_visual_projection,
        allow_init=supports_init,
    )
    critic = resolve_model_config(
        options.pop("critic_model", None),
        critic_default,
        allowed_types=allowed_types,
        allowed_embeddings=allowed_embeddings,
        allow_visual_projection=allow_visual_projection,
        allow_init=supports_init,
    )
    compute_dtype = options.pop("compute_dtype", None)
    actor = _with_compute_dtype(actor, compute_dtype, allowed_compute_dtypes)
    critic = _with_compute_dtype(critic, compute_dtype, allowed_compute_dtypes)
    if policy_kwargs is not None:
        policy_kwargs["actor_model"] = actor
        policy_kwargs["critic_model"] = critic
    return {**options, "network": actor}, {**options, "network": critic}
