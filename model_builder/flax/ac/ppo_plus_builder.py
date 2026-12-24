"""Flax actor and Q-critic ensemble builder for PPO+."""

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from model_builder.flax.apply import get_apply_fn_flax_module
from model_builder.flax.Module import PreProcess, critic_ensemble
from model_builder.model_config import ACTIVATIONS, LayerConfig, MLPConfig
from model_builder.utils import (
    dummy_observation,
    get_critic_apply_fn,
    print_flax_model_summary,
    split_actor_critic_kwargs,
)

PPO_PLUS_DEFAULT_MLP = MLPConfig((LayerConfig(256, "tanh"),) * 2)


def _ppo_plus_body(features: jnp.ndarray, network: MLPConfig, use_layer_norm: bool) -> jnp.ndarray:
    for layer in network.layers:
        features = nn.Dense(
            layer.units,
            kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)),
            bias_init=nn.initializers.zeros,
        )(features)
        if use_layer_norm:
            features = nn.LayerNorm()(features)
        features = ACTIVATIONS[layer.activation](features)
    return features


class Actor(nn.Module):
    """State-dependent diagonal Gaussian actor for PPO+."""

    action_size: tuple[int, ...] | list[int]
    network: MLPConfig = PPO_PLUS_DEFAULT_MLP
    use_layer_norm: bool = True
    final_fc_init_scale: float = 1e-2

    @nn.compact
    def __call__(self, features: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        hidden = _ppo_plus_body(features, self.network, self.use_layer_norm)
        kernel_init = nn.initializers.orthogonal(self.final_fc_init_scale)
        mu = nn.Dense(
            self.action_size[0],
            kernel_init=kernel_init,
            bias_init=nn.initializers.zeros,
            name="means",
        )(hidden)
        log_std = nn.Dense(
            self.action_size[0],
            kernel_init=kernel_init,
            bias_init=nn.initializers.zeros,
            name="log_stds",
        )(hidden)
        return mu, jnp.clip(log_std, -10.0, 2.0)


class Critic(nn.Module):
    """Action-value network Q(s, a) with optional LayerNorm for PPO+."""

    network: MLPConfig = PPO_PLUS_DEFAULT_MLP
    use_layer_norm: bool = True

    @nn.compact
    def __call__(self, features: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        inputs = jnp.concatenate([features, actions], axis=-1)
        hidden = _ppo_plus_body(inputs, self.network, self.use_layer_norm)
        return nn.Dense(
            1,
            kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)),
            bias_init=nn.initializers.zeros,
            name="q",
        )(hidden)


def model_builder_maker(observation_space, action_size, action_type, policy_kwargs):
    if action_type != "continuous":
        raise ValueError("PPOPlus only supports continuous action spaces")
    for key, shape in observation_space.items():
        if len(shape) not in (1, 3):
            raise ValueError(
                f"PPOPlus only supports 1D vector or 3D image observations; got {key!r} with shape {shape}"
            )

    options = {} if policy_kwargs is None else dict(policy_kwargs)
    use_layer_norm = options.pop("use_layer_norm", True)
    num_critics = options.pop("num_critics", 2)
    final_fc_init_scale = options.pop("final_fc_init_scale", 1e-2)
    if not isinstance(use_layer_norm, bool):
        raise ValueError("use_layer_norm must be a bool")
    if type(num_critics) is not int or num_critics < 1:
        raise ValueError("num_critics must be a positive integer")
    if (
        isinstance(final_fc_init_scale, bool)
        or not isinstance(final_fc_init_scale, (int, float))
        or not math.isfinite(final_fc_init_scale)
        or final_fc_init_scale <= 0
    ):
        raise ValueError("final_fc_init_scale must be a finite positive number")
    final_fc_init_scale = float(final_fc_init_scale)

    actor_kwargs, critic_kwargs = split_actor_critic_kwargs(
        options,
        actor_default=PPO_PLUS_DEFAULT_MLP,
        critic_default=PPO_PLUS_DEFAULT_MLP,
        allowed_types=("mlp",),
    )
    if set(actor_kwargs) - {"network"}:
        unknown = sorted(set(actor_kwargs) - {"network"})
        raise ValueError(f"Unsupported PPOPlus policy_kwargs: {unknown}")
    if policy_kwargs is not None:
        policy_kwargs["actor_model"] = actor_kwargs["network"]
        policy_kwargs["critic_model"] = critic_kwargs["network"]

    def _model_builder(key=None, print_model=False):
        class ActorModel(nn.Module):
            def setup(self):
                self.preproc = PreProcess(
                    observation_space,
                    embedding_mode=actor_kwargs["network"].embedding_mode,
                    role="actor",
                )
                self.act = Actor(
                    action_size,
                    network=actor_kwargs["network"],
                    use_layer_norm=use_layer_norm,
                    final_fc_init_scale=final_fc_init_scale,
                )

            def __call__(self, x):
                return self.act(self.preproc(x))

            def shared_features(self, x):
                return self.preproc.shared_features(x)

        class CriticModel(nn.Module):
            def setup(self):
                self.preproc = PreProcess(
                    observation_space,
                    embedding_mode=critic_kwargs["network"].embedding_mode,
                    role="critic",
                )
                self.critics = critic_ensemble(
                    Critic,
                    num_critics,
                    network=critic_kwargs["network"],
                    use_layer_norm=use_layer_norm,
                )

            def __call__(self, x, shared_features, action):
                return self.critics(self.preproc(x, shared_features), action)

        actor = ActorModel()
        critic = CriticModel()
        actor_fn = get_apply_fn_flax_module(actor)
        shared_fn = get_apply_fn_flax_module(actor, method=actor.shared_features)
        critic_fn = get_critic_apply_fn(get_apply_fn_flax_module(critic), shared_fn)
        if key is None:
            return actor_fn, critic_fn
        actor_key, critic_key = jax.random.split(key)
        observation = dummy_observation(observation_space)
        action = np.zeros((1, *action_size), dtype=np.float32)
        actor_params = actor.init(actor_key, observation)
        shared_features = shared_fn(actor_params, None, observation)
        critic_params = critic.init(critic_key, observation, shared_features, action)
        print_flax_model_summary(
            print_model,
            key,
            (actor, observation),
            (critic, observation, shared_features, action),
        )
        return actor_fn, critic_fn, actor_params, critic_params

    return _model_builder
