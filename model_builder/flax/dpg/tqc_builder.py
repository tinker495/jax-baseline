import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from model_builder.flax.apply import get_apply_fn_flax_module
from model_builder.flax.dpg.gaussian_blocks import Actor
from model_builder.flax.initializers import clip_factorized_uniform, layer_init
from model_builder.flax.layers import Dense, SimbaV2Head, network_body
from model_builder.flax.Module import PreProcess, critic_ensemble
from model_builder.model_config import DEFAULT_MLP, ModelConfig, ResidualConfig
from model_builder.utils import (
    dummy_observation,
    get_critic_apply_fn,
    print_flax_model_summary,
    split_actor_critic_kwargs,
)


class Critic(nn.Module):
    network: ModelConfig = DEFAULT_MLP
    support_n: int = 25
    layer: type[nn.Module] = Dense

    @nn.compact
    def __call__(self, features: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        features = network_body(
            jnp.concatenate([features, actions], axis=1), self.network, self.layer
        )
        if isinstance(self.network, ResidualConfig) and self.network.kind == "simbav2":
            return SimbaV2Head(
                self.network.blocks[-1], self.support_n, compute_dtype=self.network.compute_dtype
            )(features)
        return self.layer(
            self.support_n,
            **layer_init(
                self.network.init, "value", kernel_init=clip_factorized_uniform(3 / self.support_n)
            )
        )(features)


def model_builder_maker(observation_space, action_size, support_n, policy_kwargs, critic_num=2):
    actor_kwargs, critic_kwargs = split_actor_critic_kwargs(
        policy_kwargs, allowed_types=("mlp", "simba", "simbav2"), supports_init=True
    )

    def model_builder(key=None, print_model=False):
        class Merged_Actor(nn.Module):
            def setup(self):
                self.preproc = PreProcess(
                    observation_space,
                    embedding_mode=actor_kwargs["network"].embedding_mode,
                    compute_dtype=actor_kwargs["network"].compute_dtype,
                    init_config=actor_kwargs["network"].init,
                    role="actor",
                )
                self.act = Actor(action_size, **actor_kwargs)

            def __call__(self, observation):
                return self.act(self.preproc(observation))

            def shared_features(self, observation):
                return self.preproc.shared_features(observation)

        class Merged_Critic(nn.Module):
            def setup(self):
                self.preproc = PreProcess(
                    observation_space,
                    embedding_mode=critic_kwargs["network"].embedding_mode,
                    compute_dtype=critic_kwargs["network"].compute_dtype,
                    init_config=critic_kwargs["network"].init,
                    role="critic",
                )
                self.critics = critic_ensemble(
                    Critic, critic_num, support_n=support_n, **critic_kwargs
                )

            def __call__(self, observation, shared_features, action):
                return self.critics(self.preproc(observation, shared_features), action)

        actor_model = Merged_Actor()
        critic_model = Merged_Critic()
        actor_fn = get_apply_fn_flax_module(actor_model)
        shared_preproc_fn = get_apply_fn_flax_module(
            actor_model, method=actor_model.shared_features
        )
        critic_fn = get_critic_apply_fn(get_apply_fn_flax_module(critic_model), shared_preproc_fn)
        if key is None:
            return actor_fn, critic_fn
        observation = dummy_observation(observation_space)
        action = np.zeros((1, *action_size), dtype=np.float32)
        actor_key, critic_key = jax.random.split(key)
        policy_params = actor_model.init(actor_key, observation)
        shared_features = shared_preproc_fn(policy_params, None, observation)
        critic_params = critic_model.init(critic_key, observation, shared_features, action)
        print_flax_model_summary(
            print_model,
            key,
            (actor_model, observation),
            (critic_model, observation, shared_features, action),
        )
        return actor_fn, critic_fn, policy_params, critic_params

    return model_builder
