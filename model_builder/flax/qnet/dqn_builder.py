from collections.abc import Sequence

import flax.linen as nn
import jax.numpy as jnp

from model_builder.flax.apply import get_apply_fn_flax_module
from model_builder.flax.initializers import clip_factorized_uniform, layer_init
from model_builder.flax.layers import Dense, NoisyDense, network_body
from model_builder.flax.Module import PreProcess
from model_builder.model_config import MLPConfig
from model_builder.utils import (
    dummy_observation,
    print_flax_model_summary,
    qnet_model_kwargs,
)


class Model(nn.Module):
    action_size: Sequence[int]
    network: MLPConfig
    noisy: bool
    dueling: bool

    def setup(self) -> None:
        if not self.noisy:
            self.layer = Dense
        else:
            self.layer = NoisyDense

    @nn.compact
    def __call__(self, feature: jnp.ndarray) -> jnp.ndarray:
        if not self.dueling:
            q_net = network_body(feature, self.network, self.layer)
            return self.layer(
                self.action_size[0],
                **layer_init(self.network.init, "value", kernel_init=clip_factorized_uniform(0.01)),
            )(q_net)
        v = network_body(feature, self.network, self.layer)
        v = self.layer(
            1, **layer_init(self.network.init, "value", kernel_init=clip_factorized_uniform(0.01))
        )(v)
        a = network_body(feature, self.network, self.layer)
        a = self.layer(
            self.action_size[0],
            **layer_init(self.network.init, "value", kernel_init=clip_factorized_uniform(0.01)),
        )(a)
        return v + a - jnp.mean(a, axis=1, keepdims=True)


def make_qnet_builder(
    observation_space,
    model_cls,
    action_space,
    dueling_model,
    param_noise,
    policy_kwargs,
    *,
    supports_init: bool = False,
    **head_kwargs
):
    """``supports_init`` declares that ``model_cls`` applies the ``init`` of its network."""
    policy_kwargs = qnet_model_kwargs(policy_kwargs, supports_init=supports_init)

    def model_builder(key=None, print_model=False):
        class Merged(nn.Module):
            def setup(self):
                self.preproc = PreProcess(
                    observation_space,
                    embedding_mode=policy_kwargs["network"].embedding_mode,
                    compute_dtype=policy_kwargs["network"].compute_dtype,
                    init_config=policy_kwargs["network"].init,
                )
                self.qnet = model_cls(
                    action_space,
                    dueling=dueling_model,
                    noisy=param_noise,
                    **head_kwargs,
                    **policy_kwargs,
                )

            def __call__(self, x):
                x = self.preproc(x)
                return self.qnet(x)

            def preprocess(self, x):
                return self.preproc(x)

            def q(self, x):
                return self.qnet(x)

        model = Merged()
        preproc_fn = get_apply_fn_flax_module(model, model.preprocess)
        model_fn = get_apply_fn_flax_module(model, model.q)
        if key is not None:
            observation = dummy_observation(observation_space)
            params = model.init(key, observation)
            print_flax_model_summary(print_model, key, (model, observation))
            return preproc_fn, model_fn, params
        return preproc_fn, model_fn

    return model_builder


def model_builder_maker(observation_space, action_space, dueling_model, param_noise, policy_kwargs):
    return make_qnet_builder(
        observation_space,
        Model,
        action_space,
        dueling_model,
        param_noise,
        policy_kwargs,
        supports_init=True,
    )
