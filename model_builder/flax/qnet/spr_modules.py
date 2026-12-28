"""Shared SPR/BBF builder internals.

SPR and BBF use byte-identical ``Projection`` / ``Transition`` / ``Prediction`` /
``Model`` modules and an identical ``Merged`` wiring; they differ only in the
PreProcess embedding-mode default and channel ``multiple``. Both builders are thin
wrappers over :func:`make_spr_style_builder_maker`.
"""

from collections.abc import Callable, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from model_builder.flax.apply import get_apply_fn_flax_module
from model_builder.flax.initializers import clip_factorized_uniform, layer_init
from model_builder.flax.layers import Dense, NoisyDense, network_body
from model_builder.flax.Module import PreProcess
from model_builder.flax.precision import conv_general_dilated_in, dot_general_in
from model_builder.model_config import DEFAULT_MLP, InitConfig, MLPConfig
from model_builder.utils import (
    dummy_observation,
    print_flax_model_summary,
    qnet_model_kwargs,
)


class Projection(nn.Module):
    embed_size: int = 128
    node: int = 512
    hidden_n: int = 2
    layer: type[Dense] = Dense
    compute_dtype: str = "float32"
    init_config: InitConfig | None = None

    @nn.compact
    def __call__(self, feature: jnp.ndarray) -> jnp.ndarray:
        feature = jnp.reshape(feature, (feature.shape[0], -1))
        projection = nn.Sequential(
            [
                self.layer(
                    self.node,
                    dot_general=dot_general_in(self.compute_dtype),
                    **layer_init(self.init_config, "hidden"),
                )
                if i % 2 == 0
                else jax.nn.relu
                for i in range(2 * self.hidden_n)
            ]
        )(feature)
        projection = self.layer(self.embed_size, **layer_init(self.init_config, "hidden"))(
            projection
        )
        return projection


class Transition(nn.Module):
    node: int = 64
    hidden_n: int = 2
    # Called with the width and the compute dtype, and with the init only if there is one.
    layer: Callable[..., nn.Module] = lambda ch, compute_dtype, init=None: nn.Sequential(
        [
            nn.Conv(
                ch,
                kernel_size=[3, 3],
                strides=[1, 1],
                padding="SAME",
                **layer_init(init, "conv", kernel_init=nn.initializers.orthogonal(1.0)),
                conv_general_dilated=conv_general_dilated_in(compute_dtype),
            ),
            nn.GroupNorm(num_groups=4),
            nn.relu,
        ]
    )
    last: Callable[..., nn.Module] = lambda ch, compute_dtype, init=None: nn.Conv(
        ch,
        kernel_size=[3, 3],
        strides=[1, 1],
        padding="SAME",
        **layer_init(init, "conv", kernel_init=nn.initializers.orthogonal(1.0)),
        conv_general_dilated=conv_general_dilated_in(compute_dtype),
    )
    compute_dtype: str = "float32"
    init_config: InitConfig | None = None

    @nn.compact
    def __call__(self, feature: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        concat = jnp.concatenate([feature, action], axis=-1)
        init = () if self.init_config is None else (self.init_config,)
        x = nn.Sequential(
            [self.layer(self.node, self.compute_dtype, *init) for _ in range(self.hidden_n)]
        )(concat)
        feature = self.last(feature.shape[-1], self.compute_dtype, *init)(x)
        return feature


class Prediction(nn.Module):
    node: int = 128
    hidden_n: int = 1
    layer: type[Dense] = Dense
    compute_dtype: str = "float32"
    init_config: InitConfig | None = None

    @nn.compact
    def __call__(self, feature: jnp.ndarray) -> jnp.ndarray:
        x = nn.Sequential(
            [
                self.layer(
                    self.node,
                    dot_general=dot_general_in(self.compute_dtype),
                    **layer_init(self.init_config, "hidden"),
                )
                if i % 2 == 0
                else jax.nn.relu
                for i in range(2 * self.hidden_n)
            ]
        )(feature)
        feature = self.layer(feature.shape[-1], **layer_init(self.init_config, "hidden"))(x)
        return feature


class Model(nn.Module):
    action_size: Sequence[int]
    network: MLPConfig
    noisy: bool
    dueling: bool
    categorial_bar_n: int

    def setup(self) -> None:
        if not self.noisy:
            self.layer = Dense
        else:
            self.layer = NoisyDense

    @nn.compact
    def __call__(self, feature: jnp.ndarray) -> jnp.ndarray:
        if not self.dueling:
            q_net = network_body(feature, self.network, self.layer)
            q_net = self.layer(
                self.action_size[0] * self.categorial_bar_n,
                **layer_init(self.network.init, "value", kernel_init=clip_factorized_uniform(0.01)),
            )(q_net)
            q_net = jnp.reshape(q_net, (-1, self.action_size[0], self.categorial_bar_n))
            return jax.nn.softmax(q_net, axis=2)
        v = network_body(feature, self.network, self.layer)
        v = self.layer(
            self.categorial_bar_n,
            **layer_init(self.network.init, "value", kernel_init=clip_factorized_uniform(0.01)),
        )(v)
        v = jnp.reshape(v, (-1, 1, self.categorial_bar_n))
        a = network_body(feature, self.network, self.layer)
        a = self.layer(
            self.action_size[0] * self.categorial_bar_n,
            **layer_init(self.network.init, "value", kernel_init=clip_factorized_uniform(0.01)),
        )(a)
        a = jnp.reshape(a, (-1, self.action_size[0], self.categorial_bar_n))
        q = v + a - jnp.mean(a, axis=1, keepdims=True)
        return jax.nn.softmax(q, axis=-1)


def make_spr_style_builder_maker(
    observation_space,
    action_space,
    dueling_model,
    param_noise,
    categorial_bar_n,
    policy_kwargs,
    *,
    preproc_multiple,
    model_default: MLPConfig = DEFAULT_MLP,
):
    policy_kwargs = qnet_model_kwargs(policy_kwargs, default=model_default, supports_init=True)

    def model_builder(key=None, print_model=False):
        class Merged(nn.Module):
            def setup(self):
                self.preproc = PreProcess(
                    observation_space,
                    embedding_mode=policy_kwargs["network"].embedding_mode,
                    compute_dtype=policy_kwargs["network"].compute_dtype,
                    init_config=policy_kwargs["network"].init,
                    flatten=False,
                    multiple=preproc_multiple,
                )
                self.qnet = Model(
                    action_space,
                    dueling=dueling_model,
                    noisy=param_noise,
                    categorial_bar_n=categorial_bar_n,
                    **policy_kwargs,
                )
                compute_dtype = policy_kwargs["network"].compute_dtype
                init = policy_kwargs["network"].init
                self.tran = Transition(compute_dtype=compute_dtype, init_config=init)
                self.proj = Projection(compute_dtype=compute_dtype, init_config=init)
                self.pred = Prediction(compute_dtype=compute_dtype, init_config=init)

            def __call__(self, x, action):
                feature = self.preprocess(x)
                q = self.q(feature)
                transition = self.transition(feature, action)
                projection = self.projection(transition)
                prediction = self.prediction(projection)
                return q, transition, projection, prediction

            def preprocess(self, x):
                return self.preproc(x)

            def q(self, x):
                x = jnp.reshape(x, (x.shape[0], -1))
                return self.qnet(x)

            def transition(self, x, action):
                batch_size = x.shape[0]
                tile_shape = (1, x.shape[1], x.shape[2], 1)
                action = jnp.reshape(action, (batch_size, 1, 1, -1))
                action = jnp.tile(action, tile_shape)
                return self.tran(x, action)

            def projection(self, x):
                return self.proj(x)

            def prediction(self, x):
                return self.pred(x)

        model = Merged()
        preproc_fn = get_apply_fn_flax_module(model, model.preprocess)
        model_fn = get_apply_fn_flax_module(model, model.q)
        transition_fn = get_apply_fn_flax_module(model, model.transition)
        projection_fn = get_apply_fn_flax_module(model, model.projection)
        prediction_fn = get_apply_fn_flax_module(model, model.prediction)

        if key is not None:
            observation = dummy_observation(observation_space)
            action = jnp.zeros((1, action_space[0]), dtype=np.float32)
            params = model.init(key, observation, action)
            print_flax_model_summary(print_model, key, (model, observation, action))
            return preproc_fn, model_fn, transition_fn, projection_fn, prediction_fn, params
        return preproc_fn, model_fn, transition_fn, projection_fn, prediction_fn

    return model_builder
