from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import flax.linen as nn
import jax.numpy as jnp
from flax.linen.module import (  # pylint: disable=g-multiple-import
    Module,
    compact,
    merge_param,
)
from flax.linen.normalization import _canonicalize_axes, _compute_stats, _normalize
from jax import lax
from jax.nn import initializers

from model_builder.flax.initializers import layer_init
from model_builder.flax.layers import Dense
from model_builder.flax.precision import conv_general_dilated_in, dot_general_in
from model_builder.model_config import (
    ACTIVATIONS,
    InitConfig,
    LayerConfig,
    MLPConfig,
    ModelConfig,
)
from model_builder.utils import embed_unless_encoded, observation_role_keys


class ResBlock(nn.Module):
    filters: int
    compute_dtype: str = "float32"
    init_config: InitConfig | None = None

    @nn.compact
    def __call__(self, inputs):
        x = nn.Conv(
            self.filters,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            **layer_init(self.init_config, "conv", kernel_init=initializers.orthogonal(1.0)),
            conv_general_dilated=conv_general_dilated_in(self.compute_dtype),
        )(inputs)
        x = nn.GroupNorm(num_groups=max(self.filters // 32, 1))(x)
        x = nn.relu(x)
        x = nn.Conv(
            self.filters,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            **layer_init(self.init_config, "conv", kernel_init=initializers.orthogonal(1.0)),
            conv_general_dilated=conv_general_dilated_in(self.compute_dtype),
        )(x)
        x = nn.GroupNorm(num_groups=max(self.filters // 32, 1))(x)
        x = nn.relu(x)
        return x + inputs


class ImpalaBlock(nn.Module):
    filters: int
    compute_dtype: str = "float32"
    init_config: InitConfig | None = None

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = nn.Conv(
            self.filters,
            kernel_size=3,
            strides=1,
            padding="SAME",
            **layer_init(self.init_config, "conv", kernel_init=initializers.orthogonal(1.0)),
            conv_general_dilated=conv_general_dilated_in(self.compute_dtype),
        )(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding="SAME")
        x = ResBlock(self.filters, self.compute_dtype, self.init_config)(x)
        x = ResBlock(self.filters, self.compute_dtype, self.init_config)(x)
        return x


def flatten_fn(x: jnp.ndarray) -> jnp.ndarray:
    return x.reshape((x.shape[0], -1))


def visual_embedding(
    mode: str = "normal",
    flatten: bool = True,
    multiple: int = 1,
    compute_dtype: str = "float32",
    visual_projection: LayerConfig | None = None,
    init_config: InitConfig | None = None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Image encoder that convolves in ``compute_dtype`` and returns float32 features."""
    conv_init = layer_init(init_config, "conv", kernel_init=initializers.orthogonal(1.0))
    output_layers = [flatten_fn] if flatten else []
    if visual_projection is not None:
        if not flatten:
            raise ValueError("visual_projection requires flattened image features")
        output_layers.extend(
            [
                Dense(
                    visual_projection.units,
                    dot_general=dot_general_in(compute_dtype),
                    **layer_init(init_config, "hidden"),
                ),
                ACTIVATIONS[visual_projection.activation],
            ]
        )

    if mode == "resnet":
        net = nn.Sequential(
            [
                ImpalaBlock(16 * multiple, compute_dtype, init_config),
                ImpalaBlock(32 * multiple, compute_dtype, init_config),
                ImpalaBlock(32 * multiple, compute_dtype, init_config),
                *output_layers,
            ]
        )

    elif mode == "normal":
        net = nn.Sequential(
            [
                nn.Conv(
                    32,
                    kernel_size=[8, 8],
                    strides=[4, 4],
                    padding="VALID",
                    **conv_init,
                    conv_general_dilated=conv_general_dilated_in(compute_dtype),
                ),
                nn.relu,
                nn.Conv(
                    64,
                    kernel_size=[4, 4],
                    strides=[2, 2],
                    padding="VALID",
                    **conv_init,
                    conv_general_dilated=conv_general_dilated_in(compute_dtype),
                ),
                nn.relu,
                nn.Conv(
                    64,
                    kernel_size=[3, 3],
                    strides=[1, 1],
                    padding="VALID",
                    **conv_init,
                    conv_general_dilated=conv_general_dilated_in(compute_dtype),
                ),
                nn.relu,
                *output_layers,
            ]
        )

    else:
        raise ValueError(f"Unknown visual_embedding mode: {mode!r}")
    return net


class PreProcess(nn.Module):
    states_size: Mapping[str, Sequence[int]]
    embedding_mode: str = "normal"
    flatten: bool = True
    pre_postprocess: Callable = lambda x: x  # Identity function
    multiple: int = 1
    role: Literal["actor", "critic"] = "actor"
    compute_dtype: str = "float32"
    visual_projection: LayerConfig | None = None
    init_config: InitConfig | None = None

    @classmethod
    def from_network(cls, states_size, network: ModelConfig, **kwargs):
        return cls(
            states_size,
            embedding_mode=network.embedding_mode,
            compute_dtype=network.compute_dtype,
            visual_projection=network.visual_projection if isinstance(network, MLPConfig) else None,
            init_config=network.init,
            **kwargs,
        )

    def setup(self):
        self.observation_keys = observation_role_keys(self.states_size, self.role)
        self.embedding = {
            key: (
                visual_embedding(
                    self.embedding_mode,
                    self.flatten,
                    multiple=self.multiple,
                    visual_projection=self.visual_projection,
                    compute_dtype=self.compute_dtype,
                    init_config=self.init_config,
                )
                if len(st) == 3
                else lambda x: x
            )
            for key, st in self.states_size.items()
            if key in self.observation_keys and (self.role == "actor" or key.startswith("critic_"))
        }

    @nn.compact
    def __call__(self, obses: dict[str, jnp.ndarray], shared_features=None) -> jnp.ndarray:
        features = {
            key: embed_unless_encoded(embed, obses[key]) for key, embed in self.embedding.items()
        }
        if self.role == "critic":
            if shared_features is None:
                raise ValueError("Critic preprocessing requires Actor-owned unified features")
            features.update(shared_features)
        return self.pre_postprocess(
            jnp.concatenate([features[key] for key in self.observation_keys], axis=1)
        )

    def shared_features(self, obses: dict[str, jnp.ndarray]):
        return {
            key: embed_unless_encoded(embed, obses[key])
            for key, embed in self.embedding.items()
            if key.startswith("unified_")
        }


PRNGKey = Any
Array = Any
Shape = tuple[int, ...]
Dtype = Any  # this could be a real type?


def critic_ensemble(critic: type[nn.Module], size: int, **kwargs: Any) -> nn.Module:
    """Stack ``size`` independently initialized critics into one vmapped module.

    The members run as batched matmuls instead of separate calls. Outputs and
    ``params``/``batch_stats`` leaves gain a leading ``size`` axis, and every
    positional input is shared across members.
    """
    return nn.vmap(
        critic,
        variable_axes={"params": 0, "batch_stats": 0},
        split_rngs={"params": True},
        in_axes=None,
        out_axes=0,
        axis_size=size,
    )(**kwargs)


class BatchReNorm(Module):
    """Batch Renormalization (https://arxiv.org/abs/1702.03275).

    Adapted from Flax's BatchNorm:
    https://github.com/google/flax/blob/ce8a3c74d8d1f4a7d8f14b9fb84b2cc76d7f8dbf/flax/linen/normalization.py#L228


    Attributes:
      use_running_average: if True, the statistics stored in batch_stats will be
        used instead of computing the batch statistics on the input.
      axis: the feature or non-batch axis of the input.
      momentum: decay rate for the exponential moving average of the batch
        statistics.
      epsilon: a small float added to variance to avoid dividing by zero.
      dtype: the dtype of the result (default: infer from input and params).
      param_dtype: the dtype passed to parameter initializers (default: float32).
      use_bias:  if True, bias (beta) is added.
      use_scale: if True, multiply by scale (gamma). When the next layer is linear
        (also e.g. nn.relu), this can be disabled since the scaling will be done
        by the next layer.
      bias_init: initializer for bias, by default, zero.
      scale_init: initializer for scale, by default, one.
      axis_name: the axis name used to combine batch statistics from multiple
        devices. See `jax.pmap` for a description of axis names (default: None).
      axis_index_groups: groups of axis indices within that named axis
        representing subsets of devices to reduce over (default: None). For
        example, `[[0, 1], [2, 3]]` would independently batch-normalize over the
        examples on the first two and last two devices. See `jax.lax.psum` for
        more details.
      use_fast_variance: If true, use a faster, but less numerically stable,
        calculation for the variance.
    """

    use_running_average: bool | None = None
    axis: int = -1
    momentum: float = 0.999
    epsilon: float = 0.001
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32
    use_bias: bool = True
    use_scale: bool = True
    bias_init: Callable[[PRNGKey, Shape, Dtype], Array] = initializers.zeros
    scale_init: Callable[[PRNGKey, Shape, Dtype], Array] = initializers.ones
    axis_name: str | None = None
    axis_index_groups: Any = None
    r_max: float = 3.0
    d_max: float = 5.0
    use_fast_variance: bool = True

    @compact
    def __call__(self, x, use_running_average: bool | None = None):
        """
        Args:
          x: the input to be normalized.
          use_running_average: if true, the statistics stored in batch_stats will be
            used instead of computing the batch statistics on the input.

        Returns:
          Normalized inputs (the same shape as inputs).
        """

        use_running_average = merge_param(
            "use_running_average", self.use_running_average, use_running_average
        )
        feature_axes = _canonicalize_axes(x.ndim, self.axis)
        reduction_axes = tuple(i for i in range(x.ndim) if i not in feature_axes)
        feature_shape = [x.shape[ax] for ax in feature_axes]

        ra_mean = self.variable(
            "batch_stats",
            "mean",
            lambda s: jnp.zeros(s, jnp.float32),
            feature_shape,
        )
        ra_var = self.variable(
            "batch_stats", "var", lambda s: jnp.ones(s, jnp.float32), feature_shape
        )

        initializing = self.is_initializing()
        if use_running_average:
            mean, var = ra_mean.value, ra_var.value
        else:
            mean, var = _compute_stats(
                x,
                reduction_axes,
                dtype=self.dtype,
                axis_name=self.axis_name if not initializing else None,
                axis_index_groups=self.axis_index_groups,
                use_fast_variance=self.use_fast_variance,
            )
        custom_mean = mean
        custom_var = var
        if not use_running_average and not initializing:
            # The code below is implemented following the Batch Renormalization paper
            std = jnp.sqrt(var + self.epsilon)
            ra_std = jnp.sqrt(ra_var.value + self.epsilon)
            r = jnp.clip(std / ra_std, 1 / self.r_max, self.r_max)
            r = lax.stop_gradient(r)
            d = jnp.clip((mean - ra_mean.value) / ra_std, -self.d_max, self.d_max)
            d = lax.stop_gradient(d)
            custom_mean = mean - (std * d / r)
            custom_var = (var + self.epsilon) / (r * r) - self.epsilon

            ra_mean.value = self.momentum * ra_mean.value + (1 - self.momentum) * mean
            ra_var.value = self.momentum * ra_var.value + (1 - self.momentum) * var

        return _normalize(
            self,
            x,
            custom_mean,
            custom_var,
            reduction_axes,
            feature_axes,
            self.dtype,
            self.param_dtype,
            self.epsilon,
            self.use_bias,
            self.use_scale,
            self.bias_init,
            self.scale_init,
        )
