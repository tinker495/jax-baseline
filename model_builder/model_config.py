"""Validated, immutable network descriptions shared by both model backends."""

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Literal

import jax

ACTIVATIONS = {
    "relu": jax.nn.relu,
    "tanh": jax.nn.tanh,
    "elu": jax.nn.elu,
    "gelu": jax.nn.gelu,
    "silu": jax.nn.silu,
    "sigmoid": jax.nn.sigmoid,
    "leaky_relu": jax.nn.leaky_relu,
    "identity": lambda x: x,
}
EMBEDDING_MODES = ("normal", "resnet")
COMPUTE_DTYPES = ("float32", "bfloat16")
INIT_KERNELS = ("orthogonal", "lecun_normal")
INIT_BIASES = ("zeros", "default")


def _validate_compute_dtype(value: object) -> None:
    if not isinstance(value, str) or value not in COMPUTE_DTYPES:
        raise ValueError(f"Unknown compute dtype: {value!r}; use {COMPUTE_DTYPES}")


@dataclass(frozen=True)
class InitConfig:
    """Initial kernels and biases of the layers by their role in the model.

    ``kernel`` names the distribution of all kernels, and the scale of a role multiplies it.
    ``bias`` is ``"zeros"``, or ``"default"`` for the biases that the builder has without an init.
    """

    kernel: str
    bias: str
    conv_scale: float
    hidden_scale: float
    policy_scale: float
    value_scale: float

    def __post_init__(self):
        if not isinstance(self.kernel, str) or self.kernel not in INIT_KERNELS:
            raise ValueError(f"Unknown init kernel: {self.kernel!r}; use {INIT_KERNELS}")
        if not isinstance(self.bias, str) or self.bias not in INIT_BIASES:
            raise ValueError(f"Unknown init bias: {self.bias!r}; use {INIT_BIASES}")
        for name in ("conv_scale", "hidden_scale", "policy_scale", "value_scale"):
            scale = getattr(self, name)
            if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Init {name} must be a positive finite number, got {scale!r}")


# Each kernel with the scales of the reference implementations that use it.
INIT_PRESETS = {
    # CleanRL, for PPO.
    "orthogonal": InitConfig(
        kernel="orthogonal",
        bias="zeros",
        conv_scale=math.sqrt(2),
        hidden_scale=math.sqrt(2),
        policy_scale=0.01,
        value_scale=1.0,
    ),
    # The defaults of Flax, which SBX uses for TQC.
    "lecun_normal": InitConfig(
        kernel="lecun_normal",
        bias="zeros",
        conv_scale=1.0,
        hidden_scale=1.0,
        policy_scale=1.0,
        value_scale=1.0,
    ),
}


def _validate_init(value: object) -> None:
    if value is not None and not isinstance(value, InitConfig):
        raise ValueError(f"Model init must be an InitConfig or None, got {value!r}")


@dataclass(frozen=True)
class LayerConfig:
    units: int
    activation: str = "relu"

    def __post_init__(self):
        if type(self.units) is not int or self.units < 1:
            raise ValueError("Layer units must be a positive integer")
        if not isinstance(self.activation, str) or self.activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {self.activation!r}; use {sorted(ACTIVATIONS)}")


@dataclass(frozen=True)
class MLPConfig:
    layers: tuple[LayerConfig, ...] = (LayerConfig(256),) * 2
    embedding_mode: str = "normal"
    # Dtype of the hidden layers. A run option, not a part of the architecture in the model JSON.
    compute_dtype: str = "float32"
    visual_projection: LayerConfig | None = None
    # None keeps the initialization that each builder defines for its layers.
    init: InitConfig | None = None

    def __post_init__(self):
        if not isinstance(self.layers, tuple) or any(
            not isinstance(layer, LayerConfig) for layer in self.layers
        ):
            raise ValueError("MLP layers must be a tuple of LayerConfig values")
        if not isinstance(self.embedding_mode, str) or self.embedding_mode not in EMBEDDING_MODES:
            raise ValueError(f"Unknown embedding mode: {self.embedding_mode!r}")
        if self.visual_projection is not None and not isinstance(
            self.visual_projection, LayerConfig
        ):
            raise ValueError("visual_projection must be a LayerConfig or None")
        _validate_compute_dtype(self.compute_dtype)
        _validate_init(self.init)


@dataclass(frozen=True)
class ResidualConfig:
    kind: Literal["simba", "simbav2", "flashsac"]
    blocks: tuple[int, ...] = (256, 256)
    activation: str = "relu"
    embedding_mode: str = "normal"
    # As in MLPConfig.
    compute_dtype: str = "float32"
    init: InitConfig | None = None

    def __post_init__(self):
        if self.kind not in ("simba", "simbav2", "flashsac"):
            raise ValueError(f"Unknown residual network type: {self.kind!r}")
        if (
            not isinstance(self.blocks, tuple)
            or not self.blocks
            or any(type(width) is not int or width < 1 for width in self.blocks)
        ):
            raise ValueError("Residual blocks must contain at least one positive integer width")
        if not isinstance(self.activation, str) or self.activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {self.activation!r}; use {sorted(ACTIVATIONS)}")
        if not isinstance(self.embedding_mode, str) or self.embedding_mode not in EMBEDDING_MODES:
            raise ValueError(f"Unknown embedding mode: {self.embedding_mode!r}")
        _validate_compute_dtype(self.compute_dtype)
        _validate_init(self.init)
        if self.init is not None and self.kind != "simba":
            raise ValueError(
                f"{self.kind!r} does not support init: it normalizes its kernels to unit norm, "
                "which removes their initial scales"
            )


ModelConfig = MLPConfig | ResidualConfig
DEFAULT_MLP = MLPConfig()


def parse_init_config(value: object) -> InitConfig | None:
    """The name of a preset, or an object with a kernel and changes to the preset of that kernel."""
    if value is None:
        return None
    options = {"kernel": value} if isinstance(value, str) else value
    if not isinstance(options, dict) or "kernel" not in options:
        raise ValueError("Model init must be the name of a preset or an object with a 'kernel'")
    names = [field.name for field in fields(InitConfig)]
    unknown = [key for key in options if key not in names]
    if unknown:
        raise ValueError(f"Unknown init keys: {unknown}; use {names}")
    kernel = options["kernel"]
    if not isinstance(kernel, str) or kernel not in INIT_PRESETS:
        raise ValueError(f"Unknown init kernel: {kernel!r}; use {INIT_KERNELS}")
    return replace(INIT_PRESETS[kernel], **options)


def _parse_visual_projection(value: object, activation: object) -> LayerConfig:
    if type(value) is int and isinstance(activation, str):
        return LayerConfig(value, activation)
    if isinstance(value, dict) and set(value) == {"units", "activation"}:
        return LayerConfig(value["units"], value["activation"])
    raise ValueError(
        "visual_projection requires an object with units and activation, "
        "or an integer width with a single MLP activation name"
    )


def parse_model_config(value: object) -> ModelConfig:
    if not isinstance(value, dict) or "type" not in value:
        raise ValueError("Model JSON must be an object with a 'type' field")
    options: dict[str, object] = {"activation": "relu", "embedding_mode": "normal"}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("Model JSON keys must be strings")
        options[key] = item
    embedding_mode = options["embedding_mode"]
    if not isinstance(embedding_mode, str):
        raise TypeError("Model embedding_mode must be a string")
    init = parse_init_config(options.pop("init", None))
    if options["type"] == "mlp":
        if (
            set(options) - {"type", "layers", "activation", "embedding_mode", "visual_projection"}
            or "layers" not in options
        ):
            raise ValueError(
                "MLP JSON requires 'layers' and accepts "
                "type/layers/activation/embedding_mode/visual_projection/init"
            )
        sizes = options["layers"]
        if not isinstance(sizes, list):
            raise ValueError("MLP layers must be a JSON array of positive integers")
        activation = options["activation"]
        projection = (
            _parse_visual_projection(options["visual_projection"], activation)
            if "visual_projection" in options
            else None
        )
        if isinstance(activation, str):
            if activation not in ACTIVATIONS:
                raise ValueError(f"Unknown activation: {activation!r}")
            activation = [activation] * len(sizes)
        if not isinstance(activation, list) or len(activation) != len(sizes):
            raise ValueError("MLP activation must be a name or one name per hidden layer")
        layers = []
        for size, name in zip(sizes, activation, strict=True):
            if type(size) is not int or not isinstance(name, str):
                raise ValueError("Each MLP layer requires integer units and an activation name")
            layers.append(LayerConfig(size, name))
        return MLPConfig(
            tuple(layers),
            embedding_mode=embedding_mode,
            visual_projection=projection,
            init=init,
        )
    kinds: dict[str, Literal["simba", "simbav2", "flashsac"]] = {
        "simba": "simba",
        "simbav2": "simbav2",
        "flashsac": "flashsac",
    }
    kind = options["type"]
    if not isinstance(kind, str) or kind not in kinds:
        raise ValueError(f"Unknown model type: {kind!r}")
    if set(options) - {"type", "blocks", "activation", "embedding_mode"} or "blocks" not in options:
        raise ValueError(
            "Residual JSON requires 'blocks' and accepts "
            "type/blocks/activation/embedding_mode/init"
        )
    blocks, activation = options["blocks"], options["activation"]
    if not isinstance(blocks, list) or not isinstance(activation, str):
        raise TypeError("Residual blocks must be a JSON array and activation must be a name")
    widths = []
    for width in blocks:
        if type(width) is not int:
            raise TypeError("Residual block widths must be integers")
        widths.append(width)
    return ResidualConfig(
        kinds[kind], tuple(widths), activation, embedding_mode=embedding_mode, init=init
    )


def load_model_config(path: str | Path) -> ModelConfig:
    try:
        return parse_model_config(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid model config {path}: {exc}") from exc


def model_config_dict(config: ModelConfig) -> dict:
    # Without an init, the description is that of the files written before the field existed.
    init = {} if config.init is None else {"init": asdict(config.init)}
    if isinstance(config, MLPConfig):
        names = [layer.activation for layer in config.layers]
        result = {
            "type": "mlp",
            "layers": [layer.units for layer in config.layers],
            "activation": names[0] if names and len(set(names)) == 1 else names,
            "embedding_mode": config.embedding_mode,
        }
        if config.visual_projection is not None:
            result["visual_projection"] = asdict(config.visual_projection)
        return result | init
    return {
        "type": config.kind,
        "blocks": list(config.blocks),
        "activation": config.activation,
        "embedding_mode": config.embedding_mode,
        **init,
    }


def resolve_model_config(
    value: object,
    default: ModelConfig,
    *,
    allowed_types: tuple[str, ...] | None = None,
    allowed_embeddings: tuple[str, ...] = EMBEDDING_MODES,
    allow_visual_projection: bool = True,
    allow_init: bool = True,
) -> ModelConfig:
    if value is None:
        config = default
    elif isinstance(value, (str, Path)):
        config = load_model_config(value)
    elif isinstance(value, (MLPConfig, ResidualConfig)):
        config = value
    else:
        config = parse_model_config(value)
    if allowed_types is None:
        allowed_types = ("mlp" if isinstance(default, MLPConfig) else default.kind,)
    actual = "mlp" if isinstance(config, MLPConfig) else config.kind
    if actual not in allowed_types:
        raise ValueError(f"This builder supports model types {allowed_types}, received {actual!r}")
    if config.embedding_mode not in allowed_embeddings:
        raise ValueError(
            f"This builder supports embedding modes {allowed_embeddings}, "
            f"received {config.embedding_mode!r}"
        )
    if not allow_visual_projection and isinstance(config, MLPConfig) and config.visual_projection:
        raise ValueError("This builder does not support visual_projection")
    if not allow_init and config.init is not None:
        raise ValueError("This builder does not support init")
    return config
