# JSON Network Configuration

[English](README.md) | [한국어](../../../docs/ko/models.md)

In a YAML config, `actor_model` and `critic_model` each name a JSON file. The Q-Net family uses `model`.

```yaml
base:
  actor_model: ../models/mlp_512x3_relu.json
  critic_model: ../models/mlp_256x2_relu.json
```

## MLP

`layers` lists the hidden layer widths in order. `[512, 512, 512]` means three hidden layers of 512 units. The environment and the algorithm determine the input size and the output heads. A string in `activation` applies to every hidden layer; an array applies to the layers in order and must have the same length as `layers`.

```json
{
  "type": "mlp",
  "layers": [512, 256, 128],
  "activation": ["relu", "silu", "tanh"],
  "embedding_mode": "normal"
}
```

`layers: []` omits the hidden layers. Without a model file, the CLI uses its default network. The supported activation functions are `relu`, `tanh`, `elu`, `gelu`, `silu`, `sigmoid`, `leaky_relu`, and `identity`. Widths must be positive integers, and unknown keys or activation functions are errors.

The TD7 MLP needs at least one hidden layer. The width of its first layer also sets the width of that role's SALE encoder and input projection. In TD7 with SIMBAv2, `blocks` applies equally to each residual block section of the encoder and the network.

## Residual Networks

For the residual networks of SIMBA, SIMBAv2, and FlashSAC, the `blocks` array lists the output width of each block in order. `[512, 512]` means two blocks with an output width of 512. With Flax, DDPG, TD3, SAC, TQC, CrossQ, and TD7 choose between MLP, SIMBA, and SIMBAv2 through `type` in the JSON, and the actor and critic can use different architectures. XQC and the Haiku builders use MLPs.

```json
{
  "type": "simba",
  "blocks": [512, 256],
  "activation": "relu",
  "embedding_mode": "normal"
}
```

`type` can be `simba`, `simbav2`, or `flashsac`. `flashsac` is the block of the FlashSAC algorithm. `blocks` must be a non-empty array of positive integers. The first value also sets the input embedding width, and the last value is the width passed to the output heads. Where the width changes, as in `[512, 256]` above, a projection is applied. A separate `width` field, an integer `blocks`, and an empty array are not allowed.

Normalizing observations with a running mean and standard deviation is independent of the network architecture. In `dpg` and `pg`, enable it with `--obs_rms_norm` on the command line or `obs_rms_norm: true` in the YAML; it is off by default. FlashSAC does not support external observation RMS normalization.

## Image Embeddings

`embedding_mode` in each model JSON selects the encoder for image observations. The default is `normal`. Flax supports `normal` and `resnet`, and Haiku supports `normal`. FlashSAC accepts only vector observations and the `normal` setting. The image encoder is not applied to vector observations.

```json
{
  "type": "mlp",
  "layers": [512, 256],
  "activation": "relu",
  "embedding_mode": "resnet"
}
```

The setting in `actor_model` applies to `actor_` images and shared `unified_` images. The setting in `critic_model` applies to `critic_` images, which only the critic sees. The actor produces the embedding of shared images, and the critic uses the same embedding.

Which losses train the encoder of shared images depends on the family. In `pg` and `impala`, the critic loss trains it together with the actor loss, weighted by `--val_coef` (default 0.25). In `dpg`, the critic loss does not train it.

### Optional post-CNN projection

Flax MLPs can apply `visual_projection` to each flattened image before concatenating it with other observations. Each image has its own dense layer and activation. The same ownership rules as `embedding_mode` apply. Only `actor_model` controls the projection of `unified_` images. Vectors bypass the projection.

For Atari PPO, set both `actor_model` and `critic_model` to [mlp_visual_512_relu.json](mlp_visual_512_relu.json). With a single shared image, both linear heads read the same 512 features.

```json
{
  "type": "mlp",
  "layers": [],
  "visual_projection": { "units": 512, "activation": "relu" }
}
```

An integer `visual_projection` uses the model's single `activation` name (default `relu`). Use the object form above when `activation` is an array. Omit `visual_projection` to keep the original architecture and checkpoint layout.

Haiku and the spatial encoders in SPR and BBF reject this option. XQC also rejects it because its unit-norm update skips dense layers inside the image encoder.

## Initialization

Without `init`, every builder keeps its own initial weights: mostly uniform kernels with random biases. `init` in a model JSON replaces them by the role of each layer. It is resolved once, when the parameters are created, and does not change their shapes or the compiled training step.

```json
{
  "type": "mlp",
  "layers": [512],
  "init": "orthogonal"
}
```

With a projection after the CNN, this is the network of CleanRL for Atari PPO. Use it for both `actor_model` and `critic_model`:

```json
{
  "type": "mlp",
  "layers": [],
  "visual_projection": { "units": 512, "activation": "relu" },
  "init": "orthogonal"
}
```

A preset is the name of a kernel initializer with the scales of a reference implementation. Both presets set the biases to zero.

| Preset         | `conv_scale` | `hidden_scale` | `policy_scale` | `value_scale` | Reference                    |
| -------------- | ------------ | -------------- | -------------- | ------------- | ---------------------------- |
| `orthogonal`   | √2           | √2             | 0.01           | 1             | CleanRL PPO                  |
| `lecun_normal` | 1            | 1              | 1              | 1             | Flax defaults, as in SBX TQC |

To change a preset, write an object. `kernel` is required, and the other keys default to the values of its preset. Scales multiply the kernel and must be positive.

```json
{
  "type": "mlp",
  "layers": [256, 256],
  "init": {
    "kernel": "orthogonal",
    "bias": "zeros",
    "hidden_scale": 1.0,
    "value_scale": 0.5
  }
}
```

- `conv_scale`: every convolution. As with `embedding_mode`, the encoder of shared `unified_` images, with its `visual_projection`, takes the `init` of `actor_model`.
- `hidden_scale`: every dense layer that is not a head, including `visual_projection`, the encoders of TD7, the embeddings of IQN and FQF, and the projections of SPR and BBF.
- `policy_scale`: the action logits, or the mean and the standard deviation of a policy, and the head of FQF that proposes the quantile fractions.
- `value_scale`: the values, quantiles, or category logits of a critic or Q-network, including both streams of a dueling network. In TQC and QRDQN it replaces the default bound, which shrinks with the number of quantiles.
- `bias`: `zeros`, or `default` for the biases that the builder uses without `init`. The standard deviation head of SAC, TQC, and CrossQ keeps its bias of 10 in both cases, because that bias sets the initial exploration.

A model ignores the scales of roles that it does not have, so an actor and a critic can share a file. The noise of noisy layers and all normalization layers keep their initial values.

`init` works with Flax for `mlp` and `simba`. It is an error for SIMBAv2, FlashSAC, and XQC, which normalize their kernels to unit norm so that a scale would have no effect, and for the Haiku builders.

## Paths, Input, and Output

`exp` resolves every relative model path against **the directory that contains the YAML file**. The same rule applies to overrides such as `--set actor_model=...`. When you run `pg`, `dpg`, `qnet`, `impala`, `apex_dpg`, or `apex_qnet` directly, paths are resolved against the current directory.

To validate the model JSON and print the expanded definitions and the commands:

```bash
uv run python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_go1.yaml --dry-run
```

To export the normalized JSON to files, name an output directory. The following command does not train. It writes files such as `runs/models/001-actor_model.json`, and the printed commands refer to the exported files.

```bash
uv run python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_go1.yaml --dry-run --export-models runs/models
```

You can edit the exported files and use them as model input again. The output directory of `--export-models` is resolved against the current directory. Without `--dry-run`, the command also trains with the exported models.

To replace a model for one run:

```bash
uv run python -m experiments.cli.exp experiments/configs/mjlab/pg_mjlab_go1.yaml --dry-run --set actor_model=../models/mlp_256x2_relu.json
```
