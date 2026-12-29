"""Single-frame storage shared by the host, device and actor rollout writers.

An adapter's optional ``frame_stack`` maps normalized keys to depths (or gives a
single depth for a one-key observation). Omitted keys and depth one keep whole
states. Gymnasium declares its FrameStack depth and EnvPool its Atari stack_num.

A backend whose stacks survive some NEXT_STEP resets declares ``stack_spans_resets``
and supplies ``stack_start`` for each resulting observation. This mask, or the default
reset mask for other adapters, is stored as ``episode_starts`` by the producer.
An actor queue that skips those steps needs whole states for such a backend.
"""

from collections.abc import Mapping

import jax
import numpy as np

from jaxbl.core.timeseries import LeafView, SeriesSpec


def rollout_spec(observation_space, frame_stack=None):
    """Adapters declare RepeatFirst uint8 HWC stacks by normalized key and frame count.

    Channels alone never imply stacking: an undeclared RGB image is one entry. Each
    frame's channels must be contiguous, with the oldest frame first.
    """
    if not isinstance(frame_stack, Mapping):
        # A scalar declaration is unambiguous only for a single image.
        frame_stack = (
            dict.fromkeys(observation_space, frame_stack)
            if len(observation_space) == 1 and type(frame_stack) is int
            else {}
        )
    views = {}
    for key, shape in observation_space.items():
        depth = frame_stack.get(key, 1)
        view = LeafView(depth, 1)
        if depth > 1 and (len(shape) != 3 or shape[-1] % depth):
            raise ValueError(f"Invalid frame stack for {key}: {shape} with depth {depth}")
        views[key] = view
    return SeriesSpec.from_mapping(views)


def newest_frame(value, depth):
    if depth == 1:
        return value
    if value.dtype != np.uint8:
        raise ValueError("Frame stacks must hold uint8 observations")
    return value[..., -(value.shape[-1] // depth) :]


def frame_history(value, depth):
    """First acting stack, excluding its newest frame, as (rows, F-1, H, W, C).

    The simulator already padded this history, including after a partial rollout.
    """
    rows, height, width, channels = value.shape
    frames = value.reshape(rows, height, width, depth, channels // depth)
    return frames.transpose(0, 3, 1, 2, 4)[:, :-1]


def split_observation(obs, spec, first=False):
    frames = {k: newest_frame(v, spec[k].window) for k, v in obs.items()}
    history = {
        k: frame_history(v, spec[k].window) for k, v in obs.items() if first and spec[k].window > 1
    }
    return frames, history


def prepend_history(xp, series, history):
    return {
        k: xp.concatenate((history[k], v), axis=1) if k in history else v for k, v in series.items()
    }


# Only needed for an environment already producing device arrays outside a scan.
split_device_observation = jax.jit(split_observation, static_argnames="first")
