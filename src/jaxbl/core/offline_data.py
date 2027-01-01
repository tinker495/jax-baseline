"""Episode-contiguous NumPy transition shards for offline/online replay."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import prod
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


@dataclass(frozen=True)
class OfflineDataset:
    obses: dict[str, np.ndarray]
    nxtobses: dict[str, np.ndarray]
    actions: np.ndarray
    rewards: np.ndarray
    terminateds: np.ndarray
    truncateds: np.ndarray

    def __len__(self) -> int:
        return len(self.rewards)

    def split_episodes(self) -> list[slice]:
        """Slices include the transition that ends the episode."""
        ends = (np.flatnonzero(self.terminateds | self.truncateds) + 1).tolist()
        return [slice(start, stop) for start, stop in pairwise([0, *ends])]

    def discounted_returns(self, gamma: float) -> np.ndarray:
        """Forward return trace for reward scaling, including each final reward."""
        returns = np.empty_like(self.rewards)
        for episode in self.split_episodes():
            running = 0.0
            for i in range(episode.start, episode.stop):
                running = gamma * running + float(self.rewards[i])
                returns[i] = running
        return returns


def offline_shards(path: str | Path) -> list[Path]:
    """Resolve the same set of input files for sweep preflight and loading."""
    source = Path(path)
    if source.is_file() and source.suffix == ".npz":
        return [source]
    if source.is_dir() and path:
        files = sorted(file for file in source.glob("*.npz") if file.is_file())
        if files:
            return files
    raise ValueError(f"Expected an .npz file or directory containing .npz shards, got {path!r}")


def _read_shard(
    arrays: Mapping[str, np.ndarray],
    observation_space: Mapping[str, Sequence[int]],
    action_shape: tuple[int, ...],
) -> OfflineDataset:
    def read(*names: str) -> np.ndarray:
        for name in names:
            if name in arrays:
                value = arrays[name]
                if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
                    raise ValueError(f"{name} must contain only finite real values")
                return value
        raise ValueError(f"Missing field {' or '.join(names)}")

    def floats(value: np.ndarray, name: str) -> np.ndarray:
        with np.errstate(over="ignore"):
            result = np.ascontiguousarray(value, dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError(f"{name} overflows float32")
        return result

    rewards = read("rewards", "reward")
    if rewards.ndim != 1:
        raise ValueError(f"rewards must have shape (N,), got {rewards.shape}")
    size = len(rewards)
    if not size:
        raise ValueError("Empty offline transition shard")

    def flags(*names: str) -> np.ndarray:
        value = read(*names)
        if value.shape != (size,) or not ((value == 0) | (value == 1)).all():
            raise ValueError(f"{names[0]} must be boolean with shape ({size},)")
        return value.astype(bool)

    truncated = (
        flags("truncated", "truncateds")
        if "truncated" in arrays or "truncateds" in arrays
        else np.zeros(size, bool)
    )
    terminated = flags("terminated", "terminateds", "dones")
    if "terminated" not in arrays and "terminateds" not in arrays:
        # Legacy dones includes time limits, which must still bootstrap.
        terminated &= ~truncated
    if not terminated[-1]:
        truncated[-1] = True

    actions = read("actions", "action")
    if actions.shape[:1] != (size,) or prod(actions.shape[1:]) != prod(action_shape):
        raise ValueError(f"Expected actions of shape {(size, *action_shape)}, got {actions.shape}")
    # Both replay implementations store discrete action columns as float32 too.
    actions = floats(actions, "actions").reshape(size, *action_shape)

    def observations(prefix: str) -> dict[str, np.ndarray]:
        result = {}
        for key, shape in observation_space.items():
            names = [f"{prefix}obs__{key}", f"{prefix}{key}"]
            if len(observation_space) == 1:
                names.append(f"{prefix}obs")
            if key in ("actor_obs", "critic_obs"):
                names.append(prefix + key.removesuffix("_obs"))
            value = read(*names)
            if value.shape != (size, *shape):
                raise ValueError(
                    f"Expected {prefix}{key} shape {(size, *shape)}, got {value.shape}"
                )
            if len(shape) >= 3:
                if (
                    value.min() < 0
                    or value.max() > 255
                    or (value.dtype.kind == "f" and not np.equal(value, np.floor(value)).all())
                ):
                    raise ValueError(f"{prefix}{key} image values must fit uint8")
                result[key] = np.ascontiguousarray(value, dtype=np.uint8)
            else:
                result[key] = floats(value, prefix + key)
        return result

    return OfflineDataset(
        observations(""),
        observations("next_"),
        actions,
        floats(rewards, "rewards"),
        terminated,
        truncated,
    )


def load_offline_dataset(
    path: str | Path,
    observation_space: Mapping[str, Sequence[int]],
    action_shape_or_n: int | Sequence[int],
) -> OfflineDataset:
    """Load sorted shards without allowing returns to cross file boundaries."""
    if not observation_space:
        raise ValueError("observation_space must be nonempty")
    action_shape = (
        (action_shape_or_n,) if isinstance(action_shape_or_n, int) else tuple(action_shape_or_n)
    )
    shards = []
    for file in offline_shards(path):
        try:
            with np.load(file, allow_pickle=False) as arrays:
                shards.append(_read_shard(arrays, observation_space, action_shape))
        except (ValueError, TypeError, OSError, EOFError, BadZipFile) as exc:
            raise ValueError(f"Invalid offline shard {file}: {exc}") from exc
    if len(shards) == 1:
        return shards[0]
    return OfflineDataset(
        {k: np.concatenate([s.obses[k] for s in shards]) for k in observation_space},
        {k: np.concatenate([s.nxtobses[k] for s in shards]) for k in observation_space},
        np.concatenate([s.actions for s in shards]),
        np.concatenate([s.rewards for s in shards]),
        np.concatenate([s.terminateds for s in shards]),
        np.concatenate([s.truncateds for s in shards]),
    )
