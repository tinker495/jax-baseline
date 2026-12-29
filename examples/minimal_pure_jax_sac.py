"""Standalone pure-JAX example running ``jaxbl.SAC`` with zero external ML/env libraries.

Demonstrates how ``jaxbl``'s pure algorithm core composes with minimal user-owned
adapters (a 2D point-mass environment, raw-JAX MLPs, and a NumPy ring buffer) using
only ``jaxbl``'s core dependencies (``jax``, ``optax``, ``numpy``).
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jaxbl import SAC, LocalReplayNeed, PreparedEnvSpec, make_env_info


class PointReachEnv:
    """Minimal continuous 2D point-reaching environment satisfying ``jaxbl.SingleEnv``."""

    def __init__(self, seed: int = 0):
        self.observation_space = {"unified_obs": [2]}
        self.action_space = None
        self._rng = np.random.default_rng(seed)
        self._pos = np.zeros(2, dtype=np.float32)
        self._step = 0

    def reset(self, *, seed: int | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._pos = self._rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        self._step = 0
        return {"unified_obs": self._pos.copy()}, {}

    def step(self, action):
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        self._pos = np.clip(self._pos + 0.1 * act, -2.0, 2.0)
        self._step += 1
        dist = float(np.linalg.norm(self._pos))
        reward = -dist
        terminated = dist < 0.05
        truncated = self._step >= 50
        return {"unified_obs": self._pos.copy()}, reward, terminated, truncated, {}

    def close(self):
        return None


class PointEnvAdapter:
    def prepare_envs(self, *, num_workers: int = 1, seed: int | None = None) -> PreparedEnvSpec:
        if num_workers != 1:
            raise ValueError("PointEnvAdapter only supports num_workers=1")
        env = PointReachEnv(seed=0 if seed is None else seed)
        eval_env = PointReachEnv(seed=10_000 if seed is None else seed + 10_000)
        info = make_env_info(
            observation_space={"unified_obs": [2]},
            action_size=[2],
            action_type="continuous",
            env_id="PointReach-v0",
            env_type="custom",
            seed=seed,
        )
        return PreparedEnvSpec(env=env, eval_env=eval_env, env_info=info)


class SimpleNumpyReplay:
    """Minimal uniform replay satisfying ``jaxbl.ReplayBuffer``."""

    def __init__(self, need: LocalReplayNeed):
        self._cap = need.buffer_size
        self._obs_dim = need.observation_space["unified_obs"][0]
        self._act_dim = need.action_shape_or_n[0]
        self._obs_series = np.zeros((self._cap, 2, self._obs_dim), dtype=np.float32)
        self._act = np.zeros((self._cap, self._act_dim), dtype=np.float32)
        self._rew = np.zeros((self._cap, 1), dtype=np.float32)
        self._done = np.zeros((self._cap, 1), dtype=np.float32)
        self._rng = np.random.default_rng(need.seed)
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def series_spec(self, *, sequence_length=None):
        if sequence_length is not None:
            raise ValueError("SimpleNumpyReplay stores single-step transitions only")
        return {"unified_obs": (1, 1)}

    def add(
        self,
        obs_t,
        action,
        reward,
        nxtobs_t,
        terminated,
        truncated=False,
        store_mask=None,
    ):
        del truncated, store_mask
        self._obs_series[self._ptr, 0] = np.asarray(obs_t["unified_obs"], dtype=np.float32)
        self._obs_series[self._ptr, 1] = np.asarray(nxtobs_t["unified_obs"], dtype=np.float32)
        self._act[self._ptr] = np.asarray(action, dtype=np.float32)
        self._rew[self._ptr, 0] = float(reward)
        self._done[self._ptr, 0] = float(bool(terminated))
        self._ptr = (self._ptr + 1) % self._cap
        self._size = min(self._size + 1, self._cap)

    def sample_series(self, batch_size: int, *, sequence_length=None, beta: float = 0.4):
        del beta
        if sequence_length is not None:
            raise ValueError("SimpleNumpyReplay stores single-step transitions only")
        idx = self._rng.integers(0, self._size, size=batch_size)
        return {
            "obs_series": {"unified_obs": self._obs_series[idx]},
            "actions": self._act[idx],
            "rewards": self._rew[idx],
            "terminateds": self._done[idx],
        }


def _init_mlp(key: jax.Array, dims: list[int]):
    params = []
    for fan_in, fan_out in itertools.pairwise(dims):
        key, sub = jax.random.split(key)
        w = jax.random.normal(sub, (fan_in, fan_out)) * jnp.sqrt(2.0 / fan_in)
        b = jnp.zeros((fan_out,), dtype=jnp.float32)
        params.append((w, b))
    return params


def _apply_mlp(params, x):
    for w, b in params[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def make_raw_jax_sac_model(observation_space, action_size, policy_kwargs):
    del policy_kwargs
    obs_dim = observation_space["unified_obs"][0]
    act_dim = action_size[0]

    def build(key: jax.Array, print_model: bool = False):
        del print_model
        k_actor, k_q1, k_q2 = jax.random.split(key, 3)
        actor_params = _init_mlp(k_actor, [obs_dim, 64, 64, act_dim * 2])
        critic_params = (
            _init_mlp(k_q1, [obs_dim + act_dim, 64, 64, 1]),
            _init_mlp(k_q2, [obs_dim + act_dim, 64, 64, 1]),
        )

        def actor(params, _rng, obses):
            out = _apply_mlp(params, obses["unified_obs"])
            mu, log_std = jnp.split(out, 2, axis=-1)
            return mu, jnp.clip(log_std, -5.0, 2.0)

        def critic(params, _policy_params, _rng, obses, actions):
            x = jnp.concatenate([obses["unified_obs"], actions], axis=-1)
            q1 = _apply_mlp(params[0], x)
            q2 = _apply_mlp(params[1], x)
            return [q1, q2]

        return actor, critic, actor_params, critic_params

    return build


def main() -> None:
    agent = SAC(
        env_builder=PointEnvAdapter(),
        model_builder_maker=make_raw_jax_sac_model,
        replay_factory=SimpleNumpyReplay,
        optimizer_factory=optax.adam,
        buffer_size=2_000,
        batch_size=32,
        learning_starts=64,
        train_freq=1,
        gradient_steps=1,
        eval_eps=4,
        log_interval=100,
        seed=0,
    )
    agent.learn(total_timesteps=250, eval_num=2)
    print("Pure-JAX jaxbl.SAC run completed cleanly.")


if __name__ == "__main__":
    main()
