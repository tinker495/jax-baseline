"""Behavior policies of APE-X: every worker explores to its own degree.

They satisfy :data:`jaxbl.core.sebulba.Policy` and act randomly until they get parameters.
One compiled call acts for all workers. It is the single-worker policy mapped over them, so
each worker draws from its own PRNG key, parameter noise and quantile samples included.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from jaxbl.core.env_protocols import Observation, batch_observation


def worker_epsilons(initial_eps, decay, worker_num):
    if worker_num == 1:
        return [initial_eps]
    return [initial_eps ** (1 + decay * idx / (worker_num - 1)) for idx in range(worker_num)]


class EpsilonGreedy:
    """Discrete actions, random with the worker's own probability.

    ``greedy_action(params, obses, key)`` returns one action index per row. Without
    ``epsilons``, parameter noise is the only exploration.
    """

    def __init__(
        self,
        greedy_action: Callable[..., jax.Array],
        action_num: int,
        worker_num: int,
        epsilons: Sequence[float] | None,
        key: jax.Array,
        seed: int,
    ):
        def act(params, obs, key, epsilon):
            key, net_key, explore_key, random_key = jax.random.split(key, 4)
            action = jnp.reshape(greedy_action(params, batch_observation(obs), net_key), (1,))
            if epsilon is not None:
                explore = jax.random.uniform(explore_key) < epsilon
                random_action = jax.random.randint(random_key, (1,), 0, action_num)
                action = jnp.where(explore, random_action, action)
            return action, key

        self._act = jax.jit(jax.vmap(act, in_axes=(None, 0, 0, 0)))
        self._keys = jax.random.split(key, worker_num)
        self._epsilons = (
            None if epsilons is None else jax.device_put(np.asarray(epsilons, np.float32))
        )
        self._shape = (worker_num, 1)
        self._action_num = action_num
        self._rng = np.random.default_rng(seed)

    def __call__(self, params, obs: Observation, episode_starts: np.ndarray):
        if params is None:
            return self._rng.integers(self._action_num, size=self._shape), None
        # Env boundary: one explicit upload of the observations, one download of the actions.
        actions, self._keys = self._act(params, jax.device_put(obs), self._keys, self._epsilons)
        return jax.device_get(actions), None


class ActionNoise:
    """Continuous actions in [-1, 1] with noise scaled by the worker's own epsilon.

    ``policy(params, obses)`` returns one action per row, and ``noise_step(noise, key, start)``
    the noise of a worker's next action. ``start`` marks the first one of an episode.
    """

    def __init__(
        self,
        policy: Callable[..., jax.Array],
        noise_step: Callable[..., jax.Array],
        action_size: int,
        epsilons: Sequence[float],
        key: jax.Array,
        seed: int,
    ):
        def act(params, obs, start, key, noise, epsilon):
            key, noise_key = jax.random.split(key)
            noise = noise_step(noise, noise_key, start)
            action = policy(params, batch_observation(obs))[0]
            return jnp.clip(action + epsilon * noise, -1.0, 1.0), key, noise

        self._act = jax.jit(jax.vmap(act, in_axes=(None, 0, 0, 0, 0, 0)))
        self._keys = jax.random.split(key, len(epsilons))
        self._shape = (len(epsilons), action_size)
        self._noise, self._epsilons = jax.device_put(
            (np.zeros(self._shape, np.float32), np.asarray(epsilons, np.float32))
        )
        # Pending until a policy action consumes them: random actions carry no noise.
        self._starts = np.zeros(len(epsilons), dtype=bool)
        self._rng = np.random.default_rng(seed)

    def __call__(self, params, obs: Observation, episode_starts: np.ndarray):
        starts = self._starts | episode_starts
        if params is None:
            self._starts = starts
            return self._rng.uniform(-1.0, 1.0, size=self._shape).astype(np.float32), None
        self._starts = np.zeros_like(starts)
        # Env boundary: one explicit upload of the observations, one download of the actions.
        obs, starts = jax.device_put((obs, starts))
        actions, self._keys, self._noise = self._act(
            params, obs, starts, self._keys, self._noise, self._epsilons
        )
        return jax.device_get(actions), None
