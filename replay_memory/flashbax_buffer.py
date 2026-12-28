"""Device-resident replay with per-worker observation rings and Flashbax priority trees."""

from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flashbax.buffers import sum_tree

from jaxbl.core.replay_protocol import LocalReplayNeed, SelfPredictionReplayNeed

# Host transitions wait in host memory for one insertion, at most this many vector steps and
# this many bytes. The learner's update chunks have no influence on either.
MAX_STAGED_STEPS = 64
MAX_STAGED_BYTES = 64 * 2**20


class _Ring(NamedTuple):
    # A worker's live rows are contiguous, ending just before write. Only the last
    # pending rows still need rewards. All cursors and lengths are per worker.
    write: jax.Array
    ready: jax.Array
    pending: jax.Array
    size: jax.Array
    actions: jax.Array
    rewards: jax.Array
    terminated: jax.Array
    ends: jax.Array
    observations: dict[str, jax.Array]
    obs_index: jax.Array
    obs_write: jax.Array
    sum_tree_state: sum_tree.SumTreeState | None


def _set_priorities(tree, indexes, priorities, valid):
    """Set leaves of the sum tree and rewrite their ancestors as exact sums of their children.

    Flashbax propagates priority *deltas* up the sum tree in float32, so internal sums drift
    from their leaves. A root above the true total lets sampling land on empty
    (zero-priority) slots, whose importance weight is infinite. Recomputing every touched
    path instead keeps all internal nodes equal to the sum of their children. It also runs
    without a loop: a GPU synchronizes with the host at every iteration of one.
    """
    first_leaf = 2**tree.tree_depth - 1
    nodes = tree.nodes.at[jnp.where(valid, indexes + first_leaf, tree.nodes.size)].set(
        priorities, mode="drop"
    )
    node = jnp.where(valid, indexes, 0) + first_leaf
    for _ in range(tree.tree_depth):
        node = (node - 1) // 2
        nodes = nodes.at[node].set(nodes[2 * node + 1] + nodes[2 * node + 2])
    return tree.replace(
        nodes=nodes,
        max_recorded_priority=jnp.maximum(
            jnp.max(jnp.where(valid, priorities, 0)), tree.max_recorded_priority
        ),
    )


def _stratified_indexes(tree, key, batch_size):
    """Flashbax's stratified sum-tree sampling (same query values), never reaching empty leaves.

    Float rounding can leave a query at or past a node's left sum when the right subtree is
    empty; descending left there keeps every sample on a positive-priority leaf.
    """
    query_keys = jax.random.split(key, batch_size)
    bounds = jnp.linspace(0.0, 1.0, batch_size + 1)
    query = jax.vmap(jax.random.uniform, in_axes=(0, None, None, 0, 0))(
        query_keys, (), jnp.float32, bounds[:-1], bounds[1:]
    )
    nodes = tree.nodes
    query = query * nodes[0]
    node = jnp.zeros(batch_size, dtype=jnp.int32)
    for _ in range(tree.tree_depth):
        left = 2 * node + 1
        left_sum = nodes[left]
        go_left = (query < left_sum) | (nodes[left + 1] <= 0)
        query = jnp.where(go_left, query, query - left_sum)
        node = jnp.where(go_left, left, left + 1)
    return node - (2**tree.tree_depth - 1)


class FlashbaxReplayBuffer:
    """Replay on a device that takes its transitions from the host or from the same device.

    Each worker supplies a sequential trajectory. Consecutive active rows share
    an observation slot, so obs[t+1] must equal nxtobs[t] unless row t is marked
    terminated or truncated. Mark any discontinuity on the row before the jump.

    Batched insertion: ``add`` only copies host transitions into a staging block. Reading
    ``state`` first inserts the staged steps in their order, so a reader always sees every
    transition added before it. Device transitions are inserted at once and never staged.
    """

    def __init__(self, need: LocalReplayNeed):
        if need.buffer_size < 1 or need.worker_size < 1 or need.n_step < 1:
            raise ValueError("buffer_size, worker_size and n_step must be positive")
        if not isinstance(need.observation_space, dict) or not need.observation_space:
            raise ValueError("observation_space must be a non-empty dict")
        if not 0 <= need.gamma <= 1:
            raise ValueError("gamma must be between zero and one")
        if need.priority is not None and (
            not 0 <= need.priority.alpha <= 1 or need.priority.eps < 0
        ):
            raise ValueError("priority alpha must be in [0, 1] and eps must be nonnegative")
        if need.device is None:
            try:
                self.device = jax.devices("gpu")[0]
            except (RuntimeError, IndexError) as error:
                raise RuntimeError("GPU replay requires an available JAX GPU device") from error
        else:
            self.device = need.device
        self.max_size = need.buffer_size
        self.worker_size = need.worker_size
        self.prediction_depth = (
            need.prediction_depth if isinstance(need, SelfPredictionReplayNeed) else None
        )
        self.n_step = need.n_step if self.prediction_depth is None else 1
        self.gamma = need.gamma
        self.priority = need.priority
        self.observation_space = need.observation_space
        self.action_shape = (
            (need.action_shape_or_n,)
            if isinstance(need.action_shape_or_n, int)
            else tuple(need.action_shape_or_n)
        )
        self.seed = need.seed
        # Masks of an add that omits them: nothing truncated, every worker active. Device
        # transitions take the device pair, so that a device rollout uploads nothing.
        self._host_masks = (
            np.zeros(self.worker_size, dtype=bool),
            np.ones(self.worker_size, dtype=bool),
        )
        self._device_masks = jax.device_put(self._host_masks, self.device)
        # Keep room for the incomplete n-step tail in addition to the requested starts.
        self._times = (self.max_size + self.worker_size - 1) // self.worker_size + self.n_step - 1
        # The terminal side table shares the observation allocation with ordinary rows.
        # Reserve one slot per 128 rows, at least enough for all ends in one
        # staging block, plus the latest successor. More ends borrow from the
        # oldest rows, so even an all-terminal workload retains half the ring.
        side = min(self._times, max(MAX_STAGED_STEPS, (self._times + 127) // 128))
        self._obs_times = self._times + side + 1
        observation_specs = {
            key: jax.ShapeDtypeStruct(
                (self.worker_size, *shape),
                jnp.uint8 if len(shape) >= 3 else jnp.float32,
            )
            for key, shape in self.observation_space.items()
        }
        self._input_specs = (
            {
                "obses": observation_specs,
                "actions": jax.ShapeDtypeStruct(
                    (self.worker_size, *self.action_shape), jnp.float32
                ),
                "rewards": jax.ShapeDtypeStruct((self.worker_size, 1), jnp.float32),
                "nxtobses": observation_specs,
                "terminateds": jax.ShapeDtypeStruct((self.worker_size, 1), jnp.float32),
            },
            jax.ShapeDtypeStruct((self.worker_size,), bool),
            jax.ShapeDtypeStruct((self.worker_size,), bool),
        )
        step_bytes = sum(
            prod(spec.shape) * np.dtype(spec.dtype).itemsize
            for spec in jax.tree.leaves(self._input_specs)
        )
        # Keep the existing host staging sizes and transfer cadence for each horizon.
        steps = min(max(MAX_STAGED_BYTES // (step_bytes * self.n_step), 1), MAX_STAGED_STEPS)
        # Insertions run programs of three lengths; a tail is padded up to one of them. Powers
        # of two make every length divide the block.
        self._staging_steps = 2 ** int(np.log2(steps))
        self._insert_sizes = sorted({1, max(self._staging_steps // 8, 1), self._staging_steps})
        self._insert_ready = False
        self._add_compiled = jax.jit(self._add, donate_argnums=(0, 1))
        self._insert_compiled = jax.jit(self._insert, donate_argnums=(0, 1))
        self._sample_compiled = jax.jit(self._sample, static_argnums=(2, 3))
        self._update_compiled = jax.jit(self._update_priorities, donate_argnums=(0,))
        self.clear()

    @property
    def state(self):
        """Replay state with every added transition."""
        self.flush()
        return self._state

    @state.setter
    def state(self, state):
        self._state = state

    def _init_state(self):
        workers = (self.worker_size,)
        rows = (self._times, self.worker_size)
        observations = {
            key: jnp.zeros((self._obs_times, *spec.shape), spec.dtype)
            for key, spec in self._input_specs[0]["obses"].items()
        }
        tree = None
        if self.priority is not None:
            tree = jax.tree.map(lambda x: x.astype(jnp.float32), sum_tree.init(prod(rows)))
        return _Ring(
            write=jnp.zeros(workers, jnp.int32),
            ready=jnp.zeros(workers, jnp.int32),
            pending=jnp.zeros(workers, jnp.int32),
            size=jnp.zeros((), jnp.int32),
            actions=jnp.zeros((*rows, *self.action_shape), jnp.float32),
            rewards=jnp.zeros(rows, jnp.float32),
            terminated=jnp.zeros(rows, bool),
            ends=jnp.zeros(rows, bool),
            observations=observations,
            obs_index=jnp.zeros(rows, jnp.int32),
            obs_write=jnp.zeros(workers, jnp.int32),
            sum_tree_state=tree,
        )

    def clear(self):
        self._staged_steps = 0
        self._staging = None
        # The fused rollout protocol passes a separate staging carry. Incomplete
        # rows now live in the ring itself and need no separate allocation.
        self._pending = ()
        with jax.default_device(self.device):
            self._state, self._key = jax.device_put(
                (jax.jit(self._init_state)(), jax.random.PRNGKey(self.seed)), self.device
            )
        self._sample_ready = False

    def __len__(self):
        """Explicit host query; add/sample never poll the device's write pointer."""
        return int(jax.device_get(self.state.size))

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
        """Append one transition per active worker.

        The worker's next active obs_t must equal this nxtobs_t unless terminated
        or truncated is set. A false store_mask entry pauses the stream without
        ending the episode.
        """
        inputs = self._inputs(obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask)
        if any(isinstance(value, jax.Array) for value in jax.tree.leaves(inputs)):
            self.state, self._pending = self._add_compiled(
                self.state, self._pending, *jax.device_put(inputs, self.device)
            )
            return
        if self._staging is None:
            self._staging = jax.tree.map(
                lambda spec: np.zeros((self._staging_steps, *spec.shape), spec.dtype),
                self._input_specs,
            )
        # Copied now: the environment may reuse its arrays for the next step.
        for block, value in zip(jax.tree.leaves(self._staging), jax.tree.leaves(inputs)):
            block[self._staged_steps] = np.reshape(value, block.shape[1:])
        self._staged_steps += 1
        if self._staged_steps == self._staging_steps:
            self.flush()

    def flush(self):
        """Insert the staged host transitions, in the order in which they were added."""
        staged, block = self._staged_steps, self._staging
        if not staged:
            return
        # The transfers may still read the block after this call, so it is never written again.
        self._staged_steps, self._staging = 0, None
        if not self._insert_ready:
            self._compile_insertions(block)
        start = 0
        while start < staged:
            size = self._insert_size(staged - start)
            self._state, self._pending = self._insert_compiled(
                self._state, self._pending, *self._put_steps(block, start, size, staged - start)
            )
            start += size

    def _insert_size(self, steps):
        """The shortest program that holds all steps, unless it would be mostly padding."""
        fitting = next((size for size in self._insert_sizes if size >= steps), None)
        if fitting is not None and fitting <= 4 * steps:
            return fitting
        return max(size for size in self._insert_sizes if size <= steps)

    def _put_steps(self, block, start, size, steps):
        """Device copy of ``size`` steps from ``start``; those past ``steps`` are padding."""
        batch, truncated, active = jax.tree.map(lambda value: value[start : start + size], block)
        active = active & (np.arange(size) < steps)[:, None]
        return jax.device_put((batch, truncated, active), self.device)

    def _compile_insertions(self, block):
        """Compile every insertion length at the first one: later pulses may need any of them."""
        for size in self._insert_sizes:
            self._insert_compiled.lower(
                self._state, self._pending, *self._put_steps(block, 0, size, 0)
            ).compile()
        self._insert_ready = True

    def prepare_add(self, obs_t, action, reward, nxtobs_t, terminated, truncated):
        """Inputs of ``_add`` on the replay's device; those that already are there do not move."""
        inputs = self._inputs(obs_t, action, reward, nxtobs_t, terminated, truncated, None)
        return jax.device_put(inputs, self.device)

    def _inputs(self, obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask):
        if (
            not isinstance(obs_t, dict)
            or not isinstance(nxtobs_t, dict)
            or obs_t.keys() != self.observation_space.keys()
            or nxtobs_t.keys() != obs_t.keys()
        ):
            raise ValueError("Observation keys must match observation_space")

        batch = {
            "obses": dict(obs_t),
            "actions": action,
            "rewards": reward,
            "nxtobses": dict(nxtobs_t),
            "terminateds": terminated,
        }
        on_device = any(
            isinstance(value, jax.Array)
            for value in jax.tree.leaves((batch, truncated, store_mask))
        )
        not_truncated, all_active = self._device_masks if on_device else self._host_masks
        # Dtype casts and reshapes are left to the staging copy or to the compiled add.
        inputs = (
            batch,
            not_truncated if truncated is False else truncated,
            all_active if store_mask is None else store_mask,
        )
        for value, spec in zip(jax.tree.leaves(inputs), jax.tree.leaves(self._input_specs)):
            if prod(np.shape(value)) != prod(spec.shape):
                raise ValueError(
                    f"Replay input shape {np.shape(value)} does not match {spec.shape}"
                )
        return inputs

    def _add(self, state, pending, batch, truncated, active):
        batch, truncated, active = jax.tree.map(
            lambda value, spec: jnp.asarray(value, spec.dtype).reshape(spec.shape),
            (batch, truncated, active),
            self._input_specs,
        )
        return self._insert(
            state, pending, *jax.tree.map(lambda value: value[None], (batch, truncated, active))
        )

    def _insert(self, state, pending, batch, truncated, active):
        """Append a time-major block, skipping inactive workers and staging padding.

        Within and across blocks, a worker's next active observation overwrites
        its previous successor slot. They must match unless the previous row
        marked a termination or truncation, which reserves a separate slot.
        """
        workers = jnp.arange(self.worker_size)
        terminated = batch["terminateds"][..., 0].astype(bool)
        ends = active & (terminated | truncated)
        ranks = jnp.cumsum(active, axis=0, dtype=jnp.int32)
        added = ranks[-1]
        write = (state.write + added) % self._times

        # An end completes every pending start through that row. Otherwise only
        # the final n-1 rows of the open episode can still be incomplete.
        last_end = jnp.max(jnp.where(ends, ranks, 0), axis=0)
        tail = jnp.minimum(
            self.n_step - 1, added + jnp.where(last_end > 0, -last_end, state.pending)
        )
        # Interleave terminal entries in the same circular allocation. Each row
        # points to its first observation; +1 is always the true successor. Only
        # ends advance by two, leaving their successor intact across the reset.
        end_counts = jnp.cumsum(ends, axis=0, dtype=jnp.int32)
        offsets = ranks - 1 + end_counts - ends
        advance = added + end_counts[-1]
        positions = (state.obs_write + offsets) % self._obs_times
        capacity = (self.max_size + self.worker_size - 1 - workers) // self.worker_size
        completed = state.pending + added - tail
        if self.max_size < self.worker_size:
            # Even a worker outside the first max_size lanes can be the only
            # active one. Prefer newly completed rows to older ones on overflow.
            ticks = jnp.arange(1, len(active) + 1)[:, None]
            last = jnp.max(jnp.where(active, ticks, 0), axis=0)
            age_order = jnp.where(completed > 0, last, jnp.where(state.ready > 0, 0, -1))
            _, lanes = jax.lax.top_k(age_order, self.max_size)
            capacity = jnp.zeros_like(state.ready).at[lanes].set(1)
        ready = jnp.minimum(capacity, state.ready + completed)
        if self._obs_times < 2 * self._times + 1:
            lost = self._evicted(state, workers, len(active), advance)
            ready = jnp.minimum(ready, state.ready + completed - lost)

        # A block can itself wrap. Give each scatter destination just one writer.
        keep = active & (ranks > added - ready - tail)
        times = jnp.where(keep, (state.write + ranks - 1) % self._times, self._times)
        starts = jnp.where(keep, positions, self._obs_times)
        successors = jnp.where(
            keep & (ends | (ranks == added)), (positions + 1) % self._obs_times, self._obs_times
        )

        def store_observations(storage, obs, nxt):
            storage = storage.at[starts, workers].set(obs, mode="drop")
            return storage.at[successors, workers].set(nxt, mode="drop")

        tree = state.sum_tree_state
        if tree is not None:
            tree = self._advance_priorities(state, write - tail, completed, ready, active.shape[0])
        return (
            _Ring(
                write=write,
                ready=ready,
                pending=tail,
                size=jnp.sum(ready, dtype=jnp.int32),
                actions=state.actions.at[times, workers].set(batch["actions"], mode="drop"),
                rewards=state.rewards.at[times, workers].set(batch["rewards"][..., 0], mode="drop"),
                terminated=state.terminated.at[times, workers].set(terminated, mode="drop"),
                ends=state.ends.at[times, workers].set(ends, mode="drop"),
                observations=jax.tree.map(
                    store_observations, state.observations, batch["obses"], batch["nxtobses"]
                ),
                obs_index=state.obs_index.at[times, workers].set(positions, mode="drop"),
                obs_write=(state.obs_write + advance) % self._obs_times,
                sum_tree_state=tree,
            ),
            pending,
        )

    def _evicted(self, state, workers, steps, advance):
        """Count starts whose observations the shared terminal table will overwrite.

        At most two slots per incoming row can expire. Inspect only this prefix,
        even for a replay with millions of rows. Reserve the final slot for the
        newest successor so that a completed start never loses its bootstrap.
        """
        length = state.ready + state.pending
        prefix = jnp.arange(min(2 * steps, self._times))[:, None]
        oldest = (state.write - length + prefix) % self._times
        ages = (state.obs_write - state.obs_index[oldest, workers]) % self._obs_times
        return jnp.sum(
            (prefix < length) & (ages + advance >= self._obs_times), axis=0, dtype=jnp.int32
        )

    def _advance_priorities(self, state, stop, completed, ready, steps):
        """Give newly complete starts max priority and remove evicted leaves."""
        tree = state.sum_tree_state
        workers = jnp.arange(self.worker_size)
        # A single end can complete n starts. Two observation writes per step
        # bound the number evicted from the shared allocation.
        offsets = jnp.arange(min(self._times, 2 * steps + self.n_step - 1))[:, None]
        oldest = state.write - state.pending - state.ready
        removed = (oldest + offsets) % self._times
        expired = (offsets < state.ready) & ((stop - 1 - removed) % self._times >= ready)
        newest = (stop - 1 - offsets) % self._times
        inserted = offsets < jnp.minimum(completed, ready)
        indexes = jnp.concatenate((removed, newest)) * self.worker_size + workers
        valid = jnp.concatenate((expired, inserted))
        priorities = jnp.concatenate(
            (
                jnp.zeros_like(removed, dtype=jnp.float32),
                jnp.full(newest.shape, tree.max_recorded_priority),
            )
        )
        return _set_priorities(tree, indexes.ravel(), priorities.ravel(), valid.ravel())

    def sample(self, batch_size: int, beta=0.4):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.require_sampleable(beta)
        self._key, batch = self._sample_compiled(self.state, self._key, batch_size, beta)
        return batch

    def require_sampleable(self, beta):
        """Raise for an invalid ``beta`` or an empty replay, before any compiled sampling.

        The replay never empties again, so the device is asked for its size only once.
        """
        if self.priority is not None and not 0 <= beta <= 1:
            raise ValueError("beta must be in [0, 1]")
        if self._sample_ready:
            return
        if len(self) == 0:
            raise ValueError("Cannot sample from empty replay")
        self._sample_ready = True

    def peek(self, batch_size: int, beta=0.4):
        """The batch that the next ``sample`` of this size draws, without drawing it."""
        return self._sample_compiled(self.state, self._key, batch_size, beta)[1]

    def _uniform_indexes(self, state, key, batch_size):
        """Draw uniformly over ready starts, including unevenly active workers."""
        _, item_key = jax.random.split(key)
        ranks = jax.random.randint(item_key, (batch_size,), 0, state.size)
        cumulative = jnp.cumsum(state.ready)
        workers = jnp.searchsorted(cumulative, ranks, side="right", method="scan_unrolled")
        available = cumulative[workers] - ranks
        starts = (state.write[workers] - state.pending[workers] - available) % self._times
        return starts, workers

    def _sample(self, state, key, batch_size, beta):
        key, sample_key = jax.random.split(key)
        extra = {}
        if self.priority is None:
            starts, workers = self._uniform_indexes(state, sample_key, batch_size)
        else:
            tree = state.sum_tree_state
            indexes = _stratified_indexes(tree, sample_key, batch_size)
            priorities = sum_tree.get_batch(tree, indexes)
            if self.priority.eps == 0:
                # No probability distribution exists if every live leaf is zero.
                # Fall back to uniform draws over complete starts with unit weights.
                times, lanes = self._uniform_indexes(state, sample_key, batch_size)
                indexes = jnp.where(tree.nodes[0] > 0, indexes, times * self.worker_size + lanes)
                priorities = jnp.where(tree.nodes[0] > 0, priorities, 1)
            extra = {"indexes": indexes, "weights": (jnp.min(priorities) / priorities) ** beta}
            starts, workers = divmod(indexes, self.worker_size)

        depth = self.prediction_depth or self.n_step
        offsets = jnp.arange(depth)
        times = (starts[:, None] + offsets) % self._times
        ends = state.ends[times, workers[:, None]]
        # The first end is included; later rows belong to another episode.
        steps = jnp.min(jnp.where(ends, offsets + 1, depth), axis=1)
        positions = state.obs_index[starts, workers]
        if self.prediction_depth is not None:
            available = (state.write[workers] - starts - 1) % self._times + 1
            steps = jnp.minimum(steps, available)
            return key, {**self._sample_sequence(state, starts, workers, positions, steps), **extra}

        rewards = state.rewards[times, workers[:, None]]
        rewards = jnp.sum(
            jnp.where(offsets < steps[:, None], rewards * self.gamma**offsets, 0), axis=1
        )
        last = (starts + steps - 1) % self._times
        terminated = state.terminated[last, workers].astype(jnp.float32)
        return key, {
            "obses": jax.tree.map(lambda x: x[positions, workers], state.observations),
            "actions": state.actions[starts, workers],
            "rewards": rewards[:, None],
            "nxtobses": jax.tree.map(
                lambda x: x[(positions + steps) % self._obs_times, workers], state.observations
            ),
            "terminateds": terminated[:, None],
            **extra,
        }

    def _sample_sequence(self, state, starts, workers, positions, steps):
        # Repeat the last transition for padding. Even on timeout the last
        # observation is the real successor, never the next episode's reset.
        offsets = jnp.arange(self.prediction_depth)
        times = (starts[:, None] + jnp.minimum(offsets, steps[:, None] - 1)) % self._times
        obs_steps = jnp.minimum(jnp.arange(self.prediction_depth + 1), steps[:, None])
        obs_indexes = (positions[:, None] + obs_steps) % self._obs_times
        workers = workers[:, None]
        return {
            "obses": jax.tree.map(lambda x: x[obs_indexes, workers], state.observations),
            "actions": state.actions[times, workers],
            "rewards": state.rewards[times, workers],
            "terminateds": state.terminated[times, workers],
            "filled": offsets < steps[:, None],
        }

    def update_priorities(self, indexes, priorities):
        if self.priority is None:
            raise ValueError("Priority updates require prioritized replay")
        if prod(np.shape(indexes)) != prod(np.shape(priorities)) or not prod(np.shape(indexes)):
            raise ValueError("Priority indexes and values must have matching non-empty shapes")
        self.state = self._update_compiled(
            self.state, *jax.device_put((indexes, priorities), self.device)
        )

    def _update_priorities(self, state, indexes, priorities):
        assert self.priority is not None
        indexes = indexes.reshape(-1).astype(jnp.int32)
        priorities = jnp.abs(priorities.reshape(-1).astype(jnp.float32)) + self.priority.eps
        # A delayed priority must not revive an evicted or incomplete start.
        times, workers = divmod(indexes, self.worker_size)
        stop = state.write[workers] - state.pending[workers]
        live = (stop - 1 - times) % self._times < state.ready[workers]
        return state._replace(
            sum_tree_state=_set_priorities(
                state.sum_tree_state,
                indexes,
                # Zero stays zero, also with an exponent of zero.
                jnp.where(priorities == 0, 0, priorities**self.priority.alpha),
                live & (indexes >= 0) & (times < self._times),
            )
        )
