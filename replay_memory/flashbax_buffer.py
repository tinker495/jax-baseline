"""Device-resident replay with Flashbax storage, sampling and priority trees."""

from math import prod

import flashbax
import jax
import jax.numpy as jnp
import numpy as np
from flashbax.buffers import sum_tree, trajectory_buffer

from jaxbl.core.replay_protocol import LocalReplayNeed, SelfPredictionReplayNeed

# Host transitions wait in host memory for one insertion, at most this many vector steps and
# this many bytes. The learner's update chunks have no influence on either.
MAX_STAGED_STEPS = 64
MAX_STAGED_BYTES = 64 * 2**20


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
        self.n_frames = int(need.n_frames)
        if self.n_frames < 1:
            raise ValueError("n_frames must be positive")
        self.compress_observations = bool(need.compress_observations and self.n_frames > 1)
        self._compressed_keys: dict[str, int] = {}
        if self.compress_observations:
            if self.prediction_depth is None:
                raise ValueError(
                    "GPU replay supports frame-stack compression only for sequence replay"
                )
            if self.worker_size != 1:
                raise ValueError(
                    "Frame-stack compression on GPU replay requires worker_size == 1"
                )
            if self.max_size <= self.n_frames:
                raise ValueError(
                    f"buffer_size ({self.max_size}) must exceed n_frames ({self.n_frames}) "
                    "when compress_observations is enabled"
                )
            for key, shape in self.observation_space.items():
                if len(shape) >= 3:
                    if shape[-1] % self.n_frames != 0:
                        raise ValueError(
                            f"Observation {key!r} has {shape[-1]} channels, "
                            f"which is not divisible by n_frames={self.n_frames}"
                        )
                    self._compressed_keys[key] = shape[-1] // self.n_frames
            if not self._compressed_keys:
                raise ValueError(
                    "compress_observations needs an image observation of shape "
                    "(H, W, C * n_frames)"
                )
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
        if self.priority is None:
            self.buffer = flashbax.make_item_buffer(
                max_length=self.max_size,
                min_length=1,
                sample_batch_size=1,
                add_batches=True,
            )
        else:
            self.buffer = flashbax.make_prioritised_trajectory_buffer(
                add_batch_size=1,
                sample_batch_size=1,
                sample_sequence_length=1,
                period=1,
                min_length_time_axis=1,
                max_length_time_axis=self.max_size,
                priority_exponent=self.priority.alpha,
                device=self.device.platform,
            )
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
        # An n-step insertion expands every step to n rows on the device.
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

    def _stored_obs_shape(self, key: str, shape: tuple[int, ...]) -> tuple[int, ...]:
        if key in self._compressed_keys:
            return (*shape[:-1], self._compressed_keys[key])
        return tuple(shape)

    @property
    def state(self):
        """Replay state with every added transition."""
        self.flush()
        return self._state

    @state.setter
    def state(self, state):
        self._state = state

    def clear(self):
        self._staged_steps = 0
        self._staging = None
        with jax.default_device(self.device):
            stored_obses = {
                key: jnp.zeros(
                    self._stored_obs_shape(key, shape),
                    dtype=jnp.uint8 if len(shape) >= 3 else jnp.float32,
                )
                for key, shape in self.observation_space.items()
            }
            example = {
                "obses": stored_obses,
                "actions": jnp.zeros(self.action_shape, dtype=jnp.float32),
                "rewards": jnp.zeros((1,), dtype=jnp.float32),
                "nxtobses": {key: jnp.zeros_like(val) for key, val in stored_obses.items()},
                "terminateds": jnp.zeros((1,), dtype=jnp.float32),
            }
            if self.prediction_depth is not None:
                example["sequence_index"] = jnp.zeros((), dtype=jnp.int32)
                example["episode_ends"] = jnp.zeros((), dtype=bool)
                if self.compress_observations:
                    example["stack_depth"] = jnp.zeros((), dtype=jnp.int32)
                    example["pad_zero"] = jnp.zeros((), dtype=bool)
            # Flashbax starts some scalars weakly typed, but every compiled call returns strong
            # types: without the cast, the programs compiled for the first state compile again.
            self._state = jax.tree.map(
                lambda value: value.astype(value.dtype), jax.jit(self.buffer.init)(example)
            )
            if self.compress_observations:
                self._pending = (
                    {
                        key: jnp.zeros(
                            self.observation_space[key],
                            dtype=(
                                jnp.uint8
                                if len(self.observation_space[key]) >= 3
                                else jnp.float32
                            ),
                        )
                        for key in self._compressed_keys
                    },
                    jnp.zeros((), dtype=jnp.int32),
                    jnp.zeros((), dtype=bool),
                    jnp.zeros((), dtype=bool),
                )
            else:
                self._pending = (
                    jax.tree.map(
                        lambda value: jnp.zeros(
                            (self.worker_size, self.n_step, *value.shape), dtype=value.dtype
                        ),
                        {key: example[key] for key in ("obses", "actions", "rewards")},
                    ),
                    jnp.zeros(self.worker_size, dtype=jnp.int32),
                )
            self._key = jax.random.PRNGKey(self.seed)
        # Compiled calls return arrays committed to the device. Starting committed keeps the
        # first add and sample from changing the signature of every later call.
        self._state, self._pending, self._key = jax.device_put(
            (self._state, self._pending, self._key), self.device
        )
        self._sample_ready = False

    def __len__(self):
        """Explicit host query; add/sample never poll the device's write pointer."""
        state = self.state
        is_full, current_index = jax.device_get((state.is_full, state.current_index))
        return self.max_size if is_full else int(current_index)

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
        """Insert a block of vector steps (time first) as if they were added one by one."""
        if self.compress_observations:
            pending, rows = jax.lax.scan(
                self._compress_step, pending, (batch, truncated, active), unroll=8
            )
            valid = active
        elif self.n_step == 1:
            rows, valid = batch, active
            if self.prediction_depth is not None:
                rows = {
                    **batch,
                    "episode_ends": batch["terminateds"][..., 0].astype(bool) | truncated,
                }
        else:
            pending, (rows, valid) = jax.lax.scan(
                self._n_step_rows, pending, (batch, truncated, active), unroll=8
            )
        return (
            self._append(
                state,
                jax.tree.map(lambda value: value.reshape((-1, *value.shape[2:])), rows),
                valid.reshape(-1),
            ),
            pending,
        )

    def _compress_step(self, pending, step):
        """Extract single frames and track frame-stack continuity for one single-worker step."""
        batch, truncated, active = step
        prev_nxtobs, prev_depth, prev_pad_zero, has_prev = pending
        live = active[0]
        same_as_prev = jnp.asarray(True)
        zero_prefix = jnp.asarray(True)
        compressed_obses = {}
        compressed_nxtobses = {}
        next_prev_nxtobs = {}
        for key, obs in batch["obses"].items():
            nxtobs = batch["nxtobses"][key]
            if key in self._compressed_keys:
                frame_channels = self._compressed_keys[key]
                obs_single = obs[0]
                nxt_single = nxtobs[0]
                same_as_prev = same_as_prev & jnp.all(obs_single == prev_nxtobs[key])
                zero_prefix = zero_prefix & jnp.all(obs_single[..., :-frame_channels] == 0)
                compressed_obses[key] = obs[..., -frame_channels:]
                compressed_nxtobses[key] = nxtobs[..., -frame_channels:]
                next_prev_nxtobs[key] = jnp.where(live, nxt_single, prev_nxtobs[key])
            else:
                compressed_obses[key] = obs
                compressed_nxtobses[key] = nxtobs
        continues = has_prev & same_as_prev
        depth = jnp.where(
            continues,
            jnp.minimum(prev_depth + jnp.int32(1), jnp.int32(self.n_frames)),
            jnp.int32(1),
        )
        pad_zero = jnp.where(continues, prev_pad_zero, zero_prefix)
        next_pending = (
            next_prev_nxtobs,
            jnp.where(live, depth, prev_depth),
            jnp.where(live, pad_zero, prev_pad_zero),
            has_prev | live,
        )
        row = {
            **batch,
            "obses": compressed_obses,
            "nxtobses": compressed_nxtobses,
            "episode_ends": batch["terminateds"][..., 0].astype(bool) | truncated,
            "stack_depth": jnp.broadcast_to(depth, (self.worker_size,)),
            "pad_zero": jnp.broadcast_to(pad_zero, (self.worker_size,)),
        }
        return next_pending, row

    def _n_step_rows(self, pending, step):
        """Stage one vector step; return the n-step rows that it completes and their mask."""
        batch, truncated, active = step
        staged, lengths = pending
        workers = jnp.arange(self.worker_size)
        staged = jax.tree.map(
            # Out of range for idle workers, whose history must not change.
            lambda history, value: history.at[workers, jnp.where(active, lengths, self.n_step)].set(
                value, mode="drop"
            ),
            staged,
            {key: batch[key] for key in ("obses", "actions", "rewards")},
        )
        lengths = lengths + active
        boundary = (batch["terminateds"].reshape(-1).astype(bool) | truncated) & active
        positions = jnp.arange(self.n_step)
        ready = (
            active[:, None]
            & (positions < lengths[:, None])
            & (boundary[:, None] | ((lengths == self.n_step)[:, None] & (positions == 0)))
        )
        distances = positions[None, :] - positions[:, None]
        discounts = jnp.where(distances >= 0, self.gamma ** jnp.maximum(distances, 0), 0)
        # Not a matrix product: GPUs compute those at reduced precision by default, which costs
        # returns three digits.
        rewards = jnp.sum(
            discounts[..., None]
            * (staged["rewards"] * (positions < lengths[:, None])[..., None])[:, None],
            axis=2,
        )
        items = {
            **staged,
            "rewards": rewards,
            "nxtobses": jax.tree.map(
                lambda value: jnp.broadcast_to(
                    value[:, None], (self.worker_size, self.n_step, *value.shape[1:])
                ),
                batch["nxtobses"],
            ),
            "terminateds": jnp.broadcast_to(
                batch["terminateds"][:, None], (self.worker_size, self.n_step, 1)
            ),
        }
        shift = (lengths == self.n_step) & active & ~boundary
        staged = jax.tree.map(
            lambda value: jnp.where(
                shift.reshape((self.worker_size,) + (1,) * (value.ndim - 1)),
                jnp.roll(value, -1, axis=1),
                value,
            ),
            staged,
        )
        rows = jax.tree.map(lambda value: value.reshape((-1, *value.shape[2:])), items)
        return (staged, jnp.where(boundary, 0, lengths - shift)), (rows, ready.reshape(-1))

    def _append(self, state, batch, valid):
        # Flashbax's native add has a static length. Compact masked workers and
        # flushed episode tails without copying a variable item count to the CPU.
        ranks = jnp.cumsum(valid, dtype=jnp.int32) - 1
        count = jnp.sum(valid, dtype=jnp.int32)
        keep = valid & (ranks >= count - self.max_size)
        indexes = jnp.where(keep, (state.current_index + ranks) % self.max_size, self.max_size)
        if self.prediction_depth is not None:
            batch = {**batch, "sequence_index": indexes}
        experience = jax.tree.map(
            lambda storage, values: storage.at[0, indexes].set(values, mode="drop"),
            state.experience,
            batch,
        )
        if self.priority is not None:
            tree = state.sum_tree_state
            tree = _set_priorities(tree, indexes, tree.max_recorded_priority, keep)
            if self.compress_observations:
                # Retire oldest slots whose frame stacks reach back into overwritten rows.
                wrapped = state.is_full | (state.current_index + count > self.max_size)
                new_index = (state.current_index + count) % self.max_size
                distances = jnp.arange(1, self.n_frames, dtype=jnp.int32)
                stale = (new_index + distances - 1) % self.max_size
                retire = wrapped & (count > 0) & (experience["stack_depth"][0, stale] > distances)
                tree = _set_priorities(
                    tree, stale, jnp.zeros(stale.shape, dtype=tree.nodes.dtype), retire
                )
            state = state.replace(
                sum_tree_state=tree,
                running_index=state.running_index + count,
            )
        return state.replace(
            experience=experience,
            current_index=(state.current_index + count) % self.max_size,
            is_full=state.is_full | (state.current_index + count >= self.max_size),
        )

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

    def _sample(self, state, key, batch_size, beta):
        key, sample_key = jax.random.split(key)
        if self.priority is None:
            if self.compress_observations:
                valid_count = jnp.where(
                    state.is_full,
                    self.max_size - (self.n_frames - 1),
                    state.current_index,
                )
                first_valid = jnp.where(
                    state.is_full,
                    (state.current_index + self.n_frames - 1) % self.max_size,
                    jnp.int32(0),
                )
                indexes = (
                    first_valid + jax.random.randint(sample_key, (batch_size,), 0, valid_count)
                ) % self.max_size
                starts = jax.tree.map(lambda value: value[0, indexes], state.experience)
                return key, self._sample_sequence(state, starts)
            sample = trajectory_buffer.sample(state, sample_key, batch_size, 1, 1)
            batch = jax.tree.map(lambda value: value[:, 0], sample.experience)
            if self.prediction_depth is not None:
                batch = self._sample_sequence(state, batch)
            return key, batch
        # One add batch and period 1: a sum-tree leaf index is the storage time index.
        indexes = _stratified_indexes(state.sum_tree_state, sample_key, batch_size)
        batch = jax.tree.map(lambda value: value[0, indexes], state.experience)
        sampled_priorities = sum_tree.get_batch(state.sum_tree_state, indexes)
        if self.prediction_depth is not None:
            batch = self._sample_sequence(state, batch)
        return key, {
            **batch,
            "weights": (jnp.min(sampled_priorities) / sampled_priorities) ** beta,
            "indexes": indexes,
        }

    def _sample_sequence(self, state, starts):
        assert self.prediction_depth is not None
        offsets = jnp.arange(self.prediction_depth)
        start = starts["sequence_index"]
        indexes = (start[:, None] + offsets) % self.max_size
        episode_ends = state.experience["episode_ends"][0, indexes]
        available = jnp.where(
            state.is_full,
            (state.current_index - start - 1) % self.max_size + 1,
            state.current_index - start,
        )
        filled = (offsets < available[:, None]) & (
            jnp.cumsum(episode_ends, axis=1) - episode_ends == 0
        )
        # Repeat the final valid transition for padding; never expose a reset or
        # overwritten row as a future observation, including truncation bootstrap.
        indexes = (
            start[:, None] + jnp.minimum(offsets, jnp.sum(filled, axis=1)[:, None] - 1)
        ) % self.max_size
        if not self.compress_observations:
            batch = jax.tree.map(lambda value: value[0, indexes], state.experience)
            return {
                "obses": jax.tree.map(
                    lambda obs, next_obs: jnp.concatenate((obs[:, :1], next_obs), axis=1),
                    batch["obses"],
                    batch["nxtobses"],
                ),
                "actions": batch["actions"],
                "rewards": batch["rewards"][..., 0],
                "terminateds": batch["terminateds"][..., 0].astype(bool),
                "filled": filled,
            }

        ages = jnp.arange(self.n_frames - 1, -1, -1, dtype=jnp.int32)
        depth = starts["stack_depth"]
        pad_zero = starts["pad_zero"]
        back_offsets = jnp.minimum(ages[None, :], depth[:, None] - 1)
        past_indexes = (start[:, None] - back_offsets) % self.max_size
        zero_mask = pad_zero[:, None] & (ages[None, :] >= depth[:, None])
        obses = {}
        for key, storage_obs in state.experience["obses"].items():
            storage_nxt = state.experience["nxtobses"][key]
            if key in self._compressed_keys:
                initial = storage_obs[0, past_indexes]
                zero_broadcast = zero_mask.reshape((*zero_mask.shape, *((1,) * (initial.ndim - 2))))
                initial = jnp.where(zero_broadcast, jnp.zeros((), initial.dtype), initial)
                future = storage_nxt[0, indexes]
                obses[key] = jnp.concatenate((initial, future), axis=1)
            else:
                obses[key] = jnp.concatenate(
                    (storage_obs[0, start][:, None], storage_nxt[0, indexes]), axis=1
                )
        return {
            "obses": obses,
            "actions": state.experience["actions"][0, indexes],
            "rewards": state.experience["rewards"][0, indexes, 0],
            "terminateds": state.experience["terminateds"][0, indexes, 0].astype(bool),
            "filled": filled,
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
        return state.replace(
            sum_tree_state=_set_priorities(
                state.sum_tree_state,
                indexes,
                # Zero stays zero, also with an exponent of zero.
                jnp.where(priorities == 0, 0, priorities**self.priority.alpha),
                jnp.ones(indexes.shape, dtype=bool),
            )
        )
