"""Device-resident replay on Flashbax trajectory storage that keeps every observation once."""

from math import prod
from typing import Any, NamedTuple

import flashbax
import jax
import jax.numpy as jnp
import numpy as np
from flashbax.buffers import prioritised_trajectory_buffer, sum_tree, trajectory_buffer

from jaxbl.core.replay_protocol import LocalReplayNeed, SelfPredictionReplayNeed
from jaxbl.core.timeseries import SeriesSpec, extract_obs_pair, extract_windows

# Host transitions wait in host memory for one insertion, at most this many vector steps and
# this many bytes. The learner's update chunks have no influence on either.
MAX_STAGED_STEPS = 64
MAX_STAGED_BYTES = 64 * 2**20
# Rows per count of the uniform sampler.
BLOCK = 256


class _State(NamedTuple):
    """Row ``worker * times + step % times`` of the buffer is also its leaf in the sum tree."""

    buf: Any  # Flashbax state
    live: jax.Array  # the one record of the rows that can start a sample, padded to whole blocks
    block_counts: jax.Array  # live rows per block
    terminal: Any  # ring of the observations after episode ends, with the row and step of each
    term_write: jax.Array
    steps: jax.Array  # added per worker
    last_nxtobs: Any  # of the newest step, to notice when the next one does not continue it
    last_open: jax.Array  # whether the newest step was stored and ended no episode
    frame_contract_broken: jax.Array  # sticky until clear, read with the replay size


def _set_priorities(tree, indexes, priorities):
    """Set leaves of the sum tree and rewrite their ancestors as exact sums of their children.

    Indexes from the capacity on are padding.

    Flashbax propagates priority *deltas* up the sum tree in float32, so internal sums drift
    from their leaves. A root above the true total lets sampling land on empty
    (zero-priority) slots, whose importance weight is infinite. Recomputing every touched
    path instead keeps all internal nodes equal to the sum of their children. It also runs
    without a loop: a GPU synchronizes with the host at every iteration of one.
    """
    valid = indexes < tree.capacity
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

    Rows of a Flashbax trajectory buffer hold one observation. The next one is in the worker's
    next row or, at an episode end, in a small ring of terminal observations. Sampling computes
    n-step returns. The contract:

    - A step continues the worker's episode if its ``obs`` is the last step's ``nxtobs``. Any other
      step, a new training session's or one that ``store_mask`` excludes, cuts the episode as a
      truncation would. At most every other step of a worker is excluded: the reset-only one.
    - Flashbax rounds up to ``ceil(buffer_size / worker_size)`` complete positions per worker,
      with a minimum of ``2 + 2 * (F - 1)`` for stacks of F frames (F = 1 without compression).
      The extra history allows a reset-only row between real steps. Overwriting that history
      can retire up to F - 1 of the oldest starts per worker. The incomplete tail is additional.
    - As in every Flashbax trajectory buffer, only complete windows are sampled: the first after
      ``(prediction_depth or n_step) + 1`` steps per worker.
    - The terminal ring has ``max(256, buffer_size // 64)`` slots, or more for many workers. When
      very short episodes fill it, the starts that need the oldest of them leave the replay.

    Compression applies to images whose channel count is a multiple of ``n_frames``.
    Stacks must shift by one frame, oldest first, and repeat the first frame on reset.
    A life loss can end a return without resetting the frame stream.
    The main and terminal rings keep only the newest frame. A worker's full tip is retained
    to distinguish a continued stack from a reset, even across insertion blocks.
    Invalid stacks are reported at the next host size query, including the first sampling
    readiness check. Later draws do not synchronize to recheck the flag.

    ``add`` only copies host transitions into a staging block. Reading ``state`` first inserts the
    staged steps in their order, so a reader always sees every transition added before it. Device
    transitions are inserted at once and never staged.
    """

    def __init__(self, need: LocalReplayNeed):
        if need.buffer_size < 1 or need.worker_size < 1 or need.n_step < 1:
            raise ValueError("buffer_size, worker_size and n_step must be positive")
        if not isinstance(need.observation_space, dict) or not need.observation_space:
            raise ValueError("observation_space must be a non-empty dict")
        if not 0 <= need.gamma <= 1:
            raise ValueError("gamma must be between zero and one")
        priority = need.priority
        if priority is not None and not (0 <= priority.alpha <= 1 and priority.eps >= 0):
            raise ValueError("priority alpha must be in [0, 1] and eps must be nonnegative")
        self.device = jax.devices("gpu")[0] if need.device is None else need.device
        self.max_size, self.worker_size = need.buffer_size, need.worker_size
        self.observation_space = need.observation_space
        if need.compress_observations and not 1 <= need.n_frames <= 255:
            raise ValueError("n_frames must be between 1 and 255")
        self.n_frames = need.n_frames if need.compress_observations else 1
        self._channels = {
            key: shape[-1] // self.n_frames
            for key, shape in self.observation_space.items()
            if self.n_frames > 1 and len(shape) >= 3 and shape[-1] % self.n_frames == 0
        }
        if self.n_frames > 1 and not self._channels:
            raise ValueError("compress_observations needs an image stack of n_frames frames")
        self.gamma, self.priority, self.seed = need.gamma, priority, need.seed
        self.prediction_depth = (
            need.prediction_depth if isinstance(need, SelfPredictionReplayNeed) else None
        )
        self.n_step = need.n_step
        self.depth = self.prediction_depth or self.n_step
        self.window = self.depth + 1
        # The newest ``depth`` steps are incomplete. Keep two complete starts and room for
        # their history even if a reset-only row separates each pair of stored steps.
        self._past = 2 * (self.n_frames - 1)
        self._times = max(2 + self._past, -(-self.max_size // self.worker_size)) + self.depth
        # A no-op after life loss can leave a terminal frame in a later stack. Keep
        # these frames at least until all dependent starts have become complete.
        self._terminal_slots = max(
            256, self.max_size // 64, (self.window + 2 + self._past) * self.worker_size
        )
        layout = dict(
            add_batch_size=self.worker_size,
            max_length_time_axis=self._times,
            min_length_time_axis=self.window,
            sample_batch_size=1,
            sample_sequence_length=self.window,
            period=1,
        )
        if priority is None:
            self.buffer = flashbax.make_trajectory_buffer(**layout)
        else:
            self.buffer = flashbax.make_prioritised_trajectory_buffer(
                **layout, priority_exponent=priority.alpha, device=self.device.platform
            )

        def spec(shape, dtype=jnp.float32):
            return jax.ShapeDtypeStruct((self.worker_size, *shape), dtype)

        observations = {
            key: spec(shape, jnp.uint8 if len(shape) >= 3 else jnp.float32)
            for key, shape in need.observation_space.items()
        }
        action = need.action_shape_or_n
        batch = {
            "obses": observations,
            "actions": spec((action,) if isinstance(action, int) else action),
            "rewards": spec(()),
            "nxtobses": observations,
            "terminateds": spec((), bool),
        }
        self._input_specs = (batch, spec((), bool), spec((), bool))
        # Masks of an add that omits them: nothing truncated, every worker active. Device
        # transitions take the device pair, so that a device rollout uploads nothing.
        self._host_masks = np.zeros(self.worker_size, bool), np.ones(self.worker_size, bool)
        self._device_masks = jax.device_put(self._host_masks, self.device)
        step_bytes = sum(
            prod(leaf.shape) * leaf.dtype.itemsize for leaf in jax.tree.leaves(self._input_specs)
        )
        # An insertion must keep the last step's row, which it may end, and write no slot twice.
        steps = min(
            max(MAX_STAGED_BYTES // step_bytes, 1),
            MAX_STAGED_STEPS,
            self._times - 1,
            self._terminal_slots // self.worker_size - 1,
        )
        # Powers of two add up to any number of staged steps, without padding.
        self._insert_sizes = [2**power for power in reversed(range(steps.bit_length()))]
        self._staging_steps = self._insert_sizes[0]
        self._insert_ready = False
        self._add_compiled = jax.jit(self._add, donate_argnums=0)
        self._sample_compiled = jax.jit(self._sample, static_argnums=(2, 3))
        self._sample_series_compiled = jax.jit(
            self._sample_series,
            static_argnames=("batch_size", "beta", "sequence_length", "uniform"),
        )
        self._update_compiled = jax.jit(self._update_priorities, donate_argnums=0)
        self.clear()

    @property
    def state(self):
        """Replay state with every added transition."""
        self.flush()
        return self._state

    @state.setter
    def state(self, state):
        self._state = state

    def _newest(self, observations):
        return {
            key: value[..., -self._channels[key] :] if key in self._channels else value
            for key, value in observations.items()
        }

    def _init(self):
        step, flags, _ = jax.tree.map(
            lambda spec: jnp.zeros(spec.shape, spec.dtype), self._input_specs
        )
        last_nxtobs = step.pop("nxtobses")
        row, flag = jax.tree.map(lambda value: value[0], (step, flags))
        index = jnp.zeros((), jnp.int32)
        if self._channels:
            row["obses"] = self._newest(row["obses"])
            row["stack_depth"] = jnp.zeros((), jnp.uint8)
            row["frame_count"] = jnp.zeros((), jnp.uint8)
        blocks = -(-self.worker_size * self._times // BLOCK)
        return _State(
            buf=self.buffer.init({**row, "ends": flag, "term_slot": index, "valid": flag}),
            live=jnp.zeros(blocks * BLOCK, bool),
            block_counts=jnp.zeros(blocks, jnp.int32),
            terminal=jax.tree.map(
                lambda value: jnp.broadcast_to(value, (self._terminal_slots, *value.shape)),
                {"obses": row["obses"], "row": index, "step": index - 1},
            ),
            term_write=index,
            steps=index,
            last_nxtobs=last_nxtobs,
            last_open=flags,
            frame_contract_broken=jnp.zeros((), bool),
        )

    def clear(self):
        self._staged_steps, self._staging = 0, None
        self._pending = ()  # part of the replay protocol, but no return is unfinished in here
        with jax.default_device(self.device):
            # Flashbax starts some scalars weakly typed, but every compiled call returns strong
            # types: without the cast, the programs compiled for the first state compile again.
            state = jax.tree.map(lambda value: value.astype(value.dtype), jax.jit(self._init)())
            key = jax.random.PRNGKey(self.seed)
        # Compiled calls return arrays committed to the device. Starting committed keeps the
        # first add and sample from changing the signature of every later call.
        self._state, self._key = jax.device_put((state, key), self.device)
        self._sample_ready = False

    def __len__(self):
        """Transitions that can be sampled. A host query: add/sample never wait for the device."""
        state = self.state
        if not self._channels:
            return int(jax.device_get(state.block_counts).sum())
        counts, broken = jax.device_get((state.block_counts, state.frame_contract_broken))
        if broken:
            self._sample_ready = False
            raise ValueError(
                "frame stack neither continues the previous step nor repeats its reset frame"
            )
        return int(counts.sum())

    def add(self, obs_t, action, reward, nxtobs_t, terminated, truncated=False, store_mask=None):
        inputs = self._inputs(obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask)
        if any(isinstance(value, jax.Array) for value in jax.tree.leaves(inputs)):
            inputs = jax.device_put(inputs, self.device)
            self.state, self._pending = self._add_compiled(self.state, self._pending, *inputs)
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
            # Later pulses may need any length, so all of them are compiled at the first one.
            sharding = self._state.steps.sharding
            for size in self._insert_sizes:
                steps = jax.tree.map(
                    lambda spec: jax.ShapeDtypeStruct(
                        (size, *spec.shape), spec.dtype, sharding=sharding
                    ),
                    self._input_specs,
                )
                self._add_compiled.lower(self._state, self._pending, *steps).compile()
            self._insert_ready = True
        start = 0
        for size in self._insert_sizes:
            if staged & size:
                steps = jax.tree.map(lambda value: value[start : start + size], block)
                self._state, self._pending = self._add_compiled(
                    self._state, self._pending, *jax.device_put(steps, self.device)
                )
                start += size

    def prepare_add(self, obs_t, action, reward, nxtobs_t, terminated, truncated):
        """Inputs of ``_add`` on the replay's device; those that already are there do not move."""
        inputs = self._inputs(obs_t, action, reward, nxtobs_t, terminated, truncated, None)
        return jax.device_put(inputs, self.device)

    def _inputs(self, obs_t, action, reward, nxtobs_t, terminated, truncated, store_mask):
        if not obs_t.keys() == nxtobs_t.keys() == self._input_specs[0]["obses"].keys():
            raise ValueError("Observation keys must match observation_space")
        batch = {
            "obses": dict(obs_t),
            "actions": action,
            "rewards": reward,
            "nxtobses": dict(nxtobs_t),
            "terminateds": terminated,
        }
        values = jax.tree.leaves((batch, truncated, store_mask))
        on_device = any(isinstance(value, jax.Array) for value in values)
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
        """Insert a vector step, or a block of them (time first) as if added one by one."""
        batch, truncated, active = jax.tree.map(
            lambda value, spec: jnp.asarray(value, spec.dtype).reshape((-1, *spec.shape)),
            (batch, truncated, active),
            self._input_specs,
        )
        count, slots = len(active), self._terminal_slots
        reported = active & (batch["terminateds"] | truncated)
        # From here on, the last step of the previous insertion comes first: this one may end it.
        nxtobs = jax.tree.map(
            lambda last, new: jnp.concatenate((last[None], new)),
            state.last_nxtobs,
            batch.pop("nxtobses"),
        )
        still_open = jnp.concatenate((state.last_open[None], active & ~reported))
        if self._channels:
            # A masked step contributes no frames. Keep the most recent real tip, including
            # after a life loss when the next stack can still continue the same game.
            latest = jax.lax.cummax(jnp.where(active, jnp.arange(1, count + 1)[:, None], 0))
            latest = jnp.pad(latest, ((1, 0), (0, 0)))
            nxtobs = {
                key: value[latest, jnp.arange(self.worker_size)] if key in self._channels else value
                for key, value in nxtobs.items()
            }
        same = jax.tree.map(
            lambda obs, last: jnp.all((obs == last[:-1]).reshape(*active.shape, -1), axis=-1),
            batch["obses"],
            nxtobs,
        )
        continued = jnp.all(jnp.stack([active, *jax.tree.leaves(same)]), axis=0)
        # Each step ends the one before it if it does not continue it, and then maybe itself. Slots
        # follow this order of arrival, so that they do not depend on how steps form blocks.
        arrivals = jnp.stack((still_open[:-1] & ~continued, reported), axis=1)
        ranks = jnp.cumsum(arrivals, dtype=jnp.int32).reshape(arrivals.shape) - 1
        # Rows that end no episode point past the terminal ring, which drops what they write.
        arrivals = jnp.where(arrivals, (state.term_write + ranks) % slots, slots)
        term_slot = jnp.minimum(
            jnp.pad(arrivals[:, 0], ((0, 1), (0, 0)), constant_values=slots),
            jnp.pad(arrivals[:, 1], ((1, 0), (0, 0)), constant_values=slots),
        )
        ends = term_slot < slots

        rows = {**batch, "ends": ends[1:], "term_slot": term_slot[1:], "valid": active}
        broken = state.frame_contract_broken
        if self._channels:
            metadata, violation = self._frame_metadata(
                state, active, batch["obses"], nxtobs, same, latest
            )
            broken = broken | violation
            rows.update(metadata)
            rows["obses"] = self._newest(rows["obses"])
        buf = trajectory_buffer.add(
            state.buf, jax.tree.map(lambda value: value.swapaxes(0, 1), rows)
        )
        experience, last = dict(buf.experience), (state.steps - 1) % self._times
        experience["ends"] = experience["ends"].at[:, last].max(ends[0])
        experience["term_slot"] = experience["term_slot"].at[:, last].min(term_slot[0])

        step = jnp.broadcast_to(state.steps - 1 + jnp.arange(count + 1)[:, None], ends.shape)
        row = jnp.arange(self.worker_size) * self._times + step % self._times
        lost = {
            key: state.terminal[key].at[term_slot].get(mode="fill", fill_value=-1)
            for key in ("row", "step")
        }
        terminal = jax.tree.map(
            lambda ring, value: ring.at[term_slot].set(value, mode="drop"),
            state.terminal,
            {"obses": self._newest(nxtobs), "row": row, "step": step},
        )
        state = state._replace(
            buf=buf.replace(experience=experience),
            terminal=terminal,
            term_write=(state.term_write + jnp.sum(ends, dtype=jnp.int32)) % slots,
            steps=state.steps + count,
            # Not a plain copy of the input: CUDA graphs fail to copy from arrays that torch and
            # JAX allocate in turns. Stacks retain their last active tip across episode ends.
            last_nxtobs={
                key: jnp.where(
                    jnp.expand_dims(
                        latest[-1] > 0 if key in self._channels else still_open[-1],
                        range(1, value.ndim - 1),
                    ),
                    value[-1],
                    state.last_nxtobs[key] if key in self._channels else 0,
                )
                for key, value in nxtobs.items()
            },
            last_open=still_open[-1],
            frame_contract_broken=broken,
        )
        return self._update_live(state, count, lost), pending

    def _frame_metadata(self, state, active, observations, nxtobs, same, latest):
        """Count frames independently of return boundaries, including through masked resets.

        A step contributes its newest frame. A life reset that took an unseen no-op
        contributes two: the preceding terminal frame, then the new one. Like ferrb,
        use only the stacked keys to decide whether a stream continues or restarts.
        """
        previous = (state.steps - 1) % self._times
        depth = state.buf.experience["stack_depth"][:, previous].astype(jnp.int32)

        def follows(before, after):
            """All stacked keys must agree on the same one-frame shift."""
            matches = []
            for key, channels in self._channels.items():
                overlap = before[key][..., channels:] == after[key][..., :-channels]
                matches.append(jnp.all(overlap, axis=tuple(range(2, overlap.ndim))))
            return jnp.all(jnp.stack(matches), axis=0)

        first = (depth == 0) & (latest[:-1] == 0)
        continued = ~first & jnp.all(jnp.stack([same[key] for key in self._channels]), axis=0)
        restart = active & ~continued & follows(observations, observations)
        tips = {key: nxtobs[key][:-1] for key in self._channels}
        successors = {key: nxtobs[key][1:] for key in self._channels}
        skipped = active & ~first & ~continued & ~restart & follows(tips, observations)
        valid = (continued | restart | skipped) & follows(observations, successors)
        violation = jnp.any(active & ~valid)
        count = active.astype(jnp.int32) + skipped
        # Subtract the cumulative count just before the latest reset. Widen before
        # addition so a stream longer than 255 frames never wraps to depth zero.
        end = jnp.cumsum(count, axis=0)
        start = jax.lax.cummax(jnp.where(restart, end - 1, -depth))
        metadata = {
            "stack_depth": jnp.minimum(end - start, self.n_frames).astype(jnp.uint8),
            "frame_count": count.astype(jnp.uint8),
        }
        return metadata, violation

    def _lost_history(self, state, lost):
        """Retire stacks reaching back to an overwritten main or terminal frame."""
        stored = state.buf.experience
        oldest = jnp.maximum(state.steps - self._times, 0)
        distance = jnp.arange(self._past)

        def dependents(workers, step):
            times = (step[..., None] + distance) % self._times
            counts = stored["frame_count"][workers[..., None], times]
            end = jnp.cumsum(counts, axis=-1, dtype=jnp.int32)
            # If the first active step skipped a frame, that frame belongs to the
            # preceding step. Its terminal slot is no longer safe to read.
            first_skipped = (counts == 2) & (end == 2)
            skipped = jax.lax.cummax(first_skipped.astype(jnp.int32), axis=end.ndim - 1)
            missing = stored["stack_depth"][workers[..., None], times] > end - skipped
            return workers[..., None] * self._times + times, missing, skipped

        workers = jnp.arange(self.worker_size)
        rows, missing, _ = dependents(workers, oldest)
        stale = jnp.where(missing, rows, state.live.size)
        rows, missing, skipped = dependents(lost["row"] // self._times, lost["step"] + 1)
        stored_end = (lost["step"] >= oldest)[..., None]
        written = lost["step"][..., None] + 1 + distance < state.steps
        retired = jnp.where(stored_end & written & (skipped > 0) & missing, rows, state.live.size)
        return jnp.concatenate((stale.ravel(), retired.ravel()))

    def _update_live(self, state, count, lost):
        """Follow ``count`` new steps and the ``lost`` terminal observations in what is live."""
        fresh, overwritten = prioritised_trajectory_buffer._calculate_new_item_indices(
            state.steps - count, count, 1, self._times, self.window, self.worker_size
        )
        # The starts whose window reaches a lost end. Ends are lost in order, so those before
        # an earlier end of the same worker are gone already.
        step = lost["step"][..., None] - jnp.arange(self.depth)
        row = lost["row"][..., None] // self._times * self._times + step % self._times
        stored = step >= jnp.maximum(state.steps - self._times, 0)
        orphaned = jnp.where(stored, row, state.live.size).reshape(-1)
        if self._channels:
            orphaned = jnp.concatenate((orphaned, self._lost_history(state, lost)))
        # Flashbax's own padding can lie inside of ours.
        capacity = self.worker_size * self._times
        fresh = jnp.where(fresh < capacity, fresh, state.live.size)
        overwritten = jnp.where(overwritten < capacity, overwritten, state.live.size)

        # An overwritten row can be fresh again, and a fresh one orphaned.
        valid = state.buf.experience["valid"].reshape(-1)
        live = state.live.at[overwritten].set(False, mode="drop")
        live = live.at[fresh].set(valid.at[fresh].get(mode="fill", fill_value=False), mode="drop")
        live = live.at[orphaned].set(False, mode="drop")

        blocks, counts = live.reshape(-1, BLOCK), state.block_counts
        rows = jnp.concatenate((overwritten, fresh, orphaned))
        if rows.size < len(blocks):
            touched = rows // BLOCK
            sums = jnp.sum(blocks.at[touched].get(mode="fill", fill_value=False), axis=1)
            counts = counts.at[touched].set(sums, mode="drop")
        else:
            counts = jnp.sum(blocks, axis=1)

        buf = state.buf
        if self.priority is not None:
            # Only fresh ones of these rows are live now. Repeated rows repeat their priority.
            tree = buf.sum_tree_state
            started = live.at[rows].get(mode="fill", fill_value=False)
            tree = _set_priorities(tree, rows, tree.max_recorded_priority * started)
            buf = buf.replace(running_index=state.steps, sum_tree_state=tree)
        return state._replace(buf=buf, live=live, block_counts=counts)

    def sample(self, batch_size: int, beta=0.4):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.require_sampleable(beta)
        self._key, batch = self._sample_compiled(self.state, self._key, batch_size, beta)
        return batch

    def series_spec(
        self, *, sequence_length: int | None = None
    ) -> dict[str, tuple[int, int | None]]:
        spec = {}
        for key in self.observation_space:
            window = self.n_frames if key in self._channels else 1
            shift = 1 if self.n_step == 1 else window
            spec[key] = (window, shift if sequence_length is None else None)
        return spec

    def sample_series(
        self,
        batch_size: int,
        beta: float = 0.4,
        *,
        sequence_length: int | None = None,
        uniform: bool = False,
    ) -> dict[str, Any]:
        """Sample endpoints or a sequence within the replay's complete window."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.require_sampleable(beta)
        self._key, batch = self._sample_series_compiled(
            self.state,
            self._key,
            batch_size,
            beta,
            sequence_length=sequence_length,
            uniform=uniform,
        )
        return batch

    def require_sampleable(self, beta):
        """Raise for an invalid ``beta`` or an empty replay, before any compiled sampling.

        The replay never empties again (see ``_times``), so its size is downloaded only once.
        """
        if self.priority is not None and not 0 <= beta <= 1:
            raise ValueError("beta must be in [0, 1]")
        if not self._sample_ready and len(self) == 0:
            raise ValueError("Cannot sample from empty replay")
        self._sample_ready = True

    def peek(self, batch_size: int, beta=0.4):
        """The batch that the next ``sample`` of this size draws, without drawing it."""
        return self._sample_compiled(self.state, self._key, batch_size, beta)[1]

    def _sample(self, state, key, batch_size, beta):
        length = self.prediction_depth
        if self._channels:
            key, batch = self._sample_series(state, key, batch_size, beta, sequence_length=length)
            spec = SeriesSpec.from_mapping(self.series_spec(sequence_length=length))
            observations = batch.pop("obs_series")
            if length is None:
                batch["obses"], batch["nxtobses"] = extract_obs_pair(observations, spec)
            else:
                batch["obses"] = extract_windows(
                    observations, spec, range(length + 1), filled=batch["filled"]
                )
            return key, batch
        key, rows, info = self._draw_rows(state, key, batch_size, beta)
        return key, {**self._read(state, rows, length), **info}

    def _sample_series(self, state, key, batch_size, beta, *, sequence_length=None, uniform=False):
        key, rows, info = self._draw_rows(state, key, batch_size, beta, uniform)
        return key, {**self._read(state, rows, sequence_length, series=True), **info}

    def _draw_rows(self, state, key, batch_size, beta, uniform=False):
        key, sample_key = jax.random.split(key)
        if self.priority is None or uniform:
            return key, self._uniform_rows(state, sample_key, batch_size), {}
        tree = state.buf.sum_tree_state
        rows = _stratified_indexes(tree, sample_key, batch_size)
        priorities = sum_tree.get_batch(tree, rows)
        if self.priority.eps == 0:
            # All priorities can become zero, which prefers no row.
            empty = tree.nodes[0] <= 0
            rows = jnp.where(empty, self._uniform_rows(state, sample_key, batch_size), rows)
            priorities = jnp.where(empty, 1, priorities)
        weights = (jnp.min(priorities) / priorities) ** beta
        return key, rows, {"weights": weights, "indexes": rows}

    def _uniform_rows(self, state, key, batch_size):
        """Uniform live rows: the block that holds each random rank, then the row within it.

        Neither step loops: a GPU would synchronize with the host at every iteration.
        """
        ends = jnp.cumsum(state.block_counts)
        ranks = jax.random.randint(key, (batch_size,), 0, ends[-1])
        blocks = jnp.searchsorted(ends, ranks, side="right", method="scan_unrolled")
        ranks = ranks - (ends - state.block_counts)[blocks]
        live = jnp.cumsum(state.live.reshape(-1, BLOCK)[blocks], axis=1)
        return blocks * BLOCK + jnp.argmax(live > ranks[:, None], axis=1)

    def _read(self, state, rows, sequence_length, *, series=False):
        """Read the same returns and episode boundaries for both observation formats."""
        # Self-prediction may retain a longer window than the transition return needs.
        depth = self.n_step if sequence_length is None else sequence_length
        if sequence_length is None and depth > self.depth:
            raise ValueError(
                f"n_step={depth} exceeds prediction_depth={self.depth}; "
                "request an explicit sequence_length"
            )
        if not 1 <= depth <= self.depth:
            raise ValueError(f"sequence_length must be between 1 and {self.depth}")
        stored = dict(state.buf.experience)
        # N-step returns need only the first observation and the last one of a window.
        if sequence_length is None or self._channels:
            obses = stored.pop("obses")
        if self._channels:
            stored.pop("frame_count")
            stored.pop("stack_depth")
        windows = prioritised_trajectory_buffer._get_sample_trajectories(
            rows, self._times, 1, depth + 1, state.buf.replace(experience=stored)
        )
        samples, positions = jnp.arange(len(rows)), jnp.arange(depth + 1)
        ends = windows["ends"][:, :depth]
        ended = jnp.any(ends, axis=1)
        steps = jnp.where(ended, jnp.argmax(ends, axis=1) + 1, depth)
        last = steps - 1
        filled = positions < steps[:, None]
        slots = windows["term_slot"][samples, last]

        def select(mask, value, other):
            return jnp.where(jnp.expand_dims(mask, range(mask.ndim, value.ndim)), value, other)

        if self._channels:
            observations = self._read_series(state, rows, sequence_length, steps, ended, slots)
        elif sequence_length is not None:
            observations = jax.tree.map(
                lambda obs, ring: select(ended[:, None] & ~filled, ring[slots, None], obs),
                windows["obses"],
                state.terminal["obses"],
            )

        if sequence_length is not None:
            # The final state is already in the window unless the episode ended. In that
            # case repeat the terminal observation from the end through the padded tail.
            repeated = samples[:, None], jnp.minimum(positions[:-1], last[:, None])
            observation_key = "obs_series" if series else "obses"
            return {
                observation_key: observations,
                **{key: windows[key][repeated] for key in ("actions", "rewards", "terminateds")},
                "filled": filled[:, :-1],
            }

        def observe(indexes):
            return jax.tree.map(
                lambda obs: obs[indexes // self._times, indexes % self._times], obses
            )

        following = rows // self._times * self._times + (rows + steps) % self._times
        returns = jnp.sum(
            jnp.where(filled, windows["rewards"] * self.gamma**positions, 0), axis=1
        )
        batch = {
            "actions": windows["actions"][:, 0],
            "rewards": returns[:, None],
            "terminateds": windows["terminateds"][samples, last].astype(jnp.float32)[:, None],
        }
        if self._channels:
            batch["obs_series"] = observations
        elif series:
            # One (batch, 2) gather per key. Only a successor can be a terminal observation.
            pairs = observe(jnp.stack((rows, following), axis=1))
            terminal = jnp.stack((jnp.zeros_like(ended), ended), axis=1)
            batch["obs_series"] = jax.tree.map(
                lambda obs, ring: select(terminal, ring[slots, None], obs),
                pairs,
                state.terminal["obses"],
            )
        else:
            batch["obses"] = observe(rows)
            batch["nxtobses"] = jax.tree.map(
                lambda obs, ring: select(ended, ring[slots], obs),
                observe(following),
                state.terminal["obses"],
            )
        return batch

    def _stack_sources(self, stored, workers, start):
        """Time columns of one stack per sample, with terminal columns complemented.

        Work backwards in frame age, ignoring masked steps. Only metadata is read for
        this search. All image keys share the same resulting gather.
        """
        times = (start - jnp.arange(self._past + 1)) % self._times
        counts = stored["frame_count"][workers, times].astype(jnp.int32)
        age = jnp.cumsum(counts, axis=1) - counts
        rows = jnp.arange(len(start))[:, None]
        frames = self.n_frames
        sources = jnp.zeros((len(start), frames), jnp.int32)
        sources = sources.at[rows, jnp.where(counts > 0, age, frames)].set(times, mode="drop")
        # The preceding real step is either adjacent or across a reset-only row.
        previous = (times - 1) % self._times
        previous = jnp.where(
            stored["valid"][workers, previous], previous, (times - 2) % self._times
        )
        sources = sources.at[rows, jnp.where(counts == 2, age + 1, frames)].set(
            ~previous, mode="drop"
        )
        depth = stored["stack_depth"][workers, start].astype(jnp.int32)
        return sources[rows, jnp.minimum(jnp.arange(frames - 1, -1, -1), depth - 1)]

    def _read_series(self, state, rows, sequence_length, steps, ended, slots):
        """Gather one compact timeline per key, including the true terminal frame.

        Within a return all frames after the initial stack are consecutive. Even when
        cut short, a multi-step successor occupies a separate full window.
        """
        stored = state.buf.experience
        workers = rows[:, None] // self._times
        start = rows[:, None] % self._times
        history = self._stack_sources(stored, workers, start)
        steps = steps[:, None]
        if sequence_length is not None:
            positions = jnp.arange(1, sequence_length + 1)
            tail = start + positions
            terminal = ended[:, None] & (positions >= steps)
        else:
            tail = start + steps
            terminal = ended[:, None]
            if self.n_step > 1:
                # The last real stack loses its oldest frame and gains the successor.
                last = (start + steps - 1) % self._times
                prefix = self._stack_sources(stored, workers, last)[:, 1:]
                history = jnp.concatenate((history, prefix), axis=1)

        observations = {}
        for key, ring in stored["obses"].items():
            first = history if key in self._channels else start
            source = jnp.concatenate((first, tail), axis=1)
            skipped = source < 0
            times = jnp.where(skipped, ~source, source) % self._times
            replace = jnp.pad(terminal, ((0, 0), (first.shape[1], 0)))
            boundary = jnp.where(skipped, stored["term_slot"][workers, times], slots[:, None])
            mask = (replace | skipped).reshape(*times.shape, *(1,) * (ring.ndim - 2))
            observations[key] = jnp.where(
                mask, state.terminal["obses"][key][boundary], ring[workers, times]
            )
        return observations

    def update_priorities(self, indexes, priorities):
        if self.priority is None:
            raise ValueError("Priority updates require prioritized replay")
        if prod(np.shape(indexes)) != prod(np.shape(priorities)) or not prod(np.shape(indexes)):
            raise ValueError("Priority indexes and values must have matching non-empty shapes")
        indexes, priorities = jax.device_put((indexes, priorities), self.device)
        self.state = self._update_compiled(self.state, indexes, priorities)

    def _update_priorities(self, state, indexes, priorities):
        assert self.priority is not None
        tree, rows = state.buf.sum_tree_state, indexes.reshape(-1).astype(jnp.int32)
        priorities = jnp.abs(priorities.reshape(-1).astype(jnp.float32)) + self.priority.eps
        # Zero stays zero, also with an exponent of zero.
        priorities = jnp.where(priorities == 0, 0, priorities**self.priority.alpha)
        # Newer steps may have replaced or excluded the rows since they were sampled.
        live = (rows >= 0) & state.live.at[rows].get(mode="fill", fill_value=False)
        rows = jnp.where(live, rows, tree.capacity)
        tree = _set_priorities(tree, rows, priorities)
        return state._replace(buf=state.buf.replace(sum_tree_state=tree))
