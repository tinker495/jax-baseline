"""Host replays sample their series natively in ferrb v0.3.0 (#215, part of #207).

Author: ksjung (tinker495)
Why: up to ferrb v0.2.0 an adapter packed whole frame stacks into ``obs_series``, so compression saved
replay memory but no upload. ferrb v0.3.0 hands out the single frames that it stores.
What: each test names the behavior that it specifies. The expected states, returns and masks come from
a table of episodes with known frames, read by the definition of a frame stack, an n-step return and
a padded sequence. Expected sizes count frames: F in a stack, F + 1 in a one-step transition, 2F in a
longer one and F + K in a sequence of K steps, against 2F and (K + 1)F for whole stacks. Training has
no reference of its own: it must not depend on whether the replay compresses.
"""

import shlex
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import ferrb
import jax
import numpy as np
import pytest
import yaml
from test_apex_series import make_agent as make_apex_agent
from test_offpolicy_hotpath import MLP, assert_same
from test_offpolicy_hotpath import make_agent as make_dpg_agent
from test_offpolicy_series import Builder, fill_agent
from test_spr_bbf_series import make_agent as make_sequence_agent

from experiments.optimizers import make_optimizer_factory
from jaxbl.core.replay_protocol import (
    LocalReplayNeed,
    PriorityNeed,
    SelfPredictionReplayNeed,
    SeriesReplay,
)
from jaxbl.core.timeseries import SeriesSpec, extract_obs_pair, extract_windows
from jaxbl.DQN.dqn import DQN
from model_builder.flax.qnet import dqn_builder
from replay_memory.replay_factory import make_apex_replay, make_replay_buffer

ROOT = Path(__file__).parents[1]
KEY = "unified_obs"
FRAMES, GAMMA = 4, 0.9
# 123 steps, in episodes shorter and longer than every horizon in use.
LENGTHS = (7, 3, 12, 1, 9, 2, 15, 5, 4, 10, 6, 13, 8, 11, 3, 14)
WRAPPING, ROOMY = 64, 128  # capacities per worker: too few for all steps, and enough


@dataclass
class Step:
    """One transition. States are the four frame numbers of their stack, oldest first."""

    state: list[int]
    successor: list[int]
    remaining: int  # steps up to the end of the episode, this one included
    terminal: bool  # whether that end is a termination, not a timeout


def recorded_steps():
    steps, reset_frame = [], 0
    for episode, length in enumerate(LENGTHS):
        # A reset repeats its frame, and each step adds one.
        states = [
            [reset_frame + max(step - age, 0) for age in reversed(range(FRAMES))]
            for step in range(length + 1)
        ]
        for step in range(length):
            steps.append(Step(states[step], states[step + 1], length - step, episode % 2 == 0))
        reset_frame += length + 1
    return steps


STEPS = recorded_steps()


def frame_table(side, worker=0):
    shape = (len(STEPS) + len(LENGTHS), side, side)
    return np.random.default_rng(worker).integers(0, 256, shape, dtype=np.uint8)


def stack(table, numbers):
    return np.stack([table[number] for number in numbers], axis=-1)


def fill(replay, side, *, key=KEY, workers=1, actions=None):
    """Record all steps. A step's action is its number, or that modulo ``actions``."""
    tables = [frame_table(side, worker) for worker in range(workers)]
    for number, step in enumerate(STEPS):
        ended = step.remaining == 1
        replay.add(
            {key: np.stack([stack(table, step.state) for table in tables])},
            np.full((workers, 1), number if actions is None else number % actions, np.float32),
            np.full(workers, reward(number), np.float32),
            {key: np.stack([stack(table, step.successor) for table in tables])},
            np.full(workers, ended and step.terminal),
            np.full(workers, ended and not step.terminal),
        )


def reward(number):
    return (number % 5) - 1.5


def make_need(side, compress, *, n_step=1, depth=None, prioritized=True):
    options = dict(
        buffer_size=WRAPPING,
        observation_space={KEY: (side, side, FRAMES)},
        action_shape_or_n=1,
        n_step=n_step,
        gamma=GAMMA,
        priority=PriorityNeed(alpha=0.6, eps=1e-3) if prioritized else None,
        compress_observations=compress,
        seed=11,
    )
    if depth is None:
        return LocalReplayNeed(**options)
    return SelfPredictionReplayNeed(**options, prediction_depth=depth)


def assert_native(replay):
    """The series methods are those of ferrb, on a replay that nothing wraps."""
    assert isinstance(replay, ferrb.ReplayBuffer)
    assert isinstance(replay, SeriesReplay)
    for name in ("sample_series", "prefetch_series", "series_spec"):
        assert getattr(type(replay), name) is getattr(ferrb.ReplayBuffer, name)


# --- Dependency and factory --------------------------------------------------------------------


# Author: ksjung (tinker495). #215 requires ferrb v0.3.0 or later. The source tag, the lock file and the
# installed build must name one version, or a run does not use the replay that the repository pins.
def test_the_pinned_ferrb_samples_series():
    assert tuple(map(int, ferrb.__version__.split(".")[:2])) >= (0, 3)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["tool"]["uv"]["sources"]["ferrb"]["tag"] == f"v{ferrb.__version__}"
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    [locked] = [package for package in lock["package"] if package["name"] == "ferrb"]
    assert locked["version"] == ferrb.__version__


# Author: ksjung (tinker495). Every host replay is ferrb's own object, for transitions of one and
# several steps, for APE-X and for the sequences of SPR (5 steps) and BBF (10 steps).
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize(
    "make, options",
    [
        (make_replay_buffer, {"n_step": 1}),
        (make_replay_buffer, {"n_step": 3}),
        (make_replay_buffer, {"n_step": 3, "depth": 5}),
        (make_replay_buffer, {"n_step": 10, "depth": 10}),
        (make_apex_replay, {"n_step": 1}),
        (make_apex_replay, {"n_step": 3}),
    ],
)
def test_host_replays_are_not_wrapped(make, options, compress):
    replay = make(make_need(8, compress, **options))
    assert_native(replay)
    assert type(replay) is ferrb.ReplayBuffer


# --- Contents and size of a batch --------------------------------------------------------------


# Author: ksjung (tinker495). Both layouts hold the recorded transitions, also after the replay has
# overwritten its oldest rows and where an episode ends within the n steps. The oldest row left here
# is the second step of its episode. With one frame per row, the stacks of the first F - 1 rows
# reach back to the overwritten reset frame, so compression gives up these rows and no others.
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("n_step", [1, 3])
def test_transitions_match_the_recorded_episodes(n_step, compress):
    replay = make_replay_buffer(make_need(8, compress, n_step=n_step))
    fill(replay, 8)
    table = frame_table(8)
    spec = SeriesSpec.from_mapping(replay.series_spec())
    batch = replay.sample_series(256)
    states, successors = extract_obs_pair(batch["obs_series"], spec)
    numbers = batch["actions"][:, 0].astype(int)
    oldest = len(STEPS) - WRAPPING + (FRAMES - 1 if compress else 0)
    assert len(replay) == len(STEPS) - oldest
    assert numbers.min() >= oldest
    assert any(STEPS[number].remaining < n_step for number in numbers) == (n_step > 1)
    for row, number in enumerate(numbers):
        taken = min(n_step, STEPS[number].remaining)
        last = STEPS[number + taken - 1]
        np.testing.assert_array_equal(states[KEY][row], stack(table, STEPS[number].state))
        np.testing.assert_array_equal(successors[KEY][row], stack(table, last.successor))
        expected = sum(GAMMA**k * reward(number + k) for k in range(taken))
        np.testing.assert_allclose(batch["rewards"][row], [expected], rtol=1e-5, atol=1e-6)
        assert batch["terminateds"][row, 0] == (last.remaining == 1 and last.terminal)


# Author: ksjung (tinker495). Both layouts hold the recorded sequences. Only the end of an episode
# cuts one, and every position after it reads the state that the last step led to.
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("depth", [5, 10])
def test_sequences_match_the_recorded_episodes(depth, compress):
    replay = make_replay_buffer(make_need(8, compress, depth=depth))
    fill(replay, 8)
    table = frame_table(8)
    spec = SeriesSpec.from_mapping(replay.series_spec(sequence_length=depth))
    batch = replay.sample_series(128, sequence_length=depth)
    states = extract_windows(
        batch["obs_series"], spec, range(depth + 1), filled=jax.numpy.asarray(batch["filled"])
    )[KEY]
    states = np.asarray(states)
    assert 0 < batch["filled"].mean() < 1
    for row, number in enumerate(batch["actions"][:, 0, 0].astype(int)):
        taken = min(depth, STEPS[number].remaining)
        np.testing.assert_array_equal(batch["filled"][row], np.arange(depth) < taken)
        np.testing.assert_allclose(
            batch["rewards"][row, :taken], [reward(number + k) for k in range(taken)]
        )
        expected = [STEPS[number + k].state for k in range(taken)]
        expected += [STEPS[number + taken - 1].successor] * (depth + 1 - taken)
        for position, frames in enumerate(expected):
            np.testing.assert_array_equal(states[row, position], stack(table, frames))


# Author: ksjung (tinker495). The sizes that #207 and #215 promise, on batches of real Atari shape: the
# frames per row counted by hand, in stacks and as stored. The same batch drawn the legacy way
# occupies as much as uncompressed series do.
@pytest.mark.parametrize(
    "name, options, view, stored, stacked, ratio",
    [
        ("DQN", {"n_step": 1}, (4, 1), 5, 8, Fraction(5, 8)),
        ("DQN 3-step", {"n_step": 3}, (4, 4), 8, 8, Fraction(1)),
        ("SPR", {"n_step": 3, "depth": 5}, (4, None), 9, 24, Fraction(3, 8)),
        ("BBF", {"n_step": 10, "depth": 10}, (4, None), 14, 44, Fraction(7, 22)),
    ],
)
def test_compressed_batches_have_the_promised_size(name, options, view, stored, stacked, ratio):
    rows, frame_bytes, depth = 32, 84 * 84, options.get("depth")
    sizes = {}
    for compress in (True, False):
        replay = make_replay_buffer(make_need(84, compress, **options))
        fill(replay, 84)
        window, next_offset = replay.series_spec(sequence_length=depth)[KEY]
        assert (window, next_offset) == (view if compress else (1, None if depth else 1))
        series = replay.sample_series(rows, sequence_length=depth)["obs_series"][KEY]
        assert series.dtype == np.uint8
        sizes[compress] = series.nbytes
        legacy = replay.sample_sequences(rows, depth) if depth else replay.sample(rows)
        legacy_bytes = sum(legacy[k][KEY].nbytes for k in ("obses", "nxtobses") if k in legacy)
        assert legacy_bytes == rows * stacked * frame_bytes
    assert sizes == {True: rows * stored * frame_bytes, False: rows * stacked * frame_bytes}
    assert Fraction(sizes[True], sizes[False]) == ratio


# --- Training ----------------------------------------------------------------------------------


def make_dqn(n_step, compress):
    return DQN(
        Builder((36, 36, FRAMES)),
        dqn_builder.model_builder_maker,
        policy_kwargs={"model": MLP},
        batch_size=8,
        buffer_size=ROOMY,
        gradient_steps=2,
        n_step=n_step,
        prioritized_replay=True,
        memory_backend="cpu",
        use_checkpointing=False,
        compress_memory=compress,
        optimizer_factory=make_optimizer_factory("adam", eps=1e-3),
        replay_factory=make_replay_buffer,
    )


def make_sequences(name, n_step, compress):
    return make_sequence_agent(
        name, make_replay_buffer, n_step=n_step, buffer_size=ROOMY, compress_memory=compress
    )


def make_apex(n_step, compress):
    return make_apex_agent(
        "DQN",
        {KEY: (36, 36, FRAMES)},
        make_apex_replay,
        num_workers=2,
        buffer_size=2 * ROOMY,
        n_step=n_step,
        compress_memory=compress,
    )


# Author: ksjung (tinker495). Learners on native replays: compression must not change a single bit of
# what they learn, and their uploads shrink by exactly the frames that it saves. The second call
# writes back priorities of the first, so equal states also mean equal priorities. It neither
# transfers implicitly nor compiles. The replay has room for all steps, as in the Atari 100k presets:
# past that, the two layouts hold different rows (see above) and thus draw different ones.
@pytest.mark.parametrize(
    "make, workers, view, ratio",
    [
        (lambda compress: make_dqn(1, compress), 1, (4, 1), Fraction(5, 8)),
        (lambda compress: make_dqn(3, compress), 1, (4, 4), Fraction(1)),
        (lambda compress: make_sequences("SPR", 3, compress), 1, (4, None), Fraction(9, 24)),
        (lambda compress: make_sequences("BBF", 10, compress), 1, (4, None), Fraction(14, 44)),
        (lambda compress: make_apex(1, compress), 2, (4, 1), Fraction(5, 8)),
        (lambda compress: make_apex(3, compress), 2, (4, 4), Fraction(1)),
    ],
    ids=["DQN", "DQN-3step", "SPR", "BBF", "APEX_DQN", "APEX_DQN-3step"],
)
def test_compression_changes_the_upload_and_not_the_training(
    make, workers, view, ratio, monkeypatch, caplog
):
    uploaded = []
    device_put = jax.device_put

    def recording_put(tree, *args, **kwargs):
        if isinstance(tree, dict) and "obs_series" in tree:
            uploaded.append(tree["obs_series"][KEY].nbytes)
        return device_put(tree, *args, **kwargs)

    monkeypatch.setattr(jax, "device_put", recording_put)
    states, sizes = [], []
    for compress in (True, False):
        agent = make(compress)
        assert_native(agent.replay_buffer)
        whole = (1, None if view[1] is None else 1)
        assert agent._series_spec == SeriesSpec.from_mapping({KEY: view if compress else whole})
        fill(agent.replay_buffer, 36, workers=workers, actions=2)
        before = jax.device_get(agent._train_state)
        pulse = (2,) if workers > 1 else (1, 2)  # APE-X takes no step number

        uploaded.clear()
        agent.train_step(*pulse)
        with jax.log_compiles(), jax.transfer_guard("disallow"):
            caplog.clear()
            agent.train_step(*pulse)
        assert not [record for record in caplog.records if "Compiling" in record.getMessage()]

        assert int(agent._update_count) == 4
        assert uploaded
        sizes.append(sum(uploaded))
        states.append(jax.device_get(agent._train_state))
        assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(states[-1]))
        changed = jax.tree.map(lambda a, b: bool((a != b).any()), before[0], states[-1][0])
        assert any(jax.tree.leaves(changed))
    assert Fraction(*sizes) == ratio
    assert_same(*states)


# Author: ksjung (tinker495). Learners of continuous actions use the same native replay, for vectors.
def test_td3_trains_on_the_native_replay():
    agent = make_dpg_agent("TD3", replay=make_replay_buffer, gradient_steps=2)
    assert type(agent.replay_buffer) is ferrb.ReplayBuffer
    assert_native(agent.replay_buffer)
    assert agent._series_spec == SeriesSpec.from_mapping({KEY: (1, 1)})
    fill_agent(agent)
    assert np.isfinite(agent.train_step(1, 2))


# --- Presets -----------------------------------------------------------------------------------


# Author: ksjung (tinker495). #215: every Atari 100k variant compresses its replay and still passes the
# checks of its runner. Replay on the GPU rejects compression, so no variant may ask for it.
@pytest.mark.parametrize(
    "path", sorted((ROOT / "experiments/configs/atari_100k").glob("*.yaml")), ids=lambda p: p.stem
)
def test_atari_100k_presets_compress_their_replay(path):
    dry_run = [sys.executable, "-m", "experiments.cli.exp", str(path), "--dry-run"]
    done = subprocess.run(dry_run, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    commands = [
        shlex.split(line) for line in done.stdout.splitlines() if "experiments.cli." in line
    ]
    variants = yaml.safe_load(path.read_text())["variants"]
    assert [command[command.index("--algo") + 1] for command in commands] == [
        variant["algo"] for variant in variants
    ]
    for command in commands:
        assert "--compress_memory" in command
        assert "--memory_backend" not in command
