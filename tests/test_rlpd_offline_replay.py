"""RLPD replay and training contracts. Author: OpenAI Codex.

The two sources use disjoint state ranges. Expected returns, terminal states and
normalization traces are calculated directly from the episodes below.
"""

from contextlib import closing, nullcontext
from dataclasses import replace
from importlib import import_module

import ferrb
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from env_builder import get_env_builder
from experiments.checkpoint_store import FileCheckpointStore
from experiments.cli import exp
from experiments.cli._run import resolve_maker
from experiments.cli._validation import parse_runner_args
from jaxbl.core.normalization import (
    FlashSACRewardNormalizer,
    RewardNormalizer,
    RunningMeanStd,
)
from jaxbl.core.offline_data import load_offline_dataset
from jaxbl.core.replay_protocol import (
    DeviceSeriesReplay,
    LocalReplayNeed,
    PrioritizedReplayBuffer,
    PriorityNeed,
    SelfPredictionReplayNeed,
)
from jaxbl.core.runtime_adapters import NoOpLoggerRun
from model_builder.model_config import LayerConfig, MLPConfig, ResidualConfig
from replay_memory.flashbax_buffer import FlashbaxReplayBuffer
from replay_memory.mixed_replay import (
    DeviceMixedReplayBuffer,
    HostMixedReplayBuffer,
    _split_batch,
)
from replay_memory.replay_factory import make_replay_buffer

SPACE = {"unified_obs": (1,)}
# Rewards [1,2,3,4] terminate, [5,6] time out, [7,8,9] end at a shard boundary.
RETURNS = np.array([2.75, 4.5, 5, 4, 8, 6, 13.25, 12.5, 9])
TRACE = np.array([1, 2.5, 4.25, 6.125, 5, 8.5, 7, 11.5, 14.75])


def transitions():
    obs = np.arange(10, 19)[:, None]
    return dict(
        obs=obs,
        next_obs=obs + 1,
        actions=np.arange(9) % 2,
        rewards=np.arange(1, 10),
        terminated=np.arange(9) == 3,
        truncated=np.arange(9) == 5,
    )


@pytest.fixture
def dataset(tmp_path):
    file = tmp_path / "demo.npz"
    np.savez(file, **transitions())
    return file


def need(file, ratio=0.5, backend="cpu"):
    return LocalReplayNeed(
        buffer_size=64,
        observation_space=SPACE,
        action_shape_or_n=1,
        gamma=0.5,
        n_step=3,
        batch_size=8,
        priority=PriorityNeed(1, 0),
        offline_data=str(file),
        offline_ratio=ratio,
        memory_backend=backend,
    )


def add_online(replay):
    for i in range(8):
        replay.add(
            {"unified_obs": np.array([[i]], np.float32)},
            np.array([[0]], np.float32),
            np.array([1], np.float32),
            {"unified_obs": np.array([[i + 1]], np.float32)},
            np.array([i == 7]),
        )


def check_offline(data, rows):
    series = np.asarray(data["obs_series"]["unified_obs"])[rows, :, 0]
    starts = series[:, 0].astype(int) - 10
    assert set(starts) == set(range(9))
    np.testing.assert_array_equal(
        series[:, 1], np.array([13, 14, 14, 14, 16, 16, 19, 19, 19])[starts]
    )
    np.testing.assert_array_equal(np.asarray(data["rewards"])[rows, 0], RETURNS[starts])
    np.testing.assert_array_equal(
        np.asarray(data["terminateds"])[rows, 0], (starts >= 1) & (starts <= 3)
    )


# Author: OpenAI Codex. Each file must close its own trace even if the next state happens to match.
def test_shards_sorted_and_closed(tmp_path):
    for name, start in (("b", 3), ("a", 0)):
        obs = np.arange(start, start + 3)[:, None]
        np.savez(
            tmp_path / f"{name}.npz",
            obs=obs,
            next_obs=obs + 1,
            action=obs[:, 0],
            reward=np.ones(3),
            terminateds=[0, 0, 0],
        )
    data = load_offline_dataset(tmp_path, SPACE, 1)
    np.testing.assert_array_equal(data.obses["unified_obs"][:, 0], np.arange(6))
    assert data.actions.shape == (6, 1)
    assert data.actions.dtype == data.rewards.dtype == np.float32
    assert data.terminateds.dtype == data.truncateds.dtype == bool
    assert data.split_episodes() == [slice(0, 3), slice(3, 6)]
    np.testing.assert_array_equal(data.truncateds, [0, 0, 1, 0, 0, 1])


# Author: OpenAI Codex. Flat, explicit and environment role names must preserve both inputs.
@pytest.mark.parametrize(
    "names",
    [("actor_obs", "critic_obs"), ("actor", "critic"), ("obs__actor_obs", "obs__critic_obs")],
)
def test_dict_aliases_and_legacy_flags(tmp_path, names):
    path = tmp_path / "roles.npz"
    arrays = {}
    for i, key in enumerate(names, 1):
        arrays[key] = np.full((3, i), i)
        arrays[f"next_{key}"] = arrays[key] + 1
    np.savez(
        path,
        **arrays,
        actions=np.zeros((3, 4)),
        rewards=[1, 2, 3],
        dones=[1, 1, 0],
        truncateds=[0, 1, 0],
    )
    data = load_offline_dataset(path, {"actor_obs": (1,), "critic_obs": (2,)}, (2, 2))
    assert data.actions.shape == (3, 2, 2)
    np.testing.assert_array_equal(data.obses["actor_obs"], arrays[names[0]])
    np.testing.assert_array_equal(data.nxtobses["critic_obs"], arrays["next_" + names[1]])
    np.testing.assert_array_equal(data.terminateds, [1, 0, 0])
    np.testing.assert_array_equal(data.truncateds, [0, 1, 1])


# Author: OpenAI Codex. Reject broken shards at ingestion, before allocating offline storage.
@pytest.mark.parametrize(
    "field,value",
    [
        ("terminated", None),
        ("obs", None),
        ("next_obs", np.zeros((8, 1))),
        ("rewards", []),
        ("rewards", np.zeros((9, 1))),
        ("actions", np.zeros((3, 3))),
        ("truncated", [2] * 9),
        ("terminated", [1]),
        ("actions", [np.inf] * 9),
        ("rewards", [np.nan] * 9),
        ("obs", np.full((9, 1), -np.inf)),
    ],
)
def test_malformed_dataset(tmp_path, field, value):
    with pytest.raises(ValueError, match="npz"):
        load_offline_dataset(tmp_path, SPACE, 1)
    fields = transitions()
    if value is None:
        del fields[field]
    else:
        fields[field] = value
    np.savez(tmp_path / "broken.npz", **fields)
    with pytest.raises(ValueError, match="broken.npz"):
        load_offline_dataset(tmp_path, SPACE, 1)


# Author: OpenAI Codex. A nonzero fraction reserves a row from each side even after rounding.
def test_split_and_disabled_host(dataset):
    assert [_split_batch(5, r) for r in (0, 0.01, 0.5, 0.99, 1)] == [
        (5, 0),
        (4, 1),
        (3, 2),
        (1, 4),
        (0, 5),
    ]
    with pytest.raises(ValueError, match="at least 2"):
        _split_batch(1, 0.5)
    assert type(make_replay_buffer(replace(need(dataset), offline_data=None))) is ferrb.ReplayBuffer
    assert type(make_replay_buffer(need(dataset, 0))) is ferrb.ReplayBuffer


# Author: OpenAI Codex. Chunk concatenation must mix every update. Only real ferrb handles may
# receive priorities, including when all synthetic handles have much larger priorities.
def test_host_chunk_per_and_immutable_returns(dataset):
    replay = make_replay_buffer(need(dataset))
    assert isinstance(replay, HostMixedReplayBuffer)
    assert isinstance(replay, PrioritizedReplayBuffer)
    assert not replay.offline.prioritized
    assert len(replay) == 0
    add_online(replay)
    assert len(replay) == len(replay.online) == 8
    assert len(replay.offline) == 9
    data = replay.sample_series(8 * 64)
    offline = np.tile([False] * 4 + [True] * 4, 64)
    np.testing.assert_array_equal(data["indexes"] == -1, offline)
    np.testing.assert_array_equal(data["obs_series"]["unified_obs"][:, 0, 0] >= 10, offline)
    np.testing.assert_array_equal(data["weights"][offline], 1)
    check_offline(data, offline)
    replay.update_priorities([-1, data["indexes"][0]], np.array([1e9, 1e6], np.float32))
    new = replay.sample_series(128)
    assert (new["indexes"] == data["indexes"][0]).sum() >= 62
    assert "indexes" not in replay.sample_series(8, uniform=True)
    assert (replay.sample_series(6)["indexes"] == -1).sum() == 3


# Author: OpenAI Codex. Pure offline PER callers still need weights and a no-op writeback.
def test_pure_offline_host(dataset):
    replay = make_replay_buffer(need(dataset, 1))
    assert len(replay) == 9 and len(replay.online) == 0
    data = replay.sample_series(256)
    check_offline(data, slice(None))
    np.testing.assert_array_equal(data["indexes"], -1)
    np.testing.assert_array_equal(data["weights"], 1)
    replay.update_priorities(data["indexes"], np.ones(256))
    assert len(replay.online) == 0
    uniform = make_replay_buffer(replace(need(dataset, 1), priority=None))
    with pytest.raises(ValueError, match="prioritized"):
        uniform.update_priorities([0], [1])


# Author: OpenAI Codex. SPR and BBF sequences must respect episode boundaries and repeat the
# terminal frame on padding. A single-step episode also exercises the minimum replay capacity.
@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_prediction_sequences(tmp_path, backend):
    require_backend(backend)
    path = tmp_path / "pixels.npz"
    pixels = np.full((1, 2, 2, 4), 9, np.uint8)
    next_pixels = pixels.copy()
    next_pixels[..., -1] = 10
    np.savez(path, obs=pixels, next_obs=next_pixels, action=[0], reward=[2], terminated=[True])
    replay = make_replay_buffer(
        SelfPredictionReplayNeed(
            buffer_size=32,
            observation_space={"unified_obs": (2, 2, 4)},
            action_shape_or_n=1,
            prediction_depth=5,
            n_step=3,
            compress_observations=True,
            offline_data=str(path),
            offline_ratio=1,
            memory_backend=backend,
            priority=PriorityNeed(0.6, 0.001),
        )
    )
    assert replay.series_spec(sequence_length=5) == {"unified_obs": (4, None)}
    data = replay.sample_series(1, sequence_length=5)
    np.testing.assert_array_equal(data["filled"], [[1, 0, 0, 0, 0]])
    np.testing.assert_array_equal(
        data["obs_series"]["unified_obs"][0, :, 0, 0, 0], [9] * 4 + [10] * 5
    )
    np.testing.assert_array_equal(data["indexes"], [-1])


# Author: OpenAI Codex. Seed return statistics per episode, separately from online workers.
@pytest.mark.parametrize("kind", [RewardNormalizer, FlashSACRewardNormalizer])
def test_seed_normalizers(dataset, kind):
    replay = make_replay_buffer(need(dataset))
    rewards = kind(3, 0.5)
    obs = RunningMeanStd(shapes=SPACE)
    replay.seed_normalizers(rewards, obs)
    np.testing.assert_allclose(rewards.scale, TRACE.std(), rtol=1e-4)
    np.testing.assert_array_equal(rewards.discounted_returns, np.zeros(3))
    np.testing.assert_allclose(obs.means["unified_obs"], [14], rtol=1e-4)
    if isinstance(rewards, FlashSACRewardNormalizer):
        assert float(rewards.max_abs_return) == 14.75


def require_backend(backend):
    if backend == "gpu" and jax.default_backend() != "gpu":
        pytest.skip("Requires a JAX GPU")


# Author: OpenAI Codex. The same return table as ferrb must hold after donated insertion and
# priority calls. Check pointer reuse and contents so even a full copy of the frozen ring fails.
def test_gpu_donated_replay(dataset):
    require_backend("gpu")
    request = need(dataset, backend="gpu")
    assert type(make_replay_buffer(replace(request, offline_data=None))) is FlashbaxReplayBuffer
    replay = make_replay_buffer(request)
    assert isinstance(replay, DeviceMixedReplayBuffer)
    assert isinstance(replay, DeviceSeriesReplay)
    assert replay.offline.priority is None
    add_online(replay)
    replay.require_sampleable(0.4)
    inputs = replay.prepare_add(
        {"unified_obs": np.array([[0]], np.float32)},
        np.array([[0]], np.float32),
        np.array([1], np.float32),
        {"unified_obs": np.array([[1]], np.float32)},
        np.array([False]),
        np.array([False]),
    )
    original = jax.device_get(replay.state.offline)
    pointer = replay.state.offline.buf.experience["rewards"].unsafe_buffer_pointer()

    @jax.jit(donate_argnums=(0, 1))
    def step(state, pending, key, inputs):
        state, pending = replay._add(state, pending, *inputs)
        key, data = replay._sample_series(state, key, 512, 0.4)
        values = jnp.where(data["indexes"] < 0, 10000.0, 2.0)
        return replay._update_priorities(state, data["indexes"], values), pending, key, data

    with jax.transfer_guard("disallow"):
        for _ in range(2):
            replay.state, replay._pending, replay._key, data = step(
                replay.state, replay._pending, replay._key, inputs
            )
    assert replay.state.offline.buf.experience["rewards"].unsafe_buffer_pointer() == pointer
    jax.tree.map(np.testing.assert_array_equal, jax.device_get(replay.state.offline), original)
    assert float(replay.state.online.buf.sum_tree_state.max_recorded_priority) == 2.0
    data = jax.device_get(data)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(data))
    assert (data["indexes"][:256] >= 0).all()
    np.testing.assert_array_equal(data["indexes"][256:], -1)
    np.testing.assert_array_equal(data["weights"][256:], 1)
    check_offline(data, slice(256, None))
    assert "indexes" not in replay.sample_series(8, uniform=True)


# Author: OpenAI Codex. A frozen ring with many short episodes cannot recycle its early ends.
def test_gpu_pure_offline_short_episodes(tmp_path):
    require_backend("gpu")
    path = tmp_path / "short.npz"
    count = 641
    obs = np.arange(count)[:, None]
    np.savez(
        path,
        obs=obs,
        next_obs=obs + 1,
        actions=obs,
        rewards=obs[:, 0],
        terminated=np.ones(count, bool),
    )
    replay = make_replay_buffer(need(path, 1, "gpu"))
    assert len(replay) == count and len(replay.online) == 0
    data = replay.sample_series(64)
    np.testing.assert_array_equal(data["actions"], data["rewards"])
    np.testing.assert_array_equal(data["indexes"], -1)
    replay.update_priorities(data["indexes"], data["rewards"])


# Author: OpenAI Codex. Every local algorithm, including the reduced TD7/SPR/BBF option sets,
# must accept both switches and preserve the RLPD default.
@pytest.mark.parametrize("family", ["dpg", "qnet"])
def test_cli_forwards_all_algorithms(dataset, family, monkeypatch):
    runner = exp.RUNNERS[family]
    # Use one tiny image so SPR and BBF also exercise their real replay setup.
    fields = transitions()
    for key in ("obs", "next_obs"):
        fields[key] = fields[key].reshape(-1, 1, 1, 1)
    np.savez(dataset, **fields)
    module = "DDPG" if family == "dpg" else "DQN"
    monkeypatch.setattr(
        import_module(f"jaxbl.{module}.base_class"),
        "get_local_env_info",
        lambda *a, **kw: (None, None, {"unified_obs": (1, 1, 1)}, [1], 1, "SingleEnv"),
    )
    for name, spec in runner.algos.items():
        options = [
            "--algo",
            name,
            "--offline_data",
            str(dataset),
            "--memory_backend",
            "cpu",
            "--buffer_size",
            "64",
        ]
        assert spec.build(parse_runner_args(runner, options))["offline_ratio"] == 0.5
        values = spec.build(parse_runner_args(runner, [*options, "--offline_ratio", ".25"]))
        assert values["offline_data"] == str(dataset)
        assert values["offline_ratio"] == 0.25
        agent = spec.cls(None, None, _init_setup_model=False, **values)
        replay = agent.replay_buffer
        assert isinstance(replay, HostMixedReplayBuffer)
        pixel = {"unified_obs": np.zeros((1, 1, 1, 1), np.uint8)}
        replay.add(pixel, np.array([0]), np.array([1.0]), pixel, np.array([True]))
        data = replay.sample_series(
            2 * agent.batch_size, sequence_length=getattr(agent, "_sequence_length", None)
        )
        starts = data["obs_series"]["unified_obs"][:, 0].reshape(2, agent.batch_size)
        np.testing.assert_array_equal((starts >= 10).sum(axis=1), agent.batch_size // 4)


# Author: OpenAI Codex. A 50 Hz task can repeat noise for up to a second. Both the CLI
# and sweep preflight must send those settings to FlashSAC and preserve its defaults.
def test_flashsac_noise_options():
    runner = exp.RUNNERS["dpg"]
    spec = runner.algos["FlashSAC"]
    defaults = spec.build(parse_runner_args(runner, ["--algo", "FlashSAC"]))
    assert defaults["actor_noise_zeta_mu"] == 2.0
    assert defaults["actor_noise_zeta_max"] == 16
    args = parse_runner_args(
        runner,
        [
            "--algo",
            "FlashSAC",
            "--actor_noise_zeta_mu",
            "1.0",
            "--actor_noise_zeta_max",
            "50",
            "--buffer_size",
            "64",
        ],
    )
    builder, policy = runner.build_env(args)
    agent = spec.cls(
        builder, None, policy_kwargs=policy, _init_setup_model=False, **spec.build(args)
    )
    with closing(agent.env), closing(agent.eval_env):
        assert agent._actor_noise_zeta_mu == 1.0
        assert agent._actor_noise_zeta_max == 50

    config = dict(
        runner="dpg",
        category="noise",
        runtime=dict(xvfb=False),
        base=dict(algo="FlashSAC", actor_noise_zeta_mu=1.0, actor_noise_zeta_max=50),
    )
    (command,) = exp._iter_commands(config)
    values = spec.build(parse_runner_args(runner, command[3:]))
    assert values["actor_noise_zeta_mu"] == 1.0
    assert values["actor_noise_zeta_max"] == 50


# Author: OpenAI Codex. Neither option accepts a nonpositive value or applies to plain SAC.
@pytest.mark.parametrize(
    "option,requirement",
    [("--actor_noise_zeta_mu", "positive"), ("--actor_noise_zeta_max", "a positive integer")],
)
def test_flashsac_noise_validation(option, requirement, capsys):
    runner = exp.RUNNERS["dpg"]
    for value in ("0", "-1"):
        with pytest.raises(SystemExit):
            parse_runner_args(runner, ["--algo", "FlashSAC", option, value])
        assert f"{option} must be {requirement}" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse_runner_args(runner, ["--algo", "SAC", option, "1"])
    assert f"--algo SAC does not use {option}" in capsys.readouterr().err


# Author: Antigravity. Vectorized FlashSAC workers sample independent zeta repeat periods
# so long horizons (e.g. 50 steps = 1 s at 50 Hz) explore all timescales simultaneously.
def test_flashsac_per_worker_zeta_periods():
    from experiments.optimizers import make_optimizer_factory
    from jaxbl.FlashSAC.flashsac import FlashSAC
    from model_builder.flax.dpg import flashsac_builder

    env_builder, _ = get_env_builder("Pendulum-v1")
    agent = FlashSAC(
        env_builder,
        flashsac_builder.model_builder_maker,
        num_workers=16,
        buffer_size=128,
        batch_size=16,
        learning_starts=0,
        actor_noise_zeta_mu=1.0,
        actor_noise_zeta_max=50,
        memory_backend="cpu",
        seed=0,
        optimizer_factory=make_optimizer_factory("adam"),
        replay_factory=make_replay_buffer,
    )
    with closing(agent.env), closing(agent.eval_env):
        obs = agent.env.current_obs()
        assert agent._noise_count.shape == (16, 1)
        assert agent._noise_period.shape == (16, 1)
        agent.actions(obs, steps=1, eval=False)
        periods = np.asarray(jax.device_get(agent._noise_period)).reshape(-1)
        assert periods.shape == (16,)
        assert np.all((periods >= 1) & (periods <= 50))
        assert len(np.unique(periods)) > 1
        first_noise = np.asarray(jax.device_get(agent._noise)).copy()
        agent.actions(obs, steps=2, eval=False)
        second_noise = np.asarray(jax.device_get(agent._noise))
        held = periods > 1
        assert np.any(held)
        assert np.allclose(first_noise[held], second_noise[held])


# Author: OpenAI Codex. Reject invalid ratios, unsplittable batches and unusable paths in preflight.
@pytest.mark.parametrize("family", ["dpg", "qnet"])
def test_cli_validation(dataset, family, tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    text = tmp_path / "bad.txt"
    text.touch()
    for options in (
        ["--offline_ratio", "1.1"],
        ["--offline_ratio", "-1"],
        ["--offline_data", str(dataset), "--offline_ratio", "0"],
        ["--offline_data", str(dataset), "--batch", "1"],
        ["--offline_data", str(text)],
        ["--offline_data", str(empty)],
        ["--offline_data", str(tmp_path / "missing.npz")],
    ):
        with pytest.raises(SystemExit):
            parse_runner_args(exp.RUNNERS[family], options)
        assert (
            "--batch" if "--batch" in options else "--offline_"
        ) in capsys.readouterr().err.split("error:")[-1]


# Author: OpenAI Codex. Actual sweep dry-run must resolve YAML-relative and working-directory
# inputs and print the selected algorithms without starting a learner.
@pytest.mark.parametrize(
    "family,algos", [("dpg", ["FlashSAC", "SAC", "TD7"]), ("qnet", ["DQN", "BBF"])]
)
def test_yaml_dry_run(dataset, family, algos, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    conf = tmp_path / "configs"
    conf.mkdir()
    source = conf / "run.yaml"
    for relative in ("../demo.npz", "demo.npz"):
        config = dict(
            category="rlpd",
            runner=family,
            base=dict(offline_data=relative, offline_ratio=0.25),
            variants=[dict(algo=algo) for algo in algos],
            runtime=dict(xvfb=False),
        )
        source.write_text(yaml.safe_dump(config))
        assert exp.main([str(source), "--dry-run"]) == 0
        output = capsys.readouterr().out
        assert output.count("--offline_ratio 0.25") == len(algos)
        assert output.count(
            f"--offline_data {dataset if relative.startswith('..') else relative}"
        ) == len(algos)
        assert all(f"--algo {algo}" in output for algo in algos)


class TinyEnv(gym.Env):
    def __init__(self, discrete, render_mode=None):
        self.render_mode = render_mode
        self.discrete = discrete
        self.action_space = gym.spaces.Discrete(2) if discrete else gym.spaces.Box(-1.0, 1.0, (1,))
        self.observation_space = (
            gym.spaces.Box(0.0, 20.0, (1,))
            if discrete
            else gym.spaces.Dict(
                {
                    "actor": gym.spaces.Box(0.0, 20.0, (1,)),
                    "critic": gym.spaces.Box(0.0, 20.0, (2,)),
                }
            )
        )

    def observation(self):
        x = np.array([self.t], np.float32)
        return x if self.discrete else {"actor": x, "critic": np.repeat(x, 2)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation(), {}

    def step(self, action):
        self.t += 1
        return self.observation(), 0.25, False, self.t == 5, {}


class Losses(NoOpLoggerRun):
    def __init__(self, path):
        super().__init__(str(path))
        self.values = []

    def log_metric(self, key, value, step=None):
        if key == "loss/qloss":
            self.values.append(float(value))


# Author: OpenAI Codex. Real learner/rollout and checkpoint code must use seeded statistics,
# run under the transfer guard, and log finite losses, including with zero online warmup.
@pytest.mark.parametrize(
    "algo,backend,ratio",
    [
        ("FlashSAC", "cpu", 0.5),
        ("SAC", "cpu", 0.5),
        ("DQN", "cpu", 0.5),
        ("DQN", "cpu", 1.0),
        ("FlashSAC", "gpu", 0.5),
        ("DQN", "gpu", 0.5),
        ("DQN", "gpu", 1.0),
    ],
)
def test_training_smoke(tmp_path, dataset, algo, backend, ratio):
    require_backend(backend)
    discrete = algo == "DQN"
    runner = exp.RUNNERS["qnet" if discrete else "dpg"]
    model = MLPConfig((LayerConfig(16, "relu"),))
    flags = ["--per", "--reward_normalization"] if discrete else []
    if discrete:
        policy = {"model": model}
    else:
        values = transitions()
        for prefix in ("", "next_"):
            actor = values.pop(prefix + "obs")
            values[prefix + "actor_obs"] = actor
            values[prefix + "critic_obs"] = np.repeat(actor, 2, axis=1)
        np.savez(dataset, **values)
        if algo == "SAC":
            flags.append("--obs_rms_norm")
        else:
            model = ResidualConfig("flashsac", (16,), "relu")
        policy = {"actor_model": model, "critic_model": model}
    args = parse_runner_args(
        runner,
        [
            "--algo",
            algo,
            "--memory_backend",
            backend,
            "--batch",
            "8",
            "--buffer_size",
            "64",
            "--offline_data",
            str(dataset),
            "--offline_ratio",
            str(ratio),
            "--n_step",
            "3",
            "--learning_starts",
            "0" if ratio == 1 else "4",
            "--gamma",
            "0.5",
            "--gradient_steps",
            "2",
            "--optimizer",
            "adam",
            *flags,
        ],
    )
    spec = runner.algos[algo]
    name = f"Test-RLPD-{algo}-v0"
    gym.register(name, entry_point=TinyEnv, kwargs={"discrete": discrete})
    try:
        agent = spec.cls(
            get_env_builder(name)[0],
            resolve_maker(runner, spec, args),
            policy_kwargs=policy,
            checkpoint_store=FileCheckpointStore(),
            **spec.build(args),
        )
        with closing(agent.env), closing(agent.eval_env):
            assert isinstance(
                agent.replay_buffer,
                DeviceMixedReplayBuffer if backend == "gpu" else HostMixedReplayBuffer,
            )
            if algo == "SAC":
                np.testing.assert_allclose(agent.obs_rms.means["actor_obs"], [14], rtol=1e-4)
            else:
                np.testing.assert_allclose(agent.reward_normalizer.scale, TRACE.std(), rtol=1e-4)
            losses = Losses(tmp_path)
            with jax.transfer_guard("disallow"):
                agent.learn(
                    total_timesteps=10,
                    log_interval=2,
                    eval_num=0,
                    logger_factory=lambda *_: nullcontext(losses),
                )
            assert agent.train_steps_count > 0
            assert losses.values and np.isfinite(losses.values).all()
            if algo == "FlashSAC":
                before = agent.reward_normalizer.to_state()
                count = agent.train_steps_count
                agent.train_steps_count = 0
                agent.reward_normalizer = FlashSACRewardNormalizer(1, 0.5)
                agent.load_params(str(tmp_path / "params"))
                assert agent.train_steps_count == count
                jax.tree.map(
                    np.testing.assert_array_equal, agent.reward_normalizer.to_state(), before
                )
    finally:
        gym.registry.pop(name, None)
