# Author: ksjung (tinker495)
# Issue #205: download one host packet or import device snapshots directly via DLPack.
# Both must keep the original bits even if the simulator overwrites its buffers. Only
# terminal consumers need a second observation. References use raw torch bytes and
# hand-computed reset outcomes.
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import numpy as np
import pytest

from env_builder import isaaclab_env, mjlab_env, torch_env
from env_builder.env_builder import get_env_builder
from env_builder.torch_env import StepLayout
from jaxbl.A2C.a2c import A2C
from jaxbl.PPO.ppo import PPO

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def mixed_step(with_terminal):
    # Odd lengths force padding. Include strided input, signed zero, a NaN payload and
    # integers that would lose bits in a numeric conversion through float32 or int32.
    obs = {
        "pixels": torch.arange(30, dtype=torch.uint8).reshape(3, 2, 5).transpose(1, 2),
        "state": torch.tensor([-0.0, 0.5, 3.0]).reshape(3, 1),
        "ids": torch.tensor([2**24 + 1, -(2**29), 7], dtype=torch.int32),
        "ticks": torch.tensor([2**41 + 1, 0, -(2**40)], dtype=torch.int64),
        "half": torch.tensor([1.5, -0.0, 0.25], dtype=torch.float16),
        "bf": torch.tensor([1.5, -0.0, 0.25], dtype=torch.bfloat16),
    }
    reward = torch.tensor([0x7FC01234, -2147483648, 1], dtype=torch.int32).view(torch.float32)
    terminated = torch.tensor([True, False, False])
    truncated = torch.tensor([False, False, True])
    transition = (obs, reward, terminated, truncated, (torch.tensor(5),))
    terminal = {k: torch.full_like(x, 9) for k, x in obs.items()} if with_terminal else None
    return transition, terminal


def check_bits(reference, result, jax_arrays):
    assert isinstance(result, jax.Array if jax_arrays else np.ndarray)
    assert result.shape == reference.shape
    dtype = jax.numpy.bfloat16 if reference.dtype == torch.bfloat16 else reference.numpy().dtype
    assert result.dtype == dtype
    raw = reference.contiguous().reshape(-1).view(torch.uint8).numpy()
    assert np.asarray(result).tobytes() == raw.tobytes()


@pytest.mark.parametrize("jax_arrays", [False, True])
@pytest.mark.parametrize("with_terminal", [False, True])
def test_step_preserves_bits_and_owns_each_snapshot(monkeypatch, jax_arrays, with_terminal):
    env = mjlab_env.MjlabVectorizedEnv("fake", FakeMjlab(), torch, jax_arrays=jax_arrays)
    transition, terminal = mixed_step(with_terminal)
    original_cpu = torch.Tensor.cpu
    downloads = []

    def record_cpu(value):
        downloads.append(value)
        return original_cpu(value)

    monkeypatch.setattr(torch.Tensor, "cpu", record_cpu)
    imports = Mock(wraps=jax.dlpack.from_dlpack)
    monkeypatch.setattr(jax.dlpack, "from_dlpack", imports)
    if jax_arrays:
        monkeypatch.setattr(StepLayout, "download", Mock(side_effect=AssertionError))

    # CPU XLA can alias slices that GPU XLA copies. Forbid any unpack dispatch,
    # allowing execution only inside the optional reset merge.
    merge = torch_env._merge_reset_rows_compiled

    def allow_merge(*args):
        with jax.no_execution(False):
            return merge(*args)

    monkeypatch.setattr(torch_env, "_merge_reset_rows_compiled", allow_merge)
    reset = (lambda: terminal) if with_terminal else None
    with jax.no_execution(), jax.transfer_guard("disallow"):
        result, merged = env._transfer(*transition[:4], info=transition[4], reset=reset)
    if jax_arrays:
        assert not downloads
        sources = jax.tree.leaves((transition, terminal))
        assert imports.call_count == len(sources)
        for source, call in zip(sources, imports.call_args_list, strict=True):
            (clone,) = call.args
            assert clone.data_ptr() != source.data_ptr()
            assert clone.is_contiguous()
            assert (clone.shape, clone.dtype) == (source.shape, source.dtype)
        for array, call in zip(jax.tree.leaves(result), imports.call_args_list):
            assert array.unsafe_buffer_pointer() == call.args[0].data_ptr()
    else:
        imports.assert_not_called()
        (packet,) = downloads
        assert packet.dtype == torch.uint8
        for array in jax.tree.leaves(result):
            assert np.shares_memory(packet.numpy(), array)
            assert (array.ctypes.data - packet.data_ptr()) % 64 == 0

    # Another step may finish before the first consumer reads the results.
    other = jax.tree.map(torch.zeros_like, transition)
    env._transfer(*other[:4], info=other[4], reset=reset)
    if not jax_arrays:
        assert len(downloads) == 2
        assert downloads[0].data_ptr() != downloads[1].data_ptr()
    jax.tree.map(partial(check_bits, jax_arrays=jax_arrays), transition, result)
    if with_terminal:
        for key, value in transition[0].items():
            expected = value.clone()
            expected[[0, 2]] = 9
            check_bits(expected, merged[key], jax_arrays)
    else:
        assert merged is None


class FakeMjlab:
    num_envs = 3
    single_action_space = SimpleNamespace(shape=(1,))
    device = "cpu"
    render_mode = None

    def __init__(self, tensor_info=True):
        self.tensor_info = tensor_info
        self.cfg = SimpleNamespace(auto_reset=False)
        self.obs = torch.zeros(3, 1)
        self.reward = torch.zeros(3)
        self.terminated = torch.zeros(3, dtype=torch.bool)
        self.truncated = torch.zeros(3, dtype=torch.bool)
        self.resets = []

    def reset(self, seed=None, env_ids=None):
        if env_ids is not None:
            self.resets.append(env_ids.tolist())
            # Overwrite all buffers, including a re-sampled noisy value in the live row.
            self.obs[:, 0] = torch.tensor([100.0, -777.0, 300.0])
            self.reward.zero_()
            self.terminated.zero_()
            self.truncated.zero_()
        return {"actor": self.obs, "critic": self.obs * 2}, {"log": {}}

    def step(self, action):
        self.terminated[0] = self.truncated[2] = True
        self.reward[:] = torch.tensor([1.0, 2.0, 3.0])
        self.obs[:, 0] = self.reward
        if self.cfg.auto_reset:
            self.obs[0], self.obs[2] = 100, 300
        info = {"log": {}}
        if self.tensor_info:
            info["nested"] = [self.reward, "label"]
        return (
            {"actor": self.obs, "critic": self.obs * 2},
            self.reward,
            self.terminated,
            self.truncated,
            info,
        )


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("jax_arrays", [True, False])
@pytest.mark.parametrize("tensor_info", [False, True])
def test_mjlab_only_resets_manually_for_terminal_consumers(
    monkeypatch, capture, jax_arrays, tensor_info
):
    fake = FakeMjlab(tensor_info)
    env = mjlab_env.MjlabVectorizedEnv(
        "fake", fake, torch, jax_arrays=jax_arrays, capture_terminal_obs=capture
    )
    with env.evaluation_context():
        assert fake.cfg.auto_reset
    assert fake.cfg.auto_reset is (not capture)
    selected = Mock(wraps=env._selected)
    monkeypatch.setattr(env, "_selected", selected)
    if not capture:
        monkeypatch.setattr(torch, "nonzero", Mock(side_effect=AssertionError))
        monkeypatch.setattr(torch_env, "_merge_reset_rows", Mock(side_effect=AssertionError))
    imports = Mock(wraps=jax.dlpack.from_dlpack)
    monkeypatch.setattr(jax.dlpack, "from_dlpack", imports)
    with jax.transfer_guard("disallow"), jax.no_execution(not capture):
        env.step(np.zeros((3, 1), np.float32))
    obs, reward, terminated, truncated, info = env.get_result()
    assert selected.call_count == (2 if capture else 1)
    assert fake.resets == ([[0, 2]] if capture else [])
    # Actor, critic, reward, two flags, plus reset observations and tensor info if present.
    expected = (7 if capture else 5) + int(tensor_info)
    assert imports.call_count == (expected if jax_arrays else 0)
    for key, factor in (("actor_obs", 1), ("critic_obs", 2)):
        current = np.array([100, 2, 300]) * factor
        successor = np.array([1, 2, 3]) * factor if capture else current
        np.testing.assert_array_equal(obs[key][:, 0], successor)
        np.testing.assert_array_equal(env.current_obs()[key][:, 0], current)
    np.testing.assert_array_equal(reward, [1, 2, 3])
    np.testing.assert_array_equal(terminated, [True, False, False])
    np.testing.assert_array_equal(truncated, [False, False, True])
    if tensor_info:
        np.testing.assert_array_equal(info["nested"][0], [1, 2, 3])
        assert info["nested"][1] == "label"
    else:
        assert info == {}


@pytest.mark.parametrize("jax_arrays", [False, True])
def test_mjlab_native_reset_preserves_training_across_evaluation(jax_arrays):
    # Author: ksjung (tinker495). Reusing the on-policy simulator for evaluation must
    # leave training identical to an uninterrupted run, including the next random reset.
    pytest.importorskip("mjlab")
    builder, _ = get_env_builder(
        "Mjlab-Cartpole-Balance",
        "mjlab",
        device="cpu",
        episode_length=4,
        reuse_for_eval=True,
        jax_arrays=jax_arrays,
    )
    action = np.array([[0.25], [-0.5]], dtype=np.float32)

    def rollout(evaluate):
        prepared = builder.prepare_envs(num_workers=2, seed=42, capture_terminal_obs=False)
        env = prepared.env
        try:
            assert env is prepared.eval_env
            assert env.env.cfg.auto_reset is True
            transitions = []
            for step in range(1, 10):
                env.step(action)
                if evaluate and step == 5:
                    # Keep a training result pending and the first episode's metrics unflushed.
                    with env.evaluation_context():
                        assert env.env.cfg.auto_reset is True
                        env.reset(seed=99)
                        for _ in range(4):
                            env.step(-action)
                            env.get_result()
                    assert env.env.cfg.auto_reset is True
                obs, reward, terminated, truncated, _ = env.get_result()
                np.testing.assert_array_equal(truncated, [step % 4 == 0] * 2)
                transitions.append((obs, reward, terminated, truncated, env.current_obs()))
            logger = SimpleNamespace(log_metric=Mock())
            env.log_metrics(logger, len(transitions))
            assert logger.log_metric.called
            return transitions, [call.args for call in logger.log_metric.call_args_list]
        finally:
            env.close()

    def assert_same_bits(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()

    reference, metrics = rollout(evaluate=False)
    actual, logged = rollout(evaluate=True)
    jax.tree.map(assert_same_bits, actual, reference)
    np.testing.assert_equal(logged, metrics)


@pytest.mark.parametrize("jax_arrays", [True, False])
def test_isaac_native_reset_still_invalidates_caches_and_logs(monkeypatch, jax_arrays):
    from test_isaaclab_env import FakeIsaacEnv, make_adapter

    fake = FakeIsaacEnv(bound=0.5)
    env = make_adapter(fake, jax_arrays=jax_arrays, capture_terminal_obs=False)
    caches = vars(fake.scene.articulations["robot"].data)
    for cache in caches.values():
        cache.timestamp = 10.0
    clone = torch.Tensor.clone

    # Only the post-reset observation needs a clone for direct DLPack.
    positions = []

    def check_clone(value, *args, **kwargs):
        if value.data_ptr() == fake.position.data_ptr():
            positions.append(value[0, 0].item())
        return clone(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", check_clone)
    compute = Mock(wraps=fake.observation_manager.compute)
    monkeypatch.setattr(fake.observation_manager, "compute", compute)
    monkeypatch.setattr(torch_env, "_merge_reset_rows", Mock(side_effect=AssertionError))
    env.step(np.array([[1.0], [0.25], [0.0]], np.float32))
    obs, *_ = env.get_result()
    compute.assert_called_once_with()
    assert positions == ([100.0] if jax_arrays else [])
    assert env._terminal is None
    assert obs is env.current_obs()
    np.testing.assert_array_equal(obs["unified_policy"][:, 0], [100, 0.25, 0])
    assert all(cache.timestamp == -1 for cache in caches.values())
    rows = isaaclab_env._MetricRows()
    env.log_metrics(rows, 7)
    assert rows.rows == [("rollout/resets", 1.0, 7)]


@pytest.mark.parametrize("algo", [A2C, PPO])
@pytest.mark.parametrize("kind", ["builder", "legacy"])
def test_on_policy_setup_negotiates_capture(monkeypatch, algo, kind):
    from test_isaaclab_env import make_adapter

    calls = []

    def make_env(*, capture_terminal_obs=True, **options):
        calls.append(capture_terminal_obs)
        return make_adapter(jax_arrays=False, capture_terminal_obs=capture_terminal_obs)

    monkeypatch.setattr(isaaclab_env, "make_isaaclab_env", make_env)
    builder, _ = get_env_builder("Fake", "isaaclab")
    prepare = builder.prepare_envs
    if kind == "legacy":

        def legacy(*, num_workers, seed):
            return prepare(num_workers=num_workers, seed=seed)

        builder = SimpleNamespace(prepare_envs=legacy)

    learner = algo.__new__(algo)
    learner.env_builder, learner.num_workers, learner.seed = builder, 3, 42
    learner.get_env_setup()
    try:
        assert calls == [kind == "legacy"]
        assert learner.worker_size == 3
    finally:
        learner.env.close()
        learner.eval_env.close()


@pytest.mark.parametrize("jax_arrays", [False, True])
@pytest.mark.parametrize("mismatch", ["shape", "dtype"])
def test_mjlab_rejects_incompatible_reset_fields(jax_arrays, mismatch):
    # A partial reset must neither overwrite adjacent packet bytes nor silently
    # broadcast or promote device fields when merging rows.
    env = mjlab_env.MjlabVectorizedEnv("fake", FakeMjlab(), torch, jax_arrays=jax_arrays)
    transition, _ = mixed_step(False)
    ids = transition[0]["ids"]
    wrong = {**transition[0], "ids": ids[:1] if mismatch == "shape" else ids.short()}
    with pytest.raises(ValueError, match="shape or dtype"):
        env._transfer(*transition[:4], reset=lambda: wrong)


def test_builder_error_is_not_retried():
    # A real failure during simulator startup must propagate without starting twice.
    prepare = Mock(side_effect=TypeError("simulator failed"))
    learner = A2C.__new__(A2C)
    learner.env_builder = SimpleNamespace(prepare_envs=prepare)
    learner.num_workers, learner.seed = 3, 42
    with pytest.raises(TypeError, match="simulator failed"):
        learner.get_env_setup()
    prepare.assert_called_once_with(num_workers=3, seed=42, capture_terminal_obs=False)
