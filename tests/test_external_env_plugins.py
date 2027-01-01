"""External task and observation contracts at the environment boundary.

Author: OpenAI Codex. External tasks must register before lookup in every process.
Expected keys follow jaxbl.core.env_protocols, and values are the counters and
constants of the independent Gym fixture below. No simulator or GPU is needed.
"""

import sys
from contextlib import closing
from functools import partial
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from env_builder import get_env_builder
from env_builder import isaaclab_env as isaac
from env_builder import mjlab_env
from env_builder.env_builder import get_env_info
from env_builder.env_plugins import load_env_plugins
from env_builder.observations import normalize_observation, normalize_observation_space
from experiments.cli._validation import parse_runner_args
from experiments.cli.exp import RUNNERS, _iter_commands
from jaxbl.core.env_protocols import VectorizedEnv, make_env_info


class Counter(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, task_id, actor, render_mode=None):
        # This lookup also requires registration in each spawned Gym worker.
        gym.spec(task_id)
        self.render_mode = render_mode
        self.actor = actor
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,))
        self.observation_space = gym.spaces.Dict(
            {actor: gym.spaces.Box(0.0, 10.0, (1,)), "critic": gym.spaces.Box(0.0, 10.0, (2,))}
        )

    def observation(self):
        return {
            self.actor: np.array([self.t], np.float32),
            "critic": np.array([8, 9], np.float32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation(), {}

    def step(self, action):
        self.t += 1
        return self.observation(), 1.0, False, self.t == 2, {}

    def render(self):
        return np.full((2, 2, 3), self.t, dtype=np.uint8)


# Author: OpenAI Codex. Neither rendering nor worker count may expose privileged data.
@pytest.mark.parametrize("actor", ["actor", "policy"])
@pytest.mark.parametrize("share,actor_key", [(False, "actor_obs"), (True, "unified_obs")])
def test_gym_single_and_spawned_workers_agree(tmp_path, monkeypatch, actor, share, actor_key):
    name = f"counter_{actor}_{share}"
    task_id = f"Test-{name}-v0"
    source = f"""import gymnasium as gym
def register_all(backend):
    assert backend == 'gymnasium'
    assert '{task_id}' not in gym.registry
    gym.register('{task_id}', entry_point='{__name__}:Counter',
                 kwargs={{'actor': '{actor}', 'task_id': '{task_id}'}})
"""
    (tmp_path / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    builder, _ = get_env_builder(task_id, env_module=name, share_actor_obs=share)
    shapes = {actor_key: [1], "critic_obs": [2]}
    try:
        with closing(builder(2, seed=3)) as vector, closing(builder(1, "rgb_array")) as single:
            assert vector.get_info()["observation_space"] == shapes
            assert get_env_info(single, task_id)["observation_space"] == shapes
            first, _ = single.reset()
            assert single.observation_space.contains(first)
            np.testing.assert_array_equal(first[actor_key], [0])
            np.testing.assert_array_equal(vector.current_obs()[actor_key], [[0], [0]])
            vector.step(np.zeros((2, 1), np.float32))
            batch = vector.get_result()[0]
            obs = single.step(np.zeros(1, np.float32))[0]
            assert batch.keys() == obs.keys() == shapes.keys()
            np.testing.assert_array_equal(obs[actor_key], [1])
            np.testing.assert_array_equal(obs["critic_obs"], [8, 9])
            np.testing.assert_array_equal(batch[actor_key], [[1], [1]])
            np.testing.assert_array_equal(batch["critic_obs"], [[8, 9], [8, 9]])
            np.testing.assert_array_equal(single.render(), np.ones((2, 2, 3), np.uint8))
    finally:
        gym.registry.pop(task_id, None)
        sys.modules.pop(name, None)


# Author: OpenAI Codex. Shared extras retain their paths, and explicit selection wins.
def test_nested_roles_and_selected_subtrees():
    obs = {
        "actor": {"joint": np.ones(3)},
        "critic": {"pen": np.ones(4)},
        "time": np.ones(1),
    }
    assert normalize_observation_space(obs) == {
        "actor_joint": [3],
        "critic_pen": [4],
        "unified_time": [1],
    }
    assert set(normalize_observation(obs, share_actor_obs=True)) == {
        "unified_joint",
        "critic_pen",
        "unified_time",
    }
    assert normalize_observation_space(obs, "actor.joint") == {"unified_actor.joint": [3]}
    assert set(normalize_observation({"policy": np.ones(1)})) == {"unified_policy"}


# Author: OpenAI Codex. Sharing must fail clearly instead of dropping or overwriting inputs.
def test_invalid_sharing():
    with pytest.raises(ValueError, match="requires actor and critic"):
        get_env_builder("Pendulum-v1", share_actor_obs=True)[0]()
    with pytest.raises(ValueError, match="produced twice"):
        normalize_observation(dict(actor=[1], critic=[2], obs=[3]), share_actor_obs=True)
    with pytest.raises(ValueError, match="drop observation_key"):
        get_env_builder("Test-v0", observation_key="actor", share_actor_obs=True)


# Author: OpenAI Codex. One installed hook may also be named explicitly, but must only
# register once per backend. An unrelated backend's plugin must never even be imported.
def test_entry_points_are_lazy_and_scoped(tmp_path, monkeypatch):
    dist = tmp_path / "external_task-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: external-task\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(
        "[jaxbl.env_plugins]\ncommon = external_task:register_all\n"
        "isaaclab.other = missing_simulator:register\n"
    )
    calls = []
    monkeypatch.setitem(sys.modules, "external_task", SimpleNamespace(register_all=calls.append))
    monkeypatch.syspath_prepend(str(tmp_path))
    get_env_builder("Unregistered-v0", "isaaclab", env_module="missing_simulator")
    assert calls == []
    load_env_plugins("gymnasium")
    load_env_plugins("gymnasium", "external_task")
    load_env_plugins("mjlab")
    assert calls == ["gymnasium", "mjlab"]


# Author: OpenAI Codex. A plain module supplied in YAML may register on import alone.
# Unknown modules must fail at import, before Gym's fallback for unknown task IDs.
def test_scalar_sweep_module_registers_on_import(tmp_path, monkeypatch):
    (tmp_path / "import_only.py").write_text(
        "import gymnasium as gym\n"
        "gym.register('Test-Import-v0',entry_point='gymnasium.envs.classic_control:CartPoleEnv')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = {
        "runner": "pg",
        "category": "test",
        "runtime": {"xvfb": False},
        "base": {"env": "Test-Import-v0", "env_module": "import_only"},
    }
    (command,) = _iter_commands(config)
    runner = RUNNERS["pg"]
    builder, _ = runner.build_env(parse_runner_args(runner, command[3:]))
    assert "Test-Import-v0" not in gym.registry
    try:
        with closing(builder()) as env:
            assert env.action_space.n == 2
    finally:
        gym.registry.pop("Test-Import-v0", None)
        sys.modules.pop("import_only", None)
    with pytest.raises(ModuleNotFoundError, match="no_such_external_task"):
        get_env_builder("Test-Import-v0", env_module="no_such_external_task")[0]()


# Author: OpenAI Codex. Every family must propagate lists and repeated or CSV module flags,
# including defaults from the environment, without running plugin code during preflight.
@pytest.mark.parametrize("family", RUNNERS)
def test_sweep_and_direct_module_sources(family, monkeypatch):
    calls = []

    def register(name, backend):
        calls.append((name, backend))

    for name in ("default_task", "first_task", "second_task", "third_task"):
        plugin = SimpleNamespace(register_all=partial(register, name))
        monkeypatch.setitem(sys.modules, name, plugin)
    monkeypatch.setenv("JAXBL_ENV_MODULES", "default_task, first_task")
    config = {
        "runner": family,
        "category": "test",
        "runtime": {"xvfb": False},
        "base": {"env": "CartPole-v1", "env_module": ["first_task,second_task", "third_task"]},
    }
    if family == "dpg":
        config["base"]["algo"] = "FlashSAC"
    (command,) = _iter_commands(config)
    assert command.count("--env_module") == 2
    runner = RUNNERS[family]
    args = parse_runner_args(runner, command[3:])
    builder, _ = runner.build_env(args)
    assert calls == []
    with closing(builder()):
        assert calls == [
            ("default_task", "gymnasium"),
            ("first_task", "gymnasium"),
            ("second_task", "gymnasium"),
            ("third_task", "gymnasium"),
        ]


# Author: OpenAI Codex. The three runners that expose the shared observation option
# must permit it on Gymnasium, while a single selected path cannot supply two roles.
@pytest.mark.parametrize("family", ["dpg", "pg", "qnet"])
def test_gym_sharing_cli(family):
    flags = ["--env", "External-v0", "--env_share_actor_obs"]
    assert parse_runner_args(RUNNERS[family], flags).env_share_actor_obs
    with pytest.raises(SystemExit):
        parse_runner_args(RUNNERS[family], [*flags, "--env_observation_key", "actor"])


# Author: OpenAI Codex. Exercise registration order up to the first simulator config
# lookup without invoking a simulator. Isaac extensions need the running application.
@pytest.mark.parametrize("backend", ["mjlab", "isaaclab"])
def test_registration_precedes_config_lookup(backend, monkeypatch):
    events = []

    class Lookup(Exception):
        pass

    def lookup(task, **kwargs):
        events.append(task)
        raise Lookup

    def install(name, **attrs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    install("task_plugin", hook=events.append)
    install("torch")
    if backend == "mjlab":
        install("mjlab", tasks=SimpleNamespace())
        install("mjlab.tasks")
        install("mjlab.tasks.registry", load_env_cfg=lookup)
        install("mjlab.envs", ManagerBasedRlEnv=object)
        factory = mjlab_env.make_mjlab_env
    else:
        for check in ("_check_installation", "_check_memory", "_check_cuda"):
            monkeypatch.setattr(isaac, check, lambda *args: None)
        monkeypatch.setattr(isaac, "_launch_app", lambda device: events.append("app"))
        install("isaaclab.envs", ManagerBasedRLEnv=object, ManagerBasedRLEnvCfg=object)
        install("isaaclab.utils.assets", check_file_path=None)
        install("isaaclab_tasks.utils.parse_cfg", parse_env_cfg=lookup)
        factory = isaac.make_isaaclab_env
    with pytest.raises(Lookup):
        factory("External-v0", worker_num=2, env_module="task_plugin:hook")
    assert events == (["app"] if backend == "isaaclab" else []) + [backend, "External-v0"]


def _evaluation_factory(*, env_module, for_evaluation, **options):
    assert for_evaluation
    load_env_plugins("isaaclab", env_module)
    return _EvaluationFixture()


class _EvaluationFixture(VectorizedEnv):
    def get_info(self):
        return make_env_info(
            {"unified_obs": [1]}, [1], "continuous", env_id="External-v0", worker_num=2
        )

    def current_obs(self):
        return {"unified_obs": np.ones((2, 1))}

    def close(self):
        pass


# Author: OpenAI Codex. A fresh Isaac evaluation process must receive the same module
# names as the trainer. The file is written only by the child registration hook.
def test_isaac_evaluation_loads_the_module_in_the_child(tmp_path, monkeypatch):
    marker = tmp_path / "backend"
    (tmp_path / "child_plugin.py").write_text(
        f"from pathlib import Path\ndef register_all(backend): Path({str(marker)!r}).write_text(backend)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        isaac,
        "IsaacLabEvaluationEnv",
        partial(isaac.IsaacLabEvaluationEnv, make_env=_evaluation_factory),
    )
    monkeypatch.setattr(isaac, "make_isaaclab_env", lambda **kwargs: _EvaluationFixture())
    builder, _ = get_env_builder("External-v0", "isaaclab", env_module=["child_plugin"])
    prepared = builder.prepare_envs(2)
    with closing(prepared.eval_env) as evaluation:
        assert not marker.exists()
        evaluation.current_obs()
        assert marker.read_text() == "isaaclab"
