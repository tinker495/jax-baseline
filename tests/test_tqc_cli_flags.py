"""Regression tests for TQC command-line options in issue #177."""

import pytest

from experiments.cli._validation import parse_runner_args
from experiments.cli.dpg import ALGOS, DPG_RUNNER
from jaxbl.DDPG import base_class
from jaxbl.TQC.tqc import TQC


def tqc_kwargs(*options):
    args = parse_runner_args(DPG_RUNNER, ["--algo", "TQC", *options])
    return ALGOS["TQC"].build(args)


# Author: ksjung (tinker495). TQC shares SAC's sigma and period defaults but keeps
# its own automatic entropy coefficient when the user omits --ent_coef.
def test_tqc_defaults():
    kwargs = tqc_kwargs()
    assert kwargs["sigma_target"] == 0.15
    assert kwargs["actor_update_period"] == 2
    assert kwargs["ent_coef"] == "auto"


# Author: ksjung (tinker495). The validator rejected these SAC options as unused
# by TQC. Both must reach its constructor with their exact command-line values.
def test_tqc_accepts_and_forwards_sac_options():
    kwargs = tqc_kwargs("--sigma_target", "0.089016", "--actor_update_period", "1")
    assert kwargs["sigma_target"] == 0.089016
    assert kwargs["actor_update_period"] == 1


# Author: ksjung (tinker495). An explicit temperature must override TQC's default.
def test_tqc_accepts_explicit_entropy_coefficient():
    assert tqc_kwargs("--ent_coef", "auto_0.1")["ent_coef"] == "auto_0.1"


# Author: ksjung (tinker495). Actor periods must be positive even when the
# selected algorithm accepts the option.
@pytest.mark.parametrize("period", ["0", "-1"])
def test_tqc_rejects_nonpositive_actor_period(period, capsys):
    with pytest.raises(SystemExit) as error:
        tqc_kwargs("--actor_update_period", period)
    assert error.value.code == 2
    assert "--actor_update_period must be a positive integer" in capsys.readouterr().err


# Author: ksjung (tinker495). With sigma = exp(-1) / sqrt(2*pi*e), Gaussian
# entropy is -1 per action dimension. SAC counts updates from step one.
def test_tqc_applies_target_entropy_and_updates_actor_every_step(monkeypatch):
    monkeypatch.setattr(
        base_class,
        "get_local_env_info",
        lambda *args, **kwargs: (None, None, {"obs": (3,)}, (6,), 1, "SingleEnv"),
    )
    kwargs = tqc_kwargs(
        "--sigma_target",
        "0.08901605491595148",
        "--actor_update_period",
        "1",
        "--memory_backend",
        "cpu",
    )
    agent = TQC(None, None, _init_setup_model=False, **kwargs)
    assert agent.target_entropy == pytest.approx(-6.0)
    assert agent._actor_schedule == (1, 1)
