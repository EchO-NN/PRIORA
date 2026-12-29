"""Exercise optional integrations with no provider or simulator access."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from priora.core import jev, physical_check
from priora.robocoliseum import link
from priora.robocoliseum.catalog import inventory


def test_checkpoint_margin_and_ambiguous_results(tmp_path, monkeypatch):
    monkeypatch.setattr(physical_check, "KEY_FILE", tmp_path / "missing")
    monkeypatch.setenv("RUA_JEV", "1")
    assert not jev.available()
    physical_check.KEY_FILE.write_text("placeholder")
    assert jev.available()
    monkeypatch.setenv("RUA_JEV", "0")
    assert not jev.available()
    for p, expected in [(0.55, "pass_state"), (0.54, "unclear")]:
        answer = {
            "choice": "pass_state",
            "probabilities": {"pass_state": p, "fail_state": 1 - p, "unclear": 0},
        }
        response = {"model": physical_check.MODEL, "answers": {"physical": answer}}
        assert physical_check._decision(response)["verdict"] == expected


@pytest.mark.parametrize("backend", ["libuipc", "mujoco", "newton", "isaac"])
def test_launcher_routes(backend, tmp_path, monkeypatch):
    task, route = next(
        (k, v) for k, v in inventory().items() if v["backend"] == backend
    )
    args = SimpleNamespace(
        task=task,
        policy="gpt",
        instances=1,
        instance=0,
        public_tail=False,
        rubik_seed=0,
    )
    monkeypatch.setenv("GENIESIM_ASSETS_SRC", str(tmp_path))
    monkeypatch.setenv("RUA_GENIE_ROOT", str(tmp_path))
    cmd = link.command(route, args, tmp_path, 4321)
    if backend == "mujoco":
        assert Path(cmd[1]).name == "record_history.py"
        assert "--benchmark.infer_host=127.0.0.1:4321" in cmd
    elif backend == "libuipc":
        assert Path(cmd[1]).name == "native_tail.py"
        assert "--infer-host=127.0.0.1:4321" in cmd
    else:
        assert cmd[1:4] == ["benchmark", "run", task]
    assert "--benchmark.record=true" in cmd


def test_libuipc_overlay_is_temporary_and_local(tmp_path, monkeypatch):
    package = tmp_path / "source/geniesim_benchmark/src/geniesim_benchmark"
    runner = package / "libuipc/runner.py"
    runner.parent.mkdir(parents=True)
    runner.write_text("# upstream")
    config = runner.with_name("config.py")
    config.write_text("# unchanged")
    env = {"RUA_GENIE_ROOT": str(tmp_path)}

    def fake_patch(cmd, **kwargs):
        assert "--fuzz=0" in cmd and cmd[-1] == str(runner)
        assert b"policy_finish" in kwargs["input"]
        Path(cmd[cmd.index("-o") + 1]).write_text("# overlay")

    monkeypatch.setattr(subprocess, "run", fake_patch)
    link.prepare_libuipc(tmp_path / "private", env)
    updated = Path(env["RUA_FINISH_RUNNER"])
    assert updated.read_text() == "# overlay" and runner.read_text() == "# upstream"
    assert updated.with_name("config.py").samefile(config)
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "private")
