"""Offline regression checks for the packaged controller, without simulator assets."""

import csv
import json
from collections import Counter
from pathlib import Path

import msgpack
import numpy as np
import pytest
from websockets.sync.client import connect

from priora.core.controller import decide
from priora.core.robot_depth import correct
from priora.robocoliseum.__main__ import main
from priora.robocoliseum.catalog import inventory
from priora.robocoliseum.link import receipt
from priora.robocoliseum.review import make
from priora.robocoliseum.session import Session

MOBILE = "g2crsb90d_wbc_open_the_door"


def test_routes_match_public_results(capsys):
    routes = inventory()
    main(["list"])
    assert len(capsys.readouterr().out.splitlines()) == len(routes) == 50
    assert Counter(r["backend"] for r in routes.values()) == {
        "isaac": 45,
        "newton": 1,
        "libuipc": 3,
        "mujoco": 1,
    }
    assert Counter(k.split("_")[1] for k in routes) == {
        "dexmanip": 10,
        "finemanip": 8,
        "wbc": 8,
        "crsemb": 24,
    }
    with (Path(__file__).parents[2] / "website/robocoliseum/results.csv").open() as f:
        assert {r["task"] for r in csv.DictReader(f)} == routes.keys()


def observation():
    return {
        "prompt": "Inspect <item>",
        "episode_idx": 1,
        "robot_type": "g2a_sim",
        "ee_type": "zhiyuan_gripper_ctek90d",
        "images": {
            "head": {
                "encoding": "JPEG",
                "image_data": b"test",
                "calibration": {"fx": 4},
            },
            "head_depth": {"encoding": "RAW_UINT16", "image_data": b"depth"},
        },
        "states": {
            "chassis_states": [0.0] * 3,
            "arm_joint_states": [0.0] * 14,
            "gripper_states": [0.0] * 2,
        },
    }


def test_probe_round_trip(tmp_path, monkeypatch):
    # A simulated Genie Sim client exercises both loopback endpoints and the receipt.
    def runner(argv, **kwargs):
        port = int(
            next(arg for arg in argv if arg.startswith("--infer-host=")).split(":")[-1]
        )
        out = Path(
            next(
                a.split("=", 1)[1]
                for a in argv
                if a.startswith("--benchmark.output_dir=")
            )
        )
        assert (
            "--benchmark.record=false" in argv and "--benchmark.instance_ids=3" in argv
        )
        assert "OPENAI_API_KEY" not in kwargs["env"]
        with connect(f"ws://127.0.0.1:{port}", proxy=None) as client:
            for done in (False, False, True):
                p = dict(observation(), episode_done=done)
                client.send(msgpack.packb({"params": p}, use_bin_type=True))
                result = msgpack.unpackb(client.recv(), raw=False)["result"]
                assert bool(result.get("episode_done")) == done
        out.mkdir()
        (out / "result.json").write_text('{"success":false}')
        (out / "checkpoint_manifest.json").write_text(
            json.dumps(
                {
                    "plan": [1],
                    "completed": [1],
                    "skipped": [],
                    "result_file": "result.json",
                }
            )
        )
        from subprocess import CompletedProcess

        return CompletedProcess(argv, 0)

    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setattr("priora.robocoliseum.link.subprocess.run", runner)
    main([MOBILE, "--instance", "3", "--output-root", str(tmp_path), "--capture"])
    (run,) = tmp_path.iterdir()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["verification_only"] and summary["all_committed"]
    assert summary["chunks"] == 2 and summary["terminals"] == 1
    assert b"head_depth" not in (run / "1.msgpack").read_bytes()
    make(run)
    assert "Inspect &lt;item&gt;" in (run / "review.html").read_text()


def test_missing_result_is_not_success(tmp_path):
    assert receipt(tmp_path)["committed"] == 0


def test_hold_on_finish(monkeypatch, tmp_path):
    class FinishOnly:
        def __init__(self, *args):
            pass

        def act(self, m, p, n, remaining):
            args = {"observation": n}
            packet, _ = decide(m, p, n, "finish", args)
            return "finish", args, packet

        def close(self):
            pass

    monkeypatch.setattr("priora.core.controller.Controller", FinishOnly)
    session = Session(inventory()[MOBILE], tmp_path, "gpt", 2)
    result = session.on_frame(observation())["result"]
    assert result["episode_done"]
    assert result["wheels"]["values"] == [[0.0] * 3] * 1000
    assert result["left_arm"]["values"] == [[0.0] * 7] * 1000


@pytest.mark.parametrize(
    "args",
    [["--instance", "10"], ["--instances", "3"], ["--public-tail"], ["--chunks", "0"]],
)
def test_reject_wrong_plan(args):
    with pytest.raises(SystemExit) as exc:
        main([MOBILE, *args])
    assert exc.value.code == 2


def test_correction_decays_beyond_robot():
    pred = np.full((64, 128), 0.75, dtype="f4")
    ref = np.full_like(pred, 0.6)
    ref[:, 64:] = np.inf
    pred[:, 64:] = 3.0
    result, meta = correct(pred, ref)
    assert meta["calibrated"]
    np.testing.assert_allclose(result[30, 30], 0.6, atol=1e-6)
    assert 2.9 < result[30, 96] < 3


def test_native_ik_runs_the_adapter_helper(sample, monkeypatch):
    """The shared preflight must delegate non-chain arms to the simulator adapter."""
    from types import SimpleNamespace

    from priora.core.preflight import check
    from priora.robocoliseum import native_ik
    from priora.robocoliseum.actions import Motion

    obs = sample()
    m = Motion(inventory()["g2op_crsemb_pour_50ml_into_graduated_cylinder"], obs)
    arms = ("left_arm", "right_arm")
    packet = {
        "result": {
            arm: {"kind": "EEF_ABS", "values": [[0.3, y, 0.8, 0, 0, 0, 1]]}
            for arm, y in zip(arms, (0.12, -0.12))
        }
    }

    def run(argv, **kwargs):
        assert Path(argv[1]).samefile(Path(native_ik.__file__).with_name("check_ik.py"))
        request = json.loads(kwargs["input"])
        assert request["seed"] == obs["states"]["arm_joint_states"]
        np.testing.assert_allclose(request["transform"], np.eye(4))
        result = {"joints": [[0.1] * 7 + [0.2] * 7]}
        return SimpleNamespace(returncode=0, stdout="RUA_RESULT=" + json.dumps(result))

    monkeypatch.setattr(native_ik.subprocess, "run", run)
    output = check(m, obs, packet)["result"]
    for arm, value in zip(arms, (0.1, 0.2)):
        assert output[arm] == {"kind": "JOINT_ABS", "values": [[value] * 7]}
