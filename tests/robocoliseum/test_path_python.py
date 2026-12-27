"""Actual sandbox and simulated tool loop, without a live account or simulator."""

import json

import pytest

from priora.robocoliseum.actions import Motion
from priora.robocoliseum.catalog import inventory
from priora.robocoliseum.controller import (
    Controller,
    decide,
    dispatch_limit_guide,
    observation,
    specs,
)
from priora.robocoliseum.path_python import Plans, calculate, check_points


@pytest.mark.parametrize("cap", [256, 32])
def test_step_limit_is_per_dispatch_only(sample, cap):
    p = sample()
    p["action_contract"] = {"max_chunk_size": cap}
    m = Motion(inventory()["g2crsb90d_wbc_open_the_door"], p)
    guide = dispatch_limit_guide(m.cap)
    assert f"max_steps={cap}" in guide and "not the episode" in guide
    tools = {s["name"]: s["description"] for s in specs(m, p)}
    for name in ("write_upper", "drive_base", "move_together"):
        assert f"{cap} steps per dispatch" in tools[name]
    assert "cumulative motion" in tools["finish"]

    def waypoint(steps):
        return {"steps": steps, "right_arm": m.q["right_arm"].tolist()}

    for n in (1, 2):
        state = json.loads(observation(m, p, n, 100000 - n)[0]["text"])
        assert state["max_steps"] == cap
        assert "not the episode limit" in state["max_steps_scope"]
        packet = m.upper(mode="joint", points=[waypoint(cap - 1), waypoint(1)])
        assert len(packet["result"]["right_arm"]["values"]) == cap
    with pytest.raises(ValueError, match="Expected an integer"):
        m.upper(mode="joint", points=[waypoint(cap), waypoint(1)])


def test_default_and_baseline(monkeypatch, frame):
    monkeypatch.delenv("RUA_PYTHON", raising=False)
    normal = {s["name"] for s in specs(*frame)}
    assert "python" in normal
    monkeypatch.setenv("RUA_PYTHON", "0")
    baseline = {t["name"]: t for t in specs(*frame)}
    assert set(baseline) == normal - {"python"}
    assert (
        baseline["write_upper"]["inputSchema"]["properties"]["points"]["type"]
        == "array"
    )
    monkeypatch.setenv("RUA_PYTHON", "1")
    assert {s["name"] for s in specs(*frame)} == normal


def test_worker_geometry_and_scope(frame):
    m, p = frame
    state = json.loads(observation(m, p, 2, None)[0]["text"])
    code = """
from scipy.interpolate import CubicSpline
print(rgb["head"].shape, cv2.cvtColor(rgb["head"], cv2.COLOR_RGB2GRAY).shape, spatial[0])
xyz=np.array(state['eef_xyz_rpy_deg']['right_arm'][:3])
dz=CubicSpline([0, 1, 2],[0, 0.01, 0.0])
points=[{'steps': np.int64(4), 'right_arm': xyz+[0.,0.,dz(i)]} for i in range(3)]
"""
    plans = Plans(2)
    plans.spatial = [12345]
    ans = plans.run(m, p, state, {"observation": 2, "code": code})
    assert ans["output"].strip() == "(480, 640, 3) (480, 640) 12345"
    assert ans["steps"] == 12
    args = {"points": ans["plan"]}
    assert plans.resolve(args)[0]["points"][1]["right_arm"][2] == pytest.approx(
        state["eef_xyz_rpy_deg"]["right_arm"][2] + 0.01
    )
    with pytest.raises(ValueError):
        Plans(3).resolve(args)
    with pytest.raises(ValueError):
        plans.run(m, p, state, {"observation": 1, "code": code})


def test_repeated_motion_shares_base_timeline(sample):
    p = sample()
    m = Motion(inventory()["g2crsb90d_wbc_open_the_door"], p)
    plans = Plans(1)
    state = json.loads(observation(m, p, 1, 100)[0]["text"])
    code = """
start = np.array(state['eef_xyz_rpy_deg']['right_arm'][:3])
points = [dict(steps=6, right_arm=start+[0.,0.,dz]) for dz in [.005,0.]*3]
"""
    token = plans.run(m, p, state, {"observation": 1, "code": code})["plan"]
    args, _ = plans.resolve(
        {
            "observation": 1,
            "mode": "eef",
            "points": token,
            "base": {"dx": 0.01, "dy": 0, "yaw_deg": 0},
        }
    )
    packet, _ = decide(m, p, 1, "move_together", args)
    rows = packet["result"]["right_arm"]["values"]
    assert len(rows) == len(packet["result"]["wheels"]["values"]) == 36
    z = state["eef_xyz_rpy_deg"]["right_arm"][2]
    assert [pt[2] for pt in rows[5::6]] == pytest.approx([z + 0.005, z] * 3)


def test_wuji_program_still_requires_hand_preview(sample, monkeypatch):
    monkeypatch.setattr("priora.robocoliseum.wuji.convert", lambda side, v, **kwargs: v)
    monkeypatch.setattr("priora.robocoliseum.wuji.describe", lambda m: {})
    p = sample(hand=True)
    m = Motion(inventory()["g2crsbwuji_dexmanip_rubik_cube_solve"], p)
    with pytest.raises(ValueError, match="reviewed hand ID"):
        check_points(m, [{"steps": 3, "right_hand": [0.0] * 20}])
    plans = Plans(1)
    state = m.state()
    code = "points=[dict(steps=4, right_hand='H1-999')]"
    token = plans.run(m, p, state, {"observation": 1, "code": code})["plan"]
    args, _ = plans.resolve({"observation": 1, "mode": "joint", "points": token})
    with pytest.raises(ValueError, match="preview_hand ID"):
        decide(m, p, 1, "write_upper", args)


@pytest.mark.parametrize(
    "code",
    [
        "import socket; socket.socket()",
        "import subprocess; subprocess.run(['/rt/bin/python3.13', '-V'])",
        "open('/runs')",
        "open('/tmp/file','w')",
        "import os; os.environ['PRIVATE_TEST_VAR']",
        "open('/proc/self/environ')",
    ],
)
def test_no_external_access(code, monkeypatch):
    monkeypatch.setenv("PRIVATE_TEST_VAR", "private")
    with pytest.raises(ValueError, match="Error"):
        calculate(code, {}, {"images": {}}, [])


@pytest.mark.parametrize(
    "wp",
    [
        {"steps": 0, "right_arm": [0] * 3},
        {"steps": 1, "right_arm": [0, 1, float("nan")]},
        {"steps": 200, "right_arm": [0] * 3},
        {"steps": 1, "right_arm": ["0"] * 3},
        {"steps": 1, "other": [0] * 3},
    ],
)
def test_invalid(frame, wp):
    with pytest.raises(ValueError):
        check_points(frame[0], [wp, wp])


def test_generated_plan_is_checked(monkeypatch, frame):
    monkeypatch.setenv("RUA_PYTHON", "1")
    m, p = frame
    events = []
    replies = []
    calls = iter(
        [
            ("python", {"code": "points=[dict(steps=7,right_arm=[0.5,0,0.9])]"}),
            ("write_upper", {"mode": "eef", "points": "P1-1", "goal_confirmed": True}),
            ("write_upper", {"mode": "eef", "points": "P1-1", "goal_confirmed": True}),
        ]
    )

    class Transport:
        def reply(self, request, data):
            replies.append(data)

        def next_message(self, timeout):
            name, args = next(calls)
            return {
                "method": "item/tool/call",
                "id": len(replies),
                "params": {
                    "threadId": "t",
                    "turnId": "u",
                    "tool": name,
                    "arguments": dict(args, observation=1),
                },
            }

    tried = []

    def check(m, p, packet):
        tried.append(packet)
        if len(tried) == 1:
            raise ValueError("IK rejected")
        return packet

    monkeypatch.setattr("priora.robocoliseum.preflight.check", check)
    c = Controller.__new__(Controller)
    c.thread, c.turn, c.pending, c.estimator = "t", "u", "last", None
    c.allowed = {"python", "write_upper"}
    c.t = Transport()
    c.log = lambda name, **kwargs: events.append((name, kwargs))
    name, args, packet = c.act(m, p, 1, 10)
    assert name == "write_upper" and len(tried) == 2
    assert packet["result"]["right_arm"]["values"][-1][:3] == [0.5, 0, 0.9]
    assert args["points"][0]["steps"] == 7
    assert [nm for nm, _ in events if nm != "history"] == [
        "read",
        "rejected",
        "motion_schedule",
        "plan_used",
    ]
    assert replies[-1]["success"] is False
