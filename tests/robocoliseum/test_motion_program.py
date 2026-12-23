"""Recheck the natural controller tool path with synthetic sensor packets and scripted RPC."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from priora.robocoliseum import jev
from priora.robocoliseum import motion_program as mp
from priora.robocoliseum.actions import Motion
from priora.robocoliseum.catalog import inventory
from priora.robocoliseum.controller import Controller, decide, specs
from priora.robocoliseum.session import Session


@pytest.fixture(autouse=True)
def options(monkeypatch):
    monkeypatch.delenv("RUA_PYTHON", raising=False)
    monkeypatch.delenv("RUA_JEV", raising=False)
    monkeypatch.setattr(jev, "available", lambda: True)
    # No network access even if a test forgets to set up a fake verdict.
    monkeypatch.setattr(
        jev.physical_check, "query", lambda *a, **kw: pytest.fail("network")
    )


def path(m, count=4):
    start = m.pose["right_arm"][:3]
    return [
        {"right_arm": (start + [0.0, 0.0, 0.005 * i]).tolist(), "steps": 5}
        for i in range(1, count + 1)
    ]


def request(m):
    return {
        "observation": 1,
        "mode": "eef",
        "points": path(m),
        "program": {"kind": "trace"},
        "goal_confirmed": True,
    }


def test_tool_schema_and_baseline(frame, monkeypatch):
    m, p = frame

    def tools():
        return {t["name"]: t["inputSchema"] for t in specs(m, p)}

    t = tools()
    control = t["write_upper"]
    assert set(control["required"]) == {"observation", "points", "mode"}
    assert set(control["properties"]) == {
        "observation",
        "points",
        "mode",
        "program",
        "goal_confirmed",
        "jev_checks",
    }
    assert "program" in t["preview_upper"]["properties"]
    assert "jev_checks" not in t["preview_upper"]["properties"]
    assert (
        "steps" not in control["properties"]["points"]["anyOf"][0]["items"]["required"]
    )
    monkeypatch.setattr(jev, "available", lambda: False)
    assert "jev_checks" not in tools()["write_upper"]["properties"]
    monkeypatch.setenv("RUA_PYTHON", "0")
    baseline = tools()["write_upper"]["properties"]
    assert "program" not in baseline and baseline["points"]["items"]["required"] == [
        "steps"
    ]


def test_loop_absolute_stride_no_mutation(frame):
    m, p = frame
    args = request(m)
    args["program"] = {
        "kind": "loop",
        "repeat": 3,
        "arm": "right",
        "stride_m": [0.001, 0, 0],
    }
    before = deepcopy(args)
    a = {}
    packet, _ = decide(m, p, 1, "write_upper", args, audit=a)
    assert args == before
    assert len(a["points"]) == 12
    rows = packet["result"]["right_arm"]["values"]
    assert len(rows) == 60
    for cycle in range(3):
        np.testing.assert_allclose(
            rows[cycle * 20 + 19][:3],
            np.add(args["points"][-1]["right_arm"], [cycle * 0.001, 0, 0]),
        )
    assert len(packet["result"]["right_arm"]["values"]) == 60


def test_trace_through_knots_and_preview(frame, monkeypatch):
    m, p = frame
    args = request(m)
    seen = []
    upper = m.upper

    def record(**kw):
        packet = upper(**kw)
        seen.append(packet)
        return packet

    monkeypatch.setattr(m, "upper", record)
    preview = dict(args, view="head")
    del preview["mode"], preview["goal_confirmed"]
    img = decide(m, p, 1, "preview_upper", preview)[1]
    assert img[0]["imageUrl"].startswith("data:image/jpeg;")
    with pytest.raises(ValueError, match="goal_confirmed"):
        decide(m, p, 1, "write_upper", dict(args, goal_confirmed=False))
    packet, _ = decide(m, p, 1, "write_upper", args)
    assert seen[0] == packet
    rows = np.array(packet["result"]["right_arm"]["values"])
    np.testing.assert_allclose(
        rows[4::5, :3], [node["right_arm"] for node in args["points"]]
    )
    assert np.all(np.diff(rows[:, 2]) > 0)
    # The middle knot retains its nonzero linear travel speed.
    np.testing.assert_allclose(np.diff(rows[8:11, 2]), [0.001, 0.001])
    direct, _ = decide(
        m,
        p,
        1,
        "write_upper",
        {"mode": "eef", "observation": 1, "points": args["points"]},
    )
    np.testing.assert_allclose(
        np.diff(np.array(direct["result"]["right_arm"]["values"])[8:11, 2]),
        [0.00052, 0.00052],
    )


def test_compact_trace_keeps_target_orientation_and_grip(frame):
    m, p = frame
    start = m.pose["right_arm"]
    xyz = start[:3]
    p0 = [*xyz, *Rotation.from_quat(start[3:]).as_euler("xyz", degrees=True)]
    args = dict(
        request(m),
        points=[{"right_arm": p0, "right_hand": [0.4]}],
        program={
            "kind": "trace",
            "arm": "right",
            "points_m": [list(xyz + [0, 0, 0.05]), list(xyz + [0, 0, 0.07])],
        },
    )
    a = {}
    packet, _ = decide(m, p, 1, "write_upper", args, audit=a)
    assert [v["steps"] for v in a["points"]] == [9, 6, 3]
    q = packet["result"]
    assert q["right_effector"][-1] == pytest.approx([0.4 * m.open])
    assert q["right_arm"]["values"][-1][:3] == pytest.approx(xyz + [0, 0, 0.07])
    assert abs(np.dot(q["right_arm"]["values"][-1][3:], start[3:])) == pytest.approx(
        1.0
    )


def test_timing_slowest_arm_short_arc_and_budget(frame):
    m, _p = frame
    m.pose["right_arm"] = np.r_[
        [0.1, 0.1, 0.1], Rotation.from_euler("z", 179, degrees=True).as_quat()
    ]
    t = mp.schedule(
        m,
        [
            {"right_arm": [0.1, 0.1, 0.1, 0, 0, -179]},
            {
                "left_arm": list(m.pose["left_arm"][:3] + [0.1, 0, 0]),
                "right_arm": [0.12, 0.1, 0.1],
            },
            {"right_arm": [0.12, 0.1, 0.1], "steps": 13},
        ],
    )
    assert [q["steps"] for q in t] == [2, 12, 13]
    m.contract["control_hz"] = 60
    assert mp.schedule(m, [{"right_arm": [0.2, 0.1, 0.1]}])[0]["steps"] == 24
    with pytest.raises(ValueError, match="max_steps"):
        mp.schedule(m, [{"right_arm": [5, 3, 2]}])


def test_together_one_base_displacement(sample):
    p = sample()
    m = Motion(inventory()["g2crsb90d_wbc_open_the_door"], p)
    args = request(m)
    args["points"] = [{"right_arm": v["right_arm"]} for v in path(m, 2)]
    args["base"] = {"dx": 0.25, "dy": 0, "yaw_deg": 0}
    args["program"] = {"kind": "loop", "repeat": 2}
    pkt, _ = decide(m, p, 1, "move_together", args)
    assert pkt["result"]["wheels"]["values"] == [[0.25, 0.0, 0.0]] * 30
    assert len(pkt["result"]["right_arm"]["values"]) == 30


@pytest.mark.parametrize(
    "prog",
    [
        {},
        {"kind": "trace", "repeat": 2},
        {"kind": "loop", "repeat": True},
        {"kind": "loop", "repeat": 300},
        {"kind": "loop", "repeat": 2, "arm": "right"},
        {"kind": "loop", "repeat": 3, "arm": "left", "stride_m": [0.1, 0, 0]},
        {"kind": "trace", "arm": "right", "points_m": [[0, 0, float("nan")]]},
    ],
)
def test_invalid_programs(frame, prog):
    m, p = frame
    with pytest.raises(ValueError):
        decide(m, p, 1, "write_upper", dict(request(m), program=prog))


def chk(after):
    return {
        "after": after,
        "camera": "head",
        "question": "Is the item held?",
        "pass_if": "Item between the fingers",
        "fail_if": "Visible empty fingers",
    }


@pytest.mark.parametrize(
    "specs_bad",
    [
        [chk(0)],
        [chk(5)],
        [chk(2), chk(2)],
        [dict(chk(1), camera="hidden")],
        [dict(chk(2), pass_if=chk(2)["fail_if"])],
    ],
)
def test_bad_checks_before_motion(frame, specs_bad):
    m, p = frame
    with pytest.raises(ValueError):
        jev.validate(p, "write_upper", request(m), specs_bad, 10)


def controller(m, p, calls):
    replies = []
    calls = iter(calls)
    c = Controller.__new__(Controller)
    c.thread, c.turn, c.pending, c.estimator = "t", "u", "previous", None
    c.allowed = {t["name"] for t in specs(m, p)}
    c.has_checks = True

    def next_message(_timeout):
        name, args = next(calls)
        return {
            "method": "item/tool/call",
            "id": len(replies),
            "params": {"threadId": "t", "turnId": "u", "tool": name, "arguments": args},
        }

    c.t = SimpleNamespace(
        next_message=next_message, reply=lambda idx, obj: replies.append(obj)
    )
    c.close = lambda: None
    return c, replies


def setup_session(frame, tmp_path, calls):
    m, p = frame
    c, replies = controller(m, p, calls)
    s = Session(m.route, tmp_path, "gpt", 100, 1)
    s.key = (p.get("episode_idx"), p["prompt"])
    s.episodes = 1
    s.agent = c
    c.log = s.log
    return s, replies


@pytest.mark.parametrize("queries", [12, 16])
def test_motion_after_many_python_calls(frame, tmp_path, queries):
    m, p = frame
    calls = [
        ("python", {"observation": 1, "code": f"print({i})"}) for i in range(queries)
    ]
    calls.append(("write_upper", request(m)))
    s, replies = setup_session(frame, tmp_path, calls)
    result = s.on_frame(p)["result"]
    assert len(replies) == queries + 1
    assert all(reply["success"] for reply in replies)
    assert len(result["right_arm"]["values"]) == 20
    assert s.calls == 1


def test_valid_motion_after_many_rejections(frame, tmp_path):
    m, p = frame
    calls = [
        ("write_upper", {"observation": 1, "mode": "eef", "points": []})
        for _ in range(12)
    ]
    calls.append(("write_upper", request(m)))
    s, replies = setup_session(frame, tmp_path, calls)
    result = s.on_frame(p)["result"]
    assert len(replies) == 13
    assert all(not reply["success"] for reply in replies[1:])
    assert len(result["right_arm"]["values"]) == 20
    assert s.calls == 1


def test_decision_still_expires(frame, tmp_path, monkeypatch):
    m, p = frame
    s, _ = setup_session(frame, tmp_path, [("write_upper", request(m))])
    clock = iter([0.0, 420.0])
    monkeypatch.setattr(
        "priora.robocoliseum.controller.time", SimpleNamespace(monotonic=clock.__next__)
    )
    with pytest.raises(TimeoutError, match="Decision timeout"):
        s.on_frame(p)


@pytest.mark.parametrize(
    "verdict", ["pass_state", "fail_state", "unclear", "unavailable"]
)
def test_jev_real_prefix_and_reply(frame, tmp_path, monkeypatch, verdict):
    m, p = frame

    def probe(obs, spec, step):
        assert step == 10 and spec == chk(2)
        assert obs["control_seconds"] == 1.0
        return {"verdict": verdict}

    monkeypatch.setattr(jev, "inspect", probe)
    s, replies = setup_session(
        frame,
        tmp_path,
        [
            ("write_upper", dict(request(m), jev_checks=[chk(2)])),
            ("finish", {"observation": 3 if verdict == "pass_state" else 2}),
        ],
    )
    first = s.on_frame(p)["result"]
    assert len(first["right_arm"]["values"]) == 10 and len(replies) == 1
    second = s.on_frame(dict(p, control_seconds=1.0))["result"]
    if verdict == "pass_state":
        assert len(replies) == 1 and len(second["right_arm"]["values"]) == 10
        assert first["right_arm"]["values"] != second["right_arm"]["values"]
        s.on_frame(dict(p, control_seconds=1.3))
        assert any(
            "Earlier head RGB at t=1.0" in v.get("text", "")
            for v in replies[-1]["contentItems"]
        )
    else:
        assert second["episode_done"] and s.calls == 1
        st = json.loads(replies[-1]["contentItems"][0]["text"])
        assert st["jev_interrupt"]["reason"] == verdict
        assert st["jev_interrupt"]["remaining_waypoints"] == 2
    assert len(replies) == 2


def test_fresh_ik_failure_never_replays(frame, tmp_path, monkeypatch):
    m, p = frame
    monkeypatch.setattr(jev, "inspect", lambda *_: {"verdict": "pass_state"})
    s, replies = setup_session(
        frame,
        tmp_path,
        [
            ("write_upper", dict(request(m), jev_checks=[chk(1)])),
            ("finish", {"observation": 2}),
        ],
    )
    assert len(s.on_frame(p)["result"]["right_arm"]["values"]) == 5

    def refuse(*a):
        raise ValueError("Not reachable")

    monkeypatch.setattr("priora.robocoliseum.preflight.check", refuse)
    assert s.on_frame(p)["result"]["episode_done"]
    assert s.calls == 1 and s.agent.sequence is None
    assert (
        json.loads(replies[-1]["contentItems"][0]["text"])["jev_interrupt"]["reason"]
        == "remaining_path_rejected"
    )


def test_terminal_cancels_pending_check(frame, tmp_path, monkeypatch):
    m, p = frame
    monkeypatch.setattr(jev, "inspect", lambda *_: pytest.fail("No checks on terminal"))
    s, _ = setup_session(
        frame, tmp_path, [("write_upper", dict(request(m), jev_checks=[chk(2)]))]
    )
    s.on_frame(p)
    s.on_frame(dict(p, episode_done=True))
    assert s.agent is None and s.calls == 1


def test_jev_multiple_and_final(frame, tmp_path, monkeypatch):
    m, p = frame
    seen = []

    def verify(obs, spec, n):
        seen.append((spec["after"], n))
        return {"verdict": "pass_state"}

    monkeypatch.setattr(jev, "inspect", verify)
    s, replies = setup_session(
        frame,
        tmp_path,
        [
            ("write_upper", dict(request(m), jev_checks=[chk(1), chk(3), chk(4)])),
            ("finish", {"observation": 4}),
        ],
    )
    assert [len(s.on_frame(p)["result"]["right_arm"]["values"]) for _ in range(3)] == [
        5,
        10,
        5,
    ]
    assert len(replies) == 1
    s.on_frame(p)
    assert seen == [(1, 5), (3, 15), (4, 20)] and len(replies) == 2 and s.calls == 3


def test_jev_each_loop_iteration_stops_when_unclear(frame, tmp_path, monkeypatch):
    m, p = frame
    seen = []

    def verify(obs, spec, step):
        seen.append((spec["after"], step))
        return {"verdict": "unclear" if len(seen) == 4 else "pass_state"}

    monkeypatch.setattr(jev, "inspect", verify)
    args = dict(
        request(m),
        points=path(m, 2),
        program={"kind": "loop", "repeat": 5},
        jev_checks=[chk(i) for i in range(2, 11, 2)],
    )
    s, replies = setup_session(
        frame, tmp_path, [("write_upper", args), ("finish", {"observation": 5})]
    )
    for _ in range(4):
        assert len(s.on_frame(p)["result"]["right_arm"]["values"]) == 10
        assert len(replies) == 1
    assert s.on_frame(p)["result"]["episode_done"]
    assert seen == [(2, 10), (4, 20), (6, 30), (8, 40)]
    status = json.loads(replies[-1]["contentItems"][0]["text"])["jev_interrupt"]
    assert status["reason"] == "unclear" and status["remaining_waypoints"] == 2
    assert s.calls == 4


def test_python_generated_auto_program(frame, tmp_path):
    _m, p = frame
    code = """xyz=np.array(state['eef_xyz_rpy_deg']['right_arm'][:3])
points=[dict(right_arm=xyz+[0.,0.,z]) for z in [.01,.02,.01,0.]]"""
    args = {"mode": "eef", "observation": 1, "points": "P1-1"}
    calls = [
        ("python", {"observation": 1, "code": code}),
        ("write_upper", args),
        ("write_upper", dict(args, goal_confirmed=True)),
    ]
    s, replies = setup_session(frame, tmp_path, calls)
    result = s.on_frame(p)["result"]
    assert replies[-1]["success"] is False
    assert "goal_confirmed" in replies[-1]["contentItems"][0]["text"]
    assert len(result["right_arm"]["values"]) == 8
