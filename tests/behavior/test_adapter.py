"""No BEHAVIOR assets, model connection, or GPU needed."""

import base64
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from priora.behavior import policy, r1, wire
from priora.core import controller, preflight
from priora.robocoliseum import actions


def observation():
    q = np.zeros((1, 61), dtype=np.float32)
    for i, y in [(17, 0.16), (42, -0.16)]:
        q[0, i : i + 7] = [0.3, y, 0.75, 0, 0, 0, 1]
    q[0, 24:26] = 0.05
    q[0, 49:51] = 0.025
    d = {
        "robot_r1::proprio": q,
        "robot_r1::cam_rel_poses": np.tile([0, 0, 1, 0, 0, 0, 1.0], (1, 3, 1)),
        "__action_chunk_size__": 30,
    }
    for sensor, i, _ in policy.CAMS.values():
        key = f"robot_r1::robot_r1:{sensor}:Camera:0::"
        d[key + "rgb"] = np.full((1, 480, 480, 3), i * 100, dtype=np.uint8)
        d[key + "depth_linear"] = np.full((1, 480, 480), np.nan)
    return d


@pytest.fixture
def frame(monkeypatch):
    # Synthetic joints only for testing the command protocol and end-frame offsets.
    def joint(parent, child):
        return (parent, child, np.eye(4), np.array([0, 0, 1]), "revolute", [-3.0, 3.0])

    links = {t: joint("base_link", "torso") for t in r1.TRUNK}
    for side in r1.SIDES:
        links[side] = joint("torso", side + "_arm_base_link")
        links.update(
            {k: joint(side + "_arm_base_link", k + "_link") for k in r1.ARMS[side]}
        )
    monkeypatch.setattr(r1, "joints", lambda: links)
    monkeypatch.setenv("RUA_JEV", "0")
    d = observation()
    task = {"instruction": "Move forward"}
    p = policy.inputs(d, task, 0, [])
    return d, task, p, r1.R1(p)


def test_observation_and_hold(frame):
    d, task, p, m = frame
    assert p == policy.inputs(
        {k: v for k, v in d.items() if not k.endswith("depth_linear")}, task, 0, []
    )
    assert list(p["images"]) == ["head", "hand_left", "hand_right"]
    assert m.profile not in actions.PROFILES
    hold = r1.actions(m.hold(1))
    assert hold.shape == (1, 23)
    np.testing.assert_allclose(hold[0, [14, 22]], [1, 0], atol=1e-6)
    with pytest.raises(ValueError):
        controller.decide(m, p, 1, "finish", {"observation": 1})
    with pytest.raises(ValueError):
        wire.reply(np.zeros((31, 23)), d)


def test_optional_preview_and_combined_motion(frame):
    _, _, p, m = frame
    names = {s["name"] for s in controller.specs(m, p)}
    assert {"preview_base", "move_together", "preview_upper", "spatial_query"} <= names
    assert "finish" not in names
    cmd = {"dx": 0.45, "dy": -0.12, "yaw_deg": 55}
    out, info = controller.decide(m, p, 1, "preview_base", dict(observation=1, **cmd))
    assert out is None
    jpeg = base64.b64decode(info[1]["imageUrl"].split(",")[1])
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape == (480, 804, 3)
    with pytest.raises(ValueError):
        controller.decide(m, p, 2, "preview_base", dict(observation=1, **cmd))
    target = m.pose["right_arm"][:3].tolist()
    combined = m.together(
        base=cmd,
        points=[dict(steps=5, right_arm=target), dict(steps=4, right_arm=target)],
        mode="eef",
    )
    v = r1.actions(preflight.check(m, p, combined))[:, :3]
    assert len(v) == sum(combined["base_timing"]["scheduled"]) > 30
    np.testing.assert_array_equal(v, r1.actions(m.drive(steps=9, **cmd))[:, :3])
    assert not np.any(v[[0, -1]]) and np.all(v[29:31, 2] > 0)
    yaw = np.r_[0.0, np.cumsum(v[:, 2].astype(float))] / 30
    xy = np.sum((v[:, 0] + 1j * v[:, 1]) * np.exp(1j * yaw[:-1])) * 0.75 / 30
    np.testing.assert_allclose(
        [xy.real, xy.imag, np.degrees(yaw[-1])], [0.45, -0.12, 55], atol=1e-5
    )
    with pytest.raises(ValueError):
        m.drive(dx=7, dy=0, yaw_deg=0, steps=256)


def test_chunk_boundaries_do_not_repeat_model_calls(frame, tmp_path):
    d, task, p, m = frame
    ep = policy.Episode(tmp_path, task)
    ep.ctrl = Mock()
    ep.ctrl.act.side_effect = [
        ("drive_base", {}, m.drive(dx=0.2, dy=0, yaw_deg=0, steps=n)) for n in (65, 55)
    ]
    for n in (30, 30, 5, 25, 30):
        out = wire.decode(ep.infer(d))
        assert out["action_chunk"].shape == (1, n, 23)
        np.testing.assert_array_equal(out["action"], out["action_chunk"][:, 0])
    assert ep.ctrl.act.call_count == 2 and ep.step == 120
    assert [
        f["seconds"] for f in ep.ctrl.act.call_args.args[1]["history"]["images"]
    ] == [1, 2]


@pytest.mark.parametrize("fast", [False, True])
def test_request_tier_and_followup(frame, tmp_path, monkeypatch, fast):
    _, _, p, m = frame
    monkeypatch.setenv("PRIORA_RC_FAST", "1" if fast else "0")
    t = Mock()
    monkeypatch.setattr(controller, "transport", lambda _: t)
    t.request.side_effect = [
        {},
        dict(model=controller.MODEL, modelProvider="openai", thread={"id": "t"}),
        {"turn": {"id": "one"}},
        {"turn": {"id": "two"}},
    ]
    t.next_message.side_effect = [
        {
            "method": "turn/completed",
            "params": {"threadId": "t", "turn": {"id": "one", "status": "completed"}},
        },
        {
            "method": "item/tool/call",
            "id": 7,
            "params": {
                "threadId": "t",
                "turnId": "two",
                "tool": "drive_base",
                "arguments": dict(observation=1, dx=0.2, dy=0, yaw_deg=0, steps=32),
            },
        },
    ]
    c = controller.Controller(tmp_path, m, Mock())
    assert c.act(m, p, 1, None)[0] == "drive_base"
    thread, first, followup = [call.args[1] for call in t.request.call_args_list[1:]]
    for payload in [thread, first, followup]:
        assert payload.get("serviceTier") == ("priority" if fast else None)
    assert "stops automatically" in thread["developerInstructions"]
    assert len(followup["input"]) == 1 and followup["input"][0]["type"] == "text"


def test_same_step_head_wrist_geometry(frame):
    from priora.core.triangulation import alignment

    d, task, _, _ = frame
    d["robot_r1::cam_rel_poses"][0, 0, 0] = 0.1
    p = policy.inputs(d, task, 0, [])
    samples = [
        {"view": "head", "a": [240, 240]},
        {"view": "hand_left", "a": [162, 240]},
    ]
    a = alignment(p, samples)["a"]
    np.testing.assert_allclose(a["xyz_m"], [0, 0, 0.502], atol=0.001)
    p["images"]["hand_left"] = policy.camera(d, "hand_left", 1)
    assert alignment(p, samples)["status"] == "unsynchronized"
