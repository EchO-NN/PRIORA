import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from priora import cli
from priora.robocoliseum import controller, vision
from priora.robocoliseum.preflight import check
from priora.robodojo import direct, optional_wall
from priora.robodojo.robodojo_server.session import DirectSession
from priora.robodojo.x5 import X5


class Chain:
    tip = "fingertip_midpoint"
    bounds = np.array([[-2.0] * 6, [2.0] * 6])

    def pose(self, q):
        return np.r_[q[:2], 1.0, 0.0, 0.0, 0.0, 1.0]

    def solve(self, points, seed):
        return [seed.tolist() for _ in points]


@pytest.fixture
def example(monkeypatch):
    monkeypatch.setenv("RUA_JEV", "0")
    monkeypatch.setenv("RUA_PYTHON", "1")
    monkeypatch.delenv("PRIORA_RC_FAST", raising=False)
    obs = {
        "states": np.zeros(14),
        "eef_positions": np.zeros((2, 3)),
        "eef_quaternions_wxyz": np.array([[1.0, 0.0, 0.0, 0.0]] * 2),
        "instruction": "Move the object.",
        "detailed_instruction": "## Scoring\nUse the assigned arm.",
        "remaining_steps": 300,
        "layout_id": 5782,
        "secret_reward": "UNOBSERVED",
        "grasp_feedback_json": "FORCE",
    }
    for key in direct.CAMERAS.values():
        obs[key] = np.zeros((64, 96, 3), np.uint8)
        obs[key + "_intrinsics_K"] = np.array(
            [[60.0, 0.0, 48.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]]
        )
        obs[key + "_T_environment_camera"] = np.eye(4)
        obs[key + "_depth_m"] = np.ones((64, 96))
    rig = SimpleNamespace(
        to_base=np.eye(4),
        mid=np.array([0.15, 0.0, 0.0]),
        states=lambda o: {
            "arm_joint_states": [0.0] * 12,
            "gripper_states": [0.25, 0.75],
        },
        chains={k + "_arm": Chain() for k in direct.SIDES},
        depth_links=Mock(),
    )
    p = direct.inputs(rig, obs, 0, 25, [])
    return rig, obs, p


@pytest.mark.parametrize("flags,mode", [([], False), (["--enable-wall"], True)])
def test_cli_explicit_opt_in(monkeypatch, flags, mode):
    monkeypatch.setenv("PRIORA_WALL_CHECKPOINT", "unused")
    monkeypatch.setenv("WALL_ENABLED", "1")
    run = Mock()
    monkeypatch.setattr(direct, "run_episode", run)
    monkeypatch.setattr(
        cli, "run_episode", Mock(side_effect=AssertionError("Legacy policy started"))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "priora-dojo",
            "run",
            "--case",
            "organize_table__standard__g2__l10",
            "--robodojo",
            ".",
            "--output",
            "unused",
            "--policy-port",
            "19000",
            *flags,
        ],
    )
    cli.main()
    args = run.call_args.args[0]
    assert args.controller == "direct" and args.enable_wall is mode and not args.fast


def test_legacy_mode_is_explicit(monkeypatch):
    run = Mock()
    monkeypatch.setattr(cli, "run_episode", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "priora",
            "run",
            "--controller",
            "wall",
            "--case",
            "organize_table__standard__g2__l10",
            "--robodojo",
            ".",
            "--output",
            "unused",
        ],
    )
    cli.main()
    run.assert_called_once()


@pytest.mark.parametrize("enabled", [False, True])
def test_shared_controller_is_direct_first(example, monkeypatch, tmp_path, enabled):
    rig, obs, p = example
    endpoint = Mock(side_effect=AssertionError("Unrequested WALL connection"))
    monkeypatch.setattr(optional_wall, "RPCClient", endpoint)
    m = X5(rig, p, optional_wall.Proposal(123, "task", rig) if enabled else None)
    t = Mock()
    monkeypatch.setattr(controller, "transport", lambda _: t)
    t.request.side_effect = [
        {},
        {"model": controller.MODEL, "modelProvider": "openai", "thread": {"id": "t"}},
        {"turn": {"id": "one"}},
    ]
    t.next_message.return_value = {
        "method": "item/tool/call",
        "id": 5,
        "params": {
            "threadId": "t",
            "turnId": "one",
            "tool": "write_upper",
            "arguments": {
                "observation": 1,
                "mode": "joint",
                "points": [{"steps": 4, "left_hand": [1.0]}],
            },
        },
    }
    c = controller.Controller(tmp_path, m, Mock())
    name, _args, packet = c.act(m, p, 1, None)
    assert name == "write_upper"
    assert direct.actions(packet, 300).shape == (4, 14)
    thread, turn = [call.args[1] for call in t.request.call_args_list[1:]]
    assert "serviceTier" not in turn
    tools = {s["name"] for s in thread["dynamicTools"]}
    expected = {"write_upper", "preview_upper", "spatial_query", "python"}
    assert tools == expected | ({"wall_propose", "accept_wall"} if enabled else set())
    assert ("WALL" in thread["developerInstructions"]) == enabled
    assert "drive_base" not in thread["developerInstructions"]
    assert ("Use no learned action policy" in thread["developerInstructions"]) == (
        not enabled
    )
    text = turn["input"][0]["text"]
    assert obs["instruction"] in text and obs["detailed_instruction"] in text
    assert all(
        k not in json.dumps(turn)
        for k in ["UNOBSERVED", "FORCE", "layout_id", "_depth_m"]
    )
    assert len([v for v in turn["input"] if v["type"] == "image"]) == 3
    endpoint.assert_not_called()
    if not enabled:
        with pytest.raises(ValueError):
            controller.decide(m, p, 1, "wall_propose", {"observation": 1})
    c.close()


def test_optional_wall_requires_review_and_expires(example, monkeypatch):
    rig, obs, p = example
    opt = optional_wall.Proposal(123, "task", rig)
    opt.observe(obs, 1)
    m = X5(rig, p, opt)
    seen = []

    class Service:
        def __init__(self, *args, **kwargs):
            self.sock = True

        def request(self, op, **kwargs):
            seen.append(op)
            if op == "metadata":
                return {
                    "backend": "WALL-OSS/native-EEF",
                    "action_type": "absolute_eef_wxyz",
                }
            if op == "infer":
                item = kwargs["observation"]
                assert item["instruction"] == obs["instruction"]
                assert set(item) == {"instruction", "vision", "state"}
                assert set(item["vision"]) == set(direct.CAMERAS.values())
                return {
                    "session_id": kwargs["session_id"],
                    "received_prompt": item["instruction"],
                    "actions": np.tile(
                        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.4] * 2, (32, 1)
                    ),
                }

        def close(self):
            pass

    monkeypatch.setattr(optional_wall, "RPCClient", Service)
    with pytest.raises(ValueError):
        controller.decide(m, p, 1, "accept_wall", {"observation": 1, "steps": 5})
    packet, info = controller.decide(m, p, 1, "wall_propose", {"observation": 1})
    assert packet is None and info[1]["imageUrl"].startswith("data:image/jpeg")
    assert seen == ["metadata", "reset", "infer", "close"]
    np.testing.assert_allclose(
        opt.packet["left_arm"]["values"][0], [0.15, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    )
    packet, _ = controller.decide(
        m, p, 1, "accept_wall", {"observation": 1, "steps": 5}
    )
    assert direct.actions(packet, 300).shape == (5, 14)
    opt.observe(obs, 2)
    for n in [1, 2]:
        with pytest.raises(ValueError):
            controller.decide(m, p, 2, "accept_wall", {"observation": n, "steps": 5})


def test_wall_unavailable_does_not_disable_write(example, monkeypatch):
    rig, obs, p = example
    opt = optional_wall.Proposal(123, "task", rig)
    opt.observe(obs, 1)
    m = X5(rig, p, opt)
    monkeypatch.setattr(
        optional_wall, "predict", Mock(side_effect=ConnectionRefusedError())
    )
    with pytest.raises(ValueError, match="direct control"):
        controller.decide(m, p, 1, "wall_propose", {"observation": 1})
    raw = m.upper(mode="eef", points=[{"steps": 5, "left_arm": [0.0, 0.0, 1.0]}])
    with pytest.raises(ValueError):
        direct.actions(raw, 300)
    assert direct.actions(check(m, p, raw), 300).shape == (5, 14)


def test_fixed_arm_and_gripper_order(example):
    rig, _, p = example
    m = X5(rig, p)
    packet = m.upper(
        mode="joint",
        points=[
            {
                "steps": 10,
                "left_arm": [0.1] * 6,
                "right_arm": [-0.2] * 6,
                "right_hand": [0.6],
            }
        ],
    )
    np.testing.assert_allclose(
        direct.actions(packet, 300)[-1], [0.1] * 6 + [0.25] + [-0.2] * 6 + [0.6]
    )
    assert "need_depth" not in packet["result"]
    assert vision.preview(
        m, p, [{"steps": 10, "right_arm": [0.1, 0.0, 1.0]}], "head"
    ).startswith("data:image/")
    with pytest.raises(ValueError):
        m.upper(mode="joint", points=[{"steps": 4, "right_arm": [3.0] * 6}])
    with pytest.raises(ValueError):
        direct.actions(packet, 9)
    with pytest.raises(ValueError):
        DirectSession.__new__(DirectSession).dispatch("fk_preview", {})


def test_native_ack_history_and_early_terminal(example, tmp_path):
    rig, obs, _p = example
    reset = {
        "episode_id": "a",
        "metadata": {"control_dt": 0.04, "max_packet_steps": 30},
    }
    rpc = Mock()
    ep = direct.Episode(rpc, tmp_path, reset, rig)

    def request(op, episode_id, step_id, actions=None):
        assert episode_id == "a"
        if op == "teacher_observation":
            return obs
        assert op == "chunk_step"
        rows = [
            {
                "valid": True,
                "executed_action": row,
                "step_id": j,
                "terminated": j == 62,
                "truncated": False,
            }
            for j, row in enumerate(actions, step_id + 1)
            if j <= 62
        ]
        return {"episode_id": "a", "step_id": step_id + len(rows), "steps": rows}

    rpc.request.side_effect = request
    assert ep.send(np.zeros((100, 14))) is None
    assert ep.step == 62
    assert [f["seconds"] for f in ep.history] == [1, 2]
    assert [c.args[0] for c in rpc.request.call_args_list] == [
        "chunk_step",
        "teacher_observation",
    ] * 2 + ["chunk_step"]
    rpc.request.side_effect = None
    rpc.request.return_value = {"episode_id": "other", "steps": [], "step_id": 63}
    with pytest.raises(ValueError):
        ep.send(np.zeros((1, 14)))
    assert ep.step == 62


def test_same_step_head_wrist_geometry(example):
    from priora.robocoliseum.triangulation import alignment

    rig, obs, _ = example
    obs["cam_left_wrist_T_environment_camera"][0, 3] = 0.1
    p = direct.inputs(rig, obs, 0, 25, [])
    samples = [{"view": "head", "a": [48, 32]}, {"view": "hand_left", "a": [36, 32]}]
    assert alignment(p, samples)["a"]["xyz_m"] == [0, 0, 0.5]
    p["images"]["hand_left"] = direct.image(rig, obs, "hand_left", 1)
    assert alignment(p, samples)["status"] == "unsynchronized"
