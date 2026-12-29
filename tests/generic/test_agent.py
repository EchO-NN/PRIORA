"""No network, credentials, simulator, or robot required."""

import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from priora.generic import Agent, Channel, Observation, ReadTool
from priora.generic.__main__ import ExamplePlanner, sample_adapter, scene
from priora.generic.codex import CodexPlanner
from priora.generic.vision import locate

START = [-0.15, 0.1, 0.5]


def test_offline_episode():
    model = ExamplePlanner()
    with Agent(sample_adapter(), model, "Align") as agent:
        plan = agent.decide(scene(0, START))
        assert model.preview and plan.points == [{"steps": 10, "tip": [0, 0, 0.5]}]
        with pytest.raises(ValueError, match="fresh"):
            agent.decide(scene(0, START))
        assert agent.decide(scene(1, [0, 0, 0.5])).finish
        with pytest.raises(ValueError, match="open episode"):
            agent.decide(scene(2, START))


def test_different_robot_custom_tool_and_validation():
    model = Mock()
    check = Mock(side_effect=[False, True])
    read = Mock(return_value={"gap": 0.12637})
    adapter = replace(
        sample_adapter(),
        channels={"lift": Channel(1, "m"), "pan": Channel(1, "degrees")},
        preflight=check,
        tracks=None,
        allow_finish=False,
        reads=(ReadTool("distance", "Test read", {}, read),),
    )
    points = [{"steps": 4, "lift": [0.1], "pan": [10]}]
    model.call.side_effect = [
        ("finish", {"observation": 1}),
        ("submit", {"observation": 0, "points": points}),
        ("submit", {"observation": 1, "points": [{"steps": 20, "lift": [0.1]}] * 2}),
        ("submit", {"observation": 1, "points": [{"steps": 1, "pan": [float("nan")]}]}),
        ("submit", {"observation": 1, "points": [{"steps": 4, "unknown": [1]}]}),
        ("submit", {"observation": 1, "points": points}),
        ("distance", {"observation": 1}),
        ("submit", {"observation": 1, "points": points}),
    ]
    with Agent(adapter, model, "Test") as agent:
        assert agent.decide(Observation(1, {}, {})).points == points
    tools = {t["name"] for t in model.start.call_args.args[1]}
    assert not tools.intersection({"finish", "preview"})
    assert check.call_count == 2 and read.call_count == 1
    assert [c.args[1] for c in model.call.call_args_list] == [True] + [False] * 6 + [
        True
    ]
    assert json.loads(model.call.call_args.args[0][0]["text"]) == {"gap": 0.126}
    model.close.assert_called_once()


def test_calibration_and_observation_boundary():
    views = scene(5, START).views
    good = [
        {"view": "front", "a": [160, 120], "b": [164, 120]},
        {"view": "side", "a": [120, 120], "b": [124, 120]},
    ]
    np.testing.assert_allclose(
        locate(views, good)["b_minus_a_mm"], [10, 0, 0], atol=1e-8
    )
    with pytest.raises(ValueError, match="Distinct"):
        locate(views, good[:1] * 2)
    with pytest.raises(ValueError, match="Unsynchronized"):
        locate(dict(views, front=scene(4, START).views["front"]), good)
    with pytest.raises(ValueError, match="calibration"):
        locate(dict(views, front=replace(views["front"], K=None)), good)


def test_history_cannot_supply_matches():
    obs = scene(2, START)
    model = Mock()
    model.call.return_value = (
        "triangulate",
        {
            "observation": 2,
            "matches": [
                {"view": "side", "a": [120, 120]},
                {"view": "old", "a": [160, 120]},
            ],
        },
    )
    with (
        Agent(sample_adapter(), model, "Test", max_calls=2) as agent,
        pytest.raises(RuntimeError, match="budget"),
    ):
        agent.decide(replace(obs, history=((1.0, obs.views["front"]),)))
    assert "history_seconds" in model.call.call_args_list[0].args[0][2]["text"]
    assert model.call.call_args.args[1] is False
    model.close.assert_called_once()


def test_codex_thread_and_host_feedback(monkeypatch, tmp_path):
    from priora.core import codex as controller

    rpc = Mock()
    monkeypatch.setattr(controller, "transport", lambda folder: rpc)
    rpc.request.side_effect = [
        {},
        {"model": controller.MODEL, "modelProvider": "openai", "thread": {"id": "t"}},
        {"turn": {"id": "turn"}},
    ]

    def event(i, name, args):
        return {
            "id": i,
            "method": "item/tool/call",
            "params": {
                "threadId": "t",
                "turnId": "turn",
                "tool": name,
                "arguments": args,
            },
        }

    rpc.next_message.side_effect = [
        event(
            1,
            "submit",
            {"observation": 0, "points": [{"steps": 4, "tip": [0, 0, 0.5]}]},
        ),
        event(2, "finish", {"observation": 1}),
    ]
    with Agent(sample_adapter(), CodexPlanner(tmp_path), "Align") as agent:
        assert not agent.decide(scene(0, START)).finish
        assert agent.decide(scene(1, [0, 0, 0.5])).finish
    assert [c.args[0] for c in rpc.request.call_args_list] == [
        "initialize",
        "thread/start",
        "turn/start",
    ]
    assert rpc.reply.call_count == 1
    assert (
        json.loads(rpc.reply.call_args.args[1]["contentItems"][0]["text"])[
            "observation"
        ]
        == 1
    )
    rpc.close.assert_called_once()
    rpc.temp.cleanup.assert_called_once()
