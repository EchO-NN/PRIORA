"""Regression tests for the two-channel reviewer and synchronous progress handoffs."""

from collections import Counter
import json
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from ..io import InputError
from . import jev_controller as ctl
from .jev_gate import decide, JevUnavailable, MODEL, OfficialJev, QUESTIONS
from .jev_progress import plan, ProgressJev
from .test_wall import Student, WallSim, response

ITEMS = [
    dict(
        object="triangle ruler",
        action="pick up",
        done_when="ruler lifts with the gripper",
    ),
    dict(object="blocks", action="push with ruler", done_when="blocks are aligned"),
]


def score(probabilities):
    q = "candidate_direction"
    return decide(
        dict(
            model=MODEL,
            answers={
                q: dict(
                    choice=max(probabilities, key=probabilities.get),
                    probabilities=probabilities,
                )
            },
        ),
        [q],
    )[q]


@pytest.mark.parametrize(
    "values,expect",
    [
        ((0.40, 0.50, 0.10), True),
        ((0.401, 0.499, 0.10), False),
        ((0.45, 0.45, 0.10), False),
        ((0.01, 0.10, 0.89), False),
    ],
)
def test_direction_margin(values, expect):
    assert (
        score(dict(zip(("aligned", "misaligned", "unknown"), values)))["review"]
        is expect
    )


def test_malformed_never_passes():
    with pytest.raises(JevUnavailable):
        score({"aligned": 0.1, "misaligned": 0.1, "unknown": 0.1})


@pytest.mark.parametrize("answer", [None, "unavailable", {}, {"probabilities": None}])
def test_missing_probabilities_are_a_provider_failure(answer):
    with pytest.raises(JevUnavailable):
        decide(
            dict(model=MODEL, answers={"candidate_direction": answer}),
            ["candidate_direction"],
        )


@pytest.mark.parametrize("failed", ["direction", "actual"])
def test_parallel_review_retries_only_unanswered_channel(tmp_path, failed):
    sent = []
    both_started = Barrier(2)

    def post(body):
        keys = list(body["questions"])
        channel = "direction" if "candidate_direction" in keys else "actual"
        first_attempt = channel not in sent
        sent.append(channel)
        if first_attempt:
            both_started.wait(timeout=5)
        if first_attempt and channel == failed:
            raise JevUnavailable("test interruption")
        answers = {}
        for k in keys:
            options = list(QUESTIONS[k]["criteria"])
            answers[k] = dict(
                choice=options[0], probabilities=dict(zip(options, (0.8, 0.1, 0.1)))
            )
        return dict(model=MODEL, answers=answers)

    gate = OfficialJev(tmp_path, post=post)
    direction = ["candidate_direction"]
    actual = ["past_actual_status", "stage_completion"]
    gate.evidence = lambda *args: {
        name: (dict(questions={k: QUESTIONS[k] for k in keys}, assets={}), [])
        for name, keys in [("direction", direction), ("actual", actual)]
    }
    packet = dict(request_id="one_block")
    with pytest.raises(JevUnavailable, match="test interruption"):
        gate.assess(None, packet)
    completed = "actual" if failed == "direction" else "direction"
    assert (tmp_path / "one_block" / (completed + "_answer.json")).is_file()
    assert not (tmp_path / "one_block" / (failed + "_answer.json")).exists()
    assert set(gate.assess(None, packet)) == set(direction + actual)
    assert set(gate.assess(None, packet)) == set(direction + actual)
    assert Counter(sent) == {failed: 2, completed: 1}


@pytest.mark.parametrize(
    "question,hit,other",
    [
        ("past_actual_status", "failure", "normal_or_no_attempt"),
        ("stage_completion", "done", "not_done"),
    ],
)
def test_actual_event_at_margin(question, hit, other):
    probs = {hit: 0.5, other: 0.4, "unknown": 0.1}
    result = decide(
        dict(model=MODEL, answers={question: dict(choice=hit, probabilities=probs)}),
        [question],
    )
    assert result[question]["review"]


@pytest.mark.parametrize("gpt_mode", ["student", "edit", "eef"])
def test_gpt_keeps_review_only_after_executed_correction(
    tmp_path, monkeypatch, gpt_mode
):
    monkeypatch.setenv("ROLLOUT_MAIN_CAMERA_INPUT", "rgb")
    monkeypatch.setenv("WALL_MIN_FREE_BYTES", "0")

    class FourStepSim(WallSim):
        limit = 4

        def request(self, op, **kwargs):
            result = super().request(op, **kwargs)
            if op == "metadata":
                result["max_episode_steps"] = self.limit
            elif op == "teacher_observation":
                result["remaining_steps"] = self.limit - self.tick
            elif op in ("wall_eef_step", "chunk_step"):
                for row in result["steps"]:
                    row["truncated"] = self.tick >= self.limit
            return result

    robot = ctl.GatedWallTools(
        tmp_path, "arrange_largest_number", Student(), rpc_factory=FourStepSim
    )
    monkeypatch.setattr(
        ctl,
        "add_candidate_images",
        lambda r, p, tool: dict(p, candidate_trajectory={"prefix_steps": 1}),
    )
    seen = []

    def assess(r, p):
        seen.append((r.tick, p["request_id"]))
        return {
            "candidate_direction": dict(
                review=r.tick == 0, top="misaligned" if r.tick == 0 else "aligned"
            )
        }

    robot.jev.assess = assess
    calls = []

    def describe(goal, image):
        calls.append((goal, image))
        return plan(ITEMS)

    pending = robot.begin(describe)
    assert len(calls) == 1 and robot.jev.stage["progresses"] == ITEMS
    assert (
        robot.tick == 0
        and robot.current_review()["request_id"] == pending["request_id"]
    )
    assert robot.new_goal(robot.jev.stage["goal"]) is pending
    with pytest.raises(InputError):
        robot.new_goal("新语义目标", ["旧格式"])
    assert robot.current_review()["request_id"] == pending["request_id"]
    args = {k: v for k, v in robot.next_call().items() if k not in ("tool", "response")}
    action = response(robot.request)
    action["steps"] = 1
    with pytest.raises(InputError):
        robot.reviewed_execute(**args, response=dict(action, request_id="outdated"))
    assert robot.tick == 0 and len(seen) == 1

    def execute(mode):
        args = {
            k: v for k, v in robot.next_call().items() if k not in ("tool", "response")
        }
        decision = response(robot.request, mode)
        decision["steps"] = 1
        if robot.tick:
            decision["assessment"]["execution_status"] = "progressing"
        if mode == "edit":
            decision["edit"]["left"]["delta_position"] = [0.001, 0, 0]
        return robot.reviewed_execute(**args, response=decision)

    final = execute(gpt_mode)
    expected = ["gpt_review", "gpt_executed"]
    if gpt_mode == "student":
        assert [x[0] for x in seen] == [0, 1, 2, 3]
        expected += ["wall_pass"] * 3
    else:
        assert (
            robot.tick == 1
            and final["gpt_takeover_review"]["previous_mode"] == gpt_mode
        )
        assert "jev_decision" not in final
        replacement = robot.new_goal("Move the set square.", ITEMS)
        assert (
            replacement["request_id"] != final["request_id"]
            and "gpt_takeover_review" in replacement
        )
        assert robot.tick == 1 and len(seen) == 1
        with pytest.raises(InputError):
            execute("invalid")
        assert (
            robot.current_review()["request_id"] == replacement["request_id"]
            and robot.tick == 1
        )
        assert execute(gpt_mode)["gpt_takeover_review"]["previous_mode"] == gpt_mode
        assert len(seen) == 1 and robot.tick == 2
        final = execute("student")
        assert [x[0] for x in seen] == [0, 3]
        expected += [
            "gpt_followup",
            "gpt_followup",
            "gpt_executed",
            "gpt_followup",
            "gpt_executed",
            "wall_pass",
        ]
    assert final["rollout_finished"] and robot.tick == 4
    assert [
        x["decision"]
        for x in map(
            json.loads, (tmp_path / "jev/decisions.jsonl").read_text().splitlines()
        )
    ] == expected


def test_review_tool_bridge_only_sees_receipt(tmp_path):
    calls, replies = [], []

    def request(method, params, timeout):
        calls.append((method, params))
        return {"turnId": params["expectedTurnId"]}

    policy = object.__new__(ctl.GatedPolicy)
    policy.thread_id, policy.timeout = "episode", 30
    policy.transport = SimpleNamespace(
        request=request, reply=lambda i, result: replies.append(result)
    )
    packet = dict(
        episode_id="episode",
        request_id="candidate",
        step_id=12,
        jev_decision={"events": ["failure"]},
        student_eef_trajectory=[{"index": 0}],
        gpt_episode_history={"new_frames": 1},
    )
    url = "data:image/jpeg;base64,AA=="
    result_path = tmp_path / "call_0000_result.json"

    def send(turn, packet, name="wall_review_candidate", success=True):
        items = [
            dict(type="inputText", text=json.dumps(packet)),
            dict(type="inputText", text="ACTUAL HISTORY"),
            dict(type="inputImage", imageUrl=url),
        ]
        return policy.deliver_tool_result(
            7,
            turn_id=turn,
            name=name,
            items=items,
            success=success,
            result_path=result_path,
        )

    assert send("turn1", packet)
    method, params = calls[0]
    assert (method, params["threadId"], params["expectedTurnId"]) == (
        "turn/steer",
        "episode",
        "turn1",
    )
    text, label, picture = params["input"]
    state = json.loads(text["text"].split("\n", 1)[1])
    assert (
        state["jev_decision"] == packet["jev_decision"]
        and state["student_eef_trajectory"] == packet["student_eef_trajectory"]
    )
    assert label == dict(type="text", text="ACTUAL HISTORY") and picture == dict(
        type="image", url=url
    )
    assert replies == [
        dict(success=True, contentItems=[dict(type="inputText", text="OK")])
    ]
    assert send("turn1", dict(packet, gpt_episode_history={"new_frames": 0}))
    assert len(calls) == 1
    assert send("turn2", dict(packet, gpt_episode_history={"new_frames": 0}))
    assert len(calls) == 2
    assert send(
        "turn2",
        {"error": "IK rejected", "no_execution": True},
        "robodojo_execute",
        False,
    )
    assert (
        replies[-1]["success"] is False
        and "IK rejected" in calls[-1][1]["input"][0]["text"]
    )


@pytest.mark.parametrize("failure", ["timeout", "wrong_turn"])
def test_unconfirmed_delivery_keeps_evidence_recoverable(tmp_path, failure):
    replies = []

    def request(*args):
        if failure == "timeout":
            raise TimeoutError("missing ACK")
        return {"turnId": "another turn"}

    policy = object.__new__(ctl.GatedPolicy)
    policy.thread_id, policy.timeout = "episode", 30
    policy.transport = SimpleNamespace(
        request=request, reply=lambda i, result: replies.append(result)
    )
    path = tmp_path / "call_0001_result.json"
    delivered = policy.deliver_tool_result(
        1,
        turn_id="turn",
        name="robodojo_execute",
        items=[dict(type="inputText", text='{"step_id":16}')],
        success=True,
        result_path=path,
    )
    assert not delivered and replies[0]["success"]
    assert (
        str(path) in replies[0]["contentItems"][0]["text"]
        and path.with_suffix(".delivery_error.json").is_file()
    )


def test_four_hz_window_changes_only_with_active_progress(tmp_path):
    gate = ProgressJev(tmp_path)
    rollout = SimpleNamespace(
        tick=0, meta={"control_dt": 0.04}, observation_path=tmp_path / "obs.json"
    )
    gate.set_stage(rollout, "align blocks", plan(ITEMS))
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    rollout.tick = 25
    frames = [{"sim_frame": t, "face_view": image} for t in range(1, 26)]
    gate.observe_frames(frames)
    gate.observe_frames(frames)
    assert [r["step_id"] for r in gate.frames] == [0, 6, 13, 19, 25]
    assert [r["step_id"] for r in gate.history_for(rollout)] == [0, 6, 13, 19]
    gate.set_stage(rollout, "align blocks", plan(ITEMS))
    assert gate.goal_start == 0
    assert gate.advance(rollout)
    assert gate.snapshot()["item"] == ITEMS[1]
    assert gate.goal_start == 25 and gate.history_for(rollout) == []
    assert not gate.advance(rollout)


def test_advance_reviews_same_physical_candidate_and_last_item_goes_to_gpt(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(WallSim, "close", lambda self: None, raising=False)
    monkeypatch.setenv("ROLLOUT_MAIN_CAMERA_INPUT", "rgb")
    monkeypatch.setenv("WALL_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        ctl,
        "add_candidate_images",
        lambda r, p, tool: dict(p, candidate_trajectory={"prefix_steps": 1}),
    )
    robot = ctl.GatedWallTools(
        tmp_path, "arrange_largest_number", Student(), rpc_factory=WallSim
    )
    seen = []

    def completed(rollout, packet):
        seen.append(
            (rollout.tick, packet["request_id"], robot.jev.snapshot()["number"])
        )
        return {"stage_completion": {"review": True, "top": "done"}}

    robot.jev.assess = completed
    try:
        pending = robot.begin(lambda goal, image: plan(ITEMS))
        assert seen == [(0, pending["request_id"], 1), (0, pending["request_id"], 2)]
        assert pending["jev_decision"]["reason"] == "last_progress_complete"
        assert not robot.history
        assert (
            json.loads((tmp_path / "run.json").read_text())["evaluation_method"]
            == "wall_jev_progress_gpt"
        )
    finally:
        robot.close()
