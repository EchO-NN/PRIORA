"""Exercise finish on synthetic RGB observations without driving a simulator or GPT."""

import json

import msgpack
import pytest

from priora.robocoliseum.actions import Motion
from priora.robocoliseum.catalog import inventory
from priora.robocoliseum.controller import decide, task_text
from priora.robocoliseum.finish import terminal_hold
from priora.robocoliseum.session import Session

CAT = inventory()


class FinishOnly:
    def __init__(self, folder, motion, log):
        self.asked = False

    def act(self, motion, p, n, remaining):
        assert not self.asked
        self.asked = True
        args = {"observation": n, "reason": "test"}
        packet, _ = decide(motion, p, n, "finish", args)
        return "finish", args, packet

    def close(self):
        pass


@pytest.mark.parametrize("backend", ["isaac", "newton", "libuipc", "mujoco"])
def test_finish_wire(backend, sample, monkeypatch, tmp_path):
    route = dict(CAT["g2crsb90d_wbc_open_the_door"], backend=backend)
    p = sample()
    wire = msgpack.packb({"params": p}, use_bin_type=True)
    monkeypatch.setattr("priora.robocoliseum.controller.Controller", FinishOnly)
    session = Session(route, tmp_path, "gpt", 3, episodes=2)
    replies = []

    class Socket(list):
        def send(self, data):
            replies.append(msgpack.unpackb(data, raw=False)["result"])

    # Newton stops *before* executing any action in a terminal packet.
    deferred = backend == "newton"
    session(Socket([wire] * (2 if deferred else 1)))
    assert session.error is None
    first = replies[0]
    assert first.get("episode_done", False) == (not deferred)
    motion = Motion(route, p)
    for key, q in motion.q.items():
        if key.endswith("_hand"):
            rows = first[key.replace("_hand", "_effector")]
        else:
            assert first[key]["kind"] == "JOINT_ABS"
            rows = first[key]["values"]
        assert rows == [q.tolist()] * (1000 if backend == "isaac" else 90)
    if backend == "isaac":
        assert len(replies) == 1 and first["episode_done"]
        assert not first["need_depth"] and "history" not in first
        with pytest.raises(RuntimeError, match="extra motion"):
            session.on_frame(p)
    if backend == "newton":
        assert replies[1] == {"episode_done": True}
    if backend == "libuipc":
        assert len(replies) == 1 and first["episode_done"]
        with pytest.raises(RuntimeError, match="extra motion"):
            session.on_frame(p)
    assert session.calls == session.budget_stops == 0
    assert session.stopping
    ack = session.on_frame({**p, "episode_done": True})["result"]
    assert ack["episode_done"] and len(ack["right_arm"]["values"]) == 1
    session.on_frame({**p, "episode_idx": 994})
    assert session.episodes == 2


def test_libuipc_budget_sends_one_hold_per_episode(tmp_path, sample):
    route = dict(CAT["g2crsb90d_wbc_open_the_door"], backend="libuipc")
    p = sample()
    session = Session(route, tmp_path, "gpt", 0, episodes=2)
    for ep in (0, 1):
        packet = dict(p, episode_idx=ep)
        reply = session.on_frame(packet)["result"]
        assert reply["episode_done"] and len(reply["right_arm"]["values"]) == 90
        with pytest.raises(RuntimeError, match="extra motion"):
            session.on_frame(packet)
    assert session.episodes == session.budget_stops == 2
    assert session.calls == 0


def test_finish_mobile_preserves_grip_without_driving(sample):
    p = sample()
    route = CAT["g2crsb90d_wbc_open_the_door"]
    m = Motion(route, p)
    hand = [0.1] * m.h
    m = Motion(route, p, {"left_hand": hand})
    packet, _ = decide(m, p, 2, "finish", {"observation": 2})
    last = packet["result"]
    last["wheels"]["values"] = [[0.1, 0, 0]]
    last["left_arm"]["values"][-1][0] += 0.01
    result = terminal_hold(m, last)["result"]
    assert result["left_arm"]["values"] == [last["left_arm"]["values"][-1]] * 1000
    assert result["left_effector"] == [hand] * 1000
    assert result["wheels"]["values"] == [[0.0, 0.0, 0.0]] * 1000
    assert result["episode_done"]


def test_official_segments_only():
    p = {
        "prompt": "Do it",
        "segments": [
            {"text": "First", "reward": "private"},
            {"instruction": "Second"},
            None,
            {},
            "  Third  ",
        ],
        "progress": "private",
    }
    msg = task_text(p, native=False)
    assert "in order" in msg and "private" not in msg
    assert msg.endswith("1. First\n2. Second\n3. Third")
    for native in (True, False):
        assert "follow the stages." in task_text(p, native=native)
        assert "follow the instruction." not in task_text(p, native=native)
    for items in ([], None, ["  Do  it "], [None, {}]):
        assert (
            task_text(dict(p, segments=items), native=False) == "Simulation task: Do it"
        )


@pytest.mark.parametrize("chunks", [0, 3], ids=["budget_end", "finish"])
def test_one_isaac_dispatch_including_terminal_feedback(
    monkeypatch, tmp_path, chunks, sample
):
    route = CAT["g2crsb90d_wbc_open_the_door"]
    p = sample()
    monkeypatch.setattr("priora.robocoliseum.controller.Controller", FinishOnly)
    session = Session(route, tmp_path, "gpt", chunks, episodes=2)
    p.pop("history", None)
    replies = []

    class Socket(list):
        def send(self, data):
            replies.append(msgpack.unpackb(data, raw=False)["result"])

    frames = [p, dict(p, episode_done=True)] * 2
    session(
        Socket(msgpack.packb({"params": frame}, use_bin_type=True) for frame in frames)
    )
    assert session.error is None
    assert session.episodes == session.final_packets == 2
    assert session.budget_stops == (2 if chunks == 0 else 0)
    assert all(r["episode_done"] for r in replies)
    assert [len(r["right_arm"]["values"]) for r in replies] == [1000, 1, 1000, 1]
    events = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert [
        (e["episode"], e["hold"], e["rows"]) for e in events if e["event"] == "dispatch"
    ] == [(1, True, 1000), (2, True, 1000)]
