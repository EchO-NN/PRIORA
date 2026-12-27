import msgpack
import numpy as np
import pytest

from priora.robocoliseum.controller import observation
from priora.robocoliseum.history import History


def camera(t):
    return {"head": {"encoding": "JPEG", "image_data": str(t).encode()}}


@pytest.mark.parametrize("backend,hz", [("isaac", 30), ("libuipc", 30), ("newton", 60)])
def test_incremental_clock_not_chunk_and_reset(backend, hz):
    timeline = History(backend)
    timeline.receive({"episode_idx": 1, "prompt": "A"})
    start = 0
    seen = []
    decisions = [0]
    for n in (8, 7, 18, 80, 31, 16, 61, 256, 50):
        r = timeline.dispatch({"result": {"right_arm": {"values": [0] * n}}}, {})[
            "result"
        ]
        d = r.get("hist_frame_interval", r.get("history", {}).get("interval", 0))
        frames = (
            [
                camera(start + i)
                for i in range(d + (backend == "newton"), n + (backend != "isaac"), d)
            ]
            if d
            else []
        )
        p = {
            "episode_idx": 1,
            "prompt": "A",
            "history": {"images": frames, "interval": d},
        }
        timeline.receive(p)
        start += n
        decisions.append(start)
        for row in p["history"]["images"]:
            assert set(row) == {"seconds", "head"}
            step = int(row["head"]["image_data"])
            assert row["seconds"] == round(step / hz, 3)
            seen.append(step)
    assert seen == sorted(set(seen)) and not set(seen).intersection(decisions)
    for k in range(hz, start, hz):
        assert min(abs(k - i) for i in seen + decisions) <= 1
    other = {"episode_idx": 2, "prompt": "A", "history": {"images": [camera(99)]}}
    timeline.receive(other)
    assert other["control_seconds"] == 0 and "history" not in other


def test_mujoco_record_without_splitting(frame):
    m, p = frame
    m.route = dict(m.route, backend="mujoco")
    p.update(simulation_time=0.0, episode_start=True)
    timeline = History("mujoco")
    timeline.receive(p)
    packet = m.upper(
        mode="joint",
        points=[{"steps": 48, "right_arm": (m.q["right_arm"] + 0.01).tolist()}],
    )
    part = timeline.dispatch(packet, p)
    assert part is packet and "hist_frame_interval" not in part["result"]
    assert len(part["result"]["right_effector"]) == 48
    assert (timeline.start, timeline.end) == (0, 48)
    from priora.robocoliseum.record_history import MainSamples

    sampler = MainSamples()
    for i in range(49):
        sampler.capture(
            {"head": np.zeros((16, 12, 3), dtype=np.uint8)}, round(i * 1000 / 15)
        )
    p.update(episode_start=False, simulation_time=3.2)
    sampler.take(p)
    assert not sampler.frames
    assert timeline.receive(p) is None
    assert p["control_seconds"] == 3.2
    assert [r["seconds"] for r in p["history"]["images"]] == [1.0, 2.0, 3.0]
    text = [i["text"] for i in observation(m, p, 2, 12) if "text" in i]
    assert sum("Earlier head" in x for x in text) == 3 and "CURRENT" in text[4]
    timeline.dispatch(m.hold(7), p)
    assert (timeline.start, timeline.end) == (48, 55)
    timeline.receive(dict(p, episode_idx=2, simulation_time=4.0))
    assert (timeline.start, timeline.end, timeline.now) == (0, 0, 0.0)


def test_mujoco_timestamp_in_wire_is_not_an_image(monkeypatch, tmp_path, frame):
    from priora.robocoliseum.session import Session

    m, p = frame
    m.route = dict(m.route, backend="mujoco")
    p.update(simulation_time=0.0, episode_start=True)
    p2 = dict(
        p,
        simulation_time=3.2,
        episode_start=False,
        history={
            "rate_hz": 1,
            "images": [dict(camera(t), seconds=float(t)) for t in (1, 2, 3)],
        },
    )
    session = Session(m.route, tmp_path, "gpt", 2)
    decisions, replies = [], []

    def act(params):
        decisions.append(params)
        return m.hold(48)

    monkeypatch.setattr(session, "on_frame", act)

    class Socket(list):
        def send(self, packet):
            replies.append(msgpack.unpackb(packet, raw=False)["result"])

    session(
        Socket(msgpack.packb({"params": data}, use_bin_type=True) for data in (p, p2))
    )
    assert session.error is None and len(decisions) == len(replies) == 2
    assert len(replies[0]["right_arm"]["values"]) == 48
    assert [r["seconds"] for r in decisions[1]["history"]["images"]] == [1.0, 2.0, 3.0]
