import pytest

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
