"""Check the static publication against the frozen layout IDs and media digests."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from build_paper import build

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "website"
DATA = WEB / "data"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_robocoliseum():
    root = WEB / "robocoliseum"
    manifest = read(root / "episodes.json")
    images, clips, digests = set(), set(), set()
    for item in manifest["episodes"]:
        poster = item["id"] + ".jpg"
        assert poster not in images and item["attempts"]
        images.add(poster)
        assert item["group"] in manifest["groups"]
        for attempt in item["attempts"]:
            clip = attempt["video"]
            assert Path(clip).name == clip and clip not in clips
            clips.add(clip)
            digest = hashlib.sha256((root / "media" / clip).read_bytes()).hexdigest()
            assert digest == attempt["sha256"] and digest not in digests, clip
            digests.add(digest)
            if observer := attempt.get("observer"):
                name = observer["video"]
                assert Path(name).name == name and name not in clips
                assert observer["fps"] > 0 and observer["frames"] > 0
                checksum = hashlib.sha256((root / "media" / name).read_bytes()).hexdigest()
                assert checksum == observer["sha256"] and checksum not in digests
                clips.add(name)
                digests.add(checksum)
            indices = attempt["observations"]
            assert indices[0] == 0 and indices == sorted(set(indices))
            assert indices[-1] == attempt["frames"] - 1
            assert isinstance(attempt["success"], bool)
            assert all(0 <= attempt[k] <= 1 for k in ("weighted", "stage"))
    assert {p.name for p in (root / "media").iterdir()} == images | clips
    print(f"Verified {len(clips)} RoboColiseum II replays for {len(images)} episodes.")


def verify():
    verify_robocoliseum()
    assert read(DATA / "paper.json") == build(), "Run python3 scripts/build_paper.py"
    print("Verified paper data and success rates from all 42 tasks.")
    panel = read(ROOT / "priora/benchmarks/dec210.json")
    catalog = read(DATA / "catalog.json")
    stats = read(DATA / "summary.json")
    ours = next(m for m in catalog["methods"] if m["id"] == "priora")
    with (DATA / "episodes.csv").open(newline="") as csvfile:
        rows = list(csv.DictReader(csvfile))
    assert len(rows) == len(panel["cases"]) == 210
    assert len({r["case_id"] for r in rows}) == len(rows)
    assert len({r["video_sha256"] for r in rows}) == len(rows)
    assert set(Counter(r["task"] for r in rows).values()) == {5}
    ids = {r["example"] for r in rows}
    assert ids == {p.stem for p in (WEB / "media/examples").glob("*.mp4")}
    assert ids == {p.stem for p in (WEB / "media/posters").glob("*.jpg")}
    assert ids == {p.stem for p in (DATA / "examples").glob("*.json")}
    groups = defaultdict(list)
    for row, case in zip(rows, panel["cases"]):
        for key in ("case_id", "task", "variant", "eval_seed", "layout_id", "reset_seed"):
            assert row[key] == str(case[key]), (key, case["case_id"])
        key = row["task"] + "__" + row["variant"]
        groups[key].append(bool(int(row["success"])))
        name = row["example"]
        assert name == key.replace("__", "--") + "--" + str(len(groups[key]))
        trace = read(DATA / "examples" / (name + ".json"))
        video = WEB / "media/examples" / (name + ".mp4")
        assert hashlib.sha256(video.read_bytes()).hexdigest() == row["video_sha256"] == trace["videoSha256"]
        cursor = 0
        for start, end, mode, idx in trace["segments"]:
            assert start == cursor < end and mode in {"wall", "edit", "eef"}
            assert 0 <= idx < len(trace["subtasks"])
            cursor = end
        assert cursor == int(row["steps"]) == trace["steps"] == trace["frames"] - 1
        assert trace["controlDt"] == 0.04
    assert groups == catalog["exampleOutcomes"]
    assert {f["id"] + "__" + v for f in catalog["families"] for v in f["variants"]} == set(groups)
    for key, results in groups.items():
        assert round(100 * mean(results), 5) == ours["variant"][key]
    for name, block in stats["dimensions"].items():
        subset = [r for r in rows if r["dimension"] == name]
        assert round(mean(int(r["success"]) for r in subset) * 100, 5) == block["success_pct"] == ours["dims"][name]
        assert round(mean(float(r["score"]) for r in subset), 5) == block["mean_score"] == ours["scores"]["dims"][name]
    assert sum(int(r["success"]) for r in rows) == stats["overall"]["successes"]
    assert round(mean(float(r["score"]) for r in rows), 5) == stats["overall"]["mean_score"]
    print(f"Verified {len(rows)} complete traces and unique recordings across {len(groups)} variants.")


if __name__ == "__main__":
    verify()
