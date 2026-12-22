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
    assert set(manifest["groups"]) == {"crsemb", "finemanip", "dexmanip", "wbc"}
    batches = {b["batch"]: b["planned"] for b in manifest["batches"]}
    assert batches == {1: 250, 2: 250}
    with (root / "results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == len(by_id) == len(manifest["episodes"])
    expected = {"pages": set(), "github": set()}
    hosts = {"pages": root / "media", "github": ROOT / "recordings" / "robocoliseum"}
    layouts, tasks, digests, sources = set(), set(), set(), set()
    for item in manifest["episodes"]:
        key = item["task"], item["number"]
        assert key not in layouts and 1 <= key[1] <= 10
        layouts.add(key)
        tasks.add(key[0])
        assert item["batch"] == (key[1] - 1) // 5 + 1
        robot, group, task = key[0].split("_", 2)
        assert group == item["group"] and group in manifest["groups"]
        slug = f"{robot}-{task.replace('_', '-')}-{key[1]}"
        assert slug == item["id"] and Path(slug).name == slug
        row = by_id[slug]
        assert all(str(item[k]) == row[k] for k in ("task", "robot", "group", "number", "batch", "steps", "blocks"))
        assert isinstance(item["success"], bool) and int(row["success"]) == item["success"]
        assert all(0 <= item[k] == float(row[k]) <= 1 for k in ("weighted", "stage"))
        if "video" not in item:
            assert not any(row[k] for k in ("replay", "fps", "frames"))
            continue
        clip = item["video"]
        assert clip["fps"] == int(row["fps"]) == 30
        assert clip["frames"] == int(row["frames"]) > 0
        assert row["replay"] == "https://echo-nn.github.io/PRIORA/robocoliseum/#" + slug
        assert clip["camera"] in {"Main", "Observer"}
        assert clip["width"] == 640 and clip["height"] in (400, 480)
        trace = clip["timeline"]
        assert trace and trace[0]["frame"] == 0
        assert clip["frames"] <= clip["sourceFrames"]
        source_end = 0
        for i, move in enumerate(trace):
            end = trace[i+1]["frame"] if i+1 < len(trace) else clip["frames"]
            assert 0 <= move["frame"] < end <= clip["frames"], slug
            assert move["kind"] in {"left", "right", "both", "base", "hand", "combined", "body", "settle"}
            assert move["mode"] in {"eef", "joint", "base", "hold"}
            assert move["label"] and move["steps"] > 0 and move["points"] >= 0
            assert move["sourceFrame"] >= source_end
            source_end = move["sourceFrame"] + end - move["frame"]
            assert source_end <= clip["sourceFrames"]
            if move["kind"] == "settle":
                assert i == len(trace)-1 and move["mode"] == "hold"
        active = [move for move in trace if move["kind"] != "settle"]
        assert len(active) == item["blocks"] and sum(m["steps"] for m in active) == item["steps"]
        source = clip["sourceSha256"]
        assert len(bytes.fromhex(source)) == 32 and source not in sources
        sources.add(source)
        name = clip["file"]
        assert name == f"{slug}-{clip['sha256'][:12]}.mp4"
        path = hosts[clip["host"]] / name
        assert path.stat().st_size == clip["bytes"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == clip["sha256"] and digest not in digests, name
        digests.add(digest)
        expected[clip["host"]].add(name)
        expected["pages"].add(slug + ".jpg")
    assert len(tasks) == 50 and len(layouts) == len(rows)
    for host, folder in hosts.items():
        assert {p.name for p in folder.iterdir()} == expected[host]
    print(f"Verified {len(digests)} unique 30 fps replays and {len(rows)} scored RoboColiseum II episodes.")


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
