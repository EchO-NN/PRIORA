"""Check the static publication against the frozen layout IDs and media digests."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from build_official_tasks import build as official_csv
from build_paper import build
from build_rc_heatmap import render

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "website"
DATA = WEB / "data"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_assisted():
    def load(name):
        data = (WEB / "behavior" / f"assisted-{name}.csv").read_text(encoding="utf-8")
        # The browser reads a simple comma-delimited table without quoted fields.
        assert '"' not in data
        return list(csv.DictReader(data.splitlines()))

    rows = load("301-302")
    assert len(rows) == 200
    parts = {key: load(key) for key in ("301", "302")}
    assert rows == sorted(parts["301"] + parts["302"], key=lambda r: (r["task"], r["instance"]))
    assert {r["task"] for r in parts["301"]} == {r["task"] for r in parts["302"]}
    assert Counter(r["outcome_source"] for r in parts["301"]) == {
        "native": 86,
        "policy_no_motion_after_retry": 10,
        "unrecovered_robot_fall": 3,
        "simulator_particle_sampling_failure": 1,
    }
    assert Counter(r["outcome_source"] for r in parts["302"]) == {
        "native": 84, "policy_no_motion_after_retry": 16,
    }
    recovered = defaultdict(dict)
    successes = Counter()
    for instance, won, native_q, final_q in [("301", 80, 0.9351, 0.8264), ("302", 81, 0.9643, 0.8553)]:
        group = parts[instance]
        assert len(group) == len({r["task"] for r in group}) == 100
        native = []
        for r in group:
            assert list(r) == ["task", "instance", "grasping_mode", "success", "final_q", "outcome_source", "q_source"]
            assert re.fullmatch(r"[A-Za-z0-9_]+", r["task"])
            assert r["instance"] == instance and r["grasping_mode"] == "assisted"
            assert r["success"] in {"0", "1"}
            successes[r["task"]] += int(r["success"])
            score = float(r["final_q"])
            assert 0 <= score <= 1
            if r["outcome_source"] == "native":
                assert r["q_source"] == "native"
                assert r["success"] == "0" or score == 1
                native.append(score)
            else:
                assert r["success"] == "0"
                recovered[instance, r["q_source"]][r["task"]] = score
        assert sum(int(r["success"]) for r in group) == won
        assert round(mean(native), 4) == native_q
        assert round(mean(float(r["final_q"]) for r in group), 4) == final_q
        assert recovered[instance, "goal_audit"] == {"make_pizza": 0.0}
    assert next(r for r in parts["301"] if r["task"] == "make_pizza")["outcome_source"] == "simulator_particle_sampling_failure"
    assert Counter(successes.values()) == {2: 69, 1: 23, 0: 8}
    assert round(mean(float(r["final_q"]) for r in rows), 4) == 0.8409
    assert round(mean(float(r["final_q"]) for r in rows if r["q_source"] != "goal_audit"), 4) == 0.8494
    # For each failed replay, keep the best goal option's numerator and denominator.
    assert recovered["301", "action_replay"] == {
        "bringing_paper_to_recycling": 1 / 3,
        "canning_food": 0 / 10,
        "clean_a_patio": 0 / 1,
        "clean_boxing_gloves": 0 / 2,
        "clean_up_your_desk": 9 / 11,
        "cook_bacon": 0 / 7,
        "cook_cabbage": 0 / 4,
        "freeze_pies": 0 / 7,
        "getting_organized_for_work": 2 / 10,
        "loading_the_car": 0 / 3,
        "putting_dishes_away_after_cleaning": 0 / 14,
        "setting_the_table": 7 / 8,
        "turning_out_all_lights_before_sleep": 0 / 5,
    }
    assert recovered["302", "action_replay"] == {
        "set_up_a_coffee_station_in_your_kitchen": 0 / 6,
        "putting_shoes_on_rack": 6 / 10,
        "storing_food": 3 / 8,
        "clean_up_your_desk": 8 / 11,
        "cook_bacon": 0 / 7,
        "freeze_pies": 3 / 7,
    }
    assert recovered["302", "interrupted_state"] == {
        "unloading_the_car": 1 / 2,
        "turning_out_all_lights_before_sleep": 2 / 5,
        "thawing_frozen_food": 1 / 3,
        "polishing_shoes": 2 / 3,
        "store_honey": 0,
        "putting_dirty_dishes_in_sink": 0,
        "clean_a_keyboard": 0,
        "dispose_of_batteries": 1 / 4,
        "laying_tile_floors": 1 / 4,
    }
    print("Verified 200 BEHAVIOR Assisted episodes, 170 native scores, 9 saved states, 19 replays and 2 reviews.")


def verify_official_report(root, groups):
    report = read(root / "official.json")
    assert report["status"] == "Completed" and report["tasks_completed"] == report["tasks_total"] == 50
    assert report["scale"] == 1
    scores = report["scores"]
    assert set(scores) == {"overall", *groups}
    assert scores["overall"] == 0.5961
    assert all(0 <= scores[key] <= 1 for key in groups)
    assert abs(mean(scores[key] for key in groups) - scores["overall"]) <= 0.0001
    raw = read(root / "official-report.json")
    assert set(raw) == {"tasks", "total"} and len(raw["tasks"]) == report["tasks_completed"]
    by_group = defaultdict(list)
    for task_id, task in raw["tasks"].items():
        assert set(task) == {"total", "score"}
        assert 0 <= task["total"] <= 1 and 1 <= len(task["score"]) <= 7
        assert all(0 <= value <= 1 for value in task["score"])
        by_group[task_id.split("_", 2)[1]].append(task["total"])
    assert {k: len(v) for k, v in by_group.items()} == {
        "crsemb": 24, "dexmanip": 10, "finemanip": 8, "wbc": 8,
    }
    assert sum(len(t["score"]) for t in raw["tasks"].values()) == 148
    # The submission UI displays four decimal places, including rounded half cases.
    for key, totals in by_group.items():
        assert abs(mean(totals) - scores[key]) <= 0.000050001
    assert abs(mean(mean(v) for v in by_group.values()) - raw["total"]) < 1e-12
    assert round(raw["total"], 4) == scores["overall"]
    export = (root / "official-tasks.csv").read_text(encoding="utf-8")
    assert export == official_csv(), "Run python3 scripts/build_official_tasks.py"
    assert '"' not in export, "The browser requires plain comma-delimited fields"
    print("Verified all 50 official task scores, 148 stage values and four dimension means.")


def verify_public_agents(root, groups):
    snapshot = read(root / "agents.json")
    agents = snapshot["agents"]
    assert len(agents) == len({a["name"] for a in agents}) == 18
    assert snapshot["date"] == "2026-12-23"
    assert {a["name"] for a in agents if a.get("rsi")} == {"HexaShell"}
    assert {a["name"] for a in agents if a.get("skills")} == {"HexaShell"}
    for agent in agents:
        assert agent["name"] != "PRIORA" and 0 <= agent["overall"] <= 100
        scores = [agent[key] for key in groups]
        if agent["name"] == "GPT-Ada":
            assert agent["ranked"] is False and all(x is None for x in scores)
        else:
            assert all(0 <= x <= 100 for x in scores)
            # Overall and per-board scores are rounded independently upstream.
            assert abs(mean(scores) - agent["overall"]) <= 0.010001, agent["name"]
    print(f"Verified {len(agents)} Season II Agent entries.")


def verify_robocoliseum(release_assets=None):
    root = WEB / "robocoliseum"
    manifest = read(root / "episodes.json")
    assert set(manifest["groups"]) == {"crsemb", "finemanip", "dexmanip", "wbc"}
    verify_official_report(root, manifest["groups"])
    verify_public_agents(root, manifest["groups"])
    with (root / "results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == len(by_id) == len(manifest["episodes"]) == 500
    assert (root / "heatmap.svg").read_text(encoding="utf8") == render(manifest)
    entries = manifest["episodes"]
    assert all(count == 10 for count in Counter(e["task"] for e in entries).values())
    assert sum(e["success"] for e in entries) == 230
    assert sum(e["attempts"] > 1 for e in entries) == 22
    assert sum("failure" in e.get("priorOutcomes", []) for e in entries) == 5
    for field, target in (("success", 46.35), ("weighted", 57.12), ("stage", 69.54)):
        values = [mean(e[field] for e in entries if e["group"] == g) for g in manifest["groups"]]
        assert round(100 * mean(values), 2) == target
    with (root / "tasks.csv").open(newline="") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == len({r["task"] for r in summaries}) == 50
    for summary in summaries:
        subset = [e for e in entries if e["task"] == summary["task"]]
        assert len(subset) == int(summary["episodes"]) == 10
        assert sum(e["success"] for e in subset) == int(summary["successes"])
        assert 100 * mean(e["success"] for e in subset) == float(summary["success_pct"])
        assert round(100 * mean(e["weighted"] for e in subset), 6) == float(summary["score"])
    lock = read(WEB / "media-lock.json")
    if release_assets is not None:
        assets = {a["name"]: a for page in read(release_assets) for a in page}
        assert {name for name in assets if name.endswith(".mp4")} == {e["video"]["file"] for e in entries}
        for name in ("results.csv", "tasks.csv", "episodes.json"):
            assert assets[name]["digest"] == "sha256:" + hashlib.sha256((root / name).read_bytes()).hexdigest()
    expected = {"pages": set(), "github": set()}
    hosts = {"pages": root / "media", "github": ROOT / "recordings" / "robocoliseum"}
    layouts, tasks, digests, sources = set(), set(), set(), set()
    for item in manifest["episodes"]:
        key = item["task"], item["number"]
        assert key not in layouts and 1 <= key[1] <= 10
        layouts.add(key)
        tasks.add(key[0])
        assert item["instance"] == key[1] - 1 == int(by_id[item["id"]]["instance"])
        robot, group, task = key[0].split("_", 2)
        assert group == item["group"] and group in manifest["groups"]
        slug = f"{robot}-{task.replace('_', '-')}-{key[1]}"
        assert slug == item["id"] and Path(slug).name == slug
        row = by_id[slug]
        assert all(str(item[k]) == row[k] for k in ("task", "robot", "group", "number", "steps", "blocks"))
        assert isinstance(item["success"], bool) and int(row["success"]) == item["success"]
        assert all(0 <= item[k] == float(row[k]) <= 1 for k in ("weighted", "stage"))
        assert int(row["attempts"]) == item["attempts"] == 1 + len(item.get("priorOutcomes", []))
        assert int(row["dispatches"]) == item["dispatches"]
        assert abs(float(row["score_100"]) - 100 * item["weighted"]) < 1e-7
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
        if release_assets is not None and clip["host"] == "github":
            asset = assets[name]
            assert asset["state"] == "uploaded" and asset["size"] == clip["bytes"]
            assert asset["digest"].startswith("sha256:")
            digest = asset["digest"].removeprefix("sha256:")
        else:
            assert path.stat().st_size == clip["bytes"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert lock["files"][path.relative_to(ROOT).as_posix()] == digest
        assert digest == clip["sha256"] and digest not in digests, name
        digests.add(digest)
        expected[clip["host"]].add(name)
        expected["pages"].add(slug + ".jpg")
    assert len(tasks) == 50 and len(layouts) == len(rows)
    for host, folder in hosts.items():
        if host == "github" and release_assets is not None:
            continue
        assert {p.name for p in folder.iterdir()} == expected[host]
    print(f"Verified {len(digests)} unique 30 fps replays and {len(rows)} scored RoboColiseum II episodes.")


def verify(release_assets=None):
    verify_assisted()
    verify_robocoliseum(release_assets)
    assert read(DATA / "paper.json") == build(), "Run python3 scripts/build_paper.py"
    print("Verified paper data and success rates from all 42 tasks.")
    panel = read(ROOT / "priora/robodojo/dec210.json")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-assets", type=Path, help="Validate streamed replays against the GitHub release asset listing")
    verify(parser.parse_args().release_assets)
