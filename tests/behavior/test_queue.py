import json
from types import SimpleNamespace

import pytest

from priora.behavior import prepare, worker
from priora.behavior.dashboard import summary


def test_selection_and_goal(tmp_path):
    src = tmp_path / "docs/challenge"
    src.mkdir(parents=True)
    (src / "task_data.json").write_text(
        json.dumps({"tasks": [{"id": "t0", "name": "Example"}]})
    )
    meta = tmp_path / "2026-challenge-task-instances/metadata"
    meta.mkdir(parents=True)
    (meta / "B100_task_misc.csv").write_text(
        "Task ID,Task\n" + "".join(f"{k},t{k}\n" for k in range(100))
    )
    task = tmp_path / "bddl3/bddl/activity_definitions/t0"
    task.mkdir(parents=True)
    (task / "problem0.bddl").write_text("(define (:init secret) (:goal (and (ok))))")
    rows = prepare.manifest(tmp_path, tmp_path, first=8, count=3, select=["t0"])
    assert [r["instance"] for r in rows] == [309, 310, 311]
    assert rows[-1]["uid"] == "000-10"
    assert rows[-1]["instruction"] == "Example\nOfficial BDDL goal: (:goal (and (ok)))"
    with pytest.raises(ValueError):
        prepare.manifest(tmp_path, tmp_path, first=19, count=2)


def test_exclusive_lease_and_review(tmp_path):
    job = dict(uid="002-10", task="example", index=10, instance=311)
    worker.write(tmp_path / "manifest.json", [job])
    _, folder, lock = worker.take(tmp_path)
    attempt = "002-10-123456789a"
    with lock:
        assert worker.take(tmp_path) is None
        worker.write(folder / "status.json", dict(attempt=attempt, state="check"))
        d = folder / attempt
        d.mkdir()
        worker.write(d / "native.json", {"failure_reason": "timeout", "success": False})
        with pytest.raises(BlockingIOError):
            worker.retry(tmp_path, [attempt])
    assert worker.take(tmp_path) is None
    assert not summary(tmp_path, job)["native"]
    worker.retry(tmp_path, [attempt])
    assert summary(tmp_path, job)["state"] == "queued"
    result = dict(
        task="example", instance_id=311, steps=30, q_score={"final": 0.5}, success=False
    )
    worker.validate_result(job, result)
    with pytest.raises(ValueError):
        worker.validate_result(job, dict(result, failure_reason="timeout"))
    worker.write(folder / "result.json", result)
    assert worker.take(tmp_path) is None
    with pytest.raises(ValueError):
        worker.retry(tmp_path, [attempt])
    assert (d / "native.json").exists()


def test_remote_command(tmp_path):
    args = SimpleNamespace(
        root=tmp_path,
        sim_source="/code",
        sim_assets="/data assets",
        sim_python="/venv/bin/python",
        gpu=1,
        ssh="gpu-node",
        port=18050,
        remote_output="/eval",
    )
    cmd, cwd, ssh, output = worker.command(
        args, {"task": "clean", "index": 4}, tmp_path / "attempt"
    )
    assert cwd is None and cmd[0] == "ssh" and ssh[-1] == "gpu-node"
    assert "127.0.0.1:18050:127.0.0.1:18050" in cmd
    assert "--instance-indices 4" in cmd[-1] and "--write-video" in cmd[-1]
    assert str(output) == "/eval/attempt"
