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


@pytest.mark.parametrize("q", [0.0, 0.375, 1.0])
def test_fall_keeps_partial_credit_separate_from_success(tmp_path, capsys, q):
    from priora.behavior.eval_with_progress import with_progress
    from priora.behavior.record_fall import record, terminal_q

    job = {"uid": "002-0", "task": "example", "index": 0, "instance": 301}
    worker.write(tmp_path / "manifest.json", [job])
    folder = tmp_path / job["uid"]
    attempt = "002-0-123456789a"
    d = folder / attempt
    d.mkdir(parents=True)
    state = dict(job, attempt=attempt, step=83, state="check")
    worker.write(folder / "status.json", state)
    worker.write(d / "state.json", state)
    worker.write(d / "error.json", {"reason": "no motion"})

    class Evaluator:
        cfg = SimpleNamespace(task=SimpleNamespace(name=job["task"]))
        instance_eval_states = (
            SimpleNamespace(
                instance_id=301,
                env_accessor=SimpleNamespace(success=False),
                metrics=[
                    SimpleNamespace(
                        initial_predicate_states=[[False] * 8],
                        timesteps=83,
                        aggregate=lambda: {"q_score": {"final": q}},
                    )
                ],
            ),
        )

        def run(self, problem=None):
            if problem:
                raise problem
            return "native"

    evaluator = with_progress(Evaluator, attempt)()
    assert evaluator.run() == "native"
    with pytest.raises(RuntimeError, match="physics"):
        evaluator.run(RuntimeError("physics"))
    assert not capsys.readouterr().out
    with pytest.raises(RuntimeError, match="Policy error"):
        evaluator.run(
            RuntimeError("Error in inference server:\nPolicy error. See private log.")
        )
    (d / "sim.log").write_text(capsys.readouterr().out + "shutdown\n")
    for stale in [
        {"step": 82},
        {"instance": 302},
        {"task": "other"},
        {"attempt": "other"},
    ]:
        assert terminal_q(d, dict(state, **stale)) is None
    record(tmp_path, [attempt])
    row = summary(tmp_path, job)
    assert not row["native"] and row["success"] is False
    assert row["q"] == q and row["q_source"] == "interrupted_state"
    assert worker.read(folder / "adjudication.json")["q"] == q
    assert not (folder / "result.json").exists()
    assert not (d / "native.json").exists()


def test_no_q_for_missing_or_corrupt_log(tmp_path):
    from priora.behavior.record_fall import terminal_q

    assert terminal_q(tmp_path, {}) is None
    (tmp_path / "sim.log").write_text('PRIORA_TERMINAL_Q_V1 {"q":')
    assert terminal_q(tmp_path, {}) is None
