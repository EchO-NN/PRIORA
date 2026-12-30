"""One lane per process, one fresh controller and simulator per attempt."""

import contextlib
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path


def write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def lease(path):
    fp = path.open("a")
    try:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        fp.close()
        raise
    return fp


def take(root):
    for job in read(root / "manifest.json"):
        d = root / job["uid"]
        d.mkdir(exist_ok=True)
        try:
            lock = lease(d / "lease")
        except BlockingIOError:
            continue
        if (d / "result.json").exists() or (d / "adjudication.json").exists():
            lock.close()
            continue
        state = read(d / "status.json")
        if state.get("state", "queued") == "queued":
            return job, d, lock
        # No lease, but a previous process left an unfinished attempt. Never
        # auto-replay a potentially scored episode after a machine restart.
        if state.get("state") not in ("done", "check"):
            write(
                d / "status.json",
                dict(state, state="check", reason="Worker exited before settlement"),
            )
        lock.close()


def retry(root, attempts):
    jobs = {r["uid"] for r in read(root / "manifest.json")}
    with contextlib.ExitStack() as stack:
        pending = {}
        for attempt in attempts:
            uid = attempt.rsplit("-", 1)[0]
            if uid not in jobs or uid in pending:
                raise ValueError(attempt)
            d = root / uid
            stack.enter_context(lease(d / "lease"))
            state = read(d / "status.json")
            if (
                state.get("state") != "check"
                or state.get("attempt") != attempt
                or (d / "result.json").exists()
                or (d / "adjudication.json").exists()
            ):
                raise ValueError("Only the last interrupted attempt can be requeued")
            pending[uid] = attempt
        for uid, attempt in pending.items():
            write(
                root / uid / "status.json",
                dict(state="queued", retry_of=attempt, updated=time.time()),
            )


def command(args, job, folder):
    paths = read(args.root / "paths.json")
    source = args.sim_source or paths["source"]
    assets = args.sim_assets or paths["assets"]
    output = folder / "eval"
    ssh = []
    if args.ssh:
        if (
            not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", args.ssh)
            or not args.remote_output
        ):
            raise ValueError("Use an SSH config alias and an absolute --remote-output")
        output = Path(args.remote_output) / folder.name
        ssh = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            args.ssh,
        ]
    if not all(
        Path(p).is_absolute() for p in (source, assets, args.sim_python, output)
    ):
        raise ValueError("Use absolute simulator paths")
    cmd = [
        "env",
        f"OMNIGIBSON_GPU_ID={args.gpu}",
        f"OMNIGIBSON_DATA_PATH={assets}",
        "OMNIGIBSON_HEADLESS=1",
        "OPENBLAS_NUM_THREADS=1",
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "PYTHONUNBUFFERED=1",
        "NO_PROXY=localhost,127.0.0.1",
        "no_proxy=localhost,127.0.0.1",
        args.sim_python,
        "-c",
        Path(__file__).with_name("eval_with_progress.py").read_text(encoding="utf-8"),
        folder.name,
        "--task-name",
        job["task"],
        "--mode",
        "public_test",
        "--instance-indices",
        str(job["index"]),
        "--policy",
        "websocket",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--num-envs",
        "1",
        "--num-rollouts",
        "1",
        "--headless",
        "--env-wrapper",
        "omnigibson.eval.wrappers.RGBDFullResWrapper",
        "--write-video",
        "--replay-action-chunk-size",
        "30",
        "--output-dir",
        str(output),
    ]
    if ssh:
        tunnel = f"127.0.0.1:{args.port}:127.0.0.1:{args.port}"
        script = f"umask 077 && cd {shlex.quote(source)} && exec {shlex.join(cmd)}"
        cmd = ssh[:-1] + [
            "-o",
            "ExitOnForwardFailure=yes",
            "-R",
            tunnel,
            ssh[-1],
            script,
        ]
    return cmd, None if ssh else source, ssh, output


def validate_result(job, result):
    if (
        result["task"] != job["task"]
        or result["instance_id"] != job["instance"]
        or not isinstance(result["success"], bool)
    ):
        raise ValueError("Unexpected evaluator result")
    for key in (
        "policy_failure",
        "connection_failure",
        "timeout_failure",
        "failure_reason",
    ):
        if result.get(key):
            raise ValueError(f"{key}: {result[key]}")
    if result["steps"] <= 0 or not 0 <= result["q_score"]["final"] <= 1:
        raise ValueError("Missing steps or invalid Q score")


@contextlib.contextmanager
def process(cmd, logfile, **kwargs):
    with logfile.open("ab") as log:
        p = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, **kwargs
        )
        try:
            yield p
        finally:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGTERM)
                    try:
                        p.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait()


def run(args, job, d):
    uid = job["uid"]
    folder = d / (uid + "-" + uuid.uuid4().hex[:10])
    cmd, cwd, ssh, output = command(args, job, folder)
    folder.mkdir(mode=0o700)
    state = dict(
        task=job["task"],
        instance=job["instance"],
        lane=args.lane,
        gpu=args.gpu,
        attempt=folder.name,
        start=time.time(),
        step=0,
        output=str(output),
        tier="fast" if os.getenv("PRIORA_RC_FAST") == "1" else "standard",
    )

    def update(**kwargs):
        state.update(kwargs, updated=time.time())
        write(folder / "state.json", state)
        write(d / "status.json", state)

    update(state="launching")
    write(folder / "command.json", cmd)
    print(folder.name, job["task"], "starting", flush=True)
    listener = [
        sys.executable,
        "-m",
        "priora.behavior",
        "listen",
        "--root",
        str(args.root),
        "--folder",
        str(folder),
        "--port",
        str(args.port),
        "--uid",
        uid,
    ]
    # The evaluator does not need controller credentials or provider settings.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("CODEX_", "OPENAI_", "RUA_", "PRIORA_"))
        and k.lower()
        not in ("http_proxy", "https_proxy", "all_proxy", "pythonpath", "pythonhome")
    }
    try:
        with process(listener, folder / "policy.log") as policy:
            for _ in range(600):
                if policy.poll() is not None:
                    raise RuntimeError("Listener failed to start, see policy.log")
                if (folder / "ready").is_file():
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError("Listener startup timeout")
            with process(cmd, folder / "sim.log", cwd=cwd, env=env) as sim:
                while sim.poll() is None:
                    p = read(folder / "progress.json")
                    if p:
                        update(
                            state="thinking"
                            if p["event"] in ("read", "decision")
                            else "running",
                            **p,
                        )
                    if policy.poll() is not None:
                        raise RuntimeError("Listener exited before the simulator")
                    if time.time() - p.get("at", state["start"]) > (960 if p else 1800):
                        raise TimeoutError(
                            "No policy progress" if p else "No first observation"
                        )
                    time.sleep(2)
                if sim.returncode:
                    raise RuntimeError(
                        f"Evaluator exited with code {sim.returncode}, see sim.log"
                    )
        path = output / "json" / f"{job['task']}_{job['instance']}_0.json"
        result = json.loads(
            subprocess.check_output(ssh + [shlex.join(["cat", str(path)])], timeout=60)
            if ssh
            else path.read_bytes()
        )
        write(folder / "native.json", result)
        validate_result(job, result)
        if (folder / "error.json").exists():
            raise RuntimeError("Policy error, see error.json")
        write(d / "result.json", result)
        update(
            state="done",
            step=result["steps"],
            success=result["success"],
            q=result["q_score"]["final"],
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        update(state="check", reason=str(exc)[:250] or "Interrupted")
        if isinstance(exc, KeyboardInterrupt):
            raise
    print(folder.name, state["state"], state.get("reason", ""), flush=True)
    return state["state"]


def work(args):
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]+", args.lane)
        or args.gpu < 0
        or not 0 < args.port <= 65535
    ):
        raise ValueError("Invalid lane, GPU or port")
    if args.limit is not None and args.limit < 1:
        raise ValueError("Expected a positive attempt limit")
    root = args.root
    if not args.ssh and not os.access(args.sim_python, os.X_OK):
        raise FileNotFoundError(args.sim_python)
    if (
        not shutil.which("codex")
        or not (
            Path(os.getenv("CODEX_HOME", "~/.codex")).expanduser() / "auth.json"
        ).is_file()
    ):
        raise RuntimeError("Install Codex CLI and log in before running")
    os.umask(0o077)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with lease(root / (args.lane + ".lock")), lease(root / f"port-{args.port}.lock"):
        attempts = strikes = 0
        while (
            not (root / "STOP").exists()
            and not (root / ("pause-" + args.lane)).exists()
        ):
            if shutil.disk_usage(root).free < 7 * 2**30:
                raise RuntimeError("Less than 7 GiB of local storage available")
            item = take(root)
            if not item:
                break
            job, d, lock = item
            with lock:
                outcome = run(args, job, d)
            attempts += 1
            strikes = strikes + 1 if outcome == "check" else 0
            if strikes >= 2:
                raise RuntimeError(
                    "Two consecutive interruptions, inspect the lane logs"
                )
            if attempts == args.limit:
                break
