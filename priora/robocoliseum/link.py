"""Start one local Genie Sim runner and expose its policy over loopback only."""

import json
import os
import subprocess
import sys
import threading
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

from websockets.sync.server import serve

from .rgb_relay import relay


@contextmanager
def endpoint(handler):
    with serve(
        handler,
        "127.0.0.1",
        0,
        compression=None,
        max_size=64 << 20,
        ping_interval=None,
        open_timeout=40,
    ) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.socket.getsockname()[1]
        finally:
            server.shutdown()
            thread.join()


def command(route, args, out, port):
    """Return argv without a shell. Arguments after -- belong to the backend."""
    backend = route["backend"]
    flags = [f"--benchmark.output_dir={out}", "--benchmark.num_episode=1"]
    if args.policy == "gpt":
        flags.extend(
            [
                "--benchmark.record=true",
                f"--benchmark.record_video_dir={out / route['scene']}",
            ]
        )
        if backend == "isaac":
            flags.extend(["--benchmark.fps=30", "--app.on_demand_render=false"])
    else:
        flags.append("--benchmark.record=false")
    if backend == "isaac":
        flags.extend(
            ["--app.headless=true", f"--benchmark.instance_ids={args.instance}"]
        )
    elif backend in ("libuipc", "newton"):
        flags.extend(
            [
                "--wait-timeout=600",
                "--infer-timeout=540",
                "--app.headless=true",
                f"--benchmark.num_instances={args.instances}",
                "--assets-root=" + os.environ["GENIESIM_ASSETS_SRC"],
            ]
        )
        if backend == "libuipc":
            flags.append("--repo-root=" + os.environ["RUA_GENIE_ROOT"])
            if args.policy == "probe":
                flags.append(f"--max-steps={5 * args.chunks}")
    elif backend == "mujoco":
        flags.extend(
            [
                "--rubik.renderer=mujoco",
                "--rubik.render=true",
                "--rubik.inference_timeout_seconds=540",
                "--benchmark.num_instances=1",
                "--benchmark.policy=websocket",
                f"--benchmark.seed={args.rubik_seed}",
            ]
        )
    else:
        raise ValueError(f"Unsupported backend {backend!r}")
    address = f"--infer-host=127.0.0.1:{port}"
    if args.public_tail:
        if backend not in ("newton", "libuipc") or args.instances != 5:
            raise ValueError(
                "The second public sequence requires five Newton or libuipc instances"
            )
        return [
            os.getenv("RUA_SIM_PYTHON", sys.executable),
            str(Path(__file__).with_name("native_tail.py")),
            backend,
            args.task,
            address,
            *flags,
        ]
    return [
        os.getenv("RUA_GENIESIM", "geniesim"),
        "benchmark",
        "run",
        args.task,
        address,
        "--",
        *flags,
    ]


def launch(route, args, handler, run):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("CODEX_", "OPENAI_", "PRIORA_"))
        and k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
    }
    env.update(PYTHONUNBUFFERED="1", GENIESIM_IDLE_KIT_DURING_INFERENCE="1")
    if route["backend"] == "mujoco":
        env["MUJOCO_GL"] = "egl"
    with ExitStack() as stack, (run / "simulator.log").open("wb") as log:
        port = stack.enter_context(endpoint(handler))
        if route["backend"] == "isaac":
            # The client couples depth to camera calibration. Discard depth before policy capture.
            port = stack.enter_context(endpoint(partial(relay, port=port)))
        cmd = command(route, args, run / "native", port)
        return subprocess.run(
            cmd, env=env, stdout=log, stderr=log, check=False
        ).returncode


def receipt(run):
    """Summarize native commits independently of policy termination or process exit."""
    base = (run / "native").resolve()
    records = []
    for file in sorted(base.rglob("checkpoint_manifest.json")):
        state = json.loads(file.read_text())
        path = (file.parent / state["result_file"]).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            continue
        records.append(
            {
                "planned": len(state["plan"]),
                "committed": len(state["completed"]),
                "skipped": len(state["skipped"]),
                "file": str(path.relative_to(run)),
                "evaluation": json.loads(path.read_text()),
            }
        )
    (run / "receipt.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    return {k: sum(r[k] for r in records) for k in ("planned", "committed", "skipped")}
