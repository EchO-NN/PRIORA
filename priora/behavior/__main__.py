"""Command line for independent BEHAVIOR-1K 2026 evaluation lanes."""

import argparse
import json
import os
import sys
from pathlib import Path


def path(s):
    return Path(s).expanduser().resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="priora behavior", description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)

    def command(name, description):
        p = commands.add_parser(name, help=description)
        p.add_argument("--root", type=path, default=path("runs/behavior"))
        return p

    prep = command("prepare", "Generate an immutable task list and R1Pro geometry")
    prep.add_argument(
        "--source", type=path, required=True, help="BEHAVIOR-1K v3.9.4 checkout"
    )
    prep.add_argument("--assets", type=path, required=True, help="OmniGibson data root")
    prep.add_argument(
        "--task", action="append", help="Optional exact task name, repeatable"
    )
    prep.add_argument("--first", type=int, default=0)
    prep.add_argument("--count", type=int, default=5)
    run = command("run", "Run a worker with an independent evaluator for each episode")
    run.add_argument("--lane", default="local")
    run.add_argument("--gpu", type=int, default=0)
    run.add_argument("--port", type=int, default=18783)
    run.add_argument("--limit", type=int, help="Stop after this many attempts")
    run.add_argument(
        "--sim-python",
        required=True,
        help="Absolute path to OmniGibson's Python on the simulator host",
    )
    run.add_argument("--ssh", help="Optional SSH config host alias for the simulator")
    run.add_argument("--sim-assets", help="Override the simulator's data path")
    run.add_argument("--sim-source", help="Override the simulator's BEHAVIOR checkout")
    run.add_argument(
        "--remote-output", help="Absolute recording root on the simulator host"
    )
    run.add_argument(
        "--fast", action="store_true", help="Request priority service for this lane"
    )
    listen = command(
        "listen", "Serve one manifest entry for an independently launched evaluator"
    )
    listen.add_argument("--uid", required=True)
    listen.add_argument("--folder", type=path, required=True)
    listen.add_argument("--port", type=int, default=18783)
    board = command(
        "board", "View live status, observations and recordings on localhost"
    )
    board.add_argument("--port", type=int, default=18826)
    retry = command("retry", "Requeue an interrupted attempt without deleting it")
    retry.add_argument("attempt", nargs="+")
    fall = command("record-fall", "Locally record a manually verified unrecovered fall")
    fall.add_argument("attempt", nargs="+")
    depth = commands.add_parser(
        "depth", help="Share an on-demand depth worker across lanes"
    )
    depth.add_argument("socket", type=path)
    args = parser.parse_args(argv)
    if args.cmd == "depth":
        from ..core.shared_depth import Server

        args.socket.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if args.socket.exists():
            parser.error("Choose an unused socket path")
        with Server(args.socket) as server:
            try:
                server.serve_forever()
            finally:
                args.socket.unlink(missing_ok=True)
        return
    root = args.root
    if args.cmd == "prepare":
        from .prepare import prepare

        jobs = prepare(
            root,
            args.source,
            args.assets,
            first=args.first,
            count=args.count,
            select=args.task,
        )
        print(f"{len(jobs)} episodes in {root}")
        return
    if not (root / "manifest.json").is_file():
        parser.error("Run prepare first or pass the existing --root")
    if args.cmd == "run":
        from .worker import work

        os.environ["PRIORA_RC_FAST"] = "1" if args.fast else "0"
        return work(args)
    if args.cmd == "listen":
        os.environ["PRIORA_R1_GEOMETRY"] = str(root / "geometry")
        from .policy import listen as serve

        tasks = {r["uid"]: r for r in json.loads((root / "manifest.json").read_text())}
        if args.uid not in tasks:
            parser.error("Unknown manifest entry")
        args.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if (args.folder / "events.jsonl").exists():
            parser.error("Use a new attempt directory")
        return serve(args.folder, args.port, tasks[args.uid])
    if args.cmd == "board":
        from .dashboard import serve

        return serve(root, args.port)
    if args.cmd == "retry":
        from .worker import retry

        return retry(root, args.attempt)
    if args.cmd == "record-fall":
        from .record_fall import record

        return record(root, args.attempt)


if __name__ == "__main__":
    sys.exit(main())
