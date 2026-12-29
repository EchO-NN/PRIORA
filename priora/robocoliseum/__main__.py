import argparse
import json
import time
import uuid
from pathlib import Path

from ..core import jev, path_python
from ..core.actions import FINISH_HOLD_STEPS
from ..core.paths import ROOT
from . import finish
from .catalog import inventory
from .link import launch, receipt
from .session import Session


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="priora robocoliseum",
        description="Run a RoboColiseum II simulation without a VLA. Use list to inspect tasks."
    )
    parser.add_argument("task")
    parser.add_argument(
        "--policy", choices=["probe", "combined-probe", "gpt"], default="probe"
    )
    parser.add_argument("--instance", type=int, default=0)
    parser.add_argument("--instances", type=int, default=1)
    parser.add_argument("--rubik-seed", type=int, default=0)
    parser.add_argument(
        "--chunks",
        type=int,
        help="Motion budget per instruction. Default 2 for probes, 100000 for GPT.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="Guard on the number of instructions. 0 accepts the full requested plan.",
    )
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--public-tail",
        action="store_true",
        help="Select public entries 5–9 for libuipc or Newton with --instances 5",
    )
    parser.add_argument(
        "--public-slot",
        type=int,
        choices=range(5, 10),
        help="Select one libuipc public entry from 5 to 9",
    )
    a = parser.parse_args(argv)
    if a.task == "list":
        for name, route in inventory().items():
            print(name, route["backend"], route["robot"], sep="\t")
        return
    if a.chunks is None:
        a.chunks = 100000 if a.policy == "gpt" else 2
    route = inventory().get(a.task)
    if not route or route["asset_status"] == "missing_public_objects":
        parser.error("Unknown task or missing public assets")
    if not 0 <= a.instance <= 9 or a.chunks < 1 or a.episodes < 0:
        parser.error("Invalid budget")
    if a.instance and route["backend"] != "isaac":
        parser.error("Native backend runs its first instance only")
    if not 1 <= a.instances <= 10 or (
        a.instances != 1 and route["backend"] not in ("libuipc", "newton")
    ):
        parser.error(
            "Multi-instance sessions require the native libuipc or Newton runner"
        )
    if a.rubik_seed < 0 or (a.rubik_seed and route["backend"] != "mujoco"):
        parser.error("Rubik seeds are for MuJoCo only")
    if a.policy == "combined-probe" and (route["base"] != "mobile" or a.chunks != 1):
        parser.error("Use a mobile task and --chunks 1")
    if a.public_tail and (
        a.instances != 5 or route["backend"] not in ("libuipc", "newton")
    ):
        parser.error("Use --public-tail with --instances 5 on libuipc or Newton")
    if a.public_slot is not None:
        if route["backend"] != "libuipc" or a.instances != 1 or a.public_tail:
            parser.error(
                "Use --public-slot on a single libuipc entry without --public-tail"
            )
        a.public_tail = True
    tag = f"{a.policy}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    folder = a.output_root.expanduser().resolve() / tag
    folder.mkdir(mode=0o700, parents=True)
    print(folder, flush=True)
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                **vars(a),
                route=route,
                history_hz=1 if a.policy == "gpt" else 0,
                native_recording=a.policy == "gpt",
                native_fps=30
                if a.policy == "gpt" and route["backend"] == "isaac"
                else None,
                official_segments=a.policy == "gpt",
                instruction_priority="official_segments" if a.policy == "gpt" else None,
                split_for_history=False,
                history_source=(
                    "recorder_rgb"
                    if route["backend"] == "mujoco"
                    else "native_interval"
                )
                if a.policy == "gpt"
                else None,
                python_motion=a.policy == "gpt" and path_python.enabled(),
                jev_configured=a.policy == "gpt"
                and path_python.enabled()
                and jev.available(),
                public_sequence=(
                    [a.public_slot]
                    if a.public_slot is not None
                    else list(range(5, 10))
                    if a.public_tail
                    else None
                ),
                finish_hold_steps=(
                    finish.ROWS if route["backend"] == "isaac" else FINISH_HOLD_STEPS
                )
                if a.policy == "gpt"
                else 0,
                libuipc_finish="local_policy_finish"
                if a.policy == "gpt" and route["backend"] == "libuipc"
                else None,
            ),
            indent=2,
            default=str,
        )
    )
    session = Session(route, folder, a.policy, a.chunks, a.episodes, a.capture)
    try:
        rc = launch(route, a, session, folder)
    finally:
        session.close()
    result = {
        "rc": rc,
        "frames": session.frames,
        "chunks": session.calls,
        "terminals": session.final_packets,
        "error": session.error,
    }
    result["policy"] = a.policy
    result["budget_stops"] = session.budget_stops
    result["verification_only"] = a.policy != "gpt" or session.budget_stops > 0
    result["checkpoint"] = receipt(folder)
    cp = result["checkpoint"]
    result["all_committed"] = bool(
        cp["planned"] and cp["committed"] == cp["planned"] and not cp["skipped"]
    )
    print(result)
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    if rc or session.error or not session.frames or not result["all_committed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
