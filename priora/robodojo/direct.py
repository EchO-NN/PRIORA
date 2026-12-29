"""RoboDojo transport for the same per-episode controller as BEHAVIOR and RoboColiseum."""

import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from ..robocoliseum.controller import Controller
from .camera_geometry import validate_transform
from .camera_intrinsics import key, validate_k
from .evaluation import case_identity
from .io import require, write_json
from .robodojo_server.protocol import RPCClient
from .x5 import ROBOT, SIDES, X5, Rig

CAMERAS = {
    "head": "cam_high",
    "hand_left": "cam_left_wrist",
    "hand_right": "cam_right_wrist",
}


def image(rig, obs, view, step):
    name = CAMERAS[view]
    rgb = np.asarray(obs[name])
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB8 camera")
    h, w = rgb.shape[:2]
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    require(ok, "JPEG encoding failed")
    K = validate_k(obs[key(name)])
    T = rig.to_base @ validate_transform(obs[name + "_T_environment_camera"])
    snapshot = f"{view}-{step}"
    cal = {
        "snapshot_id": snapshot,
        "width": w,
        "height": h,
        "frame": "base_link",
        "units": "m",
        "available": True,
        "model": "opencv_pinhole",
        "optical_to_frame": T.tolist(),
        "fx": K[0, 0],
        "fy": K[1, 1],
        "cx": K[0, 2],
        "cy": K[1, 2],
    }
    return {
        "observation_id": f"step-{step}",
        "snapshot_id": snapshot,
        "width": w,
        "height": h,
        "encoding": "JPEG",
        "image_data": data.tobytes(),
        "calibration": cal,
    }


def inputs(rig, obs, step, hz, history):
    instruction = obs["instruction"]
    detail = obs.get("detailed_instruction", "")
    require(
        isinstance(instruction, str)
        and instruction.strip()
        and isinstance(detail, str),
        "Expected native RoboDojo task text",
    )
    return {
        "states": rig.states(obs),
        "robot_type": ROBOT + "_sim",
        "ee_type": "parallel_gripper",
        "prompt": instruction,
        "official_detail": detail,
        "remaining_steps": int(obs["remaining_steps"]),
        "images": {k: image(rig, obs, k, step) for k in CAMERAS},
        "action_contract": {"control_hz": hz, "max_chunk_size": 256},
        "control_seconds": round(step / hz, 3),
        "history": {"images": history},
    }


def actions(packet, remaining):
    """Encode left J1..6, opening, right J1..6, opening. Never dispatch raw EEF."""
    data = packet["result"]
    blocks = []
    for side in SIDES:
        arm = data[side + "_arm"]
        q = np.asarray(arm["values"], float)
        g = np.asarray(data[side + "_effector"], float)
        require(
            arm["kind"] == "JOINT_ABS"
            and q.ndim == 2
            and q.shape[1] == 6
            and g.shape == (len(q), 1)
            and np.all((g >= 0) & (g <= 1)),
            "Invalid X5 packet",
        )
        blocks.extend((q, g))
    rows = np.column_stack(blocks).astype(np.float32)
    require(
        0 < len(rows) <= min(remaining, 256) and np.isfinite(rows).all(),
        "Invalid X5 horizon",
    )
    return rows


class Episode:
    def __init__(self, rpc, folder, reset, rig, wall_port=None):
        self.rpc, self.folder, self.rig = rpc, folder, rig
        self.episode = reset["episode_id"]
        meta = reset["metadata"]
        self.hz = round(1 / meta["control_dt"])
        self.packet_cap = int(meta["max_packet_steps"])
        require(
            self.hz > 0
            and abs(self.hz * meta["control_dt"] - 1) < 1.0e-6
            and self.packet_cap > 0,
            "Invalid native control timing",
        )
        self.step = self.n = 0
        self.open_ticks = np.zeros(2, dtype=int)
        self.history = []
        self.proposer = None
        if wall_port is not None:
            from .optional_wall import Proposal

            self.proposer = Proposal(wall_port, meta["task"], rig)

    def log(self, event, **fields):
        with (self.folder / "events.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        event=event, at=time.time(), step=self.step, n=self.n, **fields
                    ),
                    default=str,
                ),
                file=f,
            )

    def request(self, op, **data):
        return self.rpc.request(op, episode_id=self.episode, step_id=self.step, **data)

    def send(self, rows):
        """Split for transport and 1 Hz sampling without asking for a new decision."""
        while len(rows):
            n = min(len(rows), self.packet_cap, self.hz - self.step % self.hz)
            receipt = self.request("chunk_step", actions=rows[:n])
            ack = receipt["steps"]
            require(
                receipt["episode_id"] == self.episode
                and 0 < len(ack) <= n
                and receipt["step_id"] == self.step + len(ack),
                "Invalid action receipt",
            )
            for i, r in enumerate(ack):
                require(
                    r["valid"]
                    and r["step_id"] == self.step + i + 1
                    and np.array_equal(r["executed_action"], rows[i]),
                    "Unexpected action ACK",
                )
                if i + 1 < len(ack):
                    require(
                        not (r["terminated"] or r["truncated"]), "Post-terminal actions"
                    )
            for row in rows[: len(ack)]:
                self.open_ticks = np.where(
                    row[[6, 13]] >= 0.999, self.open_ticks + 1, 0
                )
            self.step = receipt["step_id"]
            terminal = ack[-1]["terminated"] or ack[-1]["truncated"]
            self.log("sent", count=len(ack), terminal=terminal)
            if terminal:
                return None
            require(len(ack) == n, "Short nonterminal action receipt")
            rows = rows[n:]
            if not len(rows):
                return self.request("teacher_observation")
            if self.step % self.hz == 0:
                obs = self.request("teacher_observation")
                self.history.append(
                    {
                        "seconds": self.step // self.hz,
                        "head": image(self.rig, obs, "head", self.step),
                    }
                )

    def play(self, obs):
        ctrl = None
        with ExitStack() as stack:
            while obs is not None:
                self.n += 1
                p = inputs(self.rig, obs, self.step, self.hz, self.history)
                self.history = []
                p["states"]["open_stop"] = {
                    side: bool(
                        width >= 0.999 and (self.step == 0 or ticks >= self.hz * 0.4)
                    )
                    for side, width, ticks in zip(
                        SIDES, p["states"]["gripper_states"], self.open_ticks
                    )
                }
                if self.proposer is not None:
                    self.proposer.observe(obs, self.n)
                m = X5(self.rig, p, self.proposer)
                self.log(
                    "decision", state=m.state(), history=len(p["history"]["images"])
                )
                if ctrl is None:
                    ctrl = Controller(self.folder, m, self.log)
                    stack.callback(ctrl.close)
                name, args, packet = ctrl.act(m, p, self.n, None)
                rows = actions(packet, p["remaining_steps"])
                np.save(self.folder / f"action-{self.n:04}.npy", rows)
                self.log("dispatched", tool=name, args=args, count=len(rows))
                obs = self.send(rows)


def run_episode(args, panel, case, launch_sim):
    if os.getenv("PRIORA_BASE_URL"):
        raise ValueError(
            "Use Codex account login for direct control. Unset PRIORA_BASE_URL."
        )
    if args.enable_wall and args.sim_port == args.policy_port:
        raise ValueError("Give the simulator and optional WALL service separate ports")
    if (
        not shutil.which("codex")
        or not (
            Path(os.getenv("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
        ).is_file()
    ):
        raise ValueError("Install Codex CLI and sign in first")
    run = args.output.resolve()
    folder = run / "controller"
    run.mkdir(parents=True, exist_ok=False)
    folder.mkdir(mode=0o700)
    identity = case_identity(panel, case)
    os.environ["PRIORA_RC_FAST"] = "1" if args.fast else "0"
    write_json(
        run / "config.json",
        {
            "controller": "direct",
            "wall_enabled": args.enable_wall,
            "tier": "fast" if args.fast else "standard",
            "evaluation_case": identity,
        },
    )
    try:
        with ExitStack() as stack:
            launch_sim(args, panel, case, run, stack)
            rpc = RPCClient("127.0.0.1", args.sim_port, timeout=600)
            stack.callback(rpc.close)
            reset = rpc.request(
                "reset",
                seed=case["layout_id"],
                source="gpt_joint",
                policy_version="priora-direct",
            )
            require(
                reset["metadata"]["evaluation_case"] == identity
                and reset["step_id"] == 0,
                "Unexpected native reset",
            )
            obs = rpc.request(
                "teacher_observation", episode_id=reset["episode_id"], step_id=0
            )
            ep = Episode(
                rpc,
                folder,
                reset,
                Rig(args.robodojo.resolve(), obs),
                args.policy_port if args.enable_wall else None,
            )
            ep.play(obs)
            result = json.loads((run / "sim/evaluation_outcome.json").read_text())
            require(
                result["evaluation_case"] == identity
                and result["complete"]
                and result["native_control_steps"] == ep.step,
                "Missing native terminal receipt",
            )
            write_json(folder / "result.json", result)
            print(json.dumps(result, indent=2))
    except BaseException as exc:
        write_json(
            run / "failure.json", {"type": type(exc).__name__, "message": str(exc)}
        )
        raise
