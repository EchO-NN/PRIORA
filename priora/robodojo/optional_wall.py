"""Explicit opt-in, single-observation WALL advice. Importing this module loads no model."""

import json
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from ..robocoliseum import vision
from ..robocoliseum.actions import clean, index
from ..robocoliseum.preflight import check
from .direct import CAMERAS
from .robodojo_server.protocol import RPCClient
from .x5 import SIDES


def predict(port, task, obs, instruction):
    """Ask the existing priora-wall service once with a fresh keyframe context."""
    rpc = RPCClient("127.0.0.1", port, timeout=90)
    key = uuid4().hex
    started = False
    try:
        meta = rpc.request("metadata")
        if (
            meta.get("backend") != "WALL-OSS/native-EEF"
            or meta.get("action_type") != "absolute_eef_wxyz"
        ):
            raise ValueError("Unexpected proposal service")
        rpc.request("reset", session_id=key)
        started = True
        state = {}
        for i, side in enumerate(SIDES):
            state[side + "_arm_joint_state"] = obs["states"][i * 7 : i * 7 + 6]
            state[side + "_ee_joint_state"] = obs["states"][i * 7 + 6 : i * 7 + 7]
            state[side + "_ee_pose"] = np.r_[
                obs["eef_positions"][i], obs["eef_quaternions_wxyz"][i]
            ]
        reply = rpc.request(
            "infer",
            session_id=key,
            tick=0,
            task=task,
            observation={
                "vision": {k: {"color": obs[k]} for k in CAMERAS.values()},
                "state": state,
                "instruction": instruction,
            },
            frames=[{"sim_frame": 0, "face_view": obs["cam_high"]}],
        )
        if reply["session_id"] != key or reply["received_prompt"] != instruction:
            raise ValueError("Wrong WALL context")
        return reply["actions"]
    finally:
        try:
            if started and rpc.sock is not None:
                rpc.request("close", session_id=key)
        finally:
            rpc.close()


def convert(rig, actions):
    """Native absolute link6 wxyz -> shared fingertip xyz, xyzw."""
    a = np.asarray(actions, float)
    if a.shape != (32, 16) or not np.isfinite(a).all():
        raise ValueError("Expected 32 dual-arm WALL targets")
    result = {}
    T = rig.to_base
    for i, side in enumerate(SIDES):
        arm = a[:, i * 8 : (i + 1) * 8]
        rot = Rotation.from_quat(arm[:, [4, 5, 6, 3]])
        xyz = (arm[:, :3] + rot.apply(rig.mid)) @ T[:3, :3].T + T[:3, 3]
        quat = (Rotation.from_matrix(T[:3, :3]) * rot).as_quat()
        result[side + "_arm"] = {
            "kind": "EEF_ABS",
            "base_link": "base_link",
            "values": np.c_[xyz, quat].tolist(),
        }
        result[side + "_effector"] = np.clip(arm[:, 7:8], 0, 1).tolist()
    return result


class Proposal:
    hint = "Control directly with write_upper by default. Optional WALL advice never commands motion by itself."
    tools = ("wall_propose", "accept_wall")

    def __init__(self, port, task, rig):
        self.port, self.task, self.rig = port, task, rig
        self.n = self.packet = None

    def observe(self, obs, n):
        self.obs, self.n, self.packet = obs, n, None

    def specs(self, tool):
        propose = tool(
            "wall_propose",
            "Optional second opinion from current RGB and robot state. No motion. Omit instruction for the native task or provide a short subtask. Returns a head view with projected fingertip targets and gripper commands.",
            instruction={"type": "string", "minLength": 1, "maxLength": 500},
        )
        propose["inputSchema"]["required"] = ["observation"]
        return [
            propose,
            tool(
                "accept_wall",
                "Execute a checked prefix of this observation's WALL proposal. For other motions use write_upper.",
                steps={"type": "integer", "minimum": 1, "maximum": 32},
            ),
        ]

    def call(self, m, p, n, name, args):
        if n != self.n:
            raise ValueError("Proposal expired")
        if name == "wall_propose":
            if set(args) - {"instruction"}:
                raise ValueError("Unknown proposal parameter")
            text = args.get("instruction", self.obs["instruction"])
            if (
                not isinstance(text, str)
                or not text.strip()
                or ("instruction" in args and len(text) > 500)
            ):
                raise ValueError("Expected a short instruction")
            try:
                packet = convert(
                    self.rig, predict(self.port, self.task, self.obs, text)
                )
            except (
                OSError,
                RuntimeError,
                EOFError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                raise ValueError(
                    "Proposal unavailable. Continue with direct control."
                ) from exc
            preview = vision.preview_packet(m, p, packet, "head")
            self.packet = packet
            summary = {
                side: {
                    "end_xyz": packet[side + "_arm"]["values"][-1][:3],
                    "openings": [v[0] for v in packet[side + "_effector"]],
                }
                for side in SIDES
            }
            return None, [
                {"type": "inputText", "text": json.dumps(clean(summary))},
                {"type": "inputImage", "imageUrl": preview},
            ]
        if name != "accept_wall" or self.packet is None or set(args) != {"steps"}:
            raise ValueError("No valid WALL prefix for this observation")
        length = index(args["steps"], 1, min(32, m.remaining))
        rows = {
            key: dict(v, values=v["values"][:length])
            if isinstance(v, dict)
            else v[:length]
            for key, v in self.packet.items()
        }
        return check(m, p, {"result": rows}), None
