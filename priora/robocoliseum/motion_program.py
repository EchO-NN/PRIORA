"""Compile bounded RoboDojo-style programs into CoRobot's ordinary EEF waypoints."""

import math
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from .actions import index, vec

GUIDE = """Choose by motion. For predictable, repetitive or continuous smooth paths, prefer Python. Use a built-in Python program directly in write_upper or move_together: loop repeats an absolute waypoint template (include a safe return), trace follows ordered waypoints. For custom geometry use python to generate points and submit the plan ID. For feedback-dependent interaction, write ordinary short waypoints directly. Stop at the next uncertainty and check the actual result before continuing.
Before committing a program or Python plan, confirm from current evidence that the start, target, entire path, clearance, contact and any returns can accomplish the intended goal. Set goal_confirmed=true only then. If uncertain, preview where available or write a shorter direct action to resolve it. IK alone cannot confirm contact or success. Omit EEF steps for automatic timing. Supply steps for deliberate timing or holds. Joint mode always needs steps."""

UPPER_TOOLS = ("write_upper", "move_together", "preview_upper")
LINEAR_M_S = 0.25
ANGULAR_RAD_S = 1.0


def schema(cap):
    xyz = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    return {
        "type": "object",
        "description": (
            "Optional EEF program, one dispatch. loop: repeat >=2, optionally shift one arm "
            "per cycle with arm and stride_m. trace: ordered points, or one initial waypoint "
            "plus arm and absolute points_m at fixed orientation and grip. XYZ metres."
        ),
        "properties": {
            "kind": {"type": "string", "enum": ["loop", "trace"]},
            "repeat": {"type": "integer", "minimum": 2, "maximum": cap},
            "arm": {"type": "string", "enum": ["left", "right"]},
            "stride_m": xyz,
            "points_m": {
                "type": "array",
                "items": xyz,
                "minItems": 1,
                "maxItems": cap - 1,
            },
        },
        "required": ["kind"],
        "additionalProperties": False,
    }


def expand(points, program, cap):
    if not isinstance(program, dict):
        raise TypeError("Expected program kind loop or trace")
    kind, arm = program.get("kind"), program.get("arm")
    if "arm" in program and arm not in ("left", "right"):
        raise ValueError("Select arm left or right")
    if kind == "loop":
        if set(program) not in (
            {"kind", "repeat"},
            {"kind", "repeat", "stride_m", "arm"},
        ):
            raise ValueError(
                "loop needs repeat. To shift, include both arm and stride_m."
            )
        repeat = index(program["repeat"], 2, cap)
        if len(points) * repeat > cap:
            raise ValueError(
                "Expanded loop exceeds max_steps. Shorten the template or repeat fewer times."
            )
        if arm:
            key = arm + "_arm"
            stride = vec(program["stride_m"], 3)
            if not any(key in p for p in points):
                raise ValueError("Supply a waypoint for the shifted arm")
        out = []
        for cycle in range(repeat):
            for src in points:
                node = deepcopy(src)
                if arm and key in node:
                    target = node[key]
                    if not isinstance(target, list) or len(target) not in (3, 6):
                        raise ValueError("Expected EEF XYZ or XYZ and RPY")
                    node[key] = (vec(target[:3], 3) + cycle * stride).tolist() + target[
                        3:
                    ]
                out.append(node)
        return out
    if kind == "trace":
        if set(program) == {"kind"} and len(points) >= 2:
            return points
        if set(program) == {"kind", "arm", "points_m"} and len(points) == 1:
            line = program["points_m"]
            if isinstance(line, list) and 1 <= len(line) < cap:
                return points + [{arm + "_arm": vec(x, 3).tolist()} for x in line]
        raise ValueError(
            "trace needs >=2 points or one initial point plus arm and absolute points_m"
        )
    raise ValueError("Choose loop or trace")


def schedule(m, points, base=None):
    """Seed omitted durations from the slower arm, using the shortest relative rotation."""
    hz = float(
        m.contract.get("control_hz", 60 if m.route["backend"] == "newton" else 30)
    )
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("Invalid control rate")
    positions = {k: v[:3] for k, v in m.pose.items()}
    rotations = {k: Rotation.from_quat(v[3:]) for k, v in m.pose.items()}
    timed = []
    auto = []
    for i, node in enumerate(points):
        duration = 0.0
        for k, previous in positions.items():
            if k not in node:
                continue
            target = node[k]
            if not isinstance(target, list) or len(target) not in (3, 6):
                raise ValueError("Expected EEF XYZ or XYZ and RPY")
            v = vec(target, len(target))
            distance = np.linalg.norm(v[:3] - previous)
            duration = max(duration, distance / LINEAR_M_S)
            positions[k] = v[:3]
            if len(v) == 6:
                end = Rotation.from_euler("xyz", v[3:], degrees=True)
                duration = max(
                    duration, (rotations[k].inv() * end).magnitude() / ANGULAR_RAD_S
                )
                rotations[k] = end
        if "steps" in node:
            count = index(node["steps"], 1, m.cap)
        else:
            auto.append(i)
            # Leave time for a stand-alone grip command even without TCP travel.
            if any(k.endswith("_hand") for k in node):
                duration = max(duration, 0.3)
            if "head" in node or "waist" in node:
                for k in ("head", "waist"):
                    if k in node:
                        if k not in m.q:
                            raise ValueError("Unavailable channel: " + k)
                        prev = next((a[k] for a in reversed(timed) if k in a), m.q[k])
                        duration = max(
                            duration,
                            np.max(np.abs(vec(node[k], len(m.q[k])) - prev))
                            / ANGULAR_RAD_S,
                        )
            if not math.isfinite(duration * hz):
                raise ValueError("Invalid EEF duration")
            count = max(1, math.ceil(duration * hz - 1e-9))
        timed.append(dict(node, steps=count))
    length = sum(p["steps"] for p in timed)
    # A single base displacement spans the complete expanded program.
    if base is not None and auto:
        dx, dy, yaw = vec([base["dx"], base["dy"], base["yaw_deg"]], 3)
        t = (
            max(math.hypot(dx, dy) / LINEAR_M_S, abs(math.radians(yaw)) / ANGULAR_RAD_S)
            * hz
        )
        if not math.isfinite(t):
            raise ValueError("Invalid base duration")
        extra = max(0, math.ceil(t - 1e-9) - length)
        if extra:
            weights = [timed[i]["steps"] for i in auto]
            tot = sum(weights)
            # Integer allocation preserves both the sum and all explicit durations.
            before = 0
            for i, weight in zip(auto, weights):
                timed[i]["steps"] += (
                    extra * (before + weight) // tot - extra * before // tot
                )
                before += weight
            length += extra
    if length > m.cap:
        raise ValueError(
            f"Planned {length} steps exceeds max_steps={m.cap}. Split at a safe waypoint. No motion."
        )
    return timed


def prepare(m, name, args, *, from_plan=False):
    """No execution. Return expanded, timed waypoints and audit metadata."""
    run = name != "preview_upper"
    mode = args.get("mode") if run else "eef"
    is_program = "program" in args
    program = args.pop("program", None)
    confirmed = args.pop("goal_confirmed", False)
    if run and (from_plan or is_program) and confirmed is not True:
        raise ValueError(
            "Confirm the intended goal and full path from current evidence before setting goal_confirmed=true, or use direct waypoints."
        )
    if is_program and mode != "eef":
        raise ValueError("loop and trace require EEF mode")
    points = args.get("points")
    if (
        not isinstance(points, list)
        or not 1 <= len(points) <= m.cap
        or not all(isinstance(p, dict) and p.keys() - {"steps"} for p in points)
    ):
        raise ValueError("Provide nonempty waypoint objects with at least one channel")
    if is_program:
        points = expand(points, program, m.cap)
    missing = sum("steps" not in p for p in points)
    if missing:
        if mode != "eef":
            raise ValueError("Provide steps on every joint waypoint")
        points = schedule(m, points, args.get("base"))
    args["points"] = points
    smooth = bool((is_program or from_plan) and mode == "eef" and len(points) > 1)
    return {
        "kind": program["kind"] if is_program else "python" if from_plan else "direct",
        "program": program,
        "auto_steps": missing,
        "continuous": smooth,
        "goal_confirmed": confirmed is True,
    }
