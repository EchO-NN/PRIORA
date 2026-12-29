"""Optional RGB-only physical checkpoints for preflighted EEF submissions."""

import os
import subprocess
from copy import deepcopy

import cv2
import numpy as np

from . import physical_check, vision

GUIDE = """Use optional jev_checks at as many waypoints as needed in one sequence, including successive loop iterations. Check each visible physical condition that determines whether the planned motion can continue. Skip checks if none are needed. Each check uses one current RGB image. Continuing after an internal check costs another dispatch. Only a clear pass continues a preplanned motion. When a new decision is needed, write a short direct action and inspect the result yourself. On jev_interrupt use the fresh observation, never replay the completed prefix."""
CAMERAS = {
    "head": "cam_high",
    "hand_left": "cam_left_wrist",
    "hand_right": "cam_right_wrist",
}


def available():
    if os.getenv("RUA_JEV", "1") != "1":
        return False
    try:
        return physical_check.KEY_FILE.stat().st_size > 0
    except OSError:
        return False


def cameras(p):
    return [k for k in vision.views(p) if k in CAMERAS]


def schema(p):
    out = deepcopy(physical_check.SCHEMA)
    out["items"]["properties"]["camera"]["enum"] = cameras(p)
    out["description"] = (
        "Optional EEF checks at multiple waypoints. Use distinct increasing 'after' "
        "indices (1-based after expansion). Only a clear pass continues. "
        "Continuing after each internal check costs one extra dispatch."
    )
    return out


def validate(p, name, args, checks, remaining):
    if checks == []:
        return
    if name != "write_upper" or args.get("mode") != "eef" or not available():
        raise ValueError(
            "Jev is available only for write_upper in EEF mode when configured."
        )
    if not isinstance(checks, list) or len(checks) > len(args["points"]):
        raise ValueError("Use an array of Jev checkpoints within the path.")
    mapped = []
    views = cameras(p)
    for c in checks:
        if not isinstance(c, dict) or c.get("camera") not in views:
            raise ValueError(f"Choose an available Jev camera: {views}")
        mapped.append(dict(c, camera=CAMERAS[c["camera"]]))
    physical_check.validate_checks(
        {"mode": "eef", "waypoints": args["points"], "jev_checks": mapped}
    )
    if (
        remaining is not None
        and 1 + sum(c["after"] < len(args["points"]) for c in checks) > remaining
    ):
        raise ValueError(
            "Not enough dispatches left to complete this path with checkpoints."
        )


def inspect(p, spec, step):
    def rgb(camera):
        jpg = vision.views(p)[camera]["image_data"]
        return cv2.cvtColor(
            cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR),
            cv2.COLOR_BGR2RGB,
        )

    try:
        # Keep the CoRobot camera name in the request and evidence.
        return physical_check.inspect_frame(spec, step, rgb)
    except Exception as exc:  # noqa: BLE001 - never retry a prefix on provider failure
        return dict(spec, verdict="unavailable", error=type(exc).__name__)


def prefix(packet, n):
    """Slice an already verified fixed-base joint packet, never a chassis delta."""
    out = {}
    for key, value in packet["result"].items():
        if isinstance(value, dict) and "values" in value:
            out[key] = dict(value, values=value["values"][:n])
        elif isinstance(value, list):
            out[key] = value[:n]
        else:
            out[key] = value
    return {"result": out}


class Sequence:
    """A pending tool call spanning real dispatches. One object per approved motion."""

    def __init__(self, m, points, checks, continuous):
        self.points = points
        # Resolve reviewed hand IDs while they still belong to this observation.
        self.targets = m.drafts.resolve(points) if m.h == 20 else points
        self.checks = checks
        self.continuous = continuous
        self.done = self.steps = 0
        self.history = []
        self.outcomes = []

    def part(self, packet, observation):
        start = self.done
        end = next(
            (s["after"] for s in self.checks if s["after"] > start), len(self.points)
        )
        nodes = self.points[start:end]
        length = sum(node["steps"] for node in nodes)
        self.done = end
        self.steps += length
        return (
            "write_upper",
            {"observation": observation, "mode": "eef", "points": nodes},
            prefix(packet, length),
        )

    def advance(self, m, p, n, log):
        """A new observation acknowledges only the prefix already dispatched."""
        spec = next((c for c in self.checks if c["after"] == self.done), None)
        reason = None
        if spec:
            result = inspect(p, spec, self.steps)
            log("jev_check", result=result)
            verdict = result["verdict"]
            self.outcomes.append({"after": self.done, "verdict": verdict})
            if verdict != "pass_state":
                reason = verdict
        if not reason and self.done < len(self.points):
            from .preflight import check

            try:
                # Never resume a stale joint path after a physical check.
                packet = check(
                    m,
                    p,
                    m.upper(
                        mode="eef",
                        points=self.targets[self.done :],
                        continuous=self.continuous,
                    ),
                )
            except (
                ValueError,
                TypeError,
                KeyError,
                OverflowError,
                RuntimeError,
                OSError,
                subprocess.SubprocessError,
            ) as exc:
                log("jev_recheck_rejected", error=str(exc)[:220])
                reason = "remaining_path_rejected"
            else:
                self.history.extend((p.get("history") or {}).get("images", []))
                t = p.get("control_seconds", 0)
                if t > 0 and abs(round(t) - t) < 0.0005 and "head" in vision.views(p):
                    self.history.append({"seconds": t, "head": p["images"]["head"]})
                return self.part(packet, n), None
        status = {
            "completed_waypoints": self.done,
            "remaining_waypoints": len(self.points) - self.done,
            "checks": self.outcomes,
        }
        if reason:
            status["reason"] = reason
            log("jev_interrupt", **status)
        history = self.history + list((p.get("history") or {}).get("images", []))
        key = "jev_interrupt" if reason else "jev_result"
        return None, dict(p, history={"images": history, "rate_hz": 1}, **{key: status})
