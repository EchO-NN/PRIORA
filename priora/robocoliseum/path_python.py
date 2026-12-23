"""Optional, observation-scoped waypoint calculation. No simulator handles."""

import base64
import importlib.util
import json
import math
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from . import vision

HELP = (
    "Isolated Python for regular, repetitive or smooth continuous paths. No robot movement. "
    "Fresh call with np, scipy, cv2, math, state (current observation dict), "
    "rgb (view name to RGB uint8 array), spatial (this observation's spatial_query result or []). "
    "Assign points to a list of waypoint dicts (steps optional for EEF), or print short results. "
    "Use the returned ID as points in preview_upper or a motion tool at this observation. "
    "Verify the goal and path before motion. No filesystem, network or subprocesses."
)


def enabled():
    """Available to every GPT-controlled task unless disabled for a baseline."""
    return os.environ.get("RUA_PYTHON", "1") == "1"


def command():
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    stdlib = Path(sysconfig.get_path("stdlib"))
    cmd = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--cap-drop",
        "ALL",
        "--hostname",
        "calculator",
        "--ro-bind",
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
        "--ro-bind",
        "/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        "/lib64/ld-linux-x86-64.so.2",
        "--ro-bind",
        str(Path(sys.executable).resolve()),
        "/rt/bin/" + version,
        "--ro-bind",
        str(stdlib),
        "/rt/lib/" + version,
        "--tmpfs",
        "/rt/lib/" + version + "/site-packages",
        "--remount-ro",
        "/rt/lib/" + version + "/site-packages",
        "--ro-bind",
        str(Path(__file__).with_name("path_worker.py")),
        "/calculate.py",
        "--ro-bind",
        "/dev/null",
        "/dev/null",
        "--ro-bind",
        "/dev/urandom",
        "/dev/urandom",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "LC_ALL",
        "C.UTF-8",
    ]
    # A virtual environment may install these outside the base interpreter.
    for package, libraries in (
        ("numpy", ("numpy.libs",)),
        ("scipy", ("scipy.libs",)),
        ("cv2", ("opencv_python.libs", "opencv_python_headless.libs")),
    ):
        spec = importlib.util.find_spec(package)
        if not spec or not spec.origin:
            raise ValueError(f"Missing Python motion dependency: {package}")
        site = Path(spec.origin).resolve().parent.parent
        for name in (package, *libraries):
            if (site / name).is_dir():
                cmd += ["--ro-bind", str(site / name), "/packages/" + name]
    return cmd + ["--remount-ro", "/", "/rt/bin/" + version, "-ISB", "/calculate.py"]


def calculate(code, state, p, spatial):
    if type(code) is not str or not 0 < len(code) <= 12000:
        raise ValueError("Expected 1 to 12000 characters of Python.")
    payload = {
        "code": code,
        "state": state,
        "spatial": spatial,
        "rgb": {
            k: base64.b64encode(v["image_data"]).decode("ascii")
            for k, v in vision.views(p).items()
        },
    }
    try:
        with tempfile.TemporaryFile() as out:
            proc = subprocess.run(
                command(),
                check=False,
                input=json.dumps(payload).encode(),
                stdout=out,
                stderr=subprocess.DEVNULL,
                timeout=8,
                env={},
                cwd="/",
                close_fds=True,
            )
            if proc.returncode:
                raise ValueError("Python worker unavailable or resource limit reached")
            out.seek(0)
            result = json.loads(out.read(262145))
    except (
        OSError,
        subprocess.TimeoutExpired,
        RecursionError,
        json.JSONDecodeError,
        UnicodeError,
    ) as exc:
        raise ValueError("Python computation failed or exceeded limits") from exc
    if not isinstance(result, dict) or not isinstance(result.get("output", ""), str):
        raise TypeError("Invalid computation result")
    if "error" in result:
        raise ValueError(str(result["error"])[:350])
    return result.get("output", "")[:2550], result.get("points")


def check_points(m, points):
    if not isinstance(points, list) or not 1 <= len(points) <= m.cap:
        raise ValueError("Assign points to a nonempty list of waypoint dicts.")
    steps = 0
    for wp in points:
        if not isinstance(wp, dict) or not wp.keys() - {"steps"}:
            raise ValueError("Each waypoint needs at least one channel.")
        count = wp.get("steps", 1)
        if type(count) is not int or not 1 <= count <= m.cap:
            raise ValueError(
                "Expected positive integer waypoint steps within max_steps."
            )
        steps += count
        for key, val in wp.items():
            if key == "steps":
                continue
            if key not in m.q:
                raise ValueError("Unknown channel in generated waypoint")
            if m.h == 20 and key.endswith("_hand"):
                if not isinstance(val, str) or len(val) > 40:
                    raise ValueError("Use a reviewed hand ID")
                continue
            lengths = {len(m.q[key])}
            if key.endswith("_arm") and m.pose:
                lengths.update((3, 6))
            if (
                not isinstance(val, list)
                or len(val) not in lengths
                or not all(
                    type(x) in (int, float) and abs(x) < 1e9 and math.isfinite(x)
                    for x in val
                )
            ):
                raise ValueError("Invalid generated channel vector for " + key)
    if steps > m.cap:
        raise ValueError(f"Generated {steps} steps exceeds max_steps={m.cap}.")
    if any("steps" not in wp for wp in points):
        from .motion_program import schedule

        return sum(node["steps"] for node in schedule(m, points))
    return steps


class Plans:
    """One instance per observation. Tokens do not survive a dispatch."""

    def __init__(self, observation):
        self.n = observation
        self.points = {}
        self.spatial = []

    def run(self, m, p, state, args):
        if type(args.get("observation")) is not int or args["observation"] != self.n:
            raise ValueError(f"Stale observation. Use observation {self.n}.")
        output, points = calculate(args["code"], state, p, self.spatial)
        result = {"observation": self.n, "output": output}
        if points is not None:
            steps = check_points(m, points)
            token = f"P{self.n}-{len(self.points) + 1}"
            self.points[token] = points
            result.update(
                plan=token,
                count=len(points),
                steps=steps,
                first=points[0],
                last=points[-1],
            )
        return result

    def resolve(self, args):
        token = args.get("points")
        if not isinstance(token, str):
            return args, None
        if token not in self.points:
            raise ValueError(
                "Use a plan ID from this observation or supply a waypoint list."
            )
        return dict(args, points=self.points[token]), token
