"""CoRobot packet adapter for simulation. Independent or synchronized base and upper controls."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FINISH_HOLD_STEPS = 90

# Wire values, not metres. Never pass these negative angles as RoboDojo widths.
PROFILES = {
    ("a2d_sim", "zhiyuan_gripper_omnipicker"): (7, 1, -0.785),
    ("g2a_sim", "zhiyuan_gripper_omnipicker"): (7, 1, -0.785),
    ("g2a_sim", "zhiyuan_gripper_ctek90d"): (7, 1, None),
    ("arx_sim", "arx_gripper"): (6, 1, -3.5),
    ("agilex_sim", "agilex_gripper"): (6, 1, -3.5),
    ("g2a_sim", "wuji"): (7, 20, None),
}


def vec(v, n):
    a = np.asarray(v)
    if a.shape != (n,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite numbers")
    return a.astype(float)


def index(value, lo=1, hi=256):
    if type(value) != int or not lo <= value <= hi:
        raise ValueError(f"Expected an integer in [{lo},{hi}]")
    return value


def clean(obj):
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 3)
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(e) for e in obj]
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    return obj


def pose_values(pose):
    pos = vec(pose["position"], 3)
    quat = Rotation.from_quat(vec(pose["orientation"], 4))
    return np.r_[pos, quat.as_quat()]


def pretty(pose):
    return clean(
        [*pose[:3], *Rotation.from_quat(pose[3:]).as_euler("xyz", degrees=True)]
    )


def interpolate(start, end, n, pose=False):
    t = np.linspace(0, 1, n + 1)[1:]
    t = t * t * (3 - 2 * t)
    result = start + (end - start) * t[:, None]
    if pose:
        result[:, 3:] = Slerp([0, 1], Rotation.from_quat([start[3:], end[3:]]))(
            t
        ).as_quat()
    return result.tolist()


def continuous_xyz(start, rows, points, hand_start, hand_rows):
    """Blend translation through compatible knots without cutting across stops."""
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

    ticks = np.cumsum([0] + [item["steps"] for item in points])
    path = np.asarray(rows, dtype=float)
    xyz = np.vstack([start[:3], path[ticks[1:] - 1, :3]])
    velocity = PchipInterpolator(ticks, xyz).derivative()(ticks)
    velocity[[0, -1]] = 0.0
    displacement = np.diff(xyz, axis=0)
    grip = np.vstack([hand_start, np.asarray(hand_rows)[ticks[1:] - 1]])
    changes = np.any(np.abs(np.diff(grip, axis=0)) > 1e-8, axis=1)
    for i in range(1, len(points)):
        if displacement[i - 1] @ displacement[i] <= 0 or changes[i - 1] or changes[i]:
            velocity[i] = 0.0
    path[:, :3] = CubicHermiteSpline(ticks, xyz, velocity)(np.arange(1, ticks[-1] + 1))
    # Keep all endpoints exact, including the final target.
    path[ticks[1:] - 1, :3] = xyz[1:]
    return path.tolist()


class Motion:
    profiles = PROFILES
    automatic_end = False
    drive_hint = "Each motion dispatch counts toward stage efficiency."
    depth_links = None

    def __init__(self, route, p, hand_targets=None, *, chains=None):
        self.route = route
        self.profile = key = p["robot_type"], p["ee_type"]
        if key not in self.profiles:
            raise ValueError("Unknown simulator embodiment " + str(key))
        self.d, self.h, self.open = self.profiles[key]
        self.chains = {}
        self.native = route["backend"] != "isaac"
        self.contract = p.get("action_contract") or {}
        self.cap = min(256, int(self.contract.get("max_chunk_size", 256)))
        s = p["states"]
        self.mobile = (
            route["base"] == "mobile"
            and not self.native
            and len(s.get("chassis_states") or []) == 3
        )
        if self.mobile:
            vec(s["chassis_states"], 3)
        self.q = {}
        for prefix, d, key in [
            ("arm", self.d, "arm_joint_states"),
            ("hand", self.h, "gripper_states"),
        ]:
            values = vec(s[key], d * 2)
            for i, side in enumerate(("left", "right")):
                self.q[side + "_" + prefix] = values[i * d : (i + 1) * d]
        for group in ("waist", "head"):
            values = s.get(group + "_joint_states")
            # Newton exposes head/waist observations for FK, but its runner
            # only controls the arms and fingers. Omit fixed channels entirely.
            if route["backend"] == "isaac" and values:
                self.q[group] = vec(values, len(values))
        self.holds = self.q.copy()
        for side, value in (hand_targets or {}).items():
            if side not in ("left_hand", "right_hand"):
                raise ValueError("Invalid hold channel")
            self.holds[side] = vec(value, self.h)
        self.pose = {}
        self.fk_arm_base = None
        frame = (s.get("end_pose") or {}).get("base_link") or {}
        if self.d == 6:
            from .single_ik import arm_chain

            if route["robot"] + "_sim" != self.profile[0]:
                raise ValueError("Robot does not match the configured URDF")
            for side in ("left", "right"):
                name = side + "_arm"
                chain = (
                    chains[name]
                    if chains is not None
                    else arm_chain(route["robot"], side)
                )
                self.chains[name] = chain
                self.pose[name] = chain.pose(self.q[name])
        elif all(frame.get(k + "_arm") for k in ["left", "right"]):
            self.pose = {
                side + "_arm": pose_values(frame[side + "_arm"])
                for side in ("left", "right")
            }

        elif route["robot"] == "G2_crsB_wuji":
            # Newton reports measured joints but may omit both tool poses.
            from .robot_depth import link_transforms

            frames = link_transforms(route["robot"], s)
            if all(
                k in frames
                for k in ("arm_l_end_link", "arm_r_end_link", "arm_base_link")
            ):
                self.fk_arm_base = frames["arm_base_link"]
                for side in ("left", "right"):
                    tip = frames[f"arm_{side[0]}_end_link"]
                    self.pose[side + "_arm"] = np.r_[
                        tip[:3, 3], Rotation.from_matrix(tip[:3, :3]).as_quat()
                    ]
        if self.h == 20:
            from .wuji import ROBOT, convert

            if route["robot"] != ROBOT:
                raise ValueError("Wuji palm frame requires its matching robot model")
            self.pose = {k: convert(k, v, to_palm=True) for k, v in self.pose.items()}
            self.drafts = None

    def state(self):
        state = {
            "platform": self.profile,
            "control": "dual arm",
            "base_enabled": self.mobile,
            "max_steps": self.cap,
            "joints": clean(self.q),
            "eef_xyz_rpy_deg": {k: pretty(v) for k, v in self.pose.items()},
            "hand_controls": (
                f"normalized opening 0=closed,1=open. raw state open={self.open}, closed=0"
                if self.open
                else "Wuji"
                if self.h == 20
                else "CTEK outer joint radians in [-0.91,0], 0 open. Check motion in the images."
            ),
        }

        if self.chains:
            state["eef_frame"] = {k: chain.tip for k, chain in self.chains.items()}
            state["arm_limits_rad"] = {
                k: clean(chain.bounds.T) for k, chain in self.chains.items()
            }
        if self.h == 20:
            from .wuji import describe

            state.update(describe(self))
        return state

    def _packet(self, rows, kind, drive=None):
        n = len(rows["right_arm"])
        index(n, 1, self.cap)
        # Official Isaac couples intrinsics and extrinsics to this flag.
        # The simulator-side relay removes depth images before transmission.
        a = {"need_depth": True} if not self.native else {}
        for name, data in rows.items():
            if len(data) != n or not np.isfinite(data).all():
                raise ValueError("Inconsistent action horizon")
            if name.endswith("_arm"):
                a[name] = {"kind": kind, "values": data}
                if kind == "EEF_ABS":
                    a[name]["base_link"] = "base_link"
            elif name.endswith("_hand"):
                a[name.replace("_hand", "_effector")] = data
            else:
                a[name] = {"kind": "JOINT_ABS", "values": data}
        if self.mobile and drive is None:
            drive = np.zeros(3)  # cancel a pending chassis goal at the new anchor
        if drive is not None:
            # One relative goal, never integrate the same delta a second time.
            a["wheels"] = {"kind": "POSE_DELTA", "values": [drive.tolist()] * n}
        return {"result": a}

    def hold(self, n=1):
        return self._packet(
            {k: [v.tolist()] * n for k, v in self.holds.items()}, "JOINT_ABS"
        )

    def drive(self, *, dx, dy, yaw_deg, steps):
        if not self.mobile:
            raise ValueError("No free chassis on this configuration and snapshot")
        n = index(steps, 1, self.cap)
        target = vec([dx, dy, yaw_deg], 3)
        target[2] = np.deg2rad(target[2])
        return self._packet(
            {k: [v.tolist()] * n for k, v in self.holds.items()}, "JOINT_ABS", target
        )

    def upper(self, *, mode, points, continuous=False):
        if mode not in ("eef", "joint") or mode == "eef" and not self.pose:
            raise ValueError("Choose eef when available, or joint for joint targets")
        ee = mode == "eef"
        if not isinstance(points, list) or not points:
            raise ValueError("Supply at least one waypoint")
        current = self.holds.copy()
        if ee:
            current.update(self.pose)
        out = {k: [] for k in current}
        total = 0
        for item in points:
            if not isinstance(item, dict):
                raise TypeError("Waypoint must be an object")
            n = index(item.get("steps"), 1, self.cap)
            total += n
            index(total, 1, self.cap)
            targets = {}
            for k, v in item.items():
                if k == "steps":
                    continue
                if k not in current:
                    raise ValueError("Unavailable upper-body channel: " + k)
                if ee and k.endswith("_arm"):
                    if not isinstance(v, list) or len(v) not in (3, 6):
                        raise ValueError("Expected [x,y,z] or [x,y,z,roll,pitch,yaw]")
                    val = vec(v, len(v))
                    quat = (
                        Rotation.from_euler("xyz", val[3:], degrees=True).as_quat()
                        if len(val) == 6
                        else current[k][3:]
                    )
                    targets[k] = np.r_[val[:3], quat]
                else:
                    v = vec(v, len(current[k]))
                    if k.endswith("_hand") and self.open is not None:
                        if not 0 <= v[0] <= 1:
                            raise ValueError("Opening must be in [0,1]")
                        v = v * self.open
                    if (
                        k.endswith("_hand")
                        and self.h == 1
                        and self.open is None
                        and not -0.91 <= v[0] <= 0
                    ):
                        raise ValueError(
                            "CTEK expects outer joint radians in [-0.91,0]"
                        )
                    targets[k] = v
            if not targets:
                raise ValueError("No target specified")
            for k, v in current.items():
                end = targets.get(k, v)
                out[k].extend(interpolate(v, end, n, ee and k in self.pose))
                current[k] = end
        if self.contract.get("bounds") is not None:
            limits = np.array(self.contract["bounds"])
            if limits.shape == (54, 2):
                h = np.c_[out["left_hand"], out["right_hand"]]
                if ((h < limits[14:, 0] - 0.05) | (h > limits[14:, 1] + 0.05)).any():
                    raise ValueError("Finger target exceeds the native contract")
        if continuous and ee and len(points) > 1:
            for key, start in self.pose.items():
                if any(key in p for p in points):
                    hand = key.replace("_arm", "_hand")
                    out[key] = continuous_xyz(
                        start, out[key], points, self.holds[hand], out[hand]
                    )
        if self.h == 20 and ee:
            from .wuji import convert

            # Interpolate in palm space, then convert for the native solver.
            for key in self.pose:
                out[key] = convert(key, out[key], to_palm=False).tolist()
        return self._packet(out, "EEF_ABS" if ee else "JOINT_ABS")

    def together(self, *, base, mode, points, continuous=False):
        """One synchronized CoRobot chunk. The servo owns the planar anchor."""
        if not self.mobile:
            raise ValueError("No mobile base")
        if not isinstance(base, dict) or set(base) != {"dx", "dy", "yaw_deg"}:
            raise ValueError("Provide dx, dy and yaw_deg for this chunk")
        pkt = self.upper(mode=mode, points=points, continuous=continuous)
        total = len(pkt["result"]["right_arm"]["values"])
        wheels = self.drive(**base, steps=total)["result"]["wheels"]
        # Sending composed world coordinates to IK would apply the base motion twice.
        pkt["result"]["wheels"] = wheels
        return pkt


def compose_poses(poses, base, progress=None):
    """Express mobile-frame EEF commands in the chunk-start frame for preview only.

    Use a smooth nominal path to the servo endpoint. Physics controls the actual
    base time profile. One input row per simulated step, no initial row.
    """
    local = np.asarray(poses, dtype=float)
    if local.ndim != 2 or local.shape[1] != 7 or not len(local):
        raise ValueError("Expected Nx7 pose rows")
    target = vec([base["dx"], base["dy"], base["yaw_deg"]], 3)
    if progress is None:
        motion = np.asarray(interpolate(np.zeros(3), target, len(local)))
    else:
        motion = np.asarray(progress).reshape(len(local), 1) * target
    R = Rotation.from_euler("z", motion[:, 2:3], degrees=True)
    xyz = R.apply(local[:, :3])
    xyz[:, :2] += motion[:, :2]
    return np.c_[xyz, (R * Rotation.from_quat(local[:, 3:])).as_quat()]
