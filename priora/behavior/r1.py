"""R1Pro. All transforms from public URDF, current proprioception and onboard cameras."""

import functools
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from priora.robocoliseum.actions import Motion

from . import base_motion

ROOT = Path(os.environ.get("PRIORA_R1_GEOMETRY", "runs/r1pro")).expanduser().resolve()
SIDES = ("left", "right")


def tf(x, r):
    a = np.eye(4)
    a[:3, :3] = r
    a[:3, 3] = x
    return a


def T7(p):
    return tf(p[:3], R.from_quat(p[3:]).as_matrix())


def xyz(x):
    return np.fromstring(x or "0 0 0", sep=" ")


@functools.lru_cache(maxsize=1)
def joints():
    joints = {}
    for j in ET.parse(ROOT / "r1pro.urdf").findall("joint"):
        a = j.find("origin")
        axis = j.find("axis")
        lim = j.find("limit")
        joints[j.get("name")] = (
            j.find("parent").get("link"),
            j.find("child").get("link"),
            tf(xyz(a.get("xyz")), R.from_euler("xyz", xyz(a.get("rpy"))).as_matrix())
            if a is not None
            else np.eye(4),
            xyz(axis.get("xyz")) if axis is not None else np.zeros(3),
            j.get("type"),
            [float(lim.get(k)) for k in ["lower", "upper"]]
            if lim is not None and j.get("type") not in ("continuous", "fixed")
            else None,
        )
    return joints


TRUNK = [f"torso_joint{i + 1}" for i in range(4)]
ARMS = {s: [f"{s}_arm_joint{i + 1}" for i in range(7)] for s in SIDES}


def limits(keys):
    return np.array([joints()[k][-1] for k in keys]).T


def fk(values):
    frames = {"base_link": np.eye(4)}
    for k, (par, ch, origin, axis, kind, _) in joints().items():
        if par not in frames:
            continue
        mat = frames[par] @ origin
        if k in values:
            if kind == "prismatic":
                mat[:3, 3] += mat[:3, :3] @ axis * values[k]
            else:
                mat[:3, :3] = mat[:3, :3] @ R.from_rotvec(axis * values[k]).as_matrix()
        frames[ch] = mat
    return frames


@functools.lru_cache(maxsize=1)
def meshes():
    with np.load(ROOT / "mesh.npz") as d:
        return {k[:-2]: (d[k], d[k[:-2] + "_f"]) for k in d.files if k.endswith("_v")}


def link_poses(robot, s):
    q = dict(zip(TRUNK, s["waist_joint_states"]))
    for i, side in enumerate(SIDES):
        q.update(zip(ARMS[side], s["arm_joint_states"][7 * i : 7 * i + 7]))
        q.update(
            {
                f"{side}_gripper_finger_joint{j + 1}": s["finger_qpos"][2 * i + j]
                for j in range(2)
            }
        )
    frames = fk(q)
    return {k: (frames[k], v, f) for k, (v, f) in meshes().items() if k in frames}


class Chain:
    def __init__(self, side, m):
        self.side = side
        self.tip = side + "_eef (measured R1Pro tool frame)"
        self.bounds = limits(ARMS[side])
        self.geom = [joints()[k][2:4] for k in ARMS[side]]
        self.base = fk(dict(zip(TRUNK, m.q["waist"])))[side + "_arm_base_link"]
        self.off = np.eye(4)
        self.off = np.linalg.inv(self.fk(m.q[side + "_arm"])[0]) @ T7(
            m.pose[side + "_arm"]
        )

    def fk(self, q):
        f = self.base
        piv = []
        axes = []
        for (origin, axis), v in zip(self.geom, q):
            f = f @ origin
            piv.append(f[:3, 3].copy())
            axes.append(f[:3, :3] @ axis)
            f[:3, :3] = f[:3, :3] @ R.from_rotvec(axis * v).as_matrix()
        t = f @ self.off
        return t, np.vstack((np.cross(axes, t[:3, 3] - piv).T, np.array(axes).T))

    def solve(self, rows, seed):
        q = np.array(seed, float)
        out = []
        for i, row in enumerate(rows):
            prev = q.copy()
            target = T7(row)

            def err(q, target=target):
                a, J = self.fk(q)
                return np.r_[
                    target[:3, 3] - a[:3, 3],
                    R.from_matrix(target[:3, :3] @ a[:3, :3].T).as_rotvec(),
                ], J

            for _ in range(24):
                e, J = err(q)
                if np.linalg.norm(e[:3]) < 0.0007 and np.linalg.norm(e[3:]) < 0.004:
                    break
                dq = J.T @ np.linalg.solve(J @ J.T + 0.0003 * np.eye(6), e)
                q = np.clip(
                    q + dq * min(1, 0.105 / max(np.abs(dq).max(), 1e-8)), *self.bounds
                )
            e, _ = err(q)
            if (
                np.linalg.norm(e[:3]) > 0.006
                or np.linalg.norm(e[3:]) > 0.04
                or np.max(abs(q - prev)) > 0.28
            ):
                raise ValueError(
                    f"{self.side} EEF step {i + 1} infeasible or discontinuous (position error {np.linalg.norm(e[:3]):.3f}m, angular error {np.linalg.norm(e[3:]):.3f}rad). No movement. Adjust range, posture, orientation or duration."
                )
            out.append(q.tolist())
        return out


class R1(Motion):
    profiles = {("r1pro", "parallel_gripper"): (7, 1, 1.0)}
    automatic_end = True
    depth_links = staticmethod(link_poses)
    drive_hint = """BEHAVIOR uses the task step budget and native completion conditions. One step is 1/30 s. Base deltas use body axes with planar speed up to 0.75 m/s and yaw speed up to 1 rad/s. Base translation and yaw ramp up and brake together. Short schedules automatically stretch within max_steps, including upper waypoints in move_together. The chassis can slip or tip. The four waist joints in order are the R1Pro trunk joints, the head is attached to the trunk. For Cartesian plans move the waist separately. Use joint mode for simultaneous trunk and arm changes."""

    def __init__(self, p, hands=None):
        super().__init__(
            {"backend": "isaac", "robot": "r1pro", "base": "mobile", "hz": 30}, p, hands
        )
        self.chains = {s + "_arm": Chain(s, self) for s in SIDES}

    def state(self):
        return dict(
            super().state(),
            waist_limits_rad=limits(TRUNK).T.round(4).tolist(),
            control_hz=30,
        )

    def drive(self, *, dx, dy, yaw_deg, steps):
        timing = base_motion.schedule(
            base_motion.delta(dx, dy, yaw_deg), [steps], self.cap
        )
        packet = super().drive(
            dx=dx, dy=dy, yaw_deg=yaw_deg, steps=timing["scheduled"][0]
        )
        packet["base_timing"] = timing
        return packet

    def together(self, *, base, mode, points, continuous=False):
        if not isinstance(base, dict) or set(base) != {"dx", "dy", "yaw_deg"}:
            raise ValueError("Provide dx, dy and yaw_deg for this chunk")
        if (
            not isinstance(points, list)
            or not points
            or not all(isinstance(pt, dict) for pt in points)
        ):
            raise ValueError("Supply upper-body waypoints for the base move")
        timing = base_motion.schedule(
            base_motion.delta(**base), [pt.get("steps") for pt in points], self.cap
        )
        timed = [
            dict(pt, steps=n) for pt, n in zip(points, timing["scheduled"], strict=True)
        ]
        packet = super().together(
            base=base, mode=mode, points=timed, continuous=continuous
        )
        packet["base_timing"] = timing
        return packet

    @staticmethod
    def base_progress(base, n):
        return base_motion.progress(base_motion.delta(**base), n)

    def preview_base(self, p, *, dx, dy, yaw_deg, view="head"):
        from .base_preview import render

        return render(p, view, base_motion.delta(dx, dy, yaw_deg), self.cap)

    def _packet(self, rows, kind, drive=None):
        if kind == "EEF_ABS" and not np.allclose(rows["waist"], self.q["waist"]):
            raise ValueError("Change trunk in joint mode before EEF control.")
        for k, b in [("waist", limits(TRUNK))] + (
            [(k, c.bounds) for k, c in self.chains.items()]
            if kind == "JOINT_ABS"
            else []
        ):
            v = np.array(rows[k])
            if (v < b[0] - 0.01).any() or (v > b[1] + 0.01).any():
                raise ValueError(k + " exceeds R1Pro joint limits")
        return super()._packet(rows, kind, drive)


def actions(packet):
    r = packet["result"]
    n = len(r["waist"]["values"])
    if len(r["wheels"]["values"]) != n:
        raise ValueError("Chassis and upper body must have equal action horizons")
    base = base_motion.velocities(r["wheels"]["values"][0], n)
    channels = [base, np.array(r["waist"]["values"])]
    for s in SIDES:
        arm = r[s + "_arm"]
        if arm["kind"] != "JOINT_ABS":
            raise ValueError("IK not performed")
        channels.extend([np.array(arm["values"]), 2 * np.array(r[s + "_effector"]) - 1])
    arr = np.concatenate(channels, axis=1).astype("f")
    if (
        arr.shape != (n, 23)
        or not np.isfinite(arr).all()
        or np.max(abs(arr[:, :3])) > 1.001
    ):
        raise ValueError("Invalid action")
    return arr
