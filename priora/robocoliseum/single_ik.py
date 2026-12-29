"""Local URDF kinematics for six-axis, joint-only Isaac transports."""

import json
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .catalog import REF

CENTERS = {"agilex": "gripper_{}_center_link", "arx": "gripper_{}_center"}


@lru_cache(maxsize=4)
def arm_chain(robot, side):
    return ArmChain(robot, side)


class ArmChain:
    """base_link to the physical gripper center. No scene state or simulator IK."""

    def __init__(self, robot, side):
        self.side = side
        slot = ("left", "right").index(side)
        root = REF / "geometry"
        cfg = json.loads((root / f"{robot}.json").read_text())
        urdf = ET.parse(root / robot / f"{robot}.urdf")
        self.load_chain(
            urdf,
            CENTERS[robot].format(side[0]),
            cfg["arm_joints"][slot * 6 : (slot + 1) * 6],
        )

    def load_chain(self, urdf, tip, expected_names):
        parents = {j.find("child").get("link"): j for j in urdf.findall("joint")}
        self.tip = link = tip
        joints = []
        while link != "base_link":
            joint = parents[link]
            joints.append(joint)
            link = joint.find("parent").get("link")

        origins, axes, limits, names = [], [], [], []
        fixed = np.eye(4)
        for j in reversed(joints):
            origin = j.find("origin")
            if origin is not None:
                local = np.eye(4)
                local[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                local[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
                fixed = fixed @ local
            if j.get("type") == "fixed":
                continue
            if j.get("type") != "revolute":
                raise ValueError("Unsupported arm joint")
            names.append(j.get("name"))
            origins.append(fixed)
            fixed = np.eye(4)
            axes.append(np.fromstring(j.find("axis").get("xyz"), sep=" "))
            limits.append([float(j.find("limit").get(k)) for k in ("lower", "upper")])
        if names != expected_names or len(names) != 6:
            raise ValueError("URDF does not match the arm observation order")
        self.origins = np.array(origins)
        self.axes = np.array(axes)
        self.bounds = np.array(limits).T
        self.tip_offset = fixed

    def forward(self, q):
        """Return the TCP and each joint frame before its own rotation."""
        rot = Rotation.from_rotvec(self.axes * np.asarray(q)[:, None]).as_matrix()
        frames = self.origins.copy()
        for i in range(1, 6):
            previous = frames[i - 1].copy()
            previous[:3, :3] = previous[:3, :3] @ rot[i - 1]
            frames[i] = previous @ frames[i]
        last = frames[-1].copy()
        last[:3, :3] = last[:3, :3] @ rot[-1]
        return last @ self.tip_offset, frames

    def pose(self, q):
        tip, _ = self.forward(q)
        return np.r_[tip[:3, 3], Rotation.from_matrix(tip[:3, :3]).as_quat()]

    def solve(self, rows, seed):
        """Continue from measured joints, validating every sample before any send."""
        targets = np.asarray(rows, dtype=float)
        if targets.ndim != 2 or targets.shape[1] != 7 or not np.isfinite(targets).all():
            raise ValueError("Expected finite XYZ and quaternion for each EEF step")
        if np.allclose(targets, self.pose(seed), atol=1e-10, rtol=0):
            return [seed.tolist() for _ in rows]
        rotations = Rotation.from_quat(targets[:, 3:]).as_matrix()
        q = np.clip(seed, *self.bounds)
        out = []
        for step, (xyz, rot) in enumerate(zip(targets[:, :3], rotations), 1):
            q, tip = self._fit(q, xyz, rot)
            mm = 1000 * np.linalg.norm(tip[:3, 3] - xyz)
            deg = np.rad2deg(Rotation.from_matrix(tip[:3, :3] @ rot.T).magnitude())
            if not np.isfinite([mm, deg]).all() or mm > 1.0 or deg > 0.5:
                raise ValueError(
                    f"{self.side.capitalize()} gripper IK failed at step {step} ({mm:.2f} mm, {deg:.2f} deg). "
                    "Adjust the target, add an intermediate orientation or use joint mode."
                )
            out.append(q.tolist())
        return out

    def _fit(self, seed, xyz, rot):
        # Matrix residuals avoid Euler wrap. Each derivative of R is axis x R.
        # Penalize branch changes near wrist singularities (radians relative to last step).
        continuity = 0.003

        def residual(q):
            tip, _ = self.forward(q)
            return np.concatenate(
                (
                    tip[:3, 3] - xyz,
                    0.14 * (tip[:3, :3] - rot).ravel(),
                    continuity * (q - seed),
                )
            )

        def jacobian(q):
            tip, frames = self.forward(q)
            axes = np.einsum("nij,nj->ni", frames[:, :3, :3], self.axes)
            dp = np.cross(axes, tip[:3, 3] - frames[:, :3, 3])
            dr = np.cross(axes[:, None, :], tip[:3, :3].T).transpose(0, 2, 1)
            return np.hstack((dp, 0.14 * dr.reshape(6, 9), continuity * np.eye(6))).T

        result = least_squares(
            residual, seed, jac=jacobian, bounds=self.bounds, max_nfev=35, gtol=1e-10
        )
        return result.x, self.forward(result.x)[0]
