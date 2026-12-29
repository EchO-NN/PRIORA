"""RoboDojo X5 kinematics. Inputs are the public proprioception and local robot assets."""

import xml.etree.ElementTree as ET
from functools import cached_property
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from ..robocoliseum.actions import Motion, vec
from ..robocoliseum.single_ik import ArmChain
from .camera_geometry import pose_matrix, validate_transform
from .robodojo_server.fingertips import load_fingertip_geometry, predict_fingertips

SIDES = ("left", "right")
ROBOT = "robodojo_x5"


class Chain(ArmChain):
    def __init__(self, side, urdf, robot):
        self.side = side
        self.load_chain(urdf, robot.ee_link_name, robot.arm_joints_name)
        self.tip = side + "_fingertip_midpoint"


def measured(obs, i):
    return pose_matrix(obs["eef_positions"][i], obs["eef_quaternions_wxyz"][i])


def finger_midpoint(robot):
    geometry = load_fingertip_geometry(robot)

    def midpoint(opening):
        tips = predict_fingertips(
            {
                "position": [0] * 3,
                "quaternion_wxyz": [1, 0, 0, 0],
                "gripper_opening": opening,
            },
            geometry,
        )
        return np.mean(list(tips.values()), axis=0)

    if not np.allclose(midpoint(0), midpoint(1), atol=1e-6):
        raise ValueError("Expected a symmetric parallel gripper")
    return midpoint(0)


class Rig:
    """Anchor both arms once using FK and public link6 measurements at reset."""

    def __init__(self, root, obs):
        path = root / "Assets/Robots/x5"
        cfg = yaml.safe_load((path / "robot_config.yml").read_text())
        self.robot = robot = SimpleNamespace(**cfg, ee_link_name=cfg["ee_link"])
        robot.urdf_path = path / robot.urdf_path
        self.urdf = ET.parse(robot.urdf_path)
        self.mid = finger_midpoint(robot)
        self.chains = {}
        self.roots = {}
        q = vec(obs["states"], 14)
        for i, side in enumerate(SIDES):
            chain = Chain(side, self.urdf, robot)
            tcp, _ = chain.forward(q[i * 7 : i * 7 + 6])
            self.roots[side] = measured(obs, i) @ np.linalg.inv(tcp)
            self.chains[side + "_arm"] = chain
        # x forward, y left and z up. Both arms and all cameras share this frame.
        left, right = [self.roots[k][:3, 3] for k in SIDES]
        y = left - right
        y[2] = 0
        if np.linalg.norm(y) < 1e-4:
            raise ValueError("Coincident X5 arm mounts")
        y /= np.linalg.norm(y)
        z = np.array([0.0, 0.0, 1.0])
        frame = np.eye(4)
        frame[:3, :3] = np.column_stack([np.cross(y, z), y, z])
        frame[:3, 3] = (left + right) / 2
        self.to_base = np.linalg.inv(validate_transform(frame))
        for side in SIDES:
            chain = self.chains[side + "_arm"]
            chain.origins[0] = self.to_base @ self.roots[side] @ chain.origins[0]
            chain.tip_offset[:3, 3] += chain.tip_offset[:3, :3] @ self.mid

    def states(self, obs):
        q = vec(obs["states"], 14)
        opening = q[[6, 13]]
        if np.any((opening < -1e-5) | (opening > 1.00001)):
            raise ValueError("Invalid gripper commands")
        for i, side in enumerate(SIDES):
            expected = self.to_base @ measured(obs, i)
            expected[:3, 3] += expected[:3, :3] @ self.mid
            actual, _ = self.chains[side + "_arm"].forward(q[i * 7 : i * 7 + 6])
            if (
                np.linalg.norm(expected[:3, 3] - actual[:3, 3]) > 0.002
                or Rotation.from_matrix(expected[:3, :3].T @ actual[:3, :3]).magnitude()
                > 0.01
            ):
                raise ValueError("X5 FK disagrees with measured pose for " + side)
        return {
            "arm_joint_states": np.r_[q[:6], q[7:13]].tolist(),
            "gripper_states": np.clip(opening, 0, 1).tolist(),
        }

    @cached_property
    def meshes(self):
        # Only loaded on the first depth query.
        import trimesh

        meshes = {}
        for link in ["base_link"] + [f"link{i}" for i in range(1, 9)]:
            element = self.urdf.find(f"link[@name='{link}']/collision")
            mesh = element.find("geometry/mesh")
            model = trimesh.load_mesh(
                self.robot.urdf_path.parent / mesh.get("filename"), process=False
            )
            v = np.asarray(model.vertices) * np.fromstring(
                mesh.get("scale", "1 1 1"), sep=" "
            )
            origin = element.find("origin")
            if origin is not None:
                angles = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                v = Rotation.from_euler("xyz", angles).apply(v) + np.fromstring(
                    origin.get("xyz", "0 0 0"), sep=" "
                )
            meshes[link] = (v, np.asarray(model.faces, dtype=np.int32))
        return meshes

    def depth_links(self, robot, states):
        if robot != ROBOT:
            raise ValueError("Unexpected robot")
        output = {}
        for side, q in zip(SIDES, np.reshape(states["arm_joint_states"], (2, 6))):
            chain = self.chains[side + "_arm"]
            tcp, frames = chain.forward(q)
            output[side + "_base"] = (
                self.to_base @ self.roots[side],
                *self.meshes["base_link"],
            )
            for j, frame in enumerate(frames):
                frame[:3, :3] = (
                    frame[:3, :3]
                    @ Rotation.from_rotvec(chain.axes[j] * q[j]).as_matrix()
                )
                name = "link" + str(j + 1)
                output[side + "_" + name] = (frame, *self.meshes[name])
            # A closed command tells us nothing about actual contact width.
            # Use the nominal open-stop geometry only after a sustained open command.
            if states.get("open_stop", {}).get(side):
                link6 = tcp.copy()
                link6[:3, 3] -= tcp[:3, :3] @ self.mid
                for joint in self.robot.gripper_joints_name:
                    node = self.urdf.find(f"joint[@name='{joint}']")
                    origin = node.find("origin")
                    fixed = np.eye(4)
                    fixed[:3, :3] = Rotation.from_euler(
                        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    ).as_matrix()
                    fixed[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
                    axis = np.fromstring(node.find("axis").get("xyz"), sep=" ")
                    fixed[:3, 3] += (
                        fixed[:3, :3] @ axis * float(node.find("limit").get("upper"))
                    )
                    name = node.find("child").get("link")
                    output[side + "_" + name] = (link6 @ fixed, *self.meshes[name])
        return output


class X5(Motion):
    profiles: ClassVar = {(ROBOT + "_sim", "parallel_gripper"): (6, 1, 1.0)}
    automatic_end = True
    platform_hint = (
        "Two fixed arms share one frame centered between their mounts. EEF is the midpoint "
        "of the distal fingertips with link6 orientation. Hand values are opening commands, "
        "not measured contact or force. Use current images to verify physical effects."
    )
    rules_hint = (
        "Use the current RoboDojo instruction and its official detailed scoring conditions. "
        "Respect any stated order or arm assignment. Apply return and release requirements "
        "only when specified. A demonstration arm, if present, is outside your control."
    )
    drive_hint = (
        "RoboDojo counts actual control steps. Stay within remaining_episode_steps."
    )

    def __init__(self, rig, p, proposal=None):
        self.depth_links = rig.depth_links
        self.proposal = proposal
        self.remaining = p["remaining_steps"]
        super().__init__(
            {"backend": "isaac", "robot": ROBOT, "base": "fixed"}, p, chains=rig.chains
        )

    def state(self):
        return dict(
            super().state(),
            remaining_episode_steps=self.remaining,
            control_hz=self.contract["control_hz"],
        )

    def _packet(self, rows, kind, drive=None):
        if len(rows["right_arm"]) > self.remaining:
            raise ValueError(f"Only {self.remaining} episode steps left")
        if kind == "JOINT_ABS":
            for k, chain in self.chains.items():
                values = np.asarray(rows[k])
                lo, hi = chain.bounds
                if ((values < lo - 1e-6) | (values > hi + 1e-6)).any():
                    raise ValueError(k + " outside URDF bounds")
        packet = super()._packet(rows, kind, drive)
        packet["result"].pop("need_depth", None)
        return packet
