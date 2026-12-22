"""Preflight each EEF plan and send its joint trajectory to the simulator."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .actions import pose_values


def matrix(pose):
    v = pose_values(pose)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(v[3:]).as_matrix()
    T[:3, 3] = v[:3]
    return T


def arm_base(p):
    frame = p["states"]["end_pose"]

    def transform(k):
        return matrix(frame["base_link"][k]) @ np.linalg.inv(
            matrix(frame["arm_base_link"][k])
        )

    T = transform("right_arm")
    if not np.allclose(T, transform("left_arm"), atol=1.0e-5):
        raise ValueError("Inconsistent torso transforms. Use joint mode.")
    return T


def check(m, p, packet):
    result = packet["result"]
    # Libuipc's assembled USD has welded links that the USD IK walker cannot
    # follow. Its measured base poses match the Wuji URDF used by hard IK.
    if result["right_arm"]["kind"] != "EEF_ABS":
        return packet
    if m.chains:
        # Six-axis Isaac configurations accept joint packets only. Solve the
        # complete proposed path locally, including all intermediate samples.
        result.update(
            {
                arm: {
                    "kind": "JOINT_ABS",
                    "values": chain.solve(result[arm]["values"], m.q[arm]),
                }
                for arm, chain in m.chains.items()
            }
        )
        return packet
    if "waist" in result and not np.allclose(result["waist"]["values"], m.q["waist"]):
        raise ValueError("Move torso separately before using absolute EEF coordinates.")
    inputs = {
        "robot": m.route["robot"],
        "arms": [result[arm]["values"] for arm in ("left_arm", "right_arm")],
        "seed": p["states"]["arm_joint_states"],
        "transform": (
            m.fk_arm_base if m.fk_arm_base is not None else arm_base(p)
        ).tolist(),
    }
    # The helper only receives robot state and requested poses.
    r = subprocess.run(
        [
            os.getenv("RUA_SIM_PYTHON", sys.executable),
            str(Path(__file__).with_name("check_ik.py")),
        ],
        input=json.dumps(inputs),
        text=True,
        capture_output=True,
        timeout=45,
        check=False,
    )
    if r.returncode:
        raise RuntimeError("IK helper failed: " + r.stderr[-280:])
    response = json.loads(r.stdout.split("RUA_RESULT=")[-1].splitlines()[0])
    if "error" in response:
        raise ValueError(
            f"IK failed at step {response['step']}. No motion. {response['error']}. Adjust target/orientation or use joint mode."
        )
    q = np.array(response["joints"])
    if q.shape != (len(inputs["arms"][0]), 2 * m.d) or not np.isfinite(q).all():
        raise RuntimeError("Invalid preflight output")
    if m.route["backend"] == "libuipc" and m.contract.get("bounds") is not None:
        limits = np.asarray(m.contract["bounds"], dtype=float)
        if limits.shape != (2 * (m.d + m.h), 2):
            raise ValueError("Unexpected joint bounds in the action contract")
        limits = limits[: 2 * m.d]
        if ((q < limits[:, 0] - 1e-6) | (q > limits[:, 1] + 1e-6)).any():
            raise ValueError(
                "Arm IK exceeds native limits. No motion. Revise the target."
            )
    for i, k in enumerate(("left_arm", "right_arm")):
        result[k] = {
            "kind": "JOINT_ABS",
            "values": q[:, i * m.d : (i + 1) * m.d].tolist(),
        }
    return packet
