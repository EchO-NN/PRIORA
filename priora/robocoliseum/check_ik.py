"""Runs in the Genie Sim environment. No scene access. Pure robot IK."""

import json
import sys

import numpy as np
from geniesim_benchmark.utils.eef_control import eef_poses_to_joints
from geniesim_benchmark.utils.ikfk_utils import get_shared_ikfk_solver


def solve(data):
    robot = data["robot"]
    solver = get_shared_ikfk_solver([], [], [], robot, "hard")
    arms = data["arms"]
    seed = data["seed"]
    T = np.asarray(data["transform"])
    out = []
    for step, (a, b) in enumerate(zip(*arms, strict=True), 1):
        try:
            q = eef_poses_to_joints(solver, [a], [b], seed, "base_link", T)[0]
        except (ValueError, RuntimeError) as exc:
            return {"step": step, "error": str(exc)[:220]}
        if not np.isfinite(q).all():
            return {"step": step, "error": "Nonfinite IK solution"}
        seed = q.tolist()
        out.append(seed)
    return {"joints": out}


if __name__ == "__main__":
    print("RUA_RESULT=" + json.dumps(solve(json.load(sys.stdin)), allow_nan=False))
