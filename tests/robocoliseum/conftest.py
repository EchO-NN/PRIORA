"""Synthetic synchronized RGB, state and calibration for offline control tests."""

import cv2
import numpy as np
import pytest

from priora.robocoliseum.actions import Motion
from priora.robocoliseum.catalog import inventory


def observation(*, hand=False):
    poses = {
        side + "_arm": {"position": [0.3, y, 0.8], "orientation": [0, 0, 0, 1]}
        for side, y in (("left", 0.12), ("right", -0.12))
    }
    jpg = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    camera = {
        "encoding": "JPEG",
        "image_data": jpg,
        "width": 640,
        "height": 480,
        "snapshot_id": "test",
        "calibration": {
            "available": True,
            "snapshot_id": "test",
            "frame": "base_link",
            "units": "m",
            "model": "pinhole",
            "width": 640,
            "height": 480,
            "fx": 380,
            "fy": 380,
            "cx": 320,
            "cy": 240,
            "optical_to_frame": np.eye(4).tolist(),
        },
    }
    return {
        "prompt": "Test motion",
        "episode_idx": 1,
        "robot_type": "g2a_sim",
        "ee_type": "wuji" if hand else "zhiyuan_gripper_omnipicker",
        "images": {"head": camera, "hand_left": camera, "hand_right": camera},
        "states": {
            "chassis_states": [0.0] * 3,
            "arm_joint_states": [0.0] * 14,
            "gripper_states": [0.0] * (40 if hand else 2),
            "end_pose": {"base_link": poses, "arm_base_link": poses},
        },
    }


@pytest.fixture
def frame(monkeypatch):
    # The simulator's IK executable requires the external robot assets.
    def synthetic_ik(m, p, packet):
        for arm in ("left_arm", "right_arm"):
            arm_data = packet["result"][arm]
            if arm_data["kind"] == "EEF_ABS":
                arm_data["kind"] = "JOINT_ABS"
        return packet

    monkeypatch.setattr("priora.robocoliseum.preflight.check", synthetic_ik)
    p = observation()
    return Motion(inventory()["g2op_crsemb_pour_50ml_into_graduated_cylinder"], p), p


@pytest.fixture
def sample():
    return observation
