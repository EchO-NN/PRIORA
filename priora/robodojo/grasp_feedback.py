"""Gripper status derived exclusively from the public X5 opening channels."""
from .wall_oss.grasp_supervisor import measurements

GRIPPER_GUIDE = (
    "grasp_feedback.opening is the official rate-limited opening control signal, "
    "0 closed and 1 open. Physical jaw spacing can differ. Verify retention and "
    "handoff visually. Stable opening alone cannot confirm contact."
)


def teacher_packet(observation):
    return dict(source='official_ee_joint_state', opening=measurements(observation),
                note='Rate-limited opening signal. Use RGB to verify object retention.')


def estimated_finger_joints(observation):
    """X5 robot_config.yml symmetric drive, clipped to the 0..44 mm URDF limits."""
    joints = {}
    for arm, value in measurements(observation).items():
        q = min(.044, max(0., -.010 + .054*value))
        joints[arm] = dict(joint7=q, joint8=q)
    return joints
