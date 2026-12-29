"""RoboColiseum II embodiments and simulator-specific kinematics."""

from ..core.actions import Motion as BaseMotion
from .native_ik import solve

# Wire values, not metres. Never pass these negative angles as RoboDojo widths.
PROFILES = {
    ("a2d_sim", "zhiyuan_gripper_omnipicker"): (7, 1, -0.785),
    ("g2a_sim", "zhiyuan_gripper_omnipicker"): (7, 1, -0.785),
    ("g2a_sim", "zhiyuan_gripper_ctek90d"): (7, 1, None),
    ("arx_sim", "arx_gripper"): (6, 1, -3.5),
    ("agilex_sim", "agilex_gripper"): (6, 1, -3.5),
    ("g2a_sim", "wuji"): (7, 20, None),
}


class Motion(BaseMotion):
    profiles = PROFILES

    def native_ik(self, observation, packet):
        return solve(self, observation, packet)
