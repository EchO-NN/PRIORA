# WALL arm control

WALL predicts 32 steps. Use 16 steps for a full chunk, original or edited; a shorter prefix is allowed. A GPT-authored EEF move can use 1–30 steps.

## Where to aim

current_eef and student_eef_trajectory give the two fingertips in fingertips_m (link7 and link8, environment meters) and gripper orientation. Current fingertips use measured finger travel; tip_center_m is their midpoint. Candidate fingertips use the proposed opening. Null means unavailable. EEF output position still targets the wrist (link6); observation.json retains the exact wrist pose.
Use the measured wrist pose to hold a stationary arm. Input angles are extrinsic xyz in degrees. Output a unit quaternion in wxyz order; SciPy as_quat() returns xyzw.
For a surface point, index the latest camera's dense_geometry file by the original RGB pixel [row, column] and check valid. Values are in environment meters. Depth is valid at optical Z of 0.1–10 m. A pixel on an occluder measures that occluder. See context/spatial_memory.md for calibration and earlier observations.

## Adjusting WALL's motion

edit applies delta_position (meters) and delta_rotation_vector (radians, magnitude up to 0.35) to each arm in the common frame. The offset increases evenly over the selected steps and reaches the requested value on the last one. gripper=keep preserves WALL's opening at each step; open or closed overrides it from the first step. Zero offset and keep preserve that arm's motion.

## Giving a new motion

For eef, give both arms' position, quaternion_wxyz and gripper_closed. For one pose use waypoints=[]. For a sequence give each waypoint a label, steps and a target for both arms. The top-level target matches the last waypoint. Allocate at most 30 controls total within the remaining episode budget. For either arm, each rotation must be within 0.35 rad of both the initial and preceding orientations.
The gripper command begins on the first step of its waypoint. To grasp, approach with the fingers open, then close at the same pose. To wait, repeat the pose and gripper command. Check fresh visual or grasp feedback before lifting when contact is uncertain.
Preflight checks the whole sequence before moving. At each waypoint, both measured wrists must finish within 2 mm and 0.02 rad. A missed waypoint cancels the rest. Check the returned observation before continuing. See context/eef_waypoints_example.json for an example.
