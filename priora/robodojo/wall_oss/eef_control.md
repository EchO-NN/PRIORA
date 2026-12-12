# WALL arm control

WALL predicts 32 steps. Choose 1..32 controls for WALL or an edit. For direct EEF give one goal pose, or sparse waypoints only where the path or gripper command changes. Python interpolates and times the controls. Omit steps for ordinary motion. End the plan where new visual or contact evidence is needed.
Set grasp_supervision to off, left, right, or both for this chunk. Enable it while gripping or carrying with those arms. Python checks each acknowledged control for falling bilateral contact force or further closure after stable finger spacing. An alarm interrupts the chunk and returns fresh images for a direct GPT EEF correction before another WALL inference. Inspect the object: a force reading alone cannot identify it, and cloth may produce zero reported contact force.

## Where to aim

current_eef gives the absolute measured wrist_position_m (link6) and rpy_deg for each arm. Every point in student_eef_trajectory uses the same reference: that arm's measured pose at the start of the current proposal. delta_position_m is net wrist displacement in environment XYZ meters. Add each row directly to the measured position; a return to the starting position gives zero. delta_rpy_deg is the rotation from the measured orientation to that target about fixed environment XYZ axes (degrees); compose it on the left of the measured orientation. fingertip_delta_m, when available, is each fingertip's displacement from its own measured starting position (link7 and link8). Gripper opening and closed state are per-point target values. For mode eef, send absolute wrist waypoints; mode edit applies an offset to the proposed motion. Raw proposal files store absolute poses.
Use the measured wrist pose to hold a stationary arm. Input angles are extrinsic xyz in degrees. Output a unit quaternion in wxyz order; SciPy as_quat() returns xyzw.
For a surface point, index the latest camera's dense_geometry file by the original RGB pixel [row, column] and check valid. Values are in environment meters. Depth is valid at optical Z of 0.1–10 m. A pixel on an occluder measures that occluder. See context/spatial_memory.md for calibration and earlier observations.

## Adjusting WALL's motion

edit applies delta_position (meters) and delta_rotation_vector (radians, magnitude up to 0.35) to each arm in the common frame. The offset increases evenly over the selected steps and reaches the requested value on the last one. gripper=keep preserves WALL's opening at each step; open or closed overrides it from the first step. Zero offset and keep preserve that arm's motion.

## Giving a new motion

For eef, give both arms' position, quaternion_wxyz and gripper_closed. For one pose use waypoints=[]. For a sequence give each waypoint a label and target. With waypoints, omit the top-level target; the final waypoint supplies it. Omit steps, or give a minimum duration to hold a grip or wait. The host allocates travel and settling up to the remaining native budget. For either arm, each rotation must be within 0.35 rad of both the initial and preceding orientations.
The gripper command begins on the first step of its waypoint. To grasp, approach with the fingers open, then close at the same pose. To wait, repeat the pose and gripper command. Check fresh visual or grasp feedback before lifting when contact is uncertain.
Preflight checks the whole sequence before moving. At each waypoint, both measured wrists must finish within 2 mm and 0.02 rad. A missed waypoint cancels the rest. Check the returned observation before continuing.
