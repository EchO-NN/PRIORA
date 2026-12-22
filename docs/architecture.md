# How PRIORA controls a robot

The model can write motion directly. A learned action policy can supply proposals when the benchmark and robot have a compatible checkpoint. The two controllers share the Codex app-server transport and use separate observation formats, motion tools and simulators.

| | [RoboColiseum II](robocoliseum.md) | [RoboDojo Full](reproduction.md) |
| --- | --- | --- |
| First motion candidate | GPT waypoints | WALL action chunk |
| Camera history | 1 Hz incremental head RGB | 2 Hz incremental main RGB |
| Geometry | Calibrated RGB projections, optional triangulation and estimated depth | Simulator RGB-D and dense spatial queries |
| Control | Arms, grippers or hands, optional mobile base | Two arms and grippers |

## How the RoboDojo controller assigns actions

A control cycle has two separate questions. Did the last executed action advance the current subtask? Does the proposed action fit what needs to happen next? A failed grasp can be followed by a useful WALL recovery. A successful grasp can be followed by a proposal that carries the object to the wrong destination. GPT evaluates both questions before choosing an action. [Review criteria](../priora/robodojo/robodojo_server/gate_assessment.py)

## Inputs and memory

| Component | Inputs | Output |
| --- | --- | --- |
| WALL | Current RGB cameras, robot state, language instruction and episode-specific keyframe memory | 32 absolute dual-arm EEF targets. Each arm has XYZ, a quaternion and a gripper command |
| GPT | Official instruction and scoring card, current main RGB-D, on-demand wrist views, chunk-relative EEF motion and fingertip overlays, measured grasp feedback, same-episode history | A reviewed action, or a new instruction for WALL before requesting the next proposal |
| RoboDojo | Validated controls | Acknowledged control steps, fresh observations and native termination and scoring |

An episode opens one isolated teacher workspace and conversation. The controller appends main-camera RGB frames at 2 Hz and keeps raw RGB-D frames and wrist projections available on request and retains GPT's public dialogue for that episode. WALL owns its own keyframe memory. A new episode starts a new WALL session and a new GPT workspace. [WALL session handling](../priora/robodojo/wall_oss/policy_server.py) · [Teacher history](../priora/robodojo/teacher_history.py) · [Workspace isolation](../priora/robodojo/skill/episode_isolation.py)

## Reviewing candidate motion

GPT receives the measured absolute wrist pose for each arm and 32 candidate offsets from that measurement. Every row uses the measured start of the current proposal as its reference. For example, a wrist moving 1 cm forward in each of three steps is shown at +1, +2 and +3 cm from its start. A fresh proposal after execution uses the new measured pose. `delta_position_m` is wrist displacement in the shared environment frame. `delta_rpy_deg` expresses the relative rotation about the fixed XYZ axes in degrees. Gripper opening and closed state remain per-step target values. The raw proposal and the absolute wrist waypoints accepted by the executor use the native coordinate convention.

Camera intrinsics, robot poses and rigid camera mounts relate pixels from all three cameras to the robot's environment frame. The renderer projects the two fingertips of each gripper onto the current images, using the proposed prefix. The main overlay is always included when projection is available. Wrist overlays are selected using visibility, spatial motion and gripper state. The paths describe commanded motion. Measured gripper state and contact after execution provide separate evidence about whether a grasp held. [Camera geometry](../priora/robodojo/camera_geometry.py) · [View selection](../priora/robodojo/realtime_monitor/current_view_selection.py) · [Grasp feedback](../priora/robodojo/grasp_feedback.py)

The start reply includes the first unexecuted WALL trajectory and its projected images. The host stores the robot URDF, fingertip geometry, camera intrinsics and wrist camera mounts under `$XDG_DATA_HOME/priora/robot_geometry` (default `~/.local/share/priora/robot_geometry`). The start reply provides the active file path. Asset and calibration changes select a new file. Wrist poses, object observations and spatial notes remain local to each episode.

On the first surface measurement in each camera and frame, the tool reports broad regions where no pixel passes the existing depth test. Rejected points include nearby depth-valid pixels when available. The agent checks that a suggested pixel belongs to the intended feature in RGB before requesting its coordinates.

When a feature becomes occluded, GPT can request an earlier control step from the same episode with `spatial_query(step_id=..., camera=..., arm=...)`. Omitting the pixel returns the recorded image and paths to its raw RGB-D and dense XYZ files. Supplying a pixel returns that surface's coordinates at the requested step. The main camera enters the conversation at 2 Hz. Both wrists are available on demand, including between those 2 Hz samples. Subsequent object motion can invalidate an earlier coordinate. [Historical geometry queries](../priora/robodojo/skill/rigid_spatial.py)

For fine alignment GPT selects the moving feature and its intended target from the observations. When holding an object it marks a feature of that object. An edit, a direct EEF plan or a fine WALL prefix produces a preview before it can move the robot. GPT approves the frozen trajectory or revises it. A coarse WALL prefix can proceed on the initial review. An idle arm can provide a closer wrist view if the main camera is occluded. While serving as an external camera, its policy inputs are frozen and the executor holds that arm in place during manipulation. The current main image can incorporate the external view. WALL's history and GPT's 2 Hz archive retain the original main-camera observations. [Projection review](../priora/robodojo/wall_oss/projection_review.py) · [External camera skill](../priora/robodojo/wall_oss/skills/observe-spatial-relation/SKILL.md)

## Correcting the action or the instruction

An edit acts on the proposal identified by the current request. If GPT changes the subtask at the same simulation step, WALL generates a replacement proposal from the same observation. A 16-step edit adds 1/16 of the requested position offset to the replacement's first target and the full offset to its sixteenth. An explicit gripper override starts on the first step. Each WALL inference logs the original task, the issued instruction, the instruction echoed by the policy, and its prediction ID in `wall_instructions.jsonl`. Match that ID to the executed request to distinguish a revised candidate from the one ultimately used.

For WALL and edit chunks GPT selects a 1–32 control prefix. For direct EEF it supplies a single goal or sparse waypoints for changes in direction or gripper state. Python interpolates the path and allocates and preflights travel and settling within the remaining episode budget. GPT can arm Python grasp supervision on the left arm, right arm or both. For a monitored gripper commanded closed, the monitor uses the lower of the two fingertip forces. Two consecutive readings must fall at least 1 N and 15% below the reference, which is the second-highest of the preceding readings in the six-sample window. The width channel looks for three readings stable within 0.5 mm, followed by two readings at least 2 mm below their median. Either signal can trigger an alarm. Opening the gripper resets its baseline. [Grasp monitor](../priora/robodojo/wall_oss/grasp_supervisor.py)

An alarm stops the current prefix before another control and returns a new EEF-only request with the current camera observations. The executed prefix, affected arms, signal windows, source decision and observation step are recorded with the alarm. The correction record links back to its triggering request. A new WALL inference follows the acknowledged GPT correction unless another alarm or episode termination occurs.

The X5 controller commands finger positions. PhysX drives the two prismatic joints toward those positions. A separate contact view for each finger reports the magnitude of the net normal contact force over its rigid body on the latest physics step. This excludes tangential friction. Contact can come from any surface. The slip monitor uses the lower of the two magnitudes and the sum of measured finger travel. A confirmed drop in either channel interrupts the chunk. [Contact reader](../priora/robodojo/justrua_sensors/finger_contact.py) · [Slip detector](../priora/robodojo/wall_oss/grasp_supervisor.py)

For a handoff GPT specifies the donor and receiver. Before allowing the donor to release, the handoff monitor checks three consecutive controls. Each receiving fingertip must maintain at least 1 N with a force range at most 15% of its peak over the window. Measured jaw travel must vary by at most 0.5 mm. Any absolute opening is eligible. The separate slip monitor also accepts wide grasps, and clears the hold on a deliberate opening command. A blocked release returns control to GPT for correction. [Handoff monitor](../priora/robodojo/wall_oss/handover.py)

For single-object tasks, WALL first receives the complete instruction. GPT can correct an execution error while keeping the same goal. If the proposal pursues an incompatible goal, GPT can split the instruction. For multi-object tasks it can assign a coherent object or category from the outset. A routine retry preserves the active subtask unless the observed state warrants changing it. The tool called `pi05_infer` in the recorded protocol requests WALL's proposal. [Teacher instructions](../priora/robodojo/wall_oss/teacher.md)

When GPT approves a WALL prefix unchanged, the controller sends the joint targets through the per-step limits and collision checks without extra smoothing. GPT edits and EEF corrections retain joint smoothing by default. The filter starts from the last command acknowledged by the simulator, including a direct WALL command. Gripper opening commands bypass the filter in both paths.

For a GPT-authored EEF correction, the shared cuRobo implementation checks the timed waypoints and the joint trajectory before motion. The solver applies the same frame conventions and joint limits at execution. Its collision checks cover the configured robot self-collision, table and elbow geometry. A rejected preflight leaves the simulation step unchanged so GPT can revise the plan. On acceptance, the controller records the prefix the simulator actually executed. [Shared cuRobo implementation](../priora/robodojo/wall_oss/curobo_kinematics.py) · [Motion smoothing](../priora/robodojo/wall_oss/motion_smoothing.py)
