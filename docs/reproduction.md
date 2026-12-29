# Reproduce the original RoboDojo controller with WALL

The default [direct controller](../priora/robodojo/README.md) needs only the simulator portion of this setup. To reproduce the original proposal and review loop, select `--controller wall` as shown below.

Use Linux with an NVIDIA GPU. The controller, simulator and policy can use separate Python environments. The commands below assume a source checkout. Run them from its root unless a different checkout is named.

**Controller.** Install Python 3.10 or newer, Git, FFmpeg, bubblewrap and a CJK font for the replay labels. The reference host used Python 3.11 and Codex CLI `0.169.0-alpha.11.1`. The CLI must support the app-server protocol, dynamic tools and the model selected for the teacher.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
codex login
```

**Simulator.** Clone the benchmark and install its assets, Isaac Sim 5.1, Isaac Lab 2.3 and cuRobo following the benchmark's installation guide. The reference assets revision is `7289160159f99f9a65d3dc56921b053e14676326`. With the X5 assets installed, set `ROBODOJO_X5_URDF="$ROBODOJO_ROOT/Assets/Robots/x5/X5A.urdf"` in the environment to include the native-arm tests. The run verifies source and layout hashes before it opens the teacher conversation. [RoboDojo installation](https://robodojo-benchmark.com/doc/usage/install-and-download/)

```bash
export PRIORA_ROOT="$PWD"
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git ../RoboDojo
export ROBODOJO_ROOT="$(cd ../RoboDojo && pwd)"
git -C "$ROBODOJO_ROOT" checkout a2bf7a7e640eea2d9df9e8d8b967c809d079ad13
git -C "$ROBODOJO_ROOT" submodule update --init --recursive
```

**External wrist camera.** The reference runs used `PRIORA_EXTERNAL_MAIN_VIEW=fused` in the simulator and controller environments. Install the Open3D extra in the simulator environment with `python -m pip install -e "$PRIORA_ROOT[external-view]"`. For RGB completion, install ProPainter and its dependencies in that same environment and set `PRIORA_PROPAINTER_ROOT` to its checkout, with the three upstream model files in its `weights/` directory. When completion is unavailable, the simulator records the reason and returns the measured reprojection. Set `PRIORA_EXTERNAL_MAIN_VIEW=raw` to use the observer wrist with the original main image. [RGB completion adapter](../priora/robodojo/wall_oss/propainter.py) · [ProPainter](https://github.com/sczhou/ProPainter)

**Action policy.** Use a separate CUDA environment for Wall-X. Check out the revision below, follow its installation instructions for PyTorch and the compiled operators, then install PRIORA into that same environment. Download the RoboDojo model snapshot with its sibling `checkpoint/` and `assets/processor/` directories. The service verifies the checkpoint SHA-256 on startup. [Wall-X installation](https://github.com/StarrickLiu/wall-x/tree/39fa65b9c9e95b0316db0fc9dbe41211e3a0d4cc) · [WALL-OSS 1.0 Lite RoboDojo weights](https://huggingface.co/x-square-robot/wall-oss-1.0-lite-robodojo)

```bash
git clone https://github.com/StarrickLiu/wall-x.git ../wall-x
git -C ../wall-x checkout 39fa65b9c9e95b0316db0fc9dbe41211e3a0d4cc
# After installing Wall-X in its CUDA environment
python -m pip install -e "$PRIORA_ROOT"
hf download x-square-robot/wall-oss-1.0-lite-robodojo --revision 9b20e7051e60d9a9cf9da085a93874ea5f55f9e0 --local-dir ./weights/wall
export PRIORA_WALL_CHECKPOINT="$PWD/weights/wall/checkpoint"
CUDA_VISIBLE_DEVICES=0 priora-wall --port 19660
```

## Run a task

Keep the policy server running. In a second terminal activate the controller environment. Supply the Python interpreter that can import RoboDojo's Isaac packages. Use the local simulator's usual Vulkan and Isaac environment settings.

```bash
export SIM_PYTHON=/path/to/robodojo-environment/bin/python
CASE=build_tower__standard__g0__l3
priora robodojo cases
priora robodojo check --robodojo "$ROBODOJO_ROOT" --case "$CASE"
priora robodojo run --controller wall --robodojo "$ROBODOJO_ROOT" --sim-python "$SIM_PYTHON" \
  --case "$CASE" --output "runs/$CASE" --policy-port 19660 --sim-port 19113
```

The default teacher is `gpt-6.3-astra` with `xhigh` reasoning through the signed-in Codex CLI. For a compatible Responses endpoint, set `PRIORA_BASE_URL` and provide `PRIORA_API_KEY` through the environment. The teacher sends episode observations to the chosen service. The runtime checks the reported teacher identity and effort. Each new episode requires a fresh output directory. Multiple simulations on one machine can share a policy port while using distinct simulation ports and output directories.

By default the runner retrieves the official task card and verifies its text digest. Use `--card /path/to/card.json` for an offline copy with the same digest. The trusted registry is in [cards.json](../priora/robodojo/wall_oss/cards.json).

See the [evaluation panels and output files](evaluation.md) to interpret a finished run.

## How the original RoboDojo Full controller assigns actions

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
