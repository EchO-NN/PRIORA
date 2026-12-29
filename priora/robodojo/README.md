# RoboDojo with the shared controller

[PRIORA](../../README.md) · [Shared controller](../core/controller.py) · [Simulator transport](direct.py) · [X5 adapter](x5.py) · [Tests](../../tests/robodojo/)

The default mode uses the same GPT decision loop as RoboColiseum II and BEHAVIOR-1K. A single episode has one conversation. GPT receives current RGB views and proprioception, then writes EEF or joint waypoints. It can preview a path, query a pixel, triangulate a match from the current cameras or use isolated Python for motion programs. The simulator returns a fresh observation after executing the motion.

## Run one layout

Use Linux and separate Python environments for the controller and simulator. Follow the [simulator installation](../../docs/reproduction.md) for RoboDojo revision `a2bf7a7`, Isaac Sim 5.1, Isaac Lab 2.3, benchmark assets and submodules. Use the simulator's Vulkan and Isaac environment settings. Keep its robot assets, including `Assets/Robots/x5/robot_config.yml`, the URDF and meshes, in the checkout. Complete the simulator setup before running an episode.

In the PRIORA checkout, install the controller, sign in to Codex CLI and set the two local paths.

```bash
python -m pip install -e '.[robodojo]'
codex login
export ROBODOJO_ROOT=/path/to/RoboDojo
export SIM_PYTHON=/path/to/simulator-env/bin/python
CASE=insert_key__standard__g0__l17
priora robodojo cases
priora robodojo check --robodojo "$ROBODOJO_ROOT" --case "$CASE"
priora robodojo run --robodojo "$ROBODOJO_ROOT" --sim-python "$SIM_PYTHON" \
  --case "$CASE" --output "runs/direct-$CASE"
```

Existing scripts can still use `priora-dojo` or the original top-level commands for listing, checking and running layouts. Each attempt needs a new output directory. The default [layout panel](dec210.json) contains 210 development layouts across 42 tasks. The runner verifies the asset and requested layout identity before reset. Choose distinct `--sim-port` values for concurrent simulators.

The default is GPT-6.3 Astra, xhigh effort, Standard service. Set `PRIORA_MODEL` and `PRIORA_EFFORT` before launch to change the model or effort. Use `--fast` for priority service. A live run sends the task text, camera images, robot state and tool results to the model.

## What the adapter changes

- **Rules.** The adapter reads the current observation's `instruction` and, when present, `extra_info.detailed_instruction`. The latter carries the layout-specific description and scoring criteria. It adds no handwritten task recipes. GPT does not receive the layout ID, live reward or object state.
- **Geometry.** All three RGB images use a common frame centered between the mounts. X points forward, Y left and Z up. Each EEF is the midpoint of the distal fingertip faces with the orientation of link6. Calibration comes from camera intrinsics, rigid mounts and current measured link poses. The two gripper values are previous commands. Closing a gripper does not establish grasp success.
- **Motion.** EEF targets use metres and extrinsic XYZ Euler angles in degrees. Joint targets use radians. The shared six-axis solver preflights each Cartesian sample against the X5 URDF. It checks pose error and joint bounds. It cannot certify scene collision clearance. Both modes send left then right, each with six joint values and a normalized opening from 0 to 1.
- **Timing.** One plan can contain up to 256 ticks, subject to the remaining episode budget. The bridge sends smaller packets to preserve the actual 1 Hz main RGB history at the native 25 Hz control rate. Packet boundaries do not trigger GPT. An early native terminal receipt discards the remaining controls. There is no extra finish hold.
- **Optional geometry.** Set up [Depth Pro 2-H](../../docs/architecture.md#optional-monocular-depth) for on-demand pixel queries. Robot meshes provide metric anchors. Nominal finger geometry is used at the open stop at reset or after sustained open commands. A closed command does not reveal actual finger positions. If an estimate lacks reliable anchors, the query returns no XYZ for that view. Passive triangulation remains available. The direct adapter never requests simulator depth or fingertip contact sensors.
- **Other tools.** The Python calculator requires Linux x86-64 with Bubblewrap, user namespaces and libseccomp. Set `RUA_PYTHON=0` to disable it. Optional Jev checkpoints use one current RGB image and stated physical criteria when Python and a Jev key file are configured. Set `RUA_JEV=0` to disable those external requests.

## Optional WALL proposals

| Launch option | Behavior |
| --- | --- |
| Default | GPT writes motion. WALL tools are absent. No weights or service connection are needed. |
| `--enable-wall` | GPT can ask for advice or act directly. A proposal alone never moves the arms. |
| `--controller wall` | Separate [paper reproduction path](../../docs/reproduction.md) with a WALL proposal before GPT review. |

For optional advice, start the [compatible WALL service](../../docs/reproduction.md) separately and add `--enable-wall --policy-port 19660` to the run command. A configured checkpoint, environment variable or port alone cannot enable the tools.

`wall_propose` sends the current three RGB views, native robot state and short instruction or requested subtask. Each request starts a fresh snapshot context. GPT sees a projected path and gripper commands. It can ignore the suggestion, write a different path or use `accept_wall` to execute a checked prefix of 1–32 steps. The candidate expires when the observation changes. Failed requests leave direct control available. The original reproduction path retains its separate episode-long WALL keyframe memory.

## Results

Inspect `controller/events.jsonl`, `controller/usage.json`, `controller/action-*.npy`, `sim/sensors.mp4` and `sim/evaluation_outcome.json`. A complete receipt records the native step count, success flag, score and eligibility. An interrupted run is separate from a scored failure. Keep the output directory private.

This adapter is for local evaluation. Published RoboDojo scores belong to earlier WALL-based configurations. Use `python -m pytest -q tests/robodojo` with the test extra for offline interface checks.
