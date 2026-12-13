# PRIORA: Integrating Learned Action Priors into Generalist Robot Agents

**WALL proposes a motion. GPT decides how much of it to use.** At each decision GPT can accept a prefix, adjust the proposal, or take over with its own waypoints. Both models see the consequences of the executed motion in the next observation.

[Run a task](docs/reproduction.md) · [Architecture](docs/architecture.md) · [RGB inputs and FT7 setup](docs/robodojo-rgb.md) · [Full controller on main](https://github.com/EchO-NN/PRIORA/tree/main) · [Replay gallery](https://echo-nn.github.io/PRIORA/#gallery)

## Choose a version

| Branch | How the agent gets 3D information | How the agent monitors grasping |
| --- | --- | --- |
| **`codex/robodojo-compliant` · RoboDojo RGB** | Three RGB cameras, robot geometry and DA3 FT7 depth estimates on demand | Gripper opening while a close command is active |
| [`main` · PRIORA Full](https://github.com/EchO-NN/PRIORA/tree/main) | Simulator RGB-D and calibrated 3D coordinates | Finger contact forces and gripper opening |

This branch targets the [RoboDojo Agent Track](https://robodojo-benchmark.com/leaderboard/protocol?lang=en). Eligibility remains unverified. The [FT7 model card](https://modelscope.cn/models/zzyroboscience/bennufork-rd-depth-ft7) describes training on RoboDojo data. See [evaluation requirements](docs/robodojo-rgb.md#evaluation-status) before submitting results.

## How a decision works

```mermaid
flowchart TD
    O["Three RGB views and robot state"] --> W["WALL-OSS 1.0 Lite"]
    S["Short instruction or active subtask"] --> W
    W -->|"32 proposed controls"| P["Project fingertip paths and compute cumulative wrist motion"]
    P --> G["GPT reviews the next motion"]
    H["Official task details and 2 Hz main-camera history"] --> G
    G <-->|"Optional pixel lookup"| D["DA3 FT7 on the selected RGB frames"]
    G -->|"Approve a coarse prefix"| X["Execute and observe"]
    G -->|"Edit, take over or align precisely"| V["Check and preview the trajectory"]
    V -->|"Approved"| X
    V -->|"Revise before motion"| G
    G -->|"Change the goal for WALL"| S
    X -->|"Next observation"| O
    X -->|"Possible slip or blocked handoff"| G
```

**WALL** starts with the benchmark's short instruction. GPT can assign a narrower subtask or replan from the same observation. WALL keeps its own keyframes for the episode. Only GPT receives the official detailed instruction, including the scoring criteria.

**GPT** receives the current main image, new main-camera frames sampled at 2 Hz, the gripper signals and the projected proposal. Each step reports cumulative end-effector motion from the measured starting pose. GPT can inspect wrist images and earlier frames, or move an idle arm for a closer view. Each episode starts with a fresh conversation and an isolated workspace.

| Decision | Execution |
| --- | --- |
| Approve | Run the first 1–32 controls of the WALL proposal. Discard the unused suffix after execution. |
| Edit | Ramp a position or rotation correction over a selected prefix. Optionally override the gripper command. |
| Take over | Supply absolute wrist goals or sparse waypoints. Python allocates the steps and checks the path with cuRobo. |

Edits, takeovers and fine alignment require a projected preview before execution. For fine alignment, GPT inspects the moving feature and its intended target. Optional [grasp](priora/robodojo/wall_oss/grasp_supervisor.py) and [handoff](priora/robodojo/wall_oss/handover.py) checks can interrupt motion. Stable opening alone cannot confirm that an object is held.

**Spatial queries** run FT7 on the selected step's synchronized RGB images and wrist poses. Ordinary observations and fingertip overlays need no depth inference. The controller caches up to eight predictions per episode. Estimated points may be inaccurate near edges and occlusions. GPT checks them against RGB and the trajectory overlay. [Grounding code](priora/robodojo/grounding.py) · [Teacher instructions](priora/robodojo/wall_oss/teacher.md)

## Run one episode

Follow the [installation guide](docs/reproduction.md) and start the [FT7 worker](docs/robodojo-rgb.md#start-the-ft7-worker) and WALL service. From the repository root, with `ROBODOJO_ROOT` and `SIM_PYTHON` set, run the following commands in the controller environment.

```bash
CASE=build_tower__standard__g0__l3
./priora-rgb cases
./priora-rgb check --robodojo "$ROBODOJO_ROOT" --case "$CASE"
./priora-rgb run --robodojo "$ROBODOJO_ROOT" --sim-python "$SIM_PYTHON" \
  --case "$CASE" --output "runs/$CASE" --policy-port 19660 --sim-port 19113
```

The default reviewer is `gpt-6.3-astra` with `xhigh` reasoning through Codex CLI. The run sends observations to the configured model service. Use a fresh output directory for each attempt.

Read `sim/evaluation_outcome.json` for the native outcome and `controller/history.json` for executed actions. The [evaluation guide](docs/evaluation.md#episode-files) explains the remaining files, including how to archive a run.

## Original experiments and replays

The [project page](https://echo-nn.github.io/PRIORA/) compares both controllers on 34 shared tasks with different layouts. The [per-task CSV](website/data/priora-runs.csv) lists the RGB controller as **PRIORA (Agent Track)**. Only the full controller was evaluated on Open. The replay gallery and examples below show the full RGB-D controller.

| Main camera | Left wrist | Right wrist |
| :---: | :---: | :---: |
| ![Two arms, blocks and boards on the table](examples/build_tower/cam_high.png) | ![Left wrist at the same step](examples/build_tower/cam_left_wrist.png) | ![Right wrist at the same step](examples/build_tower/cam_right_wrist.png) |

*“Build a tower using the wooden blocks and wooden boards.”* GPT approved all 32 controls of the opening WALL proposal. [Inspect the recorded decision](examples/build_tower/README.md)

<details>
<summary>December RGB-D results and original pipeline</summary>

[![Original PRIORA pipeline](website/assets/priora-pipeline.png)](https://echo-nn.github.io/PRIORA/assets/priora-pipeline.svg)

The December evaluation paired WALL-OSS 1.0 Lite with GPT-6.3 Astra at xhigh on five layouts for each of 42 tasks. The overall rate weights episodes equally. The five-dimension mean gives each capability the same weight.

| Capability | Success | Mean score (0–100) |
| --- | ---: | ---: |
| Generalization | 98.33% | 98.33 |
| Precision | 85.00% | 88.88 |
| Long-Horizon | 82.50% | 89.63 |
| Memory | 93.33% | 93.33 |
| Open | 67.50% | 76.25 |
| **Five-dimension mean** | **85.33%** | **89.28** |
| **All episodes** | **86.19%** | **89.95** |

These project results include selected retries and seven rescored episodes. Before rescoring, the selected runs gave 83.33% success and a mean score of 87.38. Revisions included a custom xylophone threshold and one independent coin replay. The controller later changed its joint limits and direct WALL smoothing.

[Scoring details](docs/evaluation.md) · [Task results](website/data/tasks.csv) · [Episode results](website/data/episodes.csv) · [Watch the recordings](https://echo-nn.github.io/PRIORA/#gallery)

</details>

## Acknowledgments

PRIORA builds on the synchronous review protocol and memory design of GPT-as-Policy. WALL, FT7 and simulator assets are distributed separately. See [third-party notices](THIRD_PARTY_NOTICES.md) for dependencies and licenses.
