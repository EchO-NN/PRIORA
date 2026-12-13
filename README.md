# PRIORA: Integrating Learned Action Priors into Generalist Robot Agents

When a generalist model can issue robot actions itself, what does a policy trained on demonstrations still contribute? PRIORA lets both models act in the same episode. **WALL proposes a trajectory. GPT inspects it before the robot moves**, then releases a prefix, edits it, or supplies its own waypoints. After execution, both models can use the resulting observation for the next decision.

[Project page and episode replays](https://echo-nn.github.io/PRIORA/) · [Agent architecture](docs/architecture.md) · [Run a task](docs/reproduction.md#run-a-task) · [Installation](docs/reproduction.md) · [Evaluation panels](docs/evaluation.md)

[![PRIORA pipeline showing action proposal, evidence preparation, and the agent loop.](website/assets/priora-pipeline.png)](https://echo-nn.github.io/PRIORA/assets/priora-pipeline.svg)

## Choose a controller

| Branch | Camera input and 3D coordinates | Grasp monitoring |
| --- | --- | --- |
| **`main` · PRIORA Full** | Simulator RGB-D and calibrated 3D coordinates | Finger contact forces and gripper opening |
| [`codex/robodojo-compliant` · RoboDojo Agent Track](https://github.com/EchO-NN/PRIORA/tree/codex/robodojo-compliant) | RGB from three cameras, with DA3 FT7 depth estimates on demand | Gripper opening during commanded closure |

The full controller is the default. For the RGB controller, follow the [Agent Track setup guide](https://github.com/EchO-NN/PRIORA/blob/codex/robodojo-compliant/docs/robodojo-rgb.md). It covers the FT7 checkpoint and eligibility considerations.

## RoboDojo results

The December evaluation of the full controller paired WALL-OSS 1.0 Lite with GPT-6.3 Astra at xhigh. We used five layouts for each of 42 tasks. The overall rate weights episodes equally. The five-dimension mean gives each capability the same weight.

| Capability | Success | Mean score (0–100) |
| --- | ---: | ---: |
| Generalization | 98.33% | 98.33 |
| Precision | 85.00% | 88.88 |
| Long-Horizon | 82.50% | 89.63 |
| Memory | 93.33% | 93.33 |
| Open | 67.50% | 76.25 |
| **Five-dimension mean** | **85.33%** | **89.28** |
| **All episodes** | **86.19%** | **89.95** |

The [per-task comparison](website/data/priora-runs.csv) covers 34 shared tasks on different layouts. Only the full controller was evaluated on the eight Open tasks.

These are project results with selected retries and seven rescored episodes. The original recorded outcomes of these runs give 83.33% success and a mean score of 87.38. The revised results include a custom xylophone threshold and one independent coin replay. The controller in this release subsequently changed joint limits and direct WALL smoothing.

[Scoring details](docs/evaluation.md) · [Task results](website/data/tasks.csv) · [Episode results](website/data/episodes.csv) · [Watch the recordings](https://echo-nn.github.io/PRIORA/#gallery)

## One decision in RoboDojo

| Main camera | Left wrist | Right wrist |
| :---: | :---: | :---: |
| ![Main camera showing the two arms, blocks and boards on the table](examples/build_tower/cam_high.png) | ![Left wrist observation at the same simulation step](examples/build_tower/cam_left_wrist.png) | ![Right wrist observation at the same simulation step](examples/build_tower/cam_right_wrist.png) |

*“Build a tower using the wooden blocks and wooden boards.”* These views are the first frame of the first tower example. GPT approved all 32 controls of the opening WALL proposal. [Inspect the recorded decision](examples/build_tower/README.md)

## The control loop

```mermaid
flowchart LR
    O["RoboDojo observation"] --> W["WALL proposes 32 steps"]
    O --> G["GPT reviews intent and execution"]
    W -->|"Candidate and projected fingertip paths"| G
    G -->|"Release a prefix"| X["Execute controls"]
    G -->|"Edit or supply waypoints"| C["Validate correction"]
    C -->|"Accepted"| X
    C -->|"Rejected before motion"| G
    X -->|"Measured state and grasp feedback"| O
```

| GPT decision | What the controller executes |
| --- | --- |
| Release | The first 1–32 steps of the current WALL proposal |
| Edit | A position or rotation offset ramped over the first 1–32 steps of the current WALL proposal, with an optional gripper override |
| Supply waypoints | GPT supplies a goal pose or sparse waypoints. Python interpolates between them, schedules travel and settling within the remaining episode, and verifies the path with shared cuRobo |

Fine operations use a projected moving feature and a visible target. GPT reviews the proposed alignment before execution. During grasping and handoffs, two optional Python monitors can interrupt an action and return control to GPT. [Projection review](priora/robodojo/wall_oss/projection_review.py) · [Grasp monitor](priora/robodojo/wall_oss/grasp_supervisor.py) · [Handoff monitor](priora/robodojo/wall_oss/handover.py)

The teacher compares what the previous motion accomplished with what the next proposal appears to do. It can preserve the current subtask through a failed grasp, or change the instruction when WALL pursues a different goal. The [architecture guide](docs/architecture.md) describes that handoff, camera geometry and episode memory.

## Explore the project

| To | Start here |
| --- | --- |
| Install the simulator, policy and teacher | [Reproduction guide](docs/reproduction.md) |
| Inspect a real input and executed action | [Tower example](examples/build_tower/README.md) |
| Select a layout or interpret a run | [Evaluation manifests](docs/evaluation.md) |
| Read what GPT actually receives | [Teacher prompt](priora/robodojo/wall_oss/teacher.md) and [tool definitions](priora/robodojo/wall_oss/client.py) |
| Follow the code from launch to execution | [Episode launcher](priora/cli.py) and [simulator adapter](priora/robodojo/wall_oss/session.py) |

PRIORA builds on GPT-as-Policy's synchronous review protocol and uses JustRUA's measured gripper observations. [Third-party notices](THIRD_PARTY_NOTICES.md)
