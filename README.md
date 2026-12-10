# PRIORA: Integrating Learned Action Priors into Generalist Robot Agents

When a generalist model can issue robot actions itself, what does a policy trained on demonstrations still contribute? PRIORA lets both models act in the same episode. **WALL proposes a trajectory. GPT inspects it before the robot moves**, then releases a prefix, edits it, or supplies its own waypoints. After execution, both models can use the resulting observation for the next decision.

[Project page and episode replays](https://echo-nn.github.io/PRIORA/) · [Agent architecture](docs/architecture.md) · [Run a task](docs/reproduction.md#run-a-task) · [Installation](docs/reproduction.md) · [Evaluation panels](docs/evaluation.md)

[![PRIORA pipeline showing action proposal, evidence preparation, and monitoring and execution.](website/assets/priora-pipeline.png)](https://echo-nn.github.io/PRIORA/assets/priora-pipeline.svg)

**Jev progress supervisor.** The [4 Hz progress controller and run guide](https://github.com/EchO-NN/PRIORA/blob/jev-progress/docs/jev-progress.md) are available on the `jev-progress` branch. GPT defines observable milestones, Jev screens WALL proposals, and GPT reviews flagged actions. The table below reports the original WALL + GPT evaluation.

## RoboDojo results

These results come from the published evaluation runs, which predate the fine-alignment and physical-supervision updates below. Each capability has equal weight in the five-dimension mean.

| Capability | Success | Mean score (0–100) |
| --- | ---: | ---: |
| Generalization | 84.09% | 86.52 |
| Precision | 60.23% | 65.17 |
| Long-Horizon | 67.05% | 81.88 |
| Memory | 95.45% | 95.53 |
| Open | 59.09% | 62.05 |
| **Five-dimension mean** | **73.18%** | **78.23** |

[Compare task outcomes and watch complete episodes](https://echo-nn.github.io/PRIORA/#gallery) · [Complete rollout data](https://github.com/EchO-NN/PRIORA/tree/rollouts)

## One decision in RoboDojo

| Main camera | Left wrist | Right wrist |
| :---: | :---: | :---: |
| ![Main camera showing the two arms, blocks and boards on the table](examples/build_tower/cam_high.png) | ![Left wrist observation at the same simulation step](examples/build_tower/cam_left_wrist.png) | ![Right wrist observation at the same simulation step](examples/build_tower/cam_right_wrist.png) |

*“Build a tower using the wooden blocks and wooden boards.”* These three RGB images come from the same observation at step 0. WALL proposed 32 dual-arm steps. For this integration check, the test harness released one step and RoboDojo acknowledged it. [Inspect the recorded decision](examples/build_tower/README.md)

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
