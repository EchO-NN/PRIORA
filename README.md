# PRIORA: Integrating Multimodal Reasoning and Learned Action Priors for Generalist Robot Manipulation

Yuanzhe Ni · Zhangzheng Tu · Yao Mu

[Paper](https://arxiv.org/abs/2612.22936) · [PDF](https://arxiv.org/pdf/2612.22936) · [Project page](https://echo-nn.github.io/PRIORA/) · [Results](https://echo-nn.github.io/PRIORA/#results) · [BibTeX](website/assets/priora.bib)

When a generalist model can issue robot actions itself, what does a policy trained on demonstrations still contribute? PRIORA lets both models act in the same episode. **WALL proposes a trajectory. GPT inspects it before the robot moves**, then releases a prefix, edits it, or supplies its own waypoints. After execution, both models can use the resulting observation for the next decision.

[Project page and episode replays](https://echo-nn.github.io/PRIORA/) · [Agent architecture](docs/architecture.md) · [Run a task](docs/reproduction.md#run-a-task) · [Installation](docs/reproduction.md) · [Evaluation panels](docs/evaluation.md)

[![PRIORA pipeline showing action proposal, evidence preparation, and the agent loop.](website/assets/priora-pipeline.png)](https://echo-nn.github.io/PRIORA/assets/priora-pipeline.svg)

## Choose a controller

| Branch | Camera input and 3D coordinates | Grasp monitoring |
| --- | --- | --- |
| **`main` · PRIORA-Full** | Simulator RGB-D and calibrated 3D coordinates | Finger contact forces and gripper opening |
| [`codex/robodojo-compliant` · PRIORA-RGB](https://github.com/EchO-NN/PRIORA/tree/codex/robodojo-compliant) | RGB from three cameras, with DA3 FT7 depth estimates on demand | Gripper opening during commanded closure |

The full controller is the default. For the RGB controller, follow the [Agent Track setup guide](https://github.com/EchO-NN/PRIORA/blob/codex/robodojo-compliant/docs/robodojo-rgb.md). It covers the FT7 checkpoint and eligibility considerations.

## RoboDojo results

Both controllers pair GPT-6.3 Astra with WALL-OSS 1.0 Lite. [Table 3](https://arxiv.org/pdf/2612.22936#page=7) reports local evaluations with 15 episodes per task. Each dimension weights tasks equally. Each mean weights dimensions equally.

| Dimension | PRIORA-Full | PRIORA-RGB |
| --- | ---: | ---: |
| Generalization | 96.67% (174/180) | 93.89% (169/180) |
| Precision | 80.83% (97/120) | 72.50% (87/120) |
| Long-Horizon | 84.17% (101/120) | 77.50% (93/120) |
| Memory | 95.56% (86/90) | 97.78% (88/90) |
| Open | 69.17% (83/120) | — |
| **Non-Open · 34 tasks** | **89.31% (458/510)** | **85.42% (437/510)** |
| **All · 42 tasks** | **85.28% (541/630)** | — |

PRIORA-RGB used evaluation seed 2. Adding 93 episodes to the main sample gives 513 successes in 603 episodes and a four-dimension mean of 84.81% (Table 6). Both configurations were evaluated locally. Agent Track eligibility remains unverified.

Of the 302,295 control steps in the 510 RGB episodes, 79.73% used unchanged WALL prefixes, 1.82% used edited prefixes and 18.45% used direct end-effector control.

| Per episode on 34 tasks · 170 episodes each | GPT calls | Tokens | Est. GPT cost | Adjusted control time |
| --- | ---: | ---: | ---: | ---: |
| PRIORA-Full | 84.85 | 7,902,590 | $4.74 | 23.86 min |
| PRIORA-RGB | 72.39 | 6,561,725 | $4.00 | 22.79 min |

The usage samples cover different layouts. Control time excludes quota checks and estimated excess network delay. Cost estimates cover GPT inference only.

[Method comparison](website/data/comparison.csv) · [Results by task](website/data/priora-runs.csv) · [Seed 2](website/data/rgb-seed2.csv) · [Usage](website/data/usage.csv) · [Token breakdown](website/data/tokens.csv) · [Evaluation details](docs/evaluation.md)

The [210 development replays](https://echo-nn.github.io/PRIORA/#gallery) show an earlier Full controller. Appendix C.3 uses their motion sequences. Their outcome labels are separate from the paper's success rates.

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

## Citation

```bibtex
@misc{ni2026prioraintegratingmultimodalreasoning,
      title={PRIORA: Integrating Multimodal Reasoning and Learned Action Priors for Generalist Robot Manipulation},
      author={Yuanzhe Ni and Zhangzheng Tu and Yao Mu},
      year={2026},
      eprint={2612.22936},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.22936},
}
```
