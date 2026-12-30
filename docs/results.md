# PRIORA evaluation results

[Project overview](../README.md) · [RoboColiseum II](#robocoliseum-ii) · [RoboDojo](#robodojo) · [BEHAVIOR-1K 2026](#behavior-1k-2026)

These tables describe the controllers used in each experiment. The generic agent has an offline interface test and no benchmark scores in this report.

## RoboColiseum II

### Official evaluation

The platform completed **50 of 50 tasks** on December 29, 2026. The submission is awaiting leaderboard review. The task count measures evaluation progress. The platform reports scores. It does not give an episode success rate.

| Dimension | Reported score | Score / 100 |
| --- | ---: | ---: |
| **Overall** | **0.5961** | **59.61** |
| Dexterous manipulation | 0.4447 | 44.47 |
| Precision manipulation | 0.6928 | 69.28 |
| Whole-body coordination | 0.7113 | 71.13 |
| Cross-embodiment transfer | 0.5355 | 53.55 |

[Interactive task scores](https://echo-nn.github.io/PRIORA/#official-tasks) · [All 50 tasks and 148 stage values (CSV)](../website/robocoliseum/official-tasks.csv) · [Original report (JSON)](../website/robocoliseum/official-report.json) · [Submission summary](../website/robocoliseum/official.json)

The platform averages task totals within each dimension, then weights the four dimension means equally. The resulting score is **0.5961072916666666**. The summary above preserves the four decimal places shown by the platform.

The CSV keeps each task’s official ID, raw `total`, score out of 100 and ordered `score` entries. Stage fields use a 0–1 scale. A blank means the report supplied no value at that position. The official whole-body task `g2crsb90d_wbc_sending_food` retains its original ID even though the local catalog uses `g2crsb90d_wbc_deliver_tissues`. The official report supplies no stage names, so the table numbers stages in report order.

### Local evaluation

[Results](https://echo-nn.github.io/PRIORA/#summary) · [Agent comparison](https://echo-nn.github.io/PRIORA/#rc-agents) · [Interactive heatmap](https://echo-nn.github.io/PRIORA/#rc-heatmap) · [Replay gallery](https://echo-nn.github.io/PRIORA/#gallery-coliseum) · [500 episodes](../website/robocoliseum/results.csv) · [50 tasks](../website/robocoliseum/tasks.csv) · [Downloads](https://github.com/EchO-NN/PRIORA/releases/tag/robocoliseum-ii-500-20261223)

**230 of 500 episodes succeeded (46.00%). The four-dimension mean score was 57.12 out of 100.** GPT-6.3 Astra directly controlled the arms, hands and mobile base without WALL. The evaluation covers 50 task and robot pairs with ten episodes each.

| Dimension | Tasks | Successes / episodes | Success rate | Score |
| --- | ---: | ---: | ---: | ---: |
| Cross-embodiment | 24 | 115 / 240 | 47.92% | 55.79 |
| Fine manipulation | 8 | 55 / 80 | 68.75% | 76.98 |
| Dexterous hands | 10 | 25 / 100 | 25.00% | 37.13 |
| Whole-body control | 8 | 35 / 80 | 43.75% | 58.57 |
| **All episodes** | **50** | **230 / 500** | **46.00%** | **55.89** |
| **Four-dimension mean** | — | — | **46.35%** | **57.12** |

Success uses the simulator’s end-to-end check. Score uses its budget-weighted result scaled to 100. The four-dimension mean gives each dimension a quarter of the weight. The [interactive heatmap](https://echo-nn.github.io/PRIORA/#rc-heatmap) opens a 30 fps replay with its instruction and command timeline for every cell.

[![Outcomes, success rates and scores for every task and robot](../website/robocoliseum/heatmap.svg)](https://echo-nn.github.io/PRIORA/#rc-heatmap)

This local evaluation covers the public episodes as of December 23, 2026. The [protocol](../website/README.md#robocoliseum-ii) describes controller changes, upstream configuration revisions and repeat attempts. Each episode contributes its final scored attempt. Of 22 episodes with multiple attempts, five had a prior scored failure and one of those five changed to success.

### Agent comparison

[All 18 public agents and sortable scores](https://echo-nn.github.io/PRIORA/#rc-agents) · [Season II Agent board](https://robocoliseum.ai/robocoliseum/leaderboard?season=season2&model_type=agent) · [Snapshot](../website/robocoliseum/agents.json)

The two PRIORA rows show the official evaluation and the local public-layout run separately. Other agents come from the December 23, 2026 snapshot. The protocols and episode sets vary. The table makes no claim about leaderboard rank.

| Agent | Overall | Cross-embodiment | Fine manipulation | Dexterous hands | Whole-body control |
| --- | ---: | ---: | ---: | ---: | ---: |
| **PRIORA · official, review pending** | **59.61** | **53.55** | **69.28** | **44.47** | **71.13** |
| **PRIORA · local** | **57.12** | **55.79** | **76.98** | **37.13** | **58.57** |
| [GPT-Ada](https://openai.com/index/voyager/) · unranked | 58.40 | — | — | — | — |
| [HexaShell](https://github.com/HexaFuture/HexaShell#robocoliseum-eval) · RSI† · Skills | 54.08 | 55.38 | 68.11 | 45.84 | 47.00 |
| [Auriga](https://github.com/lose4578/Auriga#robocoliseum-20-season-ii) | 42.31 | 37.06 | 60.67 | 20.07 | 51.46 |
| GPT-6.3 Astra · Agent2Act | 39.31 | 41.44 | 63.35 | 18.16 | 34.27 |
| FF Omnimind | 27.46 | 14.34 | 32.05 | 38.86 | 24.61 |
| GPT-6.2 Astra · Agent2Act | 27.37 | 21.74 | 40.68 | 16.07 | 31.01 |
| PoliSys | 12.89 | 0.00 | 0.00 | 51.51 | 0.05 |

† We include human-reviewed, agent-assisted skill improvement during development under RSI. HexaShell documents its [practice rounds](https://github.com/HexaFuture/HexaShell/blob/main/skills/README.md) and [skill revision process](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots.md#83-learning-in-rounds). Unmarked entries have no confirmed RSI label. A dash indicates an unpublished score.

## BEHAVIOR-1K 2026

[Task explorer](https://echo-nn.github.io/PRIORA/#behavior) · [All 200 episodes (CSV)](../website/behavior/assisted-301-302.csv) · [Adapter setup](../priora/behavior/README.md)

R1Pro completed **161 of 200 episodes (80.50%)** with assisted grasping. Mean final Q was **0.8409**. This local evaluation covers public instances 301 and 302 of the same 100 tasks. GPT-6.3 Astra controls the robot directly and queries depth estimates from RGB when needed. Each task has equal weight. The robot succeeded on both instances of 69 tasks, on one instance of 23 tasks and on neither instance of 8 tasks.

| Public instance | Successes | Success rate | Mean final Q | Evaluator | Saved goal state | Action replay | Goal review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [301](../website/behavior/assisted-301.csv) | 80/100 | 80.00% | 0.8264 | 86 | 0 | 13 | 1 |
| [302](../website/behavior/assisted-302.csv) | 81/100 | 81.00% | 0.8553 | 84 | 9 | 6 | 1 |
| **Combined** | **161/200** | **80.50%** | **0.8409** | **170** | **9** | **19** | **2** |

The last four columns count episodes by the source of their final Q. Q measures goal completion on a 0–1 scale. The CSV separates the outcome from the source of Q. Of the 39 failures, the evaluator recorded 9 directly. The other 30 episodes ended after no motion on retry (26), an unrecovered fall (3) or a simulator sampling error (1). Recovering Q left every failure unchanged.

The evaluator saved 170 final scores (`native`). For 9 interruptions on instance 302, we computed Q from the original initial and final goal conditions saved at the interruption (`interrupted_state`). For 19 other episodes, we replayed the executed actions (`action_replay`). The two *Make pizza* scores are local estimates based on the original recordings and logs (`goal_audit`). Excluding only those two estimates gives **0.8494** across 198 episodes.

### Assisted 301 replays

The interrupted runs ended before the evaluator wrote a final score. For the 13 tasks below, we replayed the original 23-dimensional actions on the same public instance with the original seed and assisted grasping. No policy generated new actions. For each goal option, the BEHAVIOR metric counts conditions that were false at reset and true at the last step, then divides by the number of conditions in that option. A failed episode receives the highest of those fractions. Temporary progress that disappeared by the end earns no credit.

| Task | Interruption | Steps | Decision states checked | Camera images checked | New goals / total | Replay Q |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bringing paper to recycling | No action | 16,566 | 301 | 96 | 1/3 | 0.3333 |
| Canning food | No action | 10,641 | 315 | 66 | 0/10 | 0.0000 |
| Clean a patio | No action | 10,959 | 185 | 66 | 0/1 | 0.0000 |
| Clean boxing gloves | No action | 7,148 | 190 | 45 | 0/2 | 0.0000 |
| Clean up your desk | No action | 11,604 | 450 | 72 | 9/11 | 0.8182 |
| Cook bacon | No action | 4,784 | 97 | 30 | 0/7 | 0.0000 |
| Cook cabbage | No action | 5,149 | 150 | 33 | 0/4 | 0.0000 |
| Freeze pies | No action | 2,534 | 57 | 18 | 0/7 | 0.0000 |
| Getting organized for work | Fall | 8,410 | 228 | 54 | 2/10 | 0.2000 |
| Loading the car | Fall | 11,424 | 363 | 69 | 0/3 | 0.0000 |
| Putting dishes away after cleaning | Fall | 7,972 | 160 | 48 | 0/14 | 0.0000 |
| Setting the table | No action | 12,785 | 350 | 78 | 7/8 | 0.8750 |
| Turning out all lights before sleep | No action | 2,084 | 41 | 15 | 0/5 | 0.0000 |

At every recorded decision, we checked arm, trunk and gripper readings against the three-decimal logs. We compared sampled head and wrist images through the last decision. These checks support the reconstructions but cannot establish that every object state was identical.

### Make pizza · local goal review

The simulator stopped while sampling particles for a pepperoni slice. The controller had sent commands through step 15,900. The original video ends at step 15,882. An action replay diverged from the recorded joint and camera observations, so we excluded its result.

The task definition requires a finished pizza and the finished pizza on the cookie sheet. The original recording shows the dough on the tray by the sink. The robot opened the oven without transferring the tray, then returned to the refrigerator. The simulator log shows ingredient preparation and no conversion of the dough into a pizza. We assigned **0/2 (Q = 0.0000)** on review of those two conditions. The CSV marks this local estimate as `goal_audit`, distinct from `native` and `action_replay`.

### Assisted 302 replays

All 16 interruptions on instance 302 followed a retry without motion. Nine had saved goal states. For six others, we replayed the original actions and compared joint and gripper readings at each recorded decision and sampled camera images.

| Task | Steps | Decision states checked | Camera images checked | New goals / total | Replay Q |
| --- | ---: | ---: | ---: | ---: | ---: |
| Set up a coffee station in your kitchen | 1,777 | 24 | 15 | 0/6 | 0.0000 |
| Putting shoes on rack | 5,277 | 137 | 36 | 6/10 | 0.6000 |
| Storing food | 5,653 | 149 | 36 | 3/8 | 0.3750 |
| Clean up your desk | 19,428 | 491 | 114 | 8/11 | 0.7273 |
| Cook bacon | 5,365 | 152 | 36 | 0/7 | 0.0000 |
| Freeze pies | 15,432 | 379 | 93 | 3/7 | 0.4286 |

For *Freeze pies*, one right-wrist frame at step 10,487 exceeded the image comparison threshold. Visual inspection showed differences mainly in the background. All 379 decision states and the three final views agreed with the original recording. We retained the replay score.

### Make pizza · instance 302

The remaining episode ended at step 13,053. The replays diverged from the recorded run, so we reviewed the original video and simulator log. The onion halves remained intact, the log showed no conversion of dough into a pizza and the final camera view did not show the oven. We estimated **0/2 (Q = 0.0000)** for the same two goals as instance 301. Both estimates are labeled `goal_audit`.

## RoboDojo

[Results](https://echo-nn.github.io/PRIORA/#results) · [Episode replays](https://echo-nn.github.io/PRIORA/#gallery-dojo) · [Success heatmap](https://echo-nn.github.io/PRIORA/#heatmap)

The [paper](https://arxiv.org/abs/2612.22936) reports two configurations with WALL-OSS 1.0 Lite. Both evaluated the same 34 non-Open tasks. Only Full evaluated the eight Open tasks. The 210 [development replays](https://echo-nn.github.io/PRIORA/#gallery-dojo) support the motion analysis in Appendix C.3 and contribute no additional outcomes to the main evaluation.

The main evaluation uses **15 episodes per task**. Each dimension weights its tasks equally. The Non-Open and All rows average four and five dimension rates respectively. Counts in parentheses pool successful episodes across tasks, so dividing those counts can give a different percentage.

| Dimension | PRIORA-Full | PRIORA-RGB |
| --- | ---: | ---: |
| Generalization | 96.67% (174/180) | 93.89% (169/180) |
| Precision | 80.83% (97/120) | 72.50% (87/120) |
| Long-Horizon | 84.17% (101/120) | 77.50% (93/120) |
| Memory | 95.56% (86/90) | 97.78% (88/90) |
| Open | 69.17% (83/120) | — |
| **Non-Open · 34 tasks** | **89.31% (458/510)** | **85.42% (437/510)** |
| **All · 42 tasks** | **85.28% (541/630)** | — |

**RGB at seed 2.** The 510 main episodes earned a mean partial-credit score of 88.09 out of 100. With 93 additional episodes across 33 tasks, RGB achieved 513 successes in 603 episodes, a four-dimension success rate of 84.81% and a mean score of 87.47. [Table 6](../website/data/rgb-seed2.csv)

**Control allocation.** Of the 302,295 steps in the main RGB evaluation, 79.73% followed unchanged WALL proposals, 1.82% followed edited proposals and 18.45% used direct end-effector control. In 332 of 437 successful episodes, the robot used both unchanged WALL motions and direct control. [Task results and control allocation](../website/data/priora-runs.csv)

### GPT usage and runtime

Each row reports averages over 170 episodes, five per shared task. The two configurations used different layouts.

| Controller | GPT calls | Tokens | Est. GPT cost | Adjusted control time |
| --- | ---: | ---: | ---: | ---: |
| PRIORA-Full | 84.85 | 7,902,590 | $4.74 | 23.86 min |
| PRIORA-RGB | 72.39 | 6,561,725 | $4.00 | 22.79 min |

Costs cover GPT inference only. Adjusted control time excludes quota checks and estimated excess network delay. It includes normal network latency.

[Method comparison](../website/data/comparison.csv) · [Usage](../website/data/usage.csv) · [Task subsets](../website/data/subsets.csv) · [Token breakdown](../website/data/tokens.csv) · [Evaluation protocol](evaluation.md) · [Interactive results](https://echo-nn.github.io/PRIORA/#results)

### How WALL proposals were reviewed

[![PRIORA Figure 1. GPT-6.3 Astra reviews motion proposals from WALL-OSS 1.0 Lite.](../website/assets/priora-pipeline.png?v=2612.22936v1)](../website/assets/priora-pipeline.png)

*Figure 1 from the paper shows the RoboDojo configuration with WALL enabled.*

Both reported RoboDojo variants use WALL. Full and RGB differ in their sources of spatial and grasp feedback.

| Controller | Branch | Spatial observations | Grasp and handoff monitoring |
| --- | --- | --- | --- |
| PRIORA-Full (`--controller wall`) | [`main`](https://github.com/EchO-NN/PRIORA/tree/main) | Simulator RGB-D and calibrated 3D coordinates | Fingertip contact forces and gripper opening |
| PRIORA-RGB | [`codex/robodojo-compliant`](https://github.com/EchO-NN/PRIORA/tree/codex/robodojo-compliant) | Three RGB views and FT7 depth estimates on demand | Gripper opening during commanded closure |

Full retrieves the official task card and verifies its text before the episode. It projects camera observations into the robot frame using calibrated depth. During a handoff, the controller can delay release until the receiving gripper shows stable contact and opening.

Both configurations were evaluated locally. Full uses inputs outside the revised [Agent Track rules](https://robodojo-benchmark.com/leaderboard/protocol?lang=en). RGB targets those rules. Eligibility remains unverified. See the [FT7 training and evaluation notes](https://github.com/EchO-NN/PRIORA/blob/codex/robodojo-compliant/docs/robodojo-rgb.md#evaluation-status).

WALL proposes 32 steps for both arms. GPT sees the projected fingertip paths, the change in each wrist pose, the current camera view and recent frames sampled at 2 Hz. It can inspect wrist views and past observations before choosing one of the five actions in [Table 2](https://arxiv.org/pdf/2612.22936#page=5).

| Action | Effect |
| --- | --- |
| `PASS` | Execute the first 1–32 steps unchanged. |
| `EDIT` | Gradually apply a position or rotation correction to the selected steps, with an optional gripper override. |
| `WRITE` | Supply an end-effector goal or sparse waypoints. The controller interpolates the path and checks it with cuRobo. |
| `SPLIT` | Select a subtask and ask WALL for a proposal from the current observation. |
| `REPLAN` | Revise the active instruction and request a new proposal before moving. |

GPT reviews a projected preview for edits, direct control and fine alignment. A grasp alarm or blocked handoff can interrupt execution. After a motion, the controller records the steps the simulator actually executed and both models receive updated observations.

[Architecture](architecture.md) · [Agent instructions](../priora/robodojo/wall_oss/teacher.md) · [Trajectory preview](../priora/robodojo/wall_oss/projection_review.py) · [Grasp monitor](../priora/robodojo/wall_oss/grasp_supervisor.py) · [Handoff monitor](../priora/robodojo/wall_oss/handover.py)

[Reproduce the WALL controller](reproduction.md) · [Run the current direct controller](../priora/robodojo/README.md) · [Evaluation and retry policy](evaluation.md)
