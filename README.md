# PRIORA: Multimodal Chain-of-Thought Prior to Action for Generalist Robot Manipulation

**Yuanzhe Ni · Zhangzheng Tu · Yao Mu**

Shanghai Jiao Tong University

[Paper](https://arxiv.org/abs/2612.22936) · [PDF](https://arxiv.org/pdf/2612.22936) · [Project page](https://echo-nn.github.io/PRIORA/) · [Benchmarks](https://echo-nn.github.io/PRIORA/#benchmarks) · [Episode library](https://echo-nn.github.io/PRIORA/#gallery) · [Quick start](#quick-start) · [BibTeX](#citation)

PRIORA is a robot control harness for multimodal models. **A vision-language-action model (VLA) is optional.** GPT can plan motion from observations, inspect a projected trajectory, revise waypoints and execute the result. When a learned policy is available, GPT can also review and reuse its motion proposals.

**Adapting PRIORA to a new robot or benchmark?** Start with the [generic agent](docs/generic.md). It has a separate planning loop, an offline example and an optional Codex backend. Your adapter defines cameras, motion channels and validation. The three benchmark runners below retain their own entry points and evaluation rules.

| Start here | Who proposes the motion? | Entry point | VLA requirement |
| --- | --- | --- | --- |
| [RoboColiseum II](docs/robocoliseum.md) | GPT writes end-effector or joint waypoints and can coordinate the arms, fingers and mobile base. | `priora-rc` | None |
| [BEHAVIOR-1K 2026](docs/behavior.md) | GPT drives the R1Pro mobile base and coordinates its trunk, two arms and grippers. | `priora-behavior` | None |
| [RoboDojo](docs/robodojo.md) | GPT controls two fixed X5 arms and their grippers. | `priora-dojo run` | Off by default. `--enable-wall` makes proposals available on request. |

All three benchmarks use the same direct controller by default. Their adapters translate observations, motion and task rules. The [paper](https://arxiv.org/abs/2612.22936) reports earlier RoboDojo experiments with WALL. Use [the reproduction instructions](docs/reproduction.md) and explicit `--controller wall` for that setup.

## Benchmarks

### RoboDojo

[Results](https://echo-nn.github.io/PRIORA/#results) · [Episode replays](https://echo-nn.github.io/PRIORA/#gallery-dojo) · [Success heatmap](https://echo-nn.github.io/PRIORA/#heatmap)

The following results describe the published WALL-based configurations. The five dimensions cover 42 tasks. **PRIORA-Full averages 85.28%** across them. On the 34 tasks shared by both configurations, Full averages **89.31%** and RGB averages **85.42%**. The replay timeline shows which proposals GPT accepted, edited or replaced.

### RoboColiseum II

[Results](https://echo-nn.github.io/PRIORA/#summary) · [Agent comparison](https://echo-nn.github.io/PRIORA/#rc-agents) · [Interactive heatmap](https://echo-nn.github.io/PRIORA/#rc-heatmap) · [Replay gallery](https://echo-nn.github.io/PRIORA/#gallery-coliseum) · [500 episodes](website/robocoliseum/results.csv) · [50 tasks](website/robocoliseum/tasks.csv) · [Downloads](https://github.com/EchO-NN/PRIORA/releases/tag/robocoliseum-ii-500-20261223)

**230 of 500 episodes succeeded (46.00%). The four-dimension score was 57.12 out of 100.** GPT-6.3 Astra directly controlled the arms, hands and mobile base without WALL. The evaluation covers 50 task and robot pairs with ten episodes each.

| Dimension | Tasks | Successes / episodes | Success rate | Score |
| --- | ---: | ---: | ---: | ---: |
| Cross-embodiment | 24 | 115 / 240 | 47.92% | 55.79 |
| Fine manipulation | 8 | 55 / 80 | 68.75% | 76.98 |
| Dexterous hands | 10 | 25 / 100 | 25.00% | 37.13 |
| Whole-body control | 8 | 35 / 80 | 43.75% | 58.57 |
| **All episodes** | **50** | **230 / 500** | **46.00%** | **55.89** |
| **Four-dimension mean** | — | — | **46.35%** | **57.12** |

Success uses the simulator’s end-to-end check. Score uses its budget-weighted result scaled to 100. The four-dimension mean gives each dimension a quarter of the weight. The [interactive heatmap](https://echo-nn.github.io/PRIORA/#rc-heatmap) opens a 30 fps replay with its instruction and command timeline for every cell.

[![Outcomes, success rates and scores for every task and robot](website/robocoliseum/heatmap.svg)](https://echo-nn.github.io/PRIORA/#rc-heatmap)

This local evaluation covers the public episodes as of December 23, 2026. The [protocol](website/README.md#robocoliseum-ii) describes controller changes, upstream configuration revisions and repeat attempts. Each episode contributes its final scored attempt. Of 22 episodes with multiple attempts, five had a prior scored failure and one of those five changed to success.

#### Agent comparison

[All 18 public agents and sortable scores](https://echo-nn.github.io/PRIORA/#rc-agents) · [Season II Agent board](https://robocoliseum.ai/robocoliseum/leaderboard?season=season2&model_type=agent) · [Snapshot](website/robocoliseum/agents.json)

The table shows our local result and selected public scores from December 23, 2026. PRIORA has no official rank. The episode sets and evaluation protocols differ.

| Agent | Overall | Cross-embodiment | Fine manipulation | Dexterous hands | Whole-body control |
| --- | ---: | ---: | ---: | ---: | ---: |
| **PRIORA · local** | **57.12** | **55.79** | **76.98** | **37.13** | **58.57** |
| [GPT-Ada](https://openai.com/index/voyager/) · unranked | 58.40 | — | — | — | — |
| [HexaShell](https://github.com/HexaFuture/HexaShell#robocoliseum-eval) · RSI† · Skills | 54.08 | 55.38 | 68.11 | 45.84 | 47.00 |
| [Auriga](https://github.com/lose4578/Auriga#robocoliseum-20-season-ii) | 42.31 | 37.06 | 60.67 | 20.07 | 51.46 |
| GPT-6.3 Astra · Agent2Act | 39.31 | 41.44 | 63.35 | 18.16 | 34.27 |
| FF Omnimind | 27.46 | 14.34 | 32.05 | 38.86 | 24.61 |
| GPT-6.2 Astra · Agent2Act | 27.37 | 21.74 | 40.68 | 16.07 | 31.01 |
| PoliSys | 12.89 | 0.00 | 0.00 | 51.51 | 0.05 |

† We include human-reviewed, agent-assisted skill improvement during development under RSI. HexaShell documents its [practice rounds](https://github.com/HexaFuture/HexaShell/blob/main/skills/README.md) and [skill revision process](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots.md#83-learning-in-rounds). Unmarked entries have no confirmed RSI label. A dash indicates an unpublished score.

### BEHAVIOR-1K 2026

[Setup and evaluation](docs/behavior.md) · [R1Pro control](priora/behavior/r1.py) · [Base preview](priora/behavior/base_preview.py) · [Dashboard and replays](docs/behavior.md#run-and-watch)

The R1Pro adapter supports three onboard RGB views, 1 Hz head-camera history, optional estimated depth and synchronized base and arm motion. The local 500-episode configuration covers five public instances per task. The full public evaluation covers ten. The dashboard shows native success and Q separately.

## How the agent acts

The model sees the current instruction, camera observations and robot state. It can query geometry or preview a candidate before committing a motion. The simulator returns a fresh observation after execution. Each episode has its own conversation and history.

### Shared direct control

GPT follows the official task stages when available. It can write waypoints directly, repeat a template, follow a smooth path or calculate a plan in isolated Python. End-effector waypoints support automatic timing. Optional Jev checkpoints can interrupt the plan based on a fresh RGB observation. On mobile robots it can move the base alone, keep it fixed while reaching, or move it together with the arms. On robots with dexterous hands it can inspect a rendered hand pose before sending finger commands.

The controller samples head-camera RGB history at 1 Hz. With calibrated views it can project proposed motion or triangulate a feature from simultaneous observations. An optional depth estimator can supply additional measurements. **This path runs without WALL, its weights or a policy server.**

[Controller and tools](priora/robocoliseum/controller.py) · [Motion adapter](priora/robocoliseum/actions.py) · [Setup and examples](docs/robocoliseum.md)

### Learned proposals on RoboDojo

[![PRIORA Figure 1. GPT-6.3 Astra reviews motion proposals from WALL-OSS 1.0 Lite.](website/assets/priora-pipeline.png?v=2612.22936v1)](https://echo-nn.github.io/PRIORA/assets/priora-pipeline.svg?v=2612.22936v1)

*Figure 1 from the paper shows the RoboDojo configuration with WALL enabled.*

Both reported RoboDojo variants use WALL. Full and RGB differ in their sources of spatial and grasp feedback.

| Controller | Branch | Spatial observations | Grasp and handoff monitoring |
| --- | --- | --- | --- |
| PRIORA-Full | [`main`](https://github.com/EchO-NN/PRIORA/tree/main) | Simulator RGB-D and calibrated 3D coordinates | Fingertip contact forces and gripper opening |
| PRIORA-RGB | [`codex/robodojo-compliant`](https://github.com/EchO-NN/PRIORA/tree/codex/robodojo-compliant) | Three RGB views and FT7 depth estimates on demand | Gripper opening during commanded closure |

Full retrieves the official task card and verifies its text before the episode. It projects camera observations into the robot frame using calibrated depth. During a handoff, the controller can delay release until the receiving gripper shows stable contact and opening.

Both configurations were evaluated locally. Full uses inputs outside the revised [Agent Track rules](https://robodojo-benchmark.com/leaderboard/protocol?lang=en). RGB targets those rules. Eligibility remains unverified. See the [FT7 training and evaluation notes](https://github.com/EchO-NN/PRIORA/blob/codex/robodojo-compliant/docs/robodojo-rgb.md#evaluation-status).

#### Reviewing a WALL proposal

WALL proposes 32 steps for both arms. GPT sees the projected fingertip paths, the change in each wrist pose, the current camera view and recent frames sampled at 2 Hz. It can inspect wrist views and past observations before choosing one of the five actions in [Table 2](https://arxiv.org/pdf/2612.22936#page=5).

| Action | Effect |
| --- | --- |
| `PASS` | Execute the first 1–32 steps unchanged. |
| `EDIT` | Gradually apply a position or rotation correction to the selected steps, with an optional gripper override. |
| `WRITE` | Supply an end-effector goal or sparse waypoints. The controller interpolates the path and checks it with cuRobo. |
| `SPLIT` | Select a subtask and ask WALL for a proposal from the current observation. |
| `REPLAN` | Revise the active instruction and request a new proposal before moving. |

GPT reviews a projected preview for edits, direct control and fine alignment. A grasp alarm or blocked handoff can interrupt execution. After a motion, the controller records the steps the simulator actually executed and both models receive updated observations.

[Architecture](docs/architecture.md) · [Agent instructions](priora/robodojo/wall_oss/teacher.md) · [Trajectory preview](priora/robodojo/wall_oss/projection_review.py) · [Grasp monitor](priora/robodojo/wall_oss/grasp_supervisor.py) · [Handoff monitor](priora/robodojo/wall_oss/handover.py)

## RoboDojo results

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

**RGB at seed 2.** The 510 main episodes earned a mean partial-credit score of 88.09 out of 100. With 93 additional episodes across 33 tasks, RGB achieved 513 successes in 603 episodes, a four-dimension success rate of 84.81% and a mean score of 87.47. [Table 6](website/data/rgb-seed2.csv)

**Control allocation.** Of the 302,295 steps in the main RGB evaluation, 79.73% followed unchanged WALL proposals, 1.82% followed edited proposals and 18.45% used direct end-effector control. In 332 of 437 successful episodes, the robot used both unchanged WALL motions and direct control. [Task results and control allocation](website/data/priora-runs.csv)

### GPT usage and runtime

Each row reports averages over 170 episodes, five per shared task. The two configurations used different layouts.

| Controller | GPT calls | Tokens | Est. GPT cost | Adjusted control time |
| --- | ---: | ---: | ---: | ---: |
| PRIORA-Full | 84.85 | 7,902,590 | $4.74 | 23.86 min |
| PRIORA-RGB | 72.39 | 6,561,725 | $4.00 | 22.79 min |

Costs cover GPT inference only. Adjusted control time excludes quota checks and estimated excess network delay. It includes normal network latency.

[Method comparison](website/data/comparison.csv) · [Usage](website/data/usage.csv) · [Task subsets](website/data/subsets.csv) · [Token breakdown](website/data/tokens.csv) · [Evaluation protocol](docs/evaluation.md) · [Interactive results](https://echo-nn.github.io/PRIORA/#results)

## Quick start

### Install the controller

Use a separate Python environment for the controller. Listing the tasks needs no simulator, model weights or account. To run GPT, install Codex CLI and sign in with access to the selected model. A live run sends observations to that service.

```bash
git clone --branch main https://github.com/EchO-NN/PRIORA.git
cd PRIORA
export PRIORA_ROOT="$PWD"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[robocoliseum,behavior,robodojo]'
priora-rc list
priora-behavior --help
priora cases
```

For RoboDojo alone, install the controller with `python -m pip install -e '.[robodojo]'`. Each simulator has its own installation.

### RoboColiseum II without a VLA

Follow the [Genie Sim setup and geometry export](docs/robocoliseum.md#prepare-the-simulator). Run a short interface probe first. The second command uses GPT and records the selected instance.

```bash
TASK=g2crsb90d_wbc_open_the_door
priora-rc "$TASK" --policy probe --chunks 2
priora-rc "$TASK" --policy gpt --instance 0 --capture
```

Inspect `summary.json` for execution status and `receipt.json` for the native evaluation. A committed result can be a failure. [Run files and local review](docs/robocoliseum.md#inspect-a-run)

### BEHAVIOR-1K without a VLA

Follow the [OmniGibson setup](docs/behavior.md#prepare-one-episode) to set the source, assets and simulator interpreter paths. Preparation runs offline. The second command starts the evaluator and uses the signed-in Codex account.

```bash
priora-behavior prepare --source "$B1K_SOURCE" --assets "$B1K_ASSETS" --task turning_on_radio --count 1 --root runs/radio
priora-behavior run --root runs/radio --sim-python "$B1K_PYTHON" --limit 1
```

### RoboDojo with direct control

Install [the simulator and assets](docs/robodojo.md). Set `ROBODOJO_ROOT` and `SIM_PYTHON` to the checkout and simulator interpreter. Then run one episode.

```bash
codex login
priora-dojo run --robodojo "$ROBODOJO_ROOT" --sim-python "$SIM_PYTHON" \
  --case insert_key__standard__g0__l17 --output runs/dojo-key
```

This is also the default for `priora run`. WALL is disabled. To make a running WALL service available as an optional tool, add `--enable-wall`. GPT can still write motions without querying it. [Inputs, geometry and optional proposals](docs/robodojo.md)

### Reproduce the original RoboDojo controller with WALL

Follow the [installation guide](docs/reproduction.md) for the pinned RoboDojo revision (`a2bf7a7`), simulator assets, Isaac Sim 5.1, Isaac Lab 2.3, cuRobo and Wall-X. Install PRIORA in the Wall-X environment and download the [WALL checkpoint and processor](https://huggingface.co/x-square-robot/wall-oss-1.0-lite-robodojo) under `weights/wall/` as described in the guide.

Start the policy service from the repository root in the Wall-X environment.

```bash
export PRIORA_WALL_CHECKPOINT="$PWD/weights/wall/checkpoint"
CUDA_VISIBLE_DEVICES=0 priora-wall --port 19660
```

For the fused external wrist view, follow the [Open3D and ProPainter setup](docs/reproduction.md). Set `PRIORA_EXTERNAL_MAIN_VIEW=raw` in the simulator and controller environments to keep the original main image during wrist observation.

#### Validate a layout and run an episode

In a new terminal, return to the repository root. Set the two paths to the RoboDojo checkout and the Python interpreter that loads Isaac Sim. The bundled [layout manifest](priora/benchmarks/dec210.json) contains 210 development cases for running the controller. The paper reports the larger evaluation described above.

```bash
source .venv/bin/activate
export ROBODOJO_ROOT=/path/to/RoboDojo
export SIM_PYTHON=/path/to/robodojo-environment/bin/python
CASE=pack_objects_into_box__standard__g2__l28
priora check --robodojo "$ROBODOJO_ROOT" --case "$CASE"
```

The default agent uses `gpt-6.3-astra` with `xhigh` reasoning through Codex CLI. Running an episode sends observations to the configured model service. Sign in and choose a fresh output directory for each attempt.

```bash
codex login
priora run --controller wall --robodojo "$ROBODOJO_ROOT" --sim-python "$SIM_PYTHON" \
  --case "$CASE" --output "runs/$CASE" --policy-port 19660 --sim-port 19113
```

#### Inspect a RoboDojo run

Under `runs/$CASE/`, read `sim/evaluation_outcome.json` for the native outcome and score, `controller/history.json` for executed actions and `controller/debug_video/` for replay artifacts. See [episode files](docs/evaluation.md#episode-files) for the full layout.

For offline use, supply a local copy of the official task card with `--card /path/to/card.json`. The runner checks its digest against the [card registry](priora/robodojo/wall_oss/cards.json).

The [RoboDojo archive](https://echo-nn.github.io/PRIORA/#gallery-dojo) contains 210 Full development rollouts. Appendix C.3 analyzes their motion sequences. Their outcome labels are separate from the main evaluation.

## Acknowledgments

PRIORA builds on the synchronous review protocol and memory design of GPT-as-Policy. PRIORA-Full uses JustRUA’s gripper observations for contact feedback. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.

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
