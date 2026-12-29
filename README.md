# PRIORA

**Multimodal Chain-of-Thought Prior to Action for Generalist Robot Manipulation**

[Project page](https://echo-nn.github.io/PRIORA/) · [Paper](https://arxiv.org/abs/2612.22936) · [Episode replays](https://echo-nn.github.io/PRIORA/#gallery) · [Quick start](#quick-start) · [Results](#local-results)

PRIORA lets a multimodal model inspect and revise robot motion before execution. Given a task, camera images and robot state, the model proposes waypoints. It can project a path onto the current image, check alignment across cameras and change the plan. After execution, fresh observations show what actually moved.

**A vision-language-action model (VLA) is optional.** All three benchmark runners support direct control. The separate generic agent lets you bring your own cameras, motion channels and execution interface.

## Choose an entry point

| Goal | Start here | Command |
| --- | --- | --- |
| Adapt PRIORA to a new simulator or robot | [Generic agent](https://github.com/EchO-NN/PRIORA/blob/codex/generic-agent/docs/generic.md) · Offline example, adapter API and optional Codex planner | `priora-generic` |
| Evaluate multiple robot embodiments | [RoboColiseum II](docs/robocoliseum.md) · Arms, dexterous hands and coordinated mobile manipulation | `priora-rc` |
| Evaluate household tasks | [BEHAVIOR-1K 2026](docs/behavior.md) · R1Pro base, trunk, arms and grippers | `priora-behavior` |
| Evaluate tabletop manipulation | [RoboDojo](docs/robodojo.md) · Dual X5 arms with optional WALL proposals | `priora-dojo` |

The three benchmark runners live on [`main`](https://github.com/EchO-NN/PRIORA/tree/main). The [`codex/generic-agent` branch](https://github.com/EchO-NN/PRIORA/tree/codex/generic-agent) keeps all three and adds a standalone planning loop. Choose that branch for the [synchronized camera fix](https://github.com/EchO-NN/PRIORA/commit/82428d646a54e622ada290e3ae9c80b168174101) in BEHAVIOR and RoboDojo.

## Quick start

### Try the generic agent offline

Use Python 3.10 or later. This example runs with synthetic images and a scripted planner. It requires no simulator, model account or robot hardware.

```bash
git clone --depth 1 --branch codex/generic-agent https://github.com/EchO-NN/PRIORA.git priora-generic
cd priora-generic
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[generic]'
priora-generic
```

The [example](https://github.com/EchO-NN/PRIORA/blob/codex/generic-agent/priora/generic/__main__.py) locates a point 0.5 m in front of the camera, previews a ten-step path and returns a plan. It then receives a synthetic follow-up observation. Look for `"preview": true` and `"finish": true` in the output.

To connect a platform, define its reference frame, channel units and plan checks in the [adapter](https://github.com/EchO-NN/PRIORA/blob/codex/generic-agent/docs/generic.md#connect-a-platform). The host supplies observations and decides whether to dispatch each plan. The generic package includes no actuator driver and has only been tested offline.

### Set up the benchmark runners

From a fresh shell, install the controller in a Linux environment separate from each simulator. These commands inspect the bundled task catalogs and CLI options without starting a simulation.

```bash
git clone --depth 1 --branch main https://github.com/EchO-NN/PRIORA.git priora-benchmarks
cd priora-benchmarks
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[robocoliseum,behavior,robodojo]'
priora-rc list
priora-behavior --help
priora-dojo cases
```

For a live GPT run, install the simulator and assets, then sign in with `codex login`. The controller sends the task, camera images, robot state and tool results to the configured model service. Each episode starts a fresh conversation.

[Run a RoboColiseum II instance](docs/robocoliseum.md#select-a-run) · [Prepare a BEHAVIOR episode](docs/behavior.md#prepare-one-episode) · [Run a RoboDojo layout](docs/robodojo.md#run-one-layout)

## How motion review works

A gripper can reach its commanded pose while a plug held between its fingers still misses the socket. The model can check the alignment before and after moving.

1. **Locate the features.** Match the same physical point in synchronized views to estimate its 3D position. The benchmark controller can also query estimated depth when configured.
2. **Inspect a candidate.** Project a proposed path onto a camera image. The model can adjust the approach or add a waypoint before submitting the plan.
3. **Check the outcome.** The adapter validates the command. After execution, the next observation lets the model compare the object's actual position with the goal.

These checks are available as tools. The model can submit a direct motion without requesting a preview. On mobile platforms, the benchmark controller can coordinate a base move with upper-body waypoints in the moving base frame.

[Controller architecture](docs/architecture.md) · [Benchmark tools](priora/robocoliseum/controller.py) · [Generic planning loop](https://github.com/EchO-NN/PRIORA/blob/codex/generic-agent/priora/generic/agent.py)

### Choosing a RoboDojo controller

| Mode | How to select it | Who proposes motion? |
| --- | --- | --- |
| Direct | `priora-dojo run` | GPT writes waypoints. WALL stays off. |
| Direct with optional proposals | Add `--enable-wall` | GPT can request a proposal from a running WALL service. |
| Original paper configuration | Use `--controller wall` | WALL proposes 32 steps. GPT can accept a prefix, edit it, write a replacement or change the instruction. |

[Optional WALL setup](docs/robodojo.md#optional-wall-proposals) · [Reproduce the paper](docs/reproduction.md) · [Original pipeline and review actions](docs/results.md#how-wall-proposals-were-reviewed)

## Local results

| Evaluation | Controller | Coverage | Success rate | Score out of 100 |
| --- | --- | --- | ---: | ---: |
| [RoboColiseum II](docs/results.md#robocoliseum-ii) | Direct | 50 task–robot pairs, 500 episodes | 46.35% | 57.12 |
| [RoboDojo](docs/results.md#robodojo) | Full with WALL | 42 tasks, 630 episodes | 85.28% | — |
| RoboDojo, excluding Open | Full with WALL | 34 tasks, 510 episodes | 89.31% | — |
| RoboDojo, excluding Open | RGB with WALL | 34 tasks, 510 episodes | 85.42% | — |

The table gives each evaluation dimension equal weight. Pooling all RoboColiseum II episodes gives **230/500 successes (46.00%)** and a mean score of **55.89**. The RoboDojo results come from the WALL-based experiments in the paper. A dash indicates that this table reports no comparable dimension-averaged score.

BEHAVIOR-1K reports native success and Q separately. Its [local dashboard](docs/behavior.md#run-and-watch) displays both metrics during evaluation.

[Detailed results and costs](docs/results.md) · [RoboDojo protocol](docs/evaluation.md) · [RoboColiseum II heatmap](https://echo-nn.github.io/PRIORA/#rc-heatmap) · [RoboDojo heatmap](https://echo-nn.github.io/PRIORA/#heatmap)

## Citation

The [arXiv record](https://arxiv.org/abs/2612.22936) provides the paper and its BibTeX citation. [Download the PDF](https://arxiv.org/pdf/2612.22936).

## Acknowledgments

PRIORA builds on the synchronous review protocol and memory design of GPT-as-Policy. PRIORA-Full uses JustRUA's gripper observations for contact feedback. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.
