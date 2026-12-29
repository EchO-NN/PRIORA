# PRIORA

**Multimodal Chain-of-Thought Prior to Action for Generalist Robot Manipulation**

[Project page](https://echo-nn.github.io/PRIORA/) · [Paper](https://arxiv.org/abs/2612.22936) · [Quick start](#quick-start) · [Architecture](docs/architecture.md) · [Results](#local-results) · [Replays](https://echo-nn.github.io/PRIORA/#gallery)

PRIORA lets a multimodal model inspect and revise robot motion before execution. The model can match features across cameras, project proposed waypoints onto an image and adjust a path. Fresh observations tell it what actually moved.

## Choose a platform

Each directory contains the implementation and its setup guide. All four ship together on `main`. Start with a command below to inspect an adapter without running a simulator.

| Platform | What it controls | First command |
| --- | --- | --- |
| [RoboDojo](priora/robodojo/) | Dual X5 arms and grippers for tabletop manipulation | `priora robodojo cases` |
| [RoboColiseum II](priora/robocoliseum/) | Multiple robot embodiments, dexterous hands and mobile manipulation | `priora robocoliseum list` |
| [BEHAVIOR-1K 2026](priora/behavior/) | R1Pro base, trunk, arms and grippers for household tasks | `priora behavior --help` |
| [Generic adapter](priora/generic/) | Your own cameras, motion channels, validation and execution interface | `priora generic` |

**All three benchmarks support direct control.** WALL is optional in RoboDojo and disabled by default. Use [optional proposals](priora/robodojo/README.md#optional-wall-proposals) to let GPT request them, or [reproduce the original WALL experiments](docs/reproduction.md).

## Quick start

Use Python 3.10 or later. Run commands from the repository root.

```bash
git clone --depth 1 https://github.com/EchO-NN/PRIORA.git
cd PRIORA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[generic]'
priora --help
priora generic
```

The [offline example](priora/generic/__main__.py) uses two synthetic camera views. It locates a point 0.5 m in front of the camera, previews a ten-step path and returns a plan. Look for `"preview": true` and `"finish": true`. No model credentials, simulator or hardware are needed. To [connect a platform](priora/generic/README.md#connect-a-platform), supply a host that validates and executes plans. The generic adapter includes no hardware driver.

For the benchmarks, install the extras you need in a Linux controller environment separate from the simulators. This installs all three controller integrations.

```bash
python -m pip install -e '.[robodojo,robocoliseum,behavior]'
priora robodojo cases
priora robocoliseum list
priora behavior --help
```

For a live GPT run, install the relevant simulator and assets, then sign in with `codex login`. The controller sends the instruction, RGB views, robot state and tool results to the configured model service. Each episode starts a fresh conversation.

[Run a RoboDojo layout](priora/robodojo/README.md#run-one-layout) · [Run a RoboColiseum instance](priora/robocoliseum/README.md#select-a-run) · [Prepare a BEHAVIOR episode](priora/behavior/README.md#prepare-one-episode)

## Local results

| Evaluation | Controller | Coverage | Success rate | Score out of 100 |
| --- | --- | --- | ---: | ---: |
| [RoboColiseum II](docs/results.md#robocoliseum-ii) | Direct | 50 task–robot pairs, 500 episodes | 46.35% | 57.12 |
| [RoboDojo](docs/results.md#robodojo) | Full with WALL | 42 tasks, 630 episodes | 85.28% | — |
| RoboDojo, excluding Open | Full with WALL | 34 tasks, 510 episodes | 89.31% | — |
| RoboDojo, excluding Open | RGB with WALL | 34 tasks, 510 episodes | 85.42% | — |

The table gives each evaluation dimension equal weight. Pooling all RoboColiseum II episodes gives **230/500 successes (46.00%)** and a mean score of **55.89**. The RoboDojo results come from the WALL-based experiments in the paper. A dash indicates that this table reports no comparable dimension-averaged score.

BEHAVIOR-1K reports native success and Q separately. Its [local dashboard](priora/behavior/README.md#run-and-watch) displays both metrics during evaluation.

[Detailed results and costs](docs/results.md) · [RoboDojo protocol](docs/evaluation.md) · [RoboColiseum II heatmap](https://echo-nn.github.io/PRIORA/#rc-heatmap) · [RoboDojo heatmap](https://echo-nn.github.io/PRIORA/#heatmap)

## Citation

The [arXiv record](https://arxiv.org/abs/2612.22936) provides the paper and its BibTeX citation. [Download the PDF](https://arxiv.org/pdf/2612.22936).

## Acknowledgments

PRIORA builds on the synchronous review protocol and memory design of GPT-as-Policy. PRIORA-Full uses JustRUA's gripper observations for contact feedback. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses.
