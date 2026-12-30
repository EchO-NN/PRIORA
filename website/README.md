# PRIORA project page

The [public site](https://echo-nn.github.io/PRIORA/) serves the static files in this directory from the main branch. GitHub Releases hosts the [RoboDojo media and pipeline figure](https://github.com/EchO-NN/PRIORA/releases/tag/replays-20261223), [500 RoboColiseum II recordings](https://github.com/EchO-NN/PRIORA/releases/tag/robocoliseum-ii-500-20261223) and [200 BEHAVIOR recordings](https://github.com/EchO-NN/PRIORA/releases/tag/behavior-1k-assisted-20261230). Run these commands from the repository root with Python 3.10 or later. The full check downloads and verifies all three media sets. For a lighter preview, pass `--pages-only` to the restore command and skip the full check. The player streams RoboColiseum II and BEHAVIOR clips directly from the release.

```sh
python3 scripts/restore_media.py
python3 scripts/check_publication.py
python3 -m http.server 8000 --directory website
```

GitHub Pages uses the [publication workflow](../.github/workflows/pages.yml). Each task variant includes every video from the December selection. [Scoring and layout provenance](../docs/evaluation.md)

The [shared episode library](https://echo-nn.github.io/PRIORA/#gallery) includes 210 RoboDojo development recordings, 500 local RoboColiseum II episodes and 200 BEHAVIOR episodes. Selecting a benchmark reveals its task filters and success rates, and selects the corresponding evaluation. The paper results and development scores use different protocols.

The [featured replays](https://echo-nn.github.io/PRIORA/#benchmarks) alternate between benchmarks at 2× speed. They pause when they leave the viewport or the player opens. Visitors can stop the previews, and reduced-motion or data-saving preferences disable automatic playback.

The previous `robocoliseum/` URL redirects into the shared page. Links to individual episodes, task comparisons and evaluation notes still work.

## BEHAVIOR-1K 2026

The [BEHAVIOR explorer](https://echo-nn.github.io/PRIORA/#behavior) uses the [task averages CSV](behavior/assisted-task-means.csv) for the dashboard and download. Each row averages two episodes and records how many Q scores came from each source. The dashboard gives all 100 tasks equal weight. Search and success-rate filters affect only the task cards. See [scoring details](../docs/results.md#behavior-1k-2026).

[Watch all 200 recordings](https://echo-nn.github.io/PRIORA/#gallery-behavior) or open a task directly from its average score. Each task includes two replays, ordered by success first and then by duration. The video selector changes the crop of the same 30 fps stream without changing the playhead. The 672 × 448 recording contains a 448 × 448 head view on the right and two 224 × 224 wrist views on the left, with the left wrist above the right.

The [replay manifest](behavior/replays.json) stores motion starts as zero-based frame indices, command groups, control modes and waypoint counts. Base commands have only a start frame and group. The timeline shows commands issued, including coordinated base and upper-body movements. It stops at the final recorded frame. The second *Make pizza* recording ends 18 frames (0.6 seconds) before the final logged step.

## RoboDojo

The [paper tables](../docs/evaluation.md#paper-data) supply the results, comparison, usage and task heatmap. Run `python3 scripts/build_paper.py` after editing the source CSVs. Commit the generated `data/paper.json` with those inputs. The publication check recomputes the averages and confirms that the site data match. [Citation on arXiv](https://arxiv.org/abs/2612.22936)

The development archive lives in `data/catalog.json`, `data/summary.json`, `data/tasks.csv`, `data/episodes.csv` and `data/variants.csv`. The previous five-layout version of `data/priora-runs.csv` is available as `data/development-runs.csv`. The variant heatmap uses this historical evaluation because Table 5 reports task totals. The [RoboDojo filter](https://echo-nn.github.io/PRIORA/#gallery-dojo) shows 210 Full development recordings. Their outcome labels include seven revised judgments.

Examples use public names of the form `task--variant--1`. The matching JSON trace contains the control period, subtask strings, and half-open segments `[start, end, mode, subtaskIndex]`. Each example runs from its initial observation through its terminal frame. Each source episode appears once. The trace includes the exact video SHA-256 and frame count. The example badges reflect the final outcome of the source rollout. The gallery shows one card per task. Each card pools all recorded layouts for that task unless a specific variant is selected. The viewer and gallery use the archive rates from the catalog.

Each video stores three synchronized 640 × 360 views side by side at 25 frames per second, ordered main, left wrist, right wrist. Playback speed ranges from 0.25× to 4×. The camera controls, control timeline, and subtask display share the video clock at every speed.

Triangles mark the first control step of each new recorded subtask within the episode. Select a triangle to seek to that boundary and see the previous and next instructions. The vertical line tracks the current playback time.

## RoboColiseum II

The [submission summary](robocoliseum/official.json) preserves the four-decimal values from the December 29 evaluation, pending leaderboard review. The [official task report](robocoliseum/official-report.json) supplies all 50 task totals and 148 stage scores. Run `python3 scripts/build_official_tasks.py` to regenerate the [task CSV](robocoliseum/official-tasks.csv). The explorer displays scores on a 100-point scale. The CSV retains the original 0–1 values and adds a 100-point total. The heatmap, videos and episode counts below describe the independent local evaluation.

[Results](https://echo-nn.github.io/PRIORA/#summary) · [Agent comparison](https://echo-nn.github.io/PRIORA/#rc-agents) · [Heatmap](https://echo-nn.github.io/PRIORA/#rc-heatmap) · [Replays](https://echo-nn.github.io/PRIORA/#gallery-coliseum) · [Manifest](robocoliseum/episodes.json) · [Episode CSV](robocoliseum/results.csv) · [Task CSV](robocoliseum/tasks.csv)

[The comparison](https://echo-nn.github.io/PRIORA/#rc-agents) reads the [public Agent snapshot](robocoliseum/agents.json) from December 23, 2026. It keeps the [Season II board](https://robocoliseum.ai/robocoliseum/leaderboard?season=season2&model_type=agent) values at their published precision. A null value indicates missing data. Public maxima exclude both PRIORA rows. The local row uses the public episode manifest. The site labels human-reviewed, agent-assisted revision of skills as RSI† and marks task-specific skills separately. [HexaShell’s learning procedure](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots.md#83-learning-in-rounds) and [Season II skill selection](https://github.com/HexaFuture/HexaShell/blob/main/skills/README.md) document this case. Badges reflect our review of public materials, and an absent badge carries no claim about a system’s development.

The local evaluation covers 500 public episodes across 50 task and robot pairs, with ten episodes per pair. Each position contributes its final scored attempt. The CSV reports attempts and earlier outcomes. Of the 22 positions that had more than one attempt, 17 had only unscored earlier attempts. Five writing episodes had a prior failure, and one of the five changed to success. Layout numbers in the player are one-based. The CSV retains the zero-based instance and the seed where recorded.

GPT-6.3 Astra used direct control, official instruction segments and 1 Hz visual history. Controller settings evolved during the run. Whiteboard cleaning and trash collection use [upstream revisions](https://github.com/AgibotTech/genie_sim/tree/ae14ebbae2ddaef81ad304ae8ec702c56c105a95/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/llm_task) on Genie Sim v3.6.0. This public-set evaluation is separate from the official leaderboard and the RoboDojo paper experiments.

Success is the simulator’s binary `E2E` result. The headline score is 100 times `POLICY_BUDGET_WEIGHTED`. Stage mean averages individual stage credits. Each dimension contributes one quarter to the four-dimension means. The pooled results give each episode equal weight. The CSV stores `weighted` and `stage` on a 0–1 scale and `score_100` on a 0–100 scale. Each row in the task summary aggregates ten episodes.

All 500 clips are 30 fps exports of recorded motion. The [release](https://github.com/EchO-NN/PRIORA/releases/tag/robocoliseum-ii-500-20261223) includes a checksum list. The [media lock](media-lock.json) pins the clips and posters. The publication workflow checks the GitHub asset digests and restores the posters. Running the full verification locally checks each file against its SHA-256 digest.

### Browse by task

The replay gallery groups 50 task and robot pairs into cards, with 12 cards per page. **Merge robot variants** combines the cards by task name and offers a robot switch in the dialog. Both views compute success over all ten episodes per task and robot pair before filtering by outcome. Select any episode to change the replay and timeline. Direct episode links continue to work.

### Execution timeline

For the 450 Isaac episodes we aligned recorded frames to decision observations, keeping executed intervals and removing inference waits. For 40 other main-camera clips we used individual episode recordings and control durations, trimming trailing idle footage. The ten Newton observer clips use simulator reset markers to split two continuous recordings. Their source digests cover decoded YUV420p frames for the given half-open session range, and the manifest also includes the original session digest. Command boundaries are estimates, particularly for slow motion, interrupted actions and camera changes. Display time measures the edited video, not wall time or inference speed.

The simulator burned instructions and episode numbers into the main-camera recordings. We used nearby clean observations to restore matching background areas and interpolated over lettering in moving regions. These small regions are approximate. Scoring uses the original simulator results.

Each entry in `video.timeline` starts at zero-based `frame` and points to the corresponding `sourceFrame`. Its exclusive end is the next entry or `video.frames`. The [labels](../scripts/replay_trace.py) describe the commands sent to the robot. A hand command need not have resulted in a successful grasp. The final stabilization hold has no additional scored steps. No inference attempt, preview or rejected command gets a segment.
