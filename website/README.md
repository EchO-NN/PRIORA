# PRIORA project page

The [public site](https://echo-nn.github.io/PRIORA/) serves the static files in this directory from the main branch. The [replay release](https://github.com/EchO-NN/PRIORA/releases/tag/replays-20261223) holds all 409 MP4s, posters and the full-resolution figure outside Git. Only publishing and local gallery previews require this download (about 1.49 GB). Run these commands from the repository root with Python 3.10 or later.

```sh
python3 scripts/restore_media.py
python3 scripts/check_publication.py
python3 -m http.server 8000 --directory website
```

GitHub Pages uses the [publication workflow](../.github/workflows/pages.yml). Each task variant includes every video from the December selection. [Scoring and layout provenance](../docs/evaluation.md)

The [project page](index.html) brings both benchmarks into one [episode library](https://echo-nn.github.io/PRIORA/#gallery). [Shared navigation and search](project.js) mix the 210 RoboDojo and 199 RoboColiseum II development replays. Selecting a benchmark reveals its task filters and success rates, and selects the corresponding evaluation. The paper results and development scores use different protocols.

The [featured replays](https://echo-nn.github.io/PRIORA/#benchmarks) alternate between benchmarks at 2× speed. They pause when they leave the viewport or the player opens. Visitors can stop the previews, and reduced-motion or data-saving preferences disable automatic playback.

The previous `robocoliseum/` URL redirects into the shared page. Links to individual episodes, task comparisons and evaluation notes still work.

## RoboDojo

The [paper tables](../docs/evaluation.md#paper-data) supply the results, comparison, usage and task heatmap. Run `python3 scripts/build_paper.py` after editing the source CSVs. Commit the generated `data/paper.json` with those inputs. The publication check recomputes the averages and confirms that the site data match. [BibTeX](assets/priora.bib)

The development archive lives in `data/catalog.json`, `data/summary.json`, `data/tasks.csv`, `data/episodes.csv` and `data/variants.csv`. The previous five-layout version of `data/priora-runs.csv` is available as `data/development-runs.csv`. The variant heatmap uses this historical evaluation because Table 5 reports task totals. The [RoboDojo filter](https://echo-nn.github.io/PRIORA/#gallery-dojo) shows 210 Full development recordings. Their outcome labels include seven revised judgments.

Examples use public names of the form `task--variant--1`. The matching JSON trace contains the control period, subtask strings, and half-open segments `[start, end, mode, subtaskIndex]`. Each example runs from its initial observation through its terminal frame. Each source episode appears once. The trace includes the exact video SHA-256 and frame count. The example badges reflect the final outcome of the source rollout. The gallery shows one card per task. Each card pools all recorded layouts for that task unless a specific variant is selected. The viewer and gallery use the archive rates from the catalog.

Each video stores three synchronized 640 × 360 views side by side at 25 frames per second, ordered main, left wrist, right wrist. Playback speed ranges from 0.25× to 4×. The camera controls, control timeline, and subtask display share the video clock at every speed.

Triangles mark the first control step of each new recorded subtask within the episode. Select a triangle to seek to that boundary and see the previous and next instructions. The vertical line tracks the current playback time.

## RoboColiseum II

[Results](https://echo-nn.github.io/PRIORA/#summary) and [replays](https://echo-nn.github.io/PRIORA/#gallery-coliseum) use a separate [episode manifest](robocoliseum/episodes.json) and [results CSV](robocoliseum/results.csv). Each batch schedules five layouts for each of 50 task and robot pairs. This snapshot contains 248 completed episodes in Batch 1 and 49 in Batch 2. Each completed layout contributes its latest scored attempt. Pending runs and scoring errors do not enter any denominator.

GPT-6.3 Astra controlled the robot directly without WALL. Dual-arm support, main-view history and the hold after a finish request changed during development. Whiteboard cleaning and trash collection use [upstream revisions](https://github.com/AgibotTech/genie_sim/tree/ae14ebbae2ddaef81ad304ae8ec702c56c105a95/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/llm_task) on Genie Sim v3.6.0. These local results are independent of the paper’s RoboDojo evaluation.

The manifest stores the simulator’s end-to-end success, the mean of credited stages and the budget-weighted score. The four-dimension mean gives each dimension equal weight. The task comparison pools only task and robot pairs with scores in both batches. Episodes use different layouts in the two batches.

The gallery includes 199 execution replays encoded at 30 fps. Each clip covers one episode from the main or observer camera. The other 98 results have no replay. The manifest records SHA-256 digests for the source and playback files. A subset of MP4s is served directly by Pages. The rest stream from the [replay release](https://github.com/EchO-NN/PRIORA/releases/tag/replays-20261223) using filenames with content hashes. The gallery does not use sampled observations as video.


### Browse by task

The replay gallery groups 50 task and robot pairs into cards, with 12 cards per page. **Merge robot variants** combines the cards by task name and offers a robot switch in the dialog. For both views the success rate includes scored episodes without video and is independent of the replay outcome filter. Select an episode from either batch to change the replay and timeline. Direct episode links continue to work.

### Execution timeline

For each of the 194 main-camera clips, match clean observation frames to the source recording in chronological order. Keep action windows using controller step counts, recorder cadence and visible motion. The five observer recordings already follow the execution clock. Command boundaries are estimates, particularly for slow motion, interrupted actions and camera changes. Display time measures the edited video, not wall time or inference speed.

The simulator burned instructions and episode numbers into the main-camera recordings. We used nearby clean observations to restore matching background areas and interpolated over lettering in moving regions. These small regions are approximate. Scoring uses the original simulator results.

Each entry in `video.timeline` starts at zero-based `frame` and points to the corresponding `sourceFrame`. Its exclusive end is the next entry or `video.frames`. The [labels](../scripts/replay_trace.py) describe the commands sent to the robot. A hand command need not have resulted in a successful grasp. The final stabilization hold has no additional scored steps. No inference attempt, preview or rejected command gets a segment.
