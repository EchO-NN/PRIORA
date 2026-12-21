# PRIORA project page

The [public site](https://echo-nn.github.io/PRIORA/) serves the static files in this directory from the main branch. Run these commands from the repository root to validate the release and preview it locally.

```sh
python3 scripts/check_publication.py
python3 -m http.server 8000 --directory website
```

GitHub Pages uses the [publication workflow](../.github/workflows/pages.yml). Each task variant includes every video from the December selection. [Scoring and layout provenance](../docs/evaluation.md)

The [pipeline figure](assets/priora-pipeline.svg) appears in the How PRIORA works section. The three featured videos preview the main camera at 2× speed. They pause when they leave the viewport or the player opens. Visitors can stop the previews, and reduced-motion or data-saving preferences disable automatic playback.

## Results and media

The [paper tables](../docs/evaluation.md#paper-data) supply the results, comparison, usage and task heatmap. Run `python3 scripts/build_paper.py` after editing the source CSVs. Commit the generated `data/paper.json` with those inputs. The publication check recomputes the averages and confirms that the site data match. [BibTeX](assets/priora.bib)

The development archive lives in `data/catalog.json`, `data/summary.json`, `data/tasks.csv`, `data/episodes.csv` and `data/variants.csv`. The previous five-layout version of `data/priora-runs.csv` is available as `data/development-runs.csv`. The variant heatmap uses this historical evaluation because Table 5 reports task totals. The gallery shows only the 210 Full development recordings. Their outcome labels include seven revised judgments.

Examples use public names of the form `task--variant--1`. The matching JSON trace contains the control period, subtask strings, and half-open segments `[start, end, mode, subtaskIndex]`. Each example runs from its initial observation through its terminal frame. Each source episode appears once. The trace includes the exact video SHA-256 and frame count. The example badges reflect the final outcome of the source rollout. The gallery shows one card per task. Each card pools all recorded layouts for that task unless a specific variant is selected. The viewer and gallery use the archive rates from the catalog.

Each video stores three synchronized 640 × 360 views side by side at 25 frames per second, ordered main, left wrist, right wrist. Playback speed ranges from 0.25× to 4×. The camera controls, control timeline, and subtask display share the video clock at every speed.

Triangles mark the first control step of each new recorded subtask within the episode. Select a triangle to seek to that boundary and see the previous and next instructions. The vertical line tracks the current playback time.

## RoboColiseum II

[Browse the separate replay archive](https://echo-nn.github.io/PRIORA/robocoliseum/). The December 22 development snapshot covers 72 scored episodes and 99 attempts across 47 task and robot combinations. Each row defaults to the latest scored attempt. The selector keeps earlier attempts accessible. Append `#<episode-id>~1` to link to the first attempt. Unscored attempts and active runs are excluded.

The controller used GPT-6.3 Astra without WALL. The archive includes changes to dual-arm support, main-view history and the hold after a finish request. The selector shows the settings for each attempt. The whiteboard and two-item trash tasks use [upstream revisions](https://github.com/AgibotTech/genie_sim/tree/ae14ebbae2ddaef81ad304ae8ec702c56c105a95/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/llm_task) on top of Genie Sim v3.6.0. These recordings are separate from the paper's RoboDojo evaluation.

The [manifest](robocoliseum/episodes.json) stores outcomes, mean stage credits, dispatch-budget weighted scores and the SHA-256 of each MP4. The left 640 pixels contain the main view. The right 320 pixels contain the left wrist above the right wrist. Frames play in capture order at two samples per second. Only the frame indices in `observations` have fresh wrist views. Other frames show a historical main image and retain the preceding wrist views. A false `terminal` field means the simulator reported a result without saving a final camera observation.
