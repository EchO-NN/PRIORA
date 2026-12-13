# PRIORA project page

The [public site](https://echo-nn.github.io/PRIORA/) serves the static files in this directory from the main branch. Run these commands from the repository root to validate the release and preview it locally.

```sh
python3 scripts/check_publication.py
python3 -m http.server 8000 --directory website
```

GitHub Pages uses the [publication workflow](../.github/workflows/pages.yml). Each task variant includes every video from the December selection. [Scoring and layout provenance](../docs/evaluation.md)

The [pipeline figure](assets/priora-pipeline.svg) appears in the How PRIORA works section. The three featured videos preview the main camera at 2× speed. They pause when they leave the viewport or the player opens. Visitors can stop the previews, and reduced-motion or data-saving preferences disable automatic playback.

## Results and media

`data/catalog.json` contains aggregate percentages and source information. PRIORA pools each evaluated layout's final outcome. The dimension rates average their task-family rates, and the overall mean weights the five dimensions equally. The episode CSV gives the original and final score for each recording.

A method’s `adaptations` field records documented use of task-specific skills or recursive self-improvement in the displayed configuration. Either flag displays an asterisk in the comparison and heatmap. RoboDojo publishes its protocol disclosures separately.

Examples use public names of the form `task--variant--1`. The matching JSON trace contains the control period, subtask strings, and half-open segments `[start, end, mode, subtaskIndex]`. Each example runs from its initial observation through its terminal frame. Each source episode appears once. The trace includes the exact video SHA-256 and frame count. The example badges reflect the final outcome of the source rollout. The gallery shows one card per task. Each card pools all recorded layouts for that task unless a specific variant is selected. The viewer, gallery, and heatmap use the same family and variant rates from the catalog.

Each video stores three synchronized 640 × 360 views side by side at 25 frames per second, ordered main, left wrist, right wrist. Playback speed ranges from 0.25× to 4×. The camera controls, control timeline, and subtask display share the video clock at every speed.

Triangles mark the first control step of each new recorded subtask within the episode. Select a triangle to seek to that boundary and see the previous and next instructions. The vertical line tracks the current playback time.
