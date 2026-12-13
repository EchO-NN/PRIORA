# RGB observations and on-demand depth

The `codex/robodojo-compliant` branch targets the [Agent Track protocol](https://robodojo-benchmark.com/leaderboard/protocol?lang=en). The [comparison CSV](../website/data/priora-runs.csv) lists this controller under PRIORA (Agent Track). The 210-episode gallery shows the full RGB-D controller on `main`.

## What the controller receives

- The simulator passes the complete current `obs["extra_info"]["detailed_instruction"]` to the controller on reset. This includes the official scoring text and any runtime substitutions. If the field is missing the episode stops. The agent receives no second website card or external task notes. WALL receives the paired short `obs["instruction"]` at startup. A split or replan replaces that text with the current GPT subtask until it changes or the native goal is restored. Only GPT receives the detailed scoring text.
- All three cameras provide RGB. The teacher sees the current main view and the incremental 2 Hz main-view history. It can request wrist RGBs and past frames. The observer mode keeps the main RGB unchanged. URDF and camera projection work without scene depth.
- The slip and handoff monitors use only public opening signals under acknowledged close commands (command below 0.5). An open command, a forced hold or a gap resets the affected arm. Three consecutive readings within a 0.5 mm equivalent range establish stability. The grasp monitor checks only the last five or six eligible readings. After three stable readings, it permits at most one transition step before two consecutive readings at least 2 mm below the stable median. This abrupt drop stops the action for direct EEF correction without another WALL proposal. Earlier baselines expire. The original drive-delay filter still applies when the command changes. For handoff, keep the receiving arm commanded closed through release. Only three consecutive acknowledged close commands with stable opening qualify. Reopening clears that arm’s samples. No absolute measured opening limit applies. No simulator contact sensors are installed. The signal reflects a rate-limited control and may not follow the physical jaw gap. Use RGB to confirm retention.
- A pixel or region lookup, including a held point in an alignment review or a selected local patch, requests a prediction for that step. DA3 FT7 uses the three synchronized RGB frames and both wrist poses. The controller caches predictions for up to eight steps of one episode. It backprojects selected points or patches, never a full XYZ archive at capture. Ordinary observations, fingertip overlays and reading an old RGB frame do not start inference. Each cache miss appears in `controller/grounding.jsonl`. Missing inference or calibration does not authorize simulator depth.

## Start the FT7 worker

Follow the [environment guide](reproduction.md). Install PRIORA and the dependencies of the [BennuFork depth estimator](https://github.com/Embodion/BennuFork/tree/3b8125ea7c4e8ec33d490043f9630993d08a7e1e/policy/BennuFork/vendor/rd_depth) in a CUDA environment. Place `rd_depth/` and `third_party/depth_anything_3/` under `FT7_ROOT`. Put [the checkpoint and configuration](https://modelscope.cn/models/zzyroboscience/bennufork-rd-depth-ft7) at `weights/ft7_full.pt` and `weights/anyview_config.json` under that same root.

From the PRIORA repository root, run the following commands in the worker environment. Multiple controllers on the same host can share this worker. If you override `PRIORA_FT7_SOCKET`, use the same private socket path for the worker and each controller.

```bash
export FT7_ROOT="$HOME/.local/share/priora/da3-ft7"
export PYTHONPATH="$FT7_ROOT/dep:$FT7_ROOT:$FT7_ROOT/third_party"
export RD_DEPTH_WEIGHTS="$FT7_ROOT/weights/ft7_full.pt"
python -m priora.robodojo.ft7_server
```

Leave the worker running while you [launch an episode](reproduction.md#run-a-task). It verifies SHA-256 digests for the checkpoint and configuration during model loading. A failed lookup reports that no point could be estimated. See [third-party notices](../THIRD_PARTY_NOTICES.md) for model licensing.

## Evaluation status

This is a local candidate. The maintainers have not certified it for leaderboard submission. Before freezing a submission, disclose prior development history, the WALL and FT7 checkpoints and training provenance, and confirm eligibility with the organizers. The FT7 model card describes training on RoboDojo layouts. The protocol limits optimization from layout feedback. Maintain fresh episode state, use the same fixed components across tasks, preserve complete logs, and follow the official evaluation interface and verification procedure.
