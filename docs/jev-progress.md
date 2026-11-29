# Jev supervision at 4 Hz

This branch publishes the controller used for the official TypeSafe Jev experiment, version `chunk16_progress_4hz_v2`. WALL proposes 32 dual-arm control steps. Jev screens the next executable prefix (normally 16 steps). GPT plans the observable milestones for each subtask and reviews proposals referred by Jev. The benchmark table on the main branch reports the earlier WALL + GPT experiments.

## Run an episode

Check out the `jev-progress` branch. Follow the [installation and WALL server instructions](reproduction.md) from this checkout. Sign in to Codex CLI and store your official TypeSafe key in a private file readable by the controller. The default path is `~/.config/priora/jev.key`; set `PRIORA_JEV_KEY_FILE` to use another path. The default teacher is GPT-6.2-Astra xhigh. The account quota check uses a 15% reserve by default in progress mode. The reviewer posts images to the official TypeSafe System One endpoint using `jev-1.14.0`. Its connection is direct by default. To use an HTTPS proxy for Jev, set `PRIORA_JEV_HTTPS_PROXY`.

With the WALL service running, start a fresh episode from the controller environment:

```bash
CASE=build_tower__standard__g0__l28
priora run --reviewer jev-progress --case "$CASE" \
  --robodojo "$ROBODOJO_ROOT" --sim-python "$SIM_PYTHON" \
  --output "runs/jev-progress/$CASE" --policy-port 19660 --sim-port 19113
```

Multiple episodes can use the same WALL service. Give each simulator its own port and fresh output directory. Each episode starts its own GPT conversation. The command above runs one episode.

## What each model sees

At episode start GPT receives the task, official task card and initial main-camera image. It plans a list of observable milestones. Each names an object, an interaction and its visible completion cue. For example, approaching a block, closing the gripper and lifting can belong to one milestone whose completion cue is the block visibly lifting with the hand. WALL receives the full current subtask. Jev receives the active milestone.

For every qualifying WALL proposal the controller sends two independent requests in parallel:

| Question group | Current evidence | Question |
| --- | --- | --- |
| Candidate | Main camera and eligible wrist views with projected fingertip paths, plus the gripper commands and expected direction of motion | Is the candidate aimed at the intended object or destination? Is the operation compatible? Does visible evidence contradict a necessary precondition? |
| Actual execution | Clean current images from the same selected views | Does the observed sequence show an unresolved execution failure? Has this milestone visibly completed? |

Both requests include the main-camera history from the beginning of the active milestone, sampled at 4 Hz in **simulation time**. Wrist views are selected per candidate. At a milestone boundary the current main-camera observation becomes the new starting frame. A change to later plan items preserves the current window when the goal, active index and active item still match.

## What moves the robot

1. Each question has its own decision. A conflict, failure or completion must rank first and lead the runner-up by at least **10 percentage points** to trigger action. Without a triggering event, the controller executes the WALL prefix.
2. On observed completion without an execution failure, Python advances to the next milestone and checks the **same unexecuted proposal** again. The last milestone goes to GPT for review. RoboDojo supplies the terminal episode outcome.
3. For a referred candidate GPT can release WALL, edit its proposal, supply new EEF waypoints, or update the subtask or plan. After a physical correction, GPT reviews the next proposal and keeps that role until it approves an unmodified WALL action. A simple approval returns the following candidate to Jev.
4. If a Jev response is unavailable, the pending candidate waits. The controller saves each successful channel reply so a retry can reuse it.

## Inspect a run

Inside the episode's `controller/` directory:

| File | What it contains |
| --- | --- |
| `reviewer.json` | Reviewer version, Jev endpoint and model, GPT identity and routing |
| `jev/plan_001.json`, `jev/current_stage.json` | Original plan and current milestone |
| `jev/progress_history/*/index.json` | The actual sampled image paths and their timestamps |
| `jev/decisions.jsonl` | Releases, advances, referrals and the action GPT actually executed |
| `jev/<request_id>/r*_p*/` | Per-channel inputs, image references and hashes, returned probabilities, timing and usage when available |
| `result.json` | Native terminal outcome for the layout |

The [progress planner and prompts](../priora/robodojo/wall_oss/jev_progress.py), [request builder and scoring](../priora/robodojo/wall_oss/jev_gate.py), and [execution handoff](../priora/robodojo/wall_oss/jev_controller.py) contain the corresponding implementation.

## The 38-layout official Jev run

This second progress panel drew one additional layout per task from historical successes. This selection supports repeatable controller comparisons on those tasks. The sampling seed was `20261128215627`. To run a listed layout, pass its case ID with `--case` and its manifest with `--panel priora/benchmarks/<manifest>`.

| Layout | Manifest |
| --- | --- |
| `align_blocks__standard__g1__l47` | [paired252.json](../priora/benchmarks/paired252.json) |
| `arrange_largest_number__random__g2__l9` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `build_tower__standard__g0__l28` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `classify_objects__standard__g2__l19` | [paired252.json](../priora/benchmarks/paired252.json) |
| `classify_objects_by_language__standard__g1__l48` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `cover_blocks__standard__g1__l21` | [paired252.json](../priora/benchmarks/paired252.json) |
| `deposit_coin__standard__g1__l36` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `fasten_screws__standard__g1__l47` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `fill_egg_holder__standard__g2__l37` | [paired252.json](../priora/benchmarks/paired252.json) |
| `fill_pen_holder__standard__g1__l53` | [paired252.json](../priora/benchmarks/paired252.json) |
| `fold_clothes__standard__g0__l0` | [paired252.json](../priora/benchmarks/paired252.json) |
| `general_pickup__standard__g1__l53` | [paired252.json](../priora/benchmarks/paired252.json) |
| `hang_mugs__standard__g1__l22` | [paired252.json](../priora/benchmarks/paired252.json) |
| `imitate_sorting_sequence__standard__g0__l3` | [paired252.json](../priora/benchmarks/paired252.json) |
| `insert_tubes__standard__g2__l28` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `make_kong__standard__g2__l33` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `make_toast__random__g2__l7` | [paired252.json](../priora/benchmarks/paired252.json) |
| `match_and_pick_from_conveyor__standard__g1__l50` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `organize_table__standard__g0__l1` | [paired252.json](../priora/benchmarks/paired252.json) |
| `pack_objects_into_box__random__g2__l25` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `pick_from_conveyor_by_image__standard__g1__l48` | [paired252.json](../priora/benchmarks/paired252.json) |
| `play_Xylophone__standard__g1__l39` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `play_tic_tac_toe__standard__g2__l18` | [paired252.json](../priora/benchmarks/paired252.json) |
| `plug_in_charger__standard__g1__l17` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `pour_balls_into_vase__standard__g2__l45` | [paired252.json](../priora/benchmarks/paired252.json) |
| `pour_liquid_into_cup__standard__g0__l54` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `press_by_number__standard__g0__l57` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `push_T__random__g1__l3` | [paired252.json](../priora/benchmarks/paired252.json) |
| `put_bottles_into_dustbin__standard__g0__l13` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `solve_equation__standard__g1__l10` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `sort_nesting_dolls_by_size__standard__g2__l29` | [paired252.json](../priora/benchmarks/paired252.json) |
| `stack_blocks__standard__g2__l50` | [paired252.json](../priora/benchmarks/paired252.json) |
| `stack_blocks_by_language__standard__g0__l50` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `stack_bowls__random__g2__l24` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `store_laptop_and_headphones__random__g1__l12` | [paired252.json](../priora/benchmarks/paired252.json) |
| `swap_T__standard__g1__l18` | [unseen210.json](../priora/benchmarks/unseen210.json) |
| `swap_blocks__standard__g2__l52` | [paired252.json](../priora/benchmarks/paired252.json) |
| `sweep_blocks__standard__g2__l8` | [paired252.json](../priora/benchmarks/paired252.json) |
