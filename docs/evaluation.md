# Running the RGB controller and reading historical results

The bundled manifest allows layout-matched runs. The [configuration comparison](../website/data/priora-runs.csv) reports the RGB controller on 34 tasks excluding Open. The 210-episode manifest, recordings and historical results below refer to the full RGB-D controller on `main`. The two evaluations used different layouts.

The [December panel](../priora/benchmarks/dec210.json) is the default for `./priora-rgb cases`, `./priora-rgb check` and `./priora-rgb run`. The manifest pins the final layout IDs and seeds against RoboDojo `a2bf7a7`. Five layouts per task yield 210 independent episode entries across 42 tasks and 54 task variants. Variants have unequal numbers of recordings. Each source rollout appears once.

[Per-episode CSV](../website/data/episodes.csv) · [Per-task CSV](../website/data/tasks.csv) · [Per-variant CSV](../website/data/variants.csv) · [Summary](../website/data/summary.json)

## Interpreting the historical RGB-D comparison

This is a project evaluation. Compared methods use their own layout panels, tools and scoring policies. The table reports their published figures as collected on 25 November 2026. The five-dimension mean averages the five capability rates equally. Each task contributes five episodes. A score of 100 denotes full credit.

We retained the designated attempt for each layout. There are 193 first attempts, 13 second attempts, three third attempts and one fourth attempt. The selection includes the successful repeat of the random sweep-blocks case in group 2, layout 15. An invalid demonstration in imitation sorting and repeated invalid resets in egg placement led to replacement layouts in the same groups. The CSV identifies the attempt number. The results describe this final selection rather than a first-attempt success rate.

The recordings span two simulator revisions. Of the selected recordings, 22 used `f57e163` and 188 used `a2bf7a7`. The CSV preserves the actual layout file digests. Re-running the current manifest uses the updated assets for all layouts. The older layout files have different digests. The reference policy used a 0.16 rad joint-step limit and joint smoothing on direct WALL moves. The current code uses 0.20 rad and smooths only edits and GPT corrections. The demonstration-arm instruction was clarified in the older setup. The RGB controller receives scoring criteria from the official detailed instruction at reset.

## Scoring changes

The original outcomes of the selected runs were 175 successes with a mean score of 87.38. Seven entries use an updated judgment. Six changed from failure to success, giving 181 successes and a mean score of 89.95. Videos preserve the recorded controls through the last actual frame. The CSV retains both judgments and the step used for rescoring.

- **Hang mugs** used the updated scorer on the recorded simulation.
- **Deposit coin** used a separate replay on another simulator host. The replay succeeded at step 203 and diverged from the recorded trajectory. The original 300-step recording received 20 points. The displayed success refers to the replay.
- **Play xylophone** used a modified downward-speed threshold of 0.20 m/s. Four of the five re-evaluations changed the outcome. This adjustment applies to the published results only. Running the released agent uses the installed benchmark's own scorer.

## Episode files

The scheduler keeps the requested output name as a relative link to a new
`.episodes/attempt_<uuid>` directory. For a queue using `work/<case>/attempt_01`,
the physical directory is under `work/.episodes/`. The simulator and the controller
use this random path throughout the episode. To archive a batch, copy the entire
work directory including hidden files and preserve relative symlinks. For a single
episode, copy the resolved directory.

Codex mounts only the current controller directory and can write only in its
agent workspace within that directory. The host resolves `controller/run.json`
and `controller/result.json` into the sibling `scheduler/` directory. These links
are inaccessible in the model workspace. The final tool reply contains the
outcome and execution counters. The scheduler retains the case ID, seeds and
layout digest for comparison with the native record.

| File under the output directory | Contents |
| --- | --- |
| `layout.json` | Selected case identity and frozen fixture |
| `controller/codex_workspace/PROMPT.md` | Teacher startup instructions for this run |
| `controller/history.json` | Decisions with acknowledged execution intervals |
| `controller/codex_workspace/episode_history_2hz/` | Main-camera history for this episode |
| `controller/debug_video/` | Replay artifacts |
| `controller/result.json` | Terminal controller outcome |
| `controller/wall_instructions.jsonl` | Short instruction or subtask sent to WALL and the policy response ID |
| `controller/grounding.jsonl` | FT7 queries on cache misses, when used |
| `sim/evaluation_outcome.json` | Native termination, validity, success and score |

To compare controllers on the same layout, match the panel digest and case identity. The layout group (`eval_seed`) selects a group of published layouts. The reset seed selects an entry within that group. After these match, use the native evaluation record to determine whether the episode finished, whether it counts toward success rate, and what score the evaluator returned.

The [tower example](../examples/build_tower/README.md) shows the opening action chunk. The [case verifier](../priora/robodojo/evaluation.py) implements the layout and source checks.
