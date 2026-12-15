# Evaluation protocol and results

## Paper data

[PRIORA on arXiv](https://arxiv.org/abs/2612.22936v1) reports local RoboDojo results with GPT-6.3 Astra and WALL-OSS 1.0 Lite. Full uses simulator RGB-D and fingertip contact forces. RGB uses three RGB views, robot state and on-demand FT7 depth estimates. The [RGB setup guide](https://github.com/EchO-NN/PRIORA/blob/codex/robodojo-compliant/docs/robodojo-rgb.md) describes the FT7 checkpoint and training provenance. The local results do not establish Agent Track eligibility.

| Paper | Data | Coverage |
| --- | --- | --- |
| [Table 3](../website/data/comparison.csv) | Success rates in percent | 21 systems, including both PRIORA configurations |
| [Table 4](../website/data/usage.csv) | Mean GPT usage, estimated USD and adjusted control time | 170 episodes per configuration |
| [Table 5](../website/data/priora-runs.csv) | Success counts and RGB control allocation | 42 Full and 34 RGB tasks, 15 episodes per task |
| [Table 6](../website/data/rgb-seed2.csv) | Success rates and partial-credit scores | 510 main episodes and 603 total completed episodes |
| [Table 7](../website/data/subsets.csv) | Independent reports on task subsets | Excluded from Table 3 |
| [Table 8](../website/data/tokens.csv) | Mean token counts and estimated costs | Same samples as Table 4 |

### How to read the results

Table 3 averages task success rates within each dimension, then weights dimensions equally. Non-Open covers Generalization, Precision, Long-Horizon and Memory. All adds Open. Pooling the successes directly gives a different rate because dimensions contain different numbers of tasks. Full achieves 458/510 on the shared tasks and 541/630 overall. RGB achieves 437/510 on the shared tasks. A blank numeric field means the result is unavailable.

The comparison follows the 14 December 2026 leaderboard and published reports in Appendix C.4. A p marks an independent report. RSI records automated improvement across episodes, including development. In the rule column, ✓ marks a difference identified by RoboDojo and ✓† one identified by the authors. A blank flag does not certify eligibility. Open values from other runs are excluded.

### RGB at evaluation seed 2

RoboDojo revision `a2bf7a7` supplies a reset seed for each layout. Standard and randomized layouts are pooled within each task. Eleven main episodes use a later attempt, nine of which succeeded. One invalid imitation layout was replaced within the task. Identical files with distinct layout identifiers and reset seeds count separately in block covering and tic-tac-toe. Independent xylophone retests are excluded.

| Coverage | Successes | Pooled success | Four-dimension success | Mean score out of 100 |
| --- | ---: | ---: | ---: | ---: |
| Main | 437/510 | 85.69% | 85.42% | 88.09 |
| All completed by 14 December 2026 | 513/603 | 85.07% | 84.81% | 87.47 |

The additional 93 episodes span 33 tasks. The 510 main episodes contain 302,295 control steps. Direct end-effector control includes active observation. In 332 of 437 successes the agent used both unmodified WALL prefixes and direct control.

### Usage samples

Tables 4 and 8 cover five episodes per shared task, with different layouts across configurations. Each episode contributes one retained attempt. Duplicate reports and retries with no metered inference are excluded. Metered calls after recovery count toward usage. Cached tokens are part of input and reasoning tokens are part of output.

GPT inference costs use $8.00 per million uncached input tokens, $0.40 per million cached input tokens and $40.00 per million output tokens. These estimates exclude local compute, cache-write charges and long-context surcharges. Control time retains normal latency and subtracts quota checks and estimated excess network delay. The [five-layout data](../website/data/development-runs.csv) retain the raw runtimes and partial-credit scores used in the project page plots.

## Development archive

The following manifest, recordings and scoring notes describe the 210 development rollouts analyzed in Appendix C.3. They contain 6,044 segments and 125,608 steps. They contribute no additional outcomes to Table 3.

The [December panel](../priora/benchmarks/dec210.json) is the default for `./priora-rgb cases`, `./priora-rgb check` and `./priora-rgb run`. The manifest pins the final layout IDs and seeds against RoboDojo `a2bf7a7`. Five layouts per task yield 210 independent episode entries across 42 tasks and 54 task variants. Variants have unequal numbers of recordings. Each source rollout appears once.

[Per-episode CSV](../website/data/episodes.csv) · [Per-task CSV](../website/data/tasks.csv) · [Per-variant CSV](../website/data/variants.csv) · [Summary](../website/data/summary.json)

### Layout selection

We retained the designated attempt for each layout. There are 193 first attempts, 13 second attempts, three third attempts and one fourth attempt. The selection includes the successful repeat of the random sweep-blocks case in group 2, layout 15. An invalid demonstration in imitation sorting and repeated invalid resets in egg placement led to replacement layouts in the same groups. The CSV identifies the attempt number. The results describe this final selection rather than a first-attempt success rate.

The recordings span two simulator revisions. Of the selected recordings, 22 used `f57e163` and 188 used `a2bf7a7`. The CSV preserves the actual layout file digests. Re-running the current manifest uses the updated assets for all layouts. The older layout files have different digests. The reference policy used a 0.16 rad joint-step limit and joint smoothing on direct WALL moves. The current code uses 0.20 rad and smooths only edits and GPT corrections. The demonstration-arm instruction was clarified in the older setup. The RGB controller receives scoring criteria from the official detailed instruction at reset.

### Archive scoring changes

The original outcomes of the selected runs were 175 successes with a mean score of 87.38. Seven entries use an updated judgment. Six changed from failure to success, giving 181 successes and a mean score of 89.95. Videos preserve the recorded controls through the last actual frame. The CSV retains both judgments and the step used for rescoring.

- **Hang mugs** used the updated scorer on the recorded simulation.
- **Deposit coin** used a separate replay on another simulator host. The replay succeeded at step 203 and diverged from the recorded trajectory. The original 300-step recording received 20 points. The displayed success refers to the replay.
- **Play xylophone** used a modified downward-speed threshold of 0.20 m/s. Four of the five re-evaluations changed the outcome. This adjustment applies only to the archive labels. Running the released agent uses the installed benchmark's own scorer.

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
