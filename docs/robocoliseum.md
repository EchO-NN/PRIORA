# Direct control on RoboColiseum II

`priora-rc` runs one local simulator client and one policy endpoint on loopback. GPT writes the motion. There is no VLA client, checkpoint or proposal service in this path. To reproduce the paper's WALL-assisted RoboDojo setup, use the [RoboDojo guide](reproduction.md).

## Install the controller

From the repository root, in a dedicated Linux Python environment, run

```bash
python -m pip install -e '.[robocoliseum]'
priora-rc list
priora-rc --help
```

The [task catalog](../priora/robocoliseum/routes.json) covers 50 Season II tasks across four backends. Listing tasks reads the bundled catalog and does not check the installation of the simulator or its assets. The [public results](../website/robocoliseum/results.csv) are a development snapshot. Live control never reads those results.

## Prepare the simulator

The isolated Python calculator uses Linux x86-64, Bubblewrap (`/usr/bin/bwrap`), user namespaces and `libseccomp.so.2`. The libuipc adapter also needs GNU `patch`. On Debian or Ubuntu, the packages are `bubblewrap libseccomp2 patch`. A calculator failure returns a tool error without running code on the host.

Use a separate [Genie Sim v3.6.0](https://github.com/AgibotTech/genie_sim/releases/tag/v3.6.0) environment. The reference setup used Python 3.12, Isaac Sim 6.2, ROS 2 Jazzy and FFmpeg. The source revision was `acf303de129d093fe2fce21a4e533b513939009e`, with robot submodule `fb6de335f6a293605204a17608cf0b22b1fef6de` and assets `dfa5864361ec79188cfcc5795a8ea60f02f7b508`. Install the appropriate runtime and assets for the backend you choose. The simulator must be able to run the requested task headlessly on its own.

Keep the controller environment active. Set absolute paths to the simulator, its interpreter and assets. A wrapper that sets up the simulator environment and forwards all arguments can also serve as the executable. Set `RUA_ROOT` to a writable workspace.

```bash
export RUA_ROOT="$PWD"
export RUA_GENIE_ROOT=/path/to/genie_sim
export GENIESIM_ASSETS_SRC=/path/to/GenieSimAssets
export RUA_SIM_PYTHON=/path/to/geniesim-env/bin/python
export RUA_GENIESIM=/path/to/geniesim-env/bin/geniesim
export RUA_REF="$RUA_ROOT/ref"
"$RUA_SIM_PYTHON" priora/robocoliseum/export_meshes.py
```

Run the exporter once per robot asset revision. It reads robot descriptions and robot USD meshes and caches URDFs, joint metadata and link-frame meshes in `$RUA_REF/geometry`. The six-axis arm solvers, Wuji hand previews and robot-based depth calibration use these files. Robot assets stay local.

## Select a run

```bash
TASK=g2crsb90d_wbc_open_the_door

# Check the simulator connection with two small motions. No model request.
priora-rc "$TASK" --policy probe --chunks 2 --capture

# Exercise one synchronized chassis and arm command on a mobile robot.
priora-rc "$TASK" --policy combined-probe --chunks 1

# Run the selected instance with direct control.
codex login
priora-rc "$TASK" --policy gpt --instance 0 --capture
```

The default policy is `probe`. Both probe modes issue simulator commands. Only `--policy gpt` starts the Codex app server and sends observations to the selected model service. It requires Codex CLI with app-server dynamic tools and file-based account login. The defaults are `PRIORA_MODEL=gpt-6.3-astra` and `PRIORA_EFFORT=xhigh`. Each episode has a separate ephemeral conversation. Shell, search and cross-episode memories are disabled.

To request Fast mode for a local run, use `PRIORA_RC_FAST=1 priora-rc "$TASK" --policy gpt --instance 0 --capture`. This sets the priority service tier in the episode's temporary Codex configuration. It leaves your account configuration and reasoning effort unchanged. Omit the variable or set it to `0` for the default tier.

| Backend | Tasks | Selection |
| --- | ---: | --- |
| Isaac | 45 | `--instance 0` through `--instance 9` select one public instance. |
| libuipc | 3 | `--instances 5` selects the first five entries. Add `--public-tail` for entries 5–9. |
| Newton | 1 | Same public sequence options as libuipc. |
| MuJoCo | 1 | `--rubik-seed N` selects a nonnegative seed. |

For a single libuipc layout in the second sequence, use `--public-slot N` with N from 5 through 9. Omit `--public-tail` and leave `--instances` at 1.

The optional [second-sequence launcher](../priora/robocoliseum/native_tail.py) selects the public subset before simulation. It checks the ten-entry plan and runs the native evaluator. Libuipc renumbers selected instances locally. Preserve the original sequence when comparing batches.

The GPT run accepts the requested plan's instructions and defaults to a guard of 100,000 motion chunks per instruction. The simulator's native limits still apply. Set `--chunks N` for a shorter check. A guard-triggered stop marks the run as verification only. The controller sends one final hold. The native evaluator determines the outcome.

| Backend | GPT finish behavior |
| --- | --- |
| Isaac | One packet carries 1,000 hold rows and the stop flag. The base stops, the final joint targets and gripper commands remain fixed, and native termination can end the hold early. |
| libuipc | A temporary [runner patch](../priora/robocoliseum/libuipc_finish.patch) finishes after the simulator acknowledges one 90-row static hold and captures the last frame. This local termination protocol differs from stock Genie Sim. The installed sources and scoring functions stay unchanged. |
| Newton | The controller sends a 90-row hold followed by a stop acknowledgment with no extra motion. |
| MuJoCo | One 90-row hold includes the stop flag. |

A hold accepted as an action counts as a dispatch. An acknowledgment without motion does not. The dispatcher logs `rows` for each submitted block. A native stage can time out before the last row runs. Use the native receipt to check stage budgets and scores.

## What the model sees and controls

The first decision includes the public instruction and its `segments` when available. The stages take precedence on conflicts. The controller records this text in `agent_*/task.txt`. Sampling history does not split action buffers. On MuJoCo the [recorder hook](../priora/robocoliseum/record_history.py) supplies the interim head frames at the next decision.

`max_steps` limits the sum of waypoint steps in a single motion dispatch. Each new dispatch gets the full allowance again, up to 256 steps or the simulator's smaller limit. The episode can span many dispatches. MuJoCo tracks cumulative dispatched steps separately and uses the simulation clock for history timestamps.

- **Observation.** Current RGB cameras, robot state, the task instruction and new 1 Hz head-camera samples. The Isaac client couples camera calibration to depth transport. A [relay](../priora/robocoliseum/rgb_relay.py) discards depth before capture and policy processing. The [session](../priora/robocoliseum/session.py) rejects unexpected simulator depth.
- **Motion.** `write_upper` accepts joint or end-effector waypoints. `drive_base` holds the upper body while moving the chassis. `move_together` synchronizes both on one timeline. Positions are in metres in the moving base frame, with x forward, y left and z up. Roll, pitch and yaw use degrees. The controller checks Cartesian plans with the robot's inverse kinematics before sending joint commands.
- **Preview.** When supported, `preview_upper` projects the planned path onto a current calibrated view. The combined preview estimates base motion. `preview_hand` renders a Wuji finger pose in isolation. The Wuji end-effector reference is the palm. Neither preview measures contact.
- **Geometry.** With calibrated views, `spatial_query` can triangulate matching features from the current synchronized images. This requires no arm movement and no learned depth. The tool returns each solvable point with its ray angle, ray gap, maximum reprojection residual and sensitivity to a single pixel. The agent decides whether the estimate is adequate. Missing calibration, unsynchronized frames or no finite forward solution can leave a point unresolved. Tool availability depends on the current robot and backend.

### Programmed motion and physical checks

GPT can submit short waypoints when the next contact needs inspection. For predictable movement it can choose one of three planning methods.

| Method | Behavior |
| --- | --- |
| `loop` | Repeat a waypoint template with an optional spatial offset per cycle. |
| `trace` | Interpolate through ordered positions while preserving the requested endpoints. The controller stops blending at reversals and changes of grip. |
| `python` | Calculate points or inspect geometry using current RGB, state and spatial query results. The isolated process returns a plan ID valid only for this observation. It cannot dispatch motion. |

The controller requires `goal_confirmed=true` before executing a program or plan ID. It fills in missing Cartesian durations, checks the expanded path against the motion budget and runs the same inverse kinematics checks as direct control. Joint waypoints need explicit durations. Set `RUA_PYTHON=0` to use direct waypoints with explicit durations only. This also disables Jev checkpoints.

**Optional Jev integration.** To enable checks, point `RUA_JEV_KEY_FILE` at a private file containing your TypeSafe key, or use `~/.config/priora/jev_physical.key`. Keep the key outside the repository. Set `RUA_JEV=0` to disable the integration even if a key is present. When GPT requests a check, the controller sends one selected current RGB image and the stated physical criteria to TypeSafe's `jev-1.16.0` endpoint. Requests may incur charges.

Each `jev_checks` entry names a camera, a question, pass and fail criteria and a one-based waypoint index after expansion. Only a pass leading by at least ten percentage points allows continuation. The controller checks the suffix again from the new state. A negative or uncertain judgment, request failure or rejected suffix returns control to GPT. Resuming after an intermediate check costs an additional dispatch. The executed prefix is never automatically repeated.

### Optional monocular depth

For pixel queries, install the Depth Pro 2 implementation, PyTorch with CUDA, OpenCV and safetensors in a separate inference environment. Its interpreter must import `depth_pro_2.model`. Set `RUA_DEPTH_PYTHON` to that interpreter and `RUA_DEPTH_ROOT` to the directory containing `DepthPro2-H/config.json` and `DepthPro2-H/model.safetensors`. The worker uses the first visible CUDA device and loads weights on the first depth request.

The [estimator](../priora/robocoliseum/estimate.py) compares predictions with rendered robot surfaces and caches them for the current observation. Depth estimates have uncertainty. If the model or sufficient robot anchors are unavailable, queries return an unavailable status. There is no fallback to simulator depth.

## Inspect a run

The default output is `$RUA_ROOT/runs/<run-id>/`. Override the parent with `--output-root`. Use `--capture` to retain the policy observations.

| Path | Contents |
| --- | --- |
| `config.json` and `events.jsonl` | Selected route, control options, observations, tool decisions and sent commands |
| `summary.json` | Simulator exit, budget stops and checkpoint coverage. `all_committed` measures completeness, not success. |
| `native/` and `receipt.json` | Native recordings and evaluation files, with a local copy of committed results |
| `agent_*/usage.json` | Latest token totals reported by the model service when available |
| `simulator.log` | Simulator output for startup and runtime diagnostics |

Generate an offline HTML review of the observations and commands for a captured run.

```bash
python -m priora.robocoliseum.review /path/to/captured-run
```

Open `review.html` in that directory. For continuous playback use the native recording. Keep raw observations, RPC logs, credentials and generated assets outside version control.

## Offline tests

```bash
python -m pip install -e '.[robocoliseum,test]'
python -m pytest -q tests/robocoliseum
```

These checks include a loopback WebSocket client, RGB filtering, history timing, native receipts, passive multi-view geometry, isolated calculation, simulated physical checks and finish behavior. They require no model requests or simulator assets.
