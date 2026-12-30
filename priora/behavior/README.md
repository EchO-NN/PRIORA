# BEHAVIOR-1K 2026

[PRIORA](../../README.md) · [R1Pro](r1.py) · [Controller](policy.py) · [Tests](../../tests/behavior/) · [Upstream installation](https://github.com/StanfordVL/BEHAVIOR-1K/tree/v3.9.4) · [Evaluation protocol](https://behavior.stanford.edu/challenge/evaluation.html)

This is a local evaluator for the R1Pro. GPT controls the mobile base, trunk, arms and grippers directly. It can inspect candidate motions, query estimated geometry and calculate paths in an isolated Python process. No VLA checkpoint is required.

## Prepare one episode

Install the controller in a Linux environment separate from the simulator. Run these commands in the PRIORA checkout.

```bash
python -m pip install -e '.[behavior]'
priora behavior --help
```

Install BEHAVIOR-1K v3.9.4, OmniGibson and the official 2026 challenge assets following the upstream instructions. Complete the simulator's first-run setup and license prompts in its environment. The reference simulator used Python 3.11 and Isaac Sim 5.1. The controller reads the task metadata, public language descriptions, BDDL goals and R1Pro robot assets locally. Set the three paths for your installation.

```bash
export B1K_SOURCE=/path/to/BEHAVIOR-1K
export B1K_ASSETS=/path/to/omnigibson-data
export B1K_PYTHON=/path/to/simulator-env/bin/python
priora behavior prepare --source "$B1K_SOURCE" --assets "$B1K_ASSETS" \
  --task turning_on_radio --count 1 --root runs/radio
```

Preparation runs offline. It creates a new directory with the task manifest, local path configuration, R1Pro URDF and geometry cache. Existing directories are protected. A new experiment needs a new root.

## Run and watch

Sign in with Codex CLI on the controller machine. Each episode uses a fresh conversation. A live run sends the task instruction, BDDL goal, onboard RGB, robot state and tool responses to the selected model. The default is GPT-6.3 Astra with xhigh effort and Standard service. Set `PRIORA_MODEL` and `PRIORA_EFFORT` before starting to change the model or effort. Only use `--fast` to request priority service when desired.

The Python path calculator requires Linux x86-64, Bubblewrap, user namespaces and libseccomp. Set `RUA_PYTHON=0` to omit it. Set `RUA_JEV=0` to disable external checkpoints. With the calculator enabled and a configured `RUA_JEV_KEY_FILE`, optional Jev checks send one RGB view and physical criteria to TypeSafe and may incur charges. Keep credentials outside the repository.

```bash
priora behavior run --root runs/radio --sim-python "$B1K_PYTHON" --limit 1
```

In another terminal, start the [local dashboard](http://127.0.0.1:18826/). Select a task to see the three camera views, action timeline, recorded observations and playback controls. FFmpeg and ffprobe are required for continuous video. During recording the player can fall back to sampled frames until a compatible video header is available.

```bash
priora behavior board --root runs/radio --port 18826
```

## Evaluate a batch

Omitting `--task` selects the 100 tasks. Instances are scheduled in rounds, one per task before moving to the next instance. Each worker claims at most one episode at a time.

| Selection | Public instance indices | Instance IDs | Planned episodes |
| --- | --- | --- | ---: |
| Default local subset | 0–4 | 301–305 | 500 |
| Remaining five | 5–9 | 306–310 | 500 |
| Full public reporting split | 0–9 | 301–310 | 1,000 |
| Development split | 10–19 | 311–320 | 1,000 |

```bash
priora behavior prepare --source "$B1K_SOURCE" --assets "$B1K_ASSETS" \
  --first 0 --count 5 --root runs/b500
priora behavior run --root runs/b500 --lane local --gpu 0 \
  --port 18783 --sim-python "$B1K_PYTHON"
```

Use `--count 10` with a fresh root for the full public split. Each episode uses the evaluator's default seed, native success checks, step limits and original Q score. A local subset is an experiment. The public submission protocol requires one rollout per specified instance and disallows selecting the best outcome from multiple attempts. Check the current upstream requirements before reporting results.

### Multiple lanes

Use the same root with a unique lane name and port per worker. Start with one simulator per host and check available system RAM as well as VRAM before adding more. Loading a large scene can briefly require more RAM than continued execution. Host-specific scheduling, mounts and process management are left to the operator.

The controller can launch the evaluator over SSH with a loopback reverse forward. Configure a host alias, host key and key-based login first. These paths are absolute paths on the simulator host. The controller's Codex credentials stay local. The remote simulator must have completed setup, including the required simulator environment variables in its launch environment.

```bash
priora behavior run --root runs/b500 --lane gpu1 --gpu 1 --port 18784 \
  --ssh simulator-host --sim-source /srv/BEHAVIOR-1K --sim-assets /srv/og-data \
  --sim-python /srv/og-env/bin/python --remote-output /srv/episodes
```

The remote lane retrieves the native JSON. Full MP4s stay on that host. For continuous playback mount or copy the remote attempt's `videos/` directory at `<root>/<uid>/<attempt>/eval/videos/`. Camera snapshots and history remain available locally. To bring your own evaluator, run `priora behavior listen --root runs/radio --uid 000-0 --folder runs/probe --port 18785` with a new folder. This standalone listener accepts one episode and does not update queue state.

### On-demand geometry

[Depth Pro 2-H setup](../../docs/architecture.md#optional-monocular-depth) is shared with RoboColiseum II. Set `RUA_DEPTH_ROOT` and `RUA_DEPTH_PYTHON` in the controller environment. For multiple lanes, an optional local depth server can share one model. Run it in a separate terminal and export the same socket path in every controller terminal.

```bash
export RUA_DEPTH_SOCKET="$XDG_RUNTIME_DIR/priora-b1k.sock"
priora behavior depth "$RUA_DEPTH_SOCKET"
```

The policy uses RGB, measured camera poses and 61 proprioceptive values. The adapter discards simulator depth before creating model inputs. On demand it estimates depth from RGB and compares the prediction against rendered robot surfaces. Insufficient anchors or a missing model give unavailable coordinates. Triangulation can instead use matched pixels from simultaneous views.

## Motion and timing

- At 30 Hz the evaluator receives 23 values per step. The first three control base motion, followed by four trunk joints and seven joints plus one gripper command per arm.
- `preview_base` projects a requested translation and yaw on the head or wrist RGB and shows a top-down footprint. It uses current calibration and assumes level ground. The footprint excludes arms and carried objects. It cannot establish collision clearance.
- `drive_base` and `move_together` share a half-cosine acceleration and braking profile. The velocity commands begin and end at zero, with up to 18 ticks per ramp, 0.75 m/s planar speed and 1 rad/s yaw speed. Short requests stretch the entire joint schedule. Requests needing more than 256 ticks in one dispatch are rejected for splitting. This command limit resets on each dispatch.
- EEF paths use the measured tool frame. The arm solver checks joint range, continuity and final pose error. Move the trunk separately for Cartesian control. Joint mode allows simultaneous trunk and arm changes.
- A single plan can span several WebSocket replies. The policy splits at 1 Hz boundaries for head RGB history while keeping the original trajectory and speed profile. A packet boundary does not call GPT again. The evaluator ends the episode. There is no extra finish hold.

## Records and recovery

Use `touch runs/b500/STOP` to drain all lanes or `touch runs/b500/pause-local` to drain only the lane named `local`. Remove the relevant marker and restart the worker command to resume. File locks prevent duplicate claims. Two consecutive interruptions stop a lane for review.

| File under the batch root | Meaning |
| --- | --- |
| `manifest.json` | Task name, public index, instance and prompt |
| `<uid>/status.json` | Current attempt and scheduling state |
| `<uid>/result.json` | Validated native result, including scored failures |
| `<uid>/<attempt>/` | Unique attempt with action arrays, events, usage, RPC, logs and any native receipt |
| `<uid>/adjudication.json` | Separate local review of an unscored fall, excluded from native Q |

A timeout or missing result is flagged for review. After checking the cause and confirming that the previous simulator is stopped, use `priora behavior retry --root runs/b500 ATTEMPT_ID` for a local retry and resume the worker. Completed results are protected. After a confirmed unrecovered fall without a native score, `priora behavior record-fall --root runs/b500 ATTEMPT_ID` records a local failure. If the policy stops between actions, the simulator logs the upstream task metric before teardown. The review command checks the attempt, task, instance and last step before including that value in the local Q mean. The dashboard labels these scores separately. If the process died without a readable terminal state, Q remains missing. The agent never sees this metric, and the review does not create or overwrite native results.

Keep run directories private. They contain model conversations, task frames, file paths and usage records. To check the protocol without an account or simulator, install the test extra and run `python -m pytest -q tests/behavior`.
