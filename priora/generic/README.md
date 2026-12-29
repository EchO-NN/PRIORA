# PRIORA for a new platform

[PRIORA](../../README.md) · [Adapter API](agent.py) · [Offline example](__main__.py) · [Tests](../../tests/generic/)

The [generic agent](agent.py) is a fourth entry point alongside the three benchmark runners. It proposes sparse waypoints and returns control to the host. The host owns observation timing, execution, feedback and termination. A single arm, a mobile manipulator and a bench with multiple cameras can each expose different channels.

## Try the offline example

```bash
python -m pip install -e '.[generic]'
priora generic
```

The shortcut `priora-generic` runs the same example. The [example](__main__.py) generates two calibrated images of one point and uses a scripted planner. It estimates a point 0.5 m in front of the camera, projects a candidate path, proposes a ten-step motion and receives a synthetic follow-up observation. It runs without model credentials, robot drivers or a simulator. The result checks the interface and geometry only.

## Connect a platform

Implement the host side in a separate package. The following sketch uses host functions that you supply.

```python
from priora.generic import Adapter, Agent, Channel
from priora.generic.codex import CodexPlanner

platform = Adapter(
    instruction=host.frame_and_control_conventions,
    channels={
        "tool": Channel(6, "Absolute XYZ in metres and extrinsic XYZ angles in degrees."),
        "grip": Channel(1, "Opening fraction from zero to one."),
    },
    max_steps=host.max_steps_per_dispatch,
    preflight=host.check_plan,
    tracks=host.predict_tool_paths,
    allow_finish=host.accepts_finish,
)

with Agent(platform, CodexPlanner(host.new_log_directory()), host.task) as agent:
    while not host.done():
        observation = host.observe()
        plan = agent.decide(observation)
        if plan.finish:
            host.request_finish()
            break
        host.review_and_dispatch(plan)
```

Use one agent and one planner per episode. A fresh observation after a rejection can include the reason in `state`. The host must deduplicate retries before calling `decide`. If a connection is retried, never dispatch a previously acknowledged plan twice.

| Component | What the adapter supplies |
| --- | --- |
| `Observation` | An increasing integer sequence, JSON-compatible measured state, a dictionary of current `View` objects and optionally a sequence of earlier `(seconds, View)` pairs. The host chooses the sampling rate. |
| `View` | RGB8 in HWC layout, a capture ID, and optional camera intrinsics, optical-to-reference pose and OpenCV distortion. Keep camera identity in the dictionary key. Use a shared capture ID only for time-aligned views. |
| `Channel` | A vector length and description of units, frame, sign, limits, absolute or relative targets and behavior on omission. The host may expose a base, torso, joints, tools and grippers in the same waypoint. |
| `preflight` | A side-effect-free check of the complete proposed trajectory. Return `True` to accept or raise `ValueError` with a short correction. The generic layer checks shapes, finite targets, observation sequence and total steps per dispatch. The adapter owns interpolation, IK, limits and collision checks. |
| `tracks` | An optional read-only callback returning named paths, each an N by 3 array of XYZ in metres including the measured start. Express all samples in the reference frame at observation time, including base and torso motion. |
| `ReadTool` | Optional read-only functions and their parameter schemas. For example, register a depth estimator, local calculations or a learned proposal. Validate tool arguments in each handler. No VLA, shell access or model weights are required by the generic loop. |
| `Plan` | The observation sequence, a list of waypoints and a finish flag. Each waypoint specifies positive integer `steps` and targets for one or more declared channels. Completion is a request to the host. Only the evaluator determines the score. |

## Geometry and action review

`triangulate` uses current views only. Supply at least two distinct calibrated cameras with the same capture ID. Each label denotes the same physical feature across views. Pixel coordinates refer to original images.

```json
{"observation":0,"matches":[{"view":"front","a":[160,120],"b":[164,120]},{"view":"side","a":[120,120],"b":[124,120]}]}
```

The [geometry module](../core/geometry.py) fits each point independently. Two valid estimates also give `b_minus_a_mm` before rounding. The planner decides how much confidence to place in each estimate. A small residual can still accompany a poorly constrained depth.

| Field | Interpretation |
| --- | --- |
| `xyz_m` | Estimated coordinates in the common reference frame |
| `angle_deg` | Largest acute angle between a pair of sight lines |
| `ray_gap_mm` | Largest separation of the closest points on those lines to the fitted point |
| `max_reprojection_px` | Largest distance between an input pixel and the reprojected estimate |
| `one_pixel_shift_mm` | Largest change in estimated position after moving one input pixel by one along either axis. A null value indicates an invalid or unbounded perturbation. |

`preview` draws the host's predicted path in a current view. The planner can revise its proposal after seeing the image. The checked `submit` result is a plan only. For custom model backends, implement the three methods of `Planner`. The optional [Codex backend](codex.py) reuses the repository's account transport, with one ephemeral conversation and a new local log directory per episode. It requires a signed-in Codex CLI. Treat logs as private because they include inputs and camera images.

## Hardware boundary

This package includes no actuator driver. Begin with recorded observations and a host that only logs proposals. Before enabling execution, the platform integrator is responsible for validating timing, transforms, reachability, collision checks, command freshness and independent stop behavior. The offline example does not qualify hardware for operation.

## Tests

```bash
python -m pytest -q tests/generic tests/robocoliseum/test_passive_alignment.py
```
