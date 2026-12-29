# How PRIORA controls a robot

[Choose an adapter](../README.md#choose-a-platform) · [Shared implementation](../priora/core/) · [Published experiments](results.md)

## One decision at a time

The host supplies a task, measured robot state and RGB views. The planner may inspect geometry, preview a motion or submit waypoints directly. An accepted plan applies to the observation that produced it. The environment owns execution and returns the next measured state. A planner's finish request and the evaluator's success decision are separate events.

The [three benchmark runners](../README.md#choose-a-platform) use the same [controller](../priora/core/controller.py). Their adapters supply the embodiment, action mapping and episode rules. The [generic agent](../priora/generic/README.md) has a smaller planning loop for a host that supplies its own action schema and checks. All four can use the same [Codex backend](../priora/core/codex.py) and [camera geometry](../priora/core/geometry.py).

## Platform boundaries

### RoboDojo

The [X5 adapter](../priora/robodojo/README.md) registers the two arms in one frame using measured tool poses and the X5 URDF. It converts the shared controller's EEF or joint commands to 14-channel joint packets. The native observation supplies the instruction and scoring description. Only `--enable-wall` adds proposal tools to this controller. The simulator ends the episode.

### RoboColiseum II

The [RoboColiseum adapter](../priora/robocoliseum/README.md) maps the [task catalog](../priora/robocoliseum/routes.json) to arm, hand and chassis controls. It handles the simulator connection, native IK when required, history sampling and backend-specific finish behavior. The local runner collects the simulator's result files.

### BEHAVIOR-1K 2026

The [R1Pro adapter](../priora/behavior/README.md) maps three RGB cameras and proprioception to the direct controller. It combines smooth base velocities with trunk, arm and gripper targets in the evaluator's 23-channel action format. A read-only chassis preview and the joint-motion preview use the same base trajectory. The evaluator returns a native success flag and Q score when the episode ends.

### Generic adapter

Define named channels and units, attach the current camera calibration and provide a read-only validation function. The [agent](../priora/generic/agent.py) returns a plan to the host. The host can reject it or execute it and supply a new observation. The [offline example](../priora/generic/__main__.py) uses synthetic cameras and a scripted planner.

## Command compatibility

The four subcommands are also available as `priora-dojo`, `priora-rc`, `priora-behavior` and `priora-generic`. The shorter `priora cases`, `priora check` and `priora run` continue to select RoboDojo.

Python integrations that imported the old shared controller from `priora.robocoliseum.controller` should import `priora.core.controller`. Shared projection, triangulation and preflight code now lives in `priora.core`. The simulator-specific robot profiles remain in `priora.robocoliseum.actions`.

## Motion review

- **Geometry.** The [triangulation solver](../priora/core/geometry.py) estimates 3D points using synchronized views of matched features. The result includes reprojection errors so the planner can assess the match. A camera name identifies a view. A capture ID identifies a moment shared by multiple views.
- **Projection.** The [benchmark tools](../priora/core/vision.py) and [generic adapter](../priora/generic/vision.py) can draw proposed motion on a calibrated image. A preview has no effect on the robot.
- **Execution.** The benchmark [motion programs](../priora/core/motion_program.py) expand repeated or continuous motions into waypoints. [Preflight](../priora/core/preflight.py) converts EEF targets through the selected adapter's IK. The generic host implements its own preflight and dispatch.

### Optional monocular depth

For pixel queries, install the Depth Pro 2 implementation, PyTorch with CUDA, OpenCV and safetensors in a separate inference environment. Its interpreter must import `depth_pro_2.model`. Set `RUA_DEPTH_PYTHON` to that interpreter and `RUA_DEPTH_ROOT` to the directory containing `DepthPro2-H/config.json` and `DepthPro2-H/model.safetensors`. The worker uses the first visible CUDA device and loads weights on the first depth request.

The [estimator](../priora/core/estimate.py) compares predictions with rendered robot surfaces and caches them for the current observation. Depth estimates have uncertainty. If the model or sufficient robot anchors are unavailable, queries return an unavailable status. There is no fallback to simulator depth.

## Optional RoboDojo proposals

Only RoboDojo exposes WALL. The default controller writes motion directly. With `--enable-wall` it can request a proposal. The [paper configuration](reproduction.md#how-the-original-robodojo-full-controller-assigns-actions) uses `--controller wall` and starts from a proposal on each review.
