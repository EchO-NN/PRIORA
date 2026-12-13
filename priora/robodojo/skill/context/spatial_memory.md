# Rigid EEF / three-camera spatial memory (v3)

Use RGB views, EEF poses, camera_intrinsics and camera_geometry. The host computes camera
geometry from the configured URDF fixed joints, camera mounting offsets and
optical-axis convention. These
robot/sensor calibration inputs are authorized. Do not query private scene state,
object poses, reward internals or additional simulator transforms yourself.
No dedicated calibration moves or per-episode affine fitting are required.
When detail is occluded, select a small native-pixel rectangle around the feature in any useful current camera (wall_camera_view locate). If surfaces overlap, refine the region, select a numbered estimated surface, or confirm it with a rectangle in another camera. A single region can contain surfaces at different depths. If unobserved, keep it unknown. For a move, choose camera_center_xyz using the current images and specify the observed region or target. Python checks and executes that viewpoint; you accept the view or choose another after inspecting fresh wrist RGB. Inspect observer_check and the actual observer wrist image: geometric visibility alone cannot confirm a grasp, insertion or contact.
During observation WALL sees the configured main view, pre-move observer wrist image and state,
and live working arm. For GPT EEF use actual environment coordinates;
send only the working arm for EEF or edit. The controller holds the observation wrist at its acquired pose and opening throughout. Release the view before using that arm for the task.
Enable grasp_supervision for grasp or transport. Only continuous close commands count. Confirmed abrupt narrowing after stability requires direct EEF correction. During a handoff set handover to
left_to_right or right_to_left. Keep the donor closed until the receiver has executed three consecutive close commands with stable reported opening. Check retention in RGB and keep the receiver commanded closed during release.
In demonstration tasks, remain still until the demonstrator returns.

## Near-field depth validity and historical local observations

**Configured valid depth is optical-axis Z from 0.1 to 10 m, not Euclidean
distance to the camera or distance to the EEF.** A surface closer than 0.1 m
is outside the usable range even when visible in RGB. The configured filter is not proof of an optical clipping
plane or a physical camera blind zone. Do not infer an absent object, empty
gripper or grasp failure solely from invalid depth. Missing values, far-range
values, occlusion and depth discontinuities can also make a lookup unusable.
No failed lookup authorizes inventing metric depth, a fingertip offset or a
rigid landmark correspondence.

Before moving close enough to invalidate depth or occlude a task-relevant
feature, retain a local observation while it is visible and numerically valid.
This is observation memory, not a dedicated calibration move or a new reason
to take over. The host automatically indexes the last 32 acknowledged archived
three-camera observations with their RGB pointers and source step.
It does not infer or track object identity for you. On each start/execute,
spatial_status.near_field_memory appears when saved patches exist. It lists the
latest eight patch IDs, labels, cameras, source steps and current visual status.
Read the full index on demand for RGB observation paths
and up to 64 saved patches. workspace.json supplies
near_field_memory_version=near_field_memory_v1 and near_field_memory_path,
which points to controller/spatial/near_field/index.json. Patch files live
under the same near_field directory. Preserve these host-owned records.

Use the two observation-only memory tools with the latest acknowledged
observation_path:

- spatial_remember(observation_path, camera, label, pixel=[u,v], radius=N)
  saves a named local patch centered on original RGB pixel (u,v), with integer
  radius from 1 to 32 pixels. Give a concrete physical label, such as
  right_lower_corner_before_approach: labels contain 1–64 ASCII letters,
  digits, underscores or hyphens, with no spaces. The label is your
  identification, not host-verified segmentation. Convert preview pixels first.
  The center and
  its estimated-depth 3x3 neighborhood must be valid and sufficiently continuous;
  invalid pixels elsewhere in the patch remain masked. A successful save
  records observed surface geometry, not a hidden pinch point or grasp proof.
  Keep the returned memory_id in SPATIAL_MEMORY.md. If this target is already
  too close or occluded, inspect the archived pointers; do not fabricate a
  valid current memory from an unrelated earlier pixel.
- spatial_recall(observation_path, memory_id) retrieves the saved patch and
  its source metadata. Use memory_id="" to inspect the compact current index
  summary; read near_field_memory_path for all retained index entries.
  A recall is ALWAYS historical, including immediately after capture; check
  source step, age_control_steps and stale_after_controls along with any
  intervening motion/contact. Numerical age is not a guarantee that the scene
  stayed unchanged. This tool does not propagate a surface through physics,
  certify present visibility or promote old XYZ to a current control target.

The host additionally checks each retained patch against current RGB: it
reprojects the old environment-frame points into the current camera using the
known K and rigid camera transform, then compares aligned local RGB samples.
This compensates for camera motion under a stationary-surface hypothesis; it
does not track a moving or deforming object. Inspect the returned visual status:

- same_observation: the patch belongs to this very observation. It still
  represents an observed surface, not proof of grasp, pinch geometry or contact.
- consistent: enough aligned samples show only small RGB changes. The patch
  may serve as a historical planning hint, never a verified current 3D target
  or proof that a grasp is stable.
- invalidated_rgb_change: sufficiently supported large RGB changes permanently
  invalidate this memory for planning. Its original archive remains available
  for audit; to use a new scene observation, capture a valid new patch with
  spatial_remember and use its new memory_id. Later similar colors do not
  reactivate the old memory.
- unverified: occlusion, out-of-frame projection, insufficient aligned coverage
  or another unresolved comparison prevents verification. Do not use this
  memory as a planning hint. Occlusion alone is not evidence that the object
  moved, and this status does not establish grasp failure.

Do not use invalidated or unverified patches for planning even when their XYZ
files still exist. Uniform white cloth can move without a distinctive RGB
change, while lighting, surface orientation and rendering changes can alter RGB
without matching physical deformation. RGB consistency is therefore limited
evidence, not a replacement for current visual reacquisition and depth checks.
Record the current visual status and any invalidation in SPATIAL_MEMORY.md.

Maintain the local-observation table in SPATIAL_MEMORY.md: target identity,
memory_id, source step/camera, last visual confirmation, intervening changes
and the next required check. A visually consistent prior patch may help
recognize a corner, its local
shape and the approach context when current metric depth is missing. Before
contact or resuming manipulation based on that memory, visually reacquire the
feature in current observations and reassess whether its geometry changed.
After cloth folding, dragging, grasping or release, old cloth coordinates may
already be wrong. Wrist motion updates camera geometry; it does NOT carry an
old cloth/object surface along with the wrist, even if a grasp was intended.

If the current lookup fails, first inspect the other current views and original
RGB, checking depth validity and identity. An existing valid alternative view
may resolve the geometry. This memory adds no movement permission; corrective
motion requires the outcome/intent gate. Do not lower the depth threshold, edit recordings, extrapolate
deformation or bypass numerical reachability to manufacture an answer.

## Coordinate contract

Let T_A_B transform a homogeneous point from frame B into frame A; matrices act
on column vectors. Every EEF pose refers to link6 in environment-origin meters,
with quaternion wxyz. The camera optical axes are +X right, +Y down, +Z forward.
For either wrist camera, the host composes each observation's measured pose:

    T_env_camera(t) = T_env_eef(t) @ T_eef_camera

T_eef_camera is the fixed rigid mounting transform, including the URDF chain,
configured camera offset and conversion to the optical frame. T_env_eef changes
with the current measured robot pose; the URDF and rigid mounting matrix do not.
The head camera has a fixed T_env_camera for its configured episode mount.
In the full archived camera_geometry, version is rigid_camera_geometry_v1, with episode_id, step_id,
rig_id and a cameras map keyed by the three camera names. Each entry supplies
T_environment_camera and may supply its inverse T_camera_environment. The fixed
T_eef_camera is present for wrist cameras and null for the head. parent_frame is
environment, left_eef or right_eef; source records the calibration provenance.
GPT tool replies summarize this as episode_id, step_id, frame and each camera's
T_environment_camera, with at most three decimal places. Inverse/fixed-mount
matrices, full precision and provenance are available through
full_camera_metadata_path, not repeated on every image. Use archived values or
spatial tools for precise calculations.
The host locks the episode's rig_id, K and fixed mounts and recomposes wrist
transforms from each measured EEF pose.
Use this observation's camera_geometry, not a wrist transform from an earlier
observation, a planned target pose, or an assumed identity transform.

Each estimated depth map uses the original RGB camera K. GPT replies supply original K once per
camera. Convert resized JPEG pixel centers to original coordinates using its
codex_preview size/original_size and the startup camera guide; do not apply
original K directly to resized pixels. For estimated optical-axis depth Z the conversion is

    p_camera = Z * inverse(K) @ [u, v, 1]
    [p_env, 1] = T_env_camera @ [p_camera, 1]
    [p_eef, 1] = inverse(T_env_eef) @ [p_env, 1]

A reconstructed point is the visible surface at that pixel, not necessarily the
object center, cloth corner behind an occluder, link6 origin or pinch point.
Use original RGB pixels. DA3 FT7 estimates depth on demand. Check the
selected feature visually because the estimated surface may be inaccurate.

## Observation-only spatial tools

Use the supplied views, measured link6 poses and calibration for the current action.
The host initializes episode geometry; add notes only for evidence needed later. Rigid geometry is
available immediately when the provided calibration is valid. Pixel queries
need no landmark registration, training correspondences or calibration motion.

spatial_query(observation_path, camera, arm, landmark, pixel=[u,v]) retrieves the
estimated surface point in camera, environment and both EEF frames.
It checks a 3x3 neighborhood for depth discontinuities. Omit step_id for the latest observation. If the target is occluded, give the exact
earlier control step and the original [u,v] from that camera at that step. Omit pixel with an explicit
step_id to inspect just the RGB from any of the three cameras.
Historical coordinates use the recorded camera and EEF poses; the surface may have moved since.
Camera names are cam_high, cam_left_wrist and cam_right_wrist; arm is left/right.
Do not treat a depth discontinuity, invalid depth or out-of-image query as a
numerical grasp target. Reinspect the source image when the sampled surface is
ambiguous.

spatial_query(..., pixel=[]) always projects the selected arm's measured link6
origin as a kinematic reference. It does NOT claim that the physical origin is
visible, lies on the rendered gripper surface or has matching surface depth.
Projection alone does not prove visibility or absence of occlusion.

Spatial tools are read-only with respect to robot motion and the simulation clock.
Continue the start -> infer -> execute contract after a spatial call.

## Program-managed geometry and evidence

Program version is rigid_spatial_v3. The host stores numeric state and events
under controller/spatial/; workspace.json supplies the read-only state/status
paths. Every start/execute result includes spatial_status; the automatic summary
provides all camera transforms and projections of both EEF origins in each view.
Those origin projections are references, not labeled visible surface pixels.
Consult supplied geometry and status when using a query, and preserve any
diagnostic uncertainty.

Current measured EEF poses update the wrist-camera transforms automatically.
Fixed mounting transforms are reused without recurring GPT matrix fitting or
the old affine sampling-domain and expiry rules. Missing or invalid supplied
calibration is an error, not permission to invent a transform or fall back to an
old fit.
If visual evidence contradicts geometry, inspect coordinate/frame selection,
pixel resizing, depth validity, landmark identity and mount assumptions. Report
the discrepancy instead of editing recorded geometry or averaging it away.

A geometry lookup does not establish the pinch offset, feasible approach angle,
scene clearance, cloth capture or successful grasp. Preserve the distinction
between a visible point, a registered robot surface and the commanded link6
pose. Existing target-distance, numerical reachability, measured-arrival and
native episode limits still apply. No hidden object truth or physics prediction
is added by this calibrated coordinate conversion.

## Concise working notes

SPATIAL_MEMORY.md records landmark identity, current references, observed
correspondences and unresolved offsets or occlusions. SPATIAL_PROMPT.md is concise
operational guidance, not an editable system prompt. Keep task progress in
NOTES.md. Update notes when evidence or guidance changes, not on every automatic
pose update. Start every episode fresh; rigid robot/sensor configuration may be
reused by the host, while prior-episode task evidence must not be imported.
Do not edit host source, prompts, numeric state or recorded observations.
Mark superseded hypotheses as obsolete.
