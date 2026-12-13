"""Always-visible operating rules; detailed manuals stay in the agent workspace."""

VERSION = 'compact_teacher_instructions_v9_near_field'

EFFICIENCY_GUIDE = """Use supplied evidence before calling more tools:
The latest successful tool reply already supplies the current observation,
request/proposal identity, next_call, robot state and any candidate trajectory.
Attached images are directly visible; viewing their source files is optional,
not a required observation step. Review these inputs and decide directly when
they suffice. Do not routinely list directories or reread call_*_result.json,
runtime_state.json or the same trajectory to rediscover supplied fields.
Reopen/crop only a specific unresolved detail requiring original resolution;
select the relevant view, not all cameras by habit. If context compaction has
lost an input, retrieve that particular artifact. Same-step rereads are not new
physical observations. After motion always inspect the returned fresh evidence.
Batch independent necessary file reads/calculations in one call. Query geometry
only when needed for a specific decision/target, not for routine student approval.
Reuse valid memory entries; add notes/patches only for new information useful to
later decisions or before losing a needed view. No per-block bookkeeping ritual.
Do not replay actions or skip outcome/intent checks to save calls. Corrective
actions still require their normal validation and fresh execution feedback.
When detail is occluded, select a small native-pixel rectangle around the feature in any useful current camera (wall_camera_view locate). If surfaces overlap, refine the region, select a numbered estimated surface, or confirm it with a rectangle in another camera. A single region can contain surfaces at different depths. If unobserved, keep it unknown. For a move, choose camera_center_xyz using the current images and specify the observed region or target. Python checks and executes that viewpoint; you accept the view or choose another after inspecting fresh wrist RGB. Inspect observer_check and the actual observer wrist image: geometric visibility alone cannot confirm a grasp, insertion or contact.
During observation WALL sees the configured main view, pre-move observer wrist image and state,
and live working arm. For GPT EEF use actual environment coordinates;
send only the working arm for EEF or edit. The controller holds the observation wrist at its acquired pose and opening throughout. Release the view before using that arm for the task.
Enable grasp_supervision for grasp or transport. Only continuous close commands count. Confirmed abrupt narrowing after stability requires direct EEF correction. During a handoff set handover to
left_to_right or right_to_left. Keep the donor closed until the receiver has executed three consecutive close commands with stable reported opening. Check retention in RGB and keep the receiver commanded closed during release.

Use the official task description and scoring table for this episode to determine whether arm return is required.
"""

SPATIAL_GUIDE = """Spatial memory (rigid_spatial_v3):
The host supplies current camera_geometry from fixed mounts and measured EEF
poses; no fitting or calibration moves are needed. spatial_query converts an
original RGB pixel into surface coordinates using DA3 FT7. Estimates can be inaccurate.
For visual alignment, prioritize the trajectory projection on RGB over estimated XYZ. When occluded, set step_id
to a recorded step before occlusion and use that camera's original pixels. Omit pixel with step_id
to view RGB only, including either wrist. The object may have moved. An empty
pixel list projects the selected arm's link6 origin. Check the physical fingertip
and target in the current observation before planning contact.
Before close approach/occlusion, spatial_remember can save a labeled local
RGB patch with estimated XYZ; spatial_recall reads it or lists entries with memory_id="".
Action replies list saved patches by ID, label, camera, source step and visual
status only when patches exist. Use workspace.json near_field_memory_path for
RGB snapshot paths on demand. A same_observation or consistent
patch is a historical hint; discard invalidated_rgb_change and treat unverified
as unknown. Reobserve before contact or confirming a grasp: cloth can deform
and wrist motion does not move the saved scene point.
For the same frame and camera, skip no_depth_boxes_xyxy (inclusive native pixels).
Group independent lookups. If the feature lacks valid depth, use another view.
Suggested nearby pixels require RGB confirmation of the same feature.
Maintain SPATIAL_MEMORY.md and SPATIAL_PROMPT.md only when useful evidence or
guidance changes; use host geometry rather than inventing transforms/offsets.
"""
