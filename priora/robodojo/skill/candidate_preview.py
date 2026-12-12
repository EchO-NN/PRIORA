"""Reuse Jev's current fingertip overlays as additional GPT evidence."""
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from ..io import write_json
from ..realtime_monitor.current_view_selection import observer_wrist_selection, selected_camera_order, select_current_views
from ..realtime_monitor.digest import digest
from ..realtime_monitor.projection import CAMERAS, annotated_views, project_candidate_views
from .image_preview import prepare_image

GUIDE = """Candidate trajectory images:
candidate_trajectory_images are ADDITIONAL annotated CURRENT RGB images of an
UNEXECUTED pi0.5 candidate, separate from clean observations and ACTUAL history.
They reuse Jev's two-fingertip projection and current-view selection. The head
view is attached. Wrist RGB and wrist overlays are saved locally, not automatically attached. Use view_image on a listed path when a wrist projection or detail is needed, including before approving based on a wrist image. Use next_wrist_rgb or spatial_query with a step_id to request a raw wrist view. Historical depth remains available by step_id.
An external observer wrist shows only the working arm's candidate on its live RGB.
Keep this view when both fingertip paths stay in frame or a commanded close/open
transition falls in frame. Blue/orange disks on this view mark close/open at the
projected fingertip midpoint. An in-frame projection can still be occluded.
Blue paths mean commanded closure, orange paths commanded opening; left arm is
solid, right arm dashed. Orange disks mark closed-to-open commands. Arrows show
trajectory motion direction. A hollow yellow cross marks the measured 3D midpoint between the fingertips when the RGB was captured. Colors/markers do not prove contact or release.
Projection uses each camera's CURRENT pose; wrist paths can be partial as the
camera will move. A clipped endpoint does not mean motion stops there. These
are predicted robot paths, not predicted object motion or completed actions.
The label binds each image to the request, observation step and candidate prefix.
Only that prefix is drawn, even when the numerical proposal contains more steps. Drawn finger spacing snaps to open/closed; numeric tips use the exact proposed opening.
After inference or goal regeneration use the newly returned images; old candidate
images in the conversation are no longer the current proposal. Full-resolution
sources remain at path; uploaded previews use the normal JPEG image settings.
"""


def _local_model_path(rollout, path):
    """Undo the existing Jev service mount mapping for this controller's files."""
    live = getattr(rollout, 'live', {})
    source, destination = live.get('shared_path_from'), live.get('shared_path_to')
    if source or destination:
        if not source or not destination:
            raise ValueError('Both shared path mapping endpoints are required')
        return Path(source).resolve() / Path(path).relative_to(Path(destination))
    return Path(path)


def _from_boundary(rollout):
    binding, temporary = rollout.boundary
    candidate = temporary['candidate_prediction']
    if (binding.observation_id != rollout.current_actual['observation_id']
            or binding.execution_watermark != rollout.tick
            or binding.control_epoch != rollout.control_epoch
            or binding.stage_id != rollout.stage['stage_id']
            or binding.stage_version != rollout.stage['version']
            or candidate['source_prediction_id'] != rollout.prediction['prediction_id']
            or candidate['status'] != 'UNEXECUTED'
            or candidate['prefix_steps'] != binding.prefix_steps
            or digest(candidate) != binding.proposal_digest
            or candidate['effective_actions_sha256'] != hashlib.sha256(
                np.asarray(rollout.actions[:binding.prefix_steps]).tobytes()).hexdigest()):
        raise ValueError('Stale Jev candidate cannot be attached to GPT')
    overlays = temporary['candidate_overlays']
    if [row['camera_id'] for row in overlays] != list(CAMERAS):
        raise ValueError('Jev candidate must contain the three ordered source views')
    for row in overlays:
        if (row['source_kind'] != 'candidate_overlay'
                or row['background_observation_id'] != binding.observation_id
                or row['proposal_digest'] != binding.proposal_digest
                or row['native_step'] != rollout.tick
                or row['simulation_time_ns'] != rollout.current_actual['simulation_time_ns']):
            raise ValueError('Jev candidate image binding mismatch')
    order = selected_camera_order(candidate.get('view_selection'))
    images = [dict(camera=row['camera_id'], path=str(_local_model_path(rollout, row['image_path'])),
                   file_sha256=row['file_sha256'], pixel_digest=row['pixel_digest'])
              for row in overlays if row['camera_id'] in order]
    return dict(source='onejev_current_candidate', observation_id=binding.observation_id,
                proposal_digest=binding.proposal_digest, prefix_steps=binding.prefix_steps,
                selected_cameras=order), images


def _render_without_monitor(rollout):
    """Use the same renderer when running GPT without an active Jev monitor."""
    needed = [key for camera in CAMERAS for key in
              (camera, camera+'_intrinsics_K', camera+'_T_environment_camera')]
    if any(key not in rollout.obs for key in needed) or not rollout.fk.get('fingertip_geometry'):
        return dict(status='unavailable', reason='Current camera calibration or fingertip geometry missing'), []
    prefix = min(getattr(rollout, 'student_max_steps', 30), len(rollout.actions), int(rollout.obs['remaining_steps']))
    trajectory = rollout.trajectory()[:prefix]
    current_eef = rollout.current_eef()
    projection = project_candidate_views(rollout.obs, trajectory, rollout.fk['fingertip_geometry'],
                                         current_eef=current_eef)
    order = selected_camera_order(select_current_views(projection, current_eef, trajectory))
    observer = getattr(rollout, 'external', None)
    wrist = None
    if observer:
        camera = f"cam_{observer['arm']}_wrist"
        working = 'right' if observer['arm'] == 'left' else 'left'
        closed = rollout.request.get('previous_gripper_closed', {}).get(working)
        if closed is None and current_eef[working].get('gripper_opening_command') is not None:
            closed = current_eef[working]['gripper_opening_command'] < .5
        wrist = observer_wrist_selection(projection['views'][camera], working, closed)
        order = [c for c in CAMERAS if (wrist['keep'] if c == camera else c in order)]
    views = annotated_views(rollout.obs, projection, observer_wrist=wrist)
    directory = Path(rollout.proposal_path).parent/'teacher_candidate'
    directory.mkdir(exist_ok=True)
    images = []
    for camera in order:
        picture = Image.fromarray(views[camera]).convert('RGB')
        stream = BytesIO()
        picture.save(stream, format='PNG')
        payload = stream.getvalue()
        path = directory/(camera+'.png')
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError('Refusing to overwrite an existing candidate image')
        else:
            path.write_bytes(payload)
        item = dict(camera=camera, path=str(path),
            file_sha256=hashlib.sha256(payload).hexdigest(),
            pixel_digest=hashlib.sha256(picture.tobytes()).hexdigest())
        if wrist and camera == wrist['camera']:
            item['projected_working_arm'] = wrist['projected_arm']
        images.append(item)
    info = dict(source='jev_renderer_without_monitor', prefix_steps=prefix, selected_cameras=order)
    if wrist:
        info['observer_wrist'] = dict(camera=wrist['camera'], projected_arm=wrist['projected_arm'],
            kept=wrist['keep'], out_of_frame_points=wrist['out_of_frame_points'],
            in_frame_events=[dict(step=e['step'], command=e['command']) for e in wrist['events']])
    return info, images


def add_candidate_images(rollout, packet, *, tool):
    # A combined WALL reply carries both the actual outcome and a new candidate.
    combined = tool in ('robodojo_start', 'robodojo_execute', 'wall_set_subtask', 'wall_camera_view', 'wall_review_projection') and packet.get('wall_candidate_status') == 'ready'
    if ((not combined and tool not in ('pi05_infer', 'onejev_publish_stage'))
            or rollout.phase != 'execute' or packet.get('rollout_finished')):
        return packet
    request = rollout.request
    if request['step_id'] != rollout.tick or request['episode_id'] != rollout.episode:
        raise ValueError('Stale inference request cannot supply candidate images')
    if packet.get('request_id', request['request_id']) != request['request_id']:
        raise ValueError('Candidate image request identity mismatch')
    details, images = (_from_boundary(rollout) if getattr(rollout, 'boundary', None)
                       else _render_without_monitor(rollout))
    info = dict(status='UNEXECUTED', episode_id=rollout.episode,
        request_id=request['request_id'], step_id=rollout.tick,
        simulation_time_s=rollout.tick*rollout.meta['control_dt'])
    info.update(details)
    result = dict(packet, candidate_trajectory=info, candidate_trajectory_images=images)
    # Full checksums and identities stay in the local audit, not repeated in GPT text.
    manifest = Path(rollout.proposal_path).parent/'teacher_candidate_images.json'
    write_json(manifest, dict(candidate_trajectory=info, images=images))
    return result


def prepare_candidate_image(item, max_edge):
    payload = Path(item['path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != item['file_sha256']:
        raise ValueError('Candidate image changed after Jev rendered it')
    with Image.open(BytesIO(payload)) as picture:
        if hashlib.sha256(picture.convert('RGB').tobytes()).hexdigest() != item['pixel_digest']:
            raise ValueError('Candidate image pixels do not match Jev evidence')
    # Preserve the existing teacher JPEG bandwidth/size policy; never alter the PNG.
    descriptor, jpeg = prepare_image(dict(camera=item['camera'], path=item['path']), max_edge)
    preview = descriptor['codex_preview']
    descriptor['codex_preview'] = {key: preview[key] for key in ('path', 'size', 'original_size')}
    return descriptor, jpeg
