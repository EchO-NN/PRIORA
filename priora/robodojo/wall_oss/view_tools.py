"""Observation-only geometry and explicit, bounded idle-camera moves."""
import os
from copy import deepcopy
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..camera_geometry import backproject
from ..execution_limits import WALL_MAX_STEPS
from ..grounding import MODEL, depths, pixel_observation
from ..io import InputError,write_json
from ..robodojo_server.action_edit_kinematics import pose, transform
from .grasp_supervisor import measurements
from .main_view_guard import sightline_distance, sightline_offset
from .projection_review import CAMERAS, pixels
from .view_visibility import (MAX_VIEW_DISTANCE_M, MIN_VIEW_DISTANCE_M, NOMINAL_VIEW_DISTANCE_M,
                              WRIST_ROLL_TOLERANCE_DEG, in_view_distance, optical_angles, projection,
                              relation_framing, relation_points)

ARMS = ('left','right')
def main_view_mode():
    mode = os.environ.get('PRIORA_EXTERNAL_MAIN_VIEW', 'fused')
    if mode not in ('raw', 'fused', 'fused_verified'):
        raise ValueError('PRIORA_EXTERNAL_MAIN_VIEW must be raw, fused or fused_verified')
    return mode


def main_fusion_enabled():
    return main_view_mode() != 'raw'


def goal_point(obs, pixel, xyz):
    if bool(pixel) == bool(xyz):
        raise InputError('Specify a main pixel [u,v] or environment XYZ, exactly one.')
    if xyz:
        p = np.asarray(xyz, float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise InputError('Invalid environment target')
        return p
    depth = obs['cam_high_depth_m']
    if (len(pixel)!=2 or any(type(i) is not int for i in pixel)
            or not (0<=pixel[0]<depth.shape[1] and 0<=pixel[1]<depth.shape[0])):
        raise InputError('Expected original main image pixel')
    u, v = pixel
    neighborhood = depth[v-1:v+2, u-1:u+2]
    if (neighborhood.shape != (3,3) or not np.isfinite(neighborhood).all()
            or neighborhood.min() < .1 or neighborhood.max() > 10 or np.ptp(neighborhood) > .02):
        raise InputError('Uncertain depth near the chosen pixel. Check RGB and choose a continuous surface.')
    z = float(depth[v,u])
    p = backproject(obs['cam_high_intrinsics_K'],pixel,z)
    main = obs['cam_high_T_environment_camera']
    return main[:3,:3]@p + main[:3,3]


def optical_rotation(yaw, pitch, roll=0.):
    """CV camera basis; positive pitch looks up and zero roll makes image right horizontal."""
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.])
    forward = np.array([np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch)])
    down = np.cross(forward, right)
    return np.column_stack((np.cos(roll)*right - np.sin(roll)*down,
                            np.sin(roll)*right + np.cos(roll)*down, forward))


def sightline_cost(obs, center, features):
    """Rank alternate sightlines using only simultaneous observed depth near each feature."""
    delta = center - features
    lengths = np.linalg.norm(delta, axis=1)
    # Ignore the feature's own surface. Sample the foreground nearest the target where
    # a cup, gripper or rim can eclipse a small detail. Never sample behind the lens.
    end = np.minimum(.20, lengths - .015)
    offsets = np.linspace(.025, end, 40).T
    probes = features[:, None, :] + (delta / lengths[:, None])[:, None, :] * offsets[:, :, None]
    free = np.zeros(probes.shape[:2], bool)
    surface = np.zeros_like(free)
    for cam in ('cam_high', 'cam_left_wrist', 'cam_right_wrist'):
        depth = obs.get(cam + '_depth_m')
        if depth is None:
            continue
        camera = obs[cam + '_T_environment_camera']
        local = (probes - camera[:3, 3]) @ camera[:3, :3]
        z = local[:, :, 2]
        uvz = local @ obs[cam + '_intrinsics_K'].T
        xy = np.rint(uvz[:, :, :2] / np.maximum(.001, z[:, :, None])).astype(int)
        u, v = xy[:, :, 0], xy[:, :, 1]
        height, width = depth.shape
        inside = (z >= .1) & (z <= 10) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        measured = depth[v.clip(0, height-1), u.clip(0, width-1)]
        valid = inside & np.isfinite(measured) & (measured >= .1) & (measured <= 10)
        tolerance = .003 + .003*z
        free |= valid & (measured > z+tolerance)
        surface |= valid & (np.abs(measured-z) <= tolerance)
    # A point behind another camera's first return is unknown. Absence of a return
    # cannot certify a clear view; actual wrist depth is still checked on arrival.
    blocked = surface & ~free
    unknown = ~surface & ~free
    return float(np.max(2*blocked.mean(axis=1) + .2*unknown.mean(axis=1)))


def observed_surfaces(obs, features, main_k=None):
    """Index the nearby measured surface samples once per observation, in world metres."""
    from scipy.spatial import cKDTree
    from .occlusion import _array_intrinsics
    clouds = []
    midpoint = features.mean(axis=0)
    radius = MAX_VIEW_DISTANCE_M + np.linalg.norm(features-midpoint, axis=1).max() + .03
    for cam in ('cam_high', 'cam_left_wrist', 'cam_right_wrist'):
        depth = obs.get(cam+'_depth_m')
        if depth is None:
            continue
        k = main_k if cam == 'cam_high' and main_k is not None else _array_intrinsics(obs[cam+'_intrinsics_K'])
        pose = obs[cam+'_T_environment_camera']
        sampled = depth[::2, ::2]
        y, x = np.nonzero(np.isfinite(sampled) & (sampled>=.1) & (sampled<=10))
        z = sampled[y,x]
        local = np.column_stack(((2*x-k[0,2])*z/k[0,0], (2*y-k[1,2])*z/k[1,1], z))
        world = local @ pose[:3,:3].T + pose[:3,3]
        clouds.append(world[np.linalg.norm(world-midpoint, axis=1) <= radius])
    return cKDTree(np.concatenate(clouds)) if any(len(c) for c in clouds) else None


def foreground_cost(tree, center, features):
    """A thin foreground object can hide an entire feature even on an otherwise clear ray."""
    if tree is None:
        return 0.
    delta = center - features
    lengths = np.linalg.norm(delta, axis=1)
    offsets = np.linspace(.02, lengths-.02, 96).T
    probes = features[:,None,:] + (delta/lengths[:,None])[:,None,:]*offsets[:,:,None]
    distances = tree.query(probes.reshape(-1,3), distance_upper_bound=.015)[0].reshape(len(features),-1)
    # Use the worst feature, with two adjacent samples to suppress isolated noise.
    nearest = np.maximum(distances[:,1:],distances[:,:-1]).min(axis=1)
    return float(np.clip(1.-nearest/.015, 0., 1.).max())


def measured_view_directions(obs, features, main_k):
    """Bearings from which a feature actually has local depth support in this observation."""
    from .occlusion import _array_intrinsics
    bearings = [[] for _ in features]
    for cam in ('cam_high','cam_left_wrist','cam_right_wrist'):
        depth = obs.get(cam+'_depth_m')
        if depth is None:
            continue
        camera = obs[cam+'_T_environment_camera']
        k = main_k if cam=='cam_high' and main_k is not None else _array_intrinsics(obs[cam+'_intrinsics_K'])
        for feature, directions in zip(features, bearings):
            p = (feature-camera[:3,3]) @ camera[:3,:3]
            if not .1 <= p[2] <= 10:
                continue
            x,y = np.rint((k@p)[:2]/p[2]).astype(int)
            if not (3<=x<depth.shape[1]-3 and 3<=y<depth.shape[0]-3):
                continue
            patch = depth[y-3:y+4,x-3:x+4]
            center = patch[2:5,2:5]
            valid = center[np.isfinite(center)&(center>0)]
            if len(valid) and np.median(valid)>=p[2]-.02 and np.sum(np.abs(patch-p[2])<.02)>=4:
                delta = camera[:3,3]-feature
                directions.append(delta/np.linalg.norm(delta))
    return bearings


def candidate_camera_poses(obs, arm, target, points=None, visible_bearings=()):
    """Choose a sightline and pitch for the target and keep the wrist image upright."""
    cam = f'cam_{arm}_wrist'
    now = obs[cam+'_T_environment_camera']
    mount = obs[cam+'_T_eef_camera']
    mount_inverse = np.linalg.inv(mount)
    focus = target if points is None else (points[0]+target)/2
    toward = target - now[:3,3]
    distance = np.linalg.norm(toward)
    if distance < 1e-7:
        toward = now[:3,2]
    horizontal = np.linalg.norm(toward[:2])
    yaw = np.arctan2(toward[1], toward[0]) if horizontal > 1e-7 else optical_angles(now)[0]
    pitch = np.arctan2(toward[2], horizontal)

    def aimed_pose(center):
        aim = focus - center
        cam_yaw = np.arctan2(aim[1], aim[0]) if np.linalg.norm(aim[:2]) > 1e-7 else yaw
        cam_pitch = np.arctan2(aim[2], np.linalg.norm(aim[:2]))
        camera = np.eye(4)
        camera[:3, :3] = optical_rotation(cam_yaw, cam_pitch)
        camera[:3, 3] = center
        return pose(camera @ mount_inverse)

    if in_view_distance(distance):
        yield aimed_pose(now[:3,3])
    # Explore oblique alternatives around the side that has measured evidence.
    # The actual main-camera guard still rejects a pose or path that covers the target.
    for bearing in visible_bearings:
        axis = np.eye(3)[np.argmin(np.abs(bearing))]
        side = np.cross(bearing,axis)
        side /= np.linalg.norm(side)
        up = np.cross(bearing,side)
        for radius in (.31, NOMINAL_VIEW_DISTANCE_M, .39):
            for tilt in np.radians([20.,35.]):
                for azimuth in np.arange(8)*np.pi/4:
                    tangent = np.cos(azimuth)*side + np.sin(azimuth)*up
                    yield aimed_pose(target+radius*(np.cos(tilt)*bearing+np.sin(tilt)*tangent))
    # Orbit in the target-facing camera's image-right / image-up plane. These axes
    # remain distinct even for a nearly vertical sightline.
    frame = optical_rotation(yaw, pitch)
    right, up, toward = frame[:,0], -frame[:,1], frame[:,2]
    bearings = np.arange(8) * (np.pi/4)
    tangents = np.cos(bearings)[:,None]*right + np.sin(bearings)[:,None]*up
    if in_view_distance(distance) and 'cam_high_T_environment_camera' in obs:
        away = sightline_offset(now[:3,3], obs['cam_high_T_environment_camera'][:3,3], target)
        # Follow the outward gradient along the permitted observation sphere.
        lateral = away - np.dot(away,toward)*toward
        length = np.linalg.norm(lateral)
        if length > 1e-6:
            tangents = np.vstack([lateral/length, tangents])
    for radius in (NOMINAL_VIEW_DISTANCE_M, MAX_VIEW_DISTANCE_M-.01, MIN_VIEW_DISTANCE_M+.01):
        yield aimed_pose(target-radius*toward)
        for angle in np.radians([15., 35., 55.]):
            for tangent in tangents:
                outward = -np.cos(angle)*toward + np.sin(angle)*tangent
                yield aimed_pose(target + radius*outward)


def observer_waypoints(source, destination, arm, remaining_steps, *, control_dt=None, camera_mount=None):
    """Budget a single observation request, then split it into checked EEF segments."""
    from ..robodojo_server.validation import MAX_EEF_ROTATION_RAD
    from .motion_smoothing import slerp
    start = source[arm]
    end = destination[arm]
    q0, q1 = (np.asarray(p['quaternion_wxyz']) for p in (start, end))
    q_angle = (Rotation.from_quat(q1[[1,2,3,0]]) * Rotation.from_quat(q0[[1,2,3,0]]).inv()).magnitude()
    if camera_mount is not None:
        start_angles, end_angles = (optical_angles(transform(p['position'], p['quaternion_wxyz']) @ camera_mount)
                                    for p in (start, end))
        delta_angles = (end_angles - start_angles + np.pi) % (2*np.pi) - np.pi
        # Interpolate in camera coordinates so a simultaneous pan and tilt does not bank
        # the image. The sum bounds rotational travel even at a steep pitch.
        q_angle = np.abs(delta_angles).sum()
    steps = min(WALL_MAX_STEPS, remaining_steps)
    if control_dt is not None:
        if not np.isfinite(control_dt) or control_dt <= 0:
            raise ValueError('Expected a positive native control period')
        travel_m = np.linalg.norm(np.subtract(end['position'], start['position']))
        # Nominal mean speeds for scheduling. The actual eased path must pass cuRobo.
        seconds = max(travel_m / 0.15, q_angle / 0.5)
        steps = min(remaining_steps, max(1, int(np.ceil(seconds / control_dt))))
    segments = max(1, int(np.ceil(q_angle / MAX_EEF_ROTATION_RAD)),
                   (steps + WALL_MAX_STEPS - 1) // WALL_MAX_STEPS)
    if segments > steps:
        return []
    nodes = []
    for i in range(1, segments + 1):
        t = i / segments
        target = deepcopy(destination)
        if i < segments:
            target[arm]['position'] = ((1-t)*np.asarray(start['position']) + t*np.asarray(end['position'])).tolist()
            if camera_mount is None:
                target[arm]['quaternion_wxyz'] = slerp(q0, q1, t)
            else:
                wrist = np.eye(4)
                wrist[:3,:3] = optical_rotation(*(start_angles + t*delta_angles)) @ camera_mount[:3,:3].T
                target[arm]['quaternion_wxyz'] = pose(wrist)['quaternion_wxyz']
        nodes.append(dict(label=f'camera {i}/{segments}', steps=i*steps//segments-(i-1)*steps//segments, target=target))
    return nodes


def eligible(r, arm):
    i=ARMS.index(arm)
    cmd = measurements(r.obs).get(arm)
    if cmd is None or cmd < .5:
        return False
    if r.external and r.external['arm']==arm:
        return True
    sequence = np.asarray(r.actions)[:,i*8:i*8+8]
    p = r.obs['eef_positions'][i]
    d = np.linalg.norm(sequence[:,:3]-p,axis=1)
    home = r.home_eef[i]
    home_d = np.linalg.norm(sequence[:,:3]-home,axis=1)
    rotations = Rotation.from_quat(sequence[:,[4,5,6,3]])
    start = Rotation.from_quat(r.obs['eef_quaternions_wxyz'][i][[1,2,3,0]])
    stationary = d.max()<=.025 and (rotations*start.inv()).magnitude().max()<=.15
    returning = home_d[-1]+.02<np.linalg.norm(p-home) and np.max(np.diff(home_d))<=.005
    return bool(np.all(sequence[:,7]>=.5) and (stationary or returning))


def camera_summary(obs):
    result = {}
    for c in ('cam_high','cam_left_wrist','cam_right_wrist'):
        t=obs[c+'_T_environment_camera']
        result[c]=dict(center_m=t[:3,3].tolist(), forward=t[:3,2].tolist(),
                       image_right=t[:3,0].tolist(),image_down=t[:3,1].tolist())
    return result


def joint_view_candidates(kinematics, obs, arm, target, points=None):
    """Generate nearby reachable wrist poses from encoder values and robot FK."""
    measured = kinematics.measured_joints()[arm]
    root = kinematics.root(arm)
    fk = kinematics.fk[arm]
    wrist = 'cam_' + arm + '_wrist'
    mount = obs[wrist + '_T_eef_camera']
    now = obs[wrist + '_T_environment_camera']
    limits = kinematics.planners[arm].path_guard.limits
    target = np.asarray(target, float)
    intrinsic = obs[wrist+'_intrinsics_K']
    shape = obs[wrist].shape
    # A home wrist may point completely away from the region. Explore combined
    # joint rotations, then apply the same cuRobo path check as for every move.
    directions = np.concatenate((np.eye(len(measured), dtype=int), -np.eye(len(measured), dtype=int)))
    origin = tuple(np.zeros(len(measured), int))
    beam = [origin]
    seen = {origin}
    candidates = []
    max_travel = max(.22, abs(np.linalg.norm(target-now[:3,3])-NOMINAL_VIEW_DISTANCE_M) + .15)
    for _ in range(8):
        frontier = []
        for offset in beam:
            for inc in directions:
                nxt = tuple(np.asarray(offset) + inc)
                if nxt in seen:
                    continue
                seen.add(nxt)
                q = measured + .18*np.asarray(nxt)
                if np.any(q<limits[:,0]) or np.any(q>limits[:,1]):
                    continue
                eef = root @ fk.matrix(q)
                camera = eef @ mount
                travel = np.linalg.norm(camera[:3,3]-now[:3,3])
                if travel > max_travel:
                    continue
                view = projection(camera,intrinsic,shape,target)
                delta = target-camera[:3,3]
                cosine = camera[:3,2]@delta/max(np.linalg.norm(delta),1e-8)
                roll = abs(optical_angles(camera)[2])
                distance = np.linalg.norm(delta)
                rank = 2*abs(distance-NOMINAL_VIEW_DISTANCE_M) + 1-cosine+.035*np.linalg.norm(q-measured)+.08*travel + .45*roll
                if points is not None:
                    view = relation_framing(camera, intrinsic, shape, points)
                    if view['center_offset'] is not None:
                        rank += view['center_offset']
                    else:
                        rank += 2
                frontier.append((rank,nxt))
                if (in_view_distance(distance) and view['framed'] and (points is not None or view['centered'])
                        and np.degrees(roll) <= WRIST_ROLL_TOLERANCE_DEG):
                    candidates.append((rank,nxt,pose(eef)))
        beam = [offset for _,offset in sorted(frontier)[:12]]
    # Keep alternate elbow/approach angles if the best line crosses the working arm.
    selected=[]
    for rank,offset,eef in sorted(candidates,key=lambda item:item[0]):
        if all(np.linalg.norm(np.subtract(offset,prev))>=1.8 for prev,_ in selected):
            selected.append((offset,eef))
        if len(selected)==18:
            break
    return [eef for _,eef in selected]


def wrist_review_ready(obs, arm, points):
    """Offer the first in-range, upright, framed image to GPT; depth agreement is diagnostic only."""
    points = np.asarray(points, dtype=float)
    cam = f'cam_{arm}_wrist'
    pose_matrix = obs[cam+'_T_environment_camera']
    return (in_view_distance(np.linalg.norm(pose_matrix[:3,3]-points.mean(axis=0)))
            and abs(np.degrees(optical_angles(pose_matrix)[2])) <= WRIST_ROLL_TOLERANCE_DEG
            and all(projection(pose_matrix,obs[cam+'_intrinsics_K'],obs[cam].shape,xyz)['framed'] for xyz in points))


def measured_relation(obs, features):
    """Resolve each named feature from its supplied XYZ or native pixel in this observation."""
    if not isinstance(features, list) or len(features) != 2:
        raise InputError('Supply two named features.')
    resolved = []
    for feature in features:
        if not isinstance(feature, dict):
            raise InputError('Expected a named feature.')
        if 'xyz' in feature:
            if 'pixel' in feature or 'camera' in feature:
                raise InputError('Choose XYZ or camera and pixel for each feature.')
            resolved.append(feature)
            continue
        cam = feature.get('camera')
        if cam not in CAMERAS or cam+'_depth_m' not in obs:
            raise InputError('Choose a current calibrated RGB camera for each feature pixel.')
        depth = obs[cam+'_depth_m']
        h, w = depth.shape[:2]
        u, v = pixels(feature.get('pixel'), (w,h), 2)
        patch = depth[v-1:v+2, u-1:u+2]
        if (patch.shape[:2] != (3,3) or not np.isfinite(patch).all()
                or patch.min() < .1 or patch.max() > 10 or np.ptp(patch) > .02):
            raise InputError(f'{cam} pixel {u},{v} lacks a continuous estimated surface. Choose a visible surface on that feature.')
        point = backproject(obs[cam+'_intrinsics_K'], [u,v], depth[v,u].item())
        camera = obs[cam+'_T_environment_camera']
        resolved.append(dict(name=feature.get('name'), xyz=(camera[:3,:3] @ point + camera[:3,3]).tolist()))
    return resolved


def view_tool(r, operation, arm=None, main_pixel=None, target_xyz=None, reason='', reference_camera='cam_high',
              region=None, confirm_camera=None, confirm_region=None, surface_id=None, relation_features=None,
              camera_center_xyz=None, observed_step=None, close_inspection=None):
    if close_inspection is None:
        close_inspection = bool((r.external or {}).get('close_inspection'))
    if type(close_inspection) is not bool:
        raise InputError("close_inspection must be a boolean")
    review = (r.external or {}).get('visual_review')
    reviewing = r.phase == 'infer' and review is not None and review['step_id'] == r.tick
    if (r.phase != 'execute' and not reviewing) or not r.meta.get('external_view_version'):
        raise InputError('Needs a current WALL proposal and an external-view capable simulator')
    if not all(f'cam_{a}_wrist_T_environment_camera' in r.obs for a in ARMS):
        raise InputError('This observation lacks calibrated wrist geometry.')
    if reviewing and operation in ('accept','release','move') and observed_step != r.tick:
        raise InputError(f'Review the wrist image at step {r.tick} and supply observed_step.')
    if operation == 'accept':
        if not reviewing or arm != r.external['arm'] or not isinstance(reason, str) or not reason.strip():
            raise InputError('Accept the current observer image with its arm, observed_step and the visible relation.')
        if not review['pose_ok']:
            raise InputError('Choose a position within the viewing range and roll limits with a clear main sightline, or release.')
        state = dict(arm=arm, step_id=r.tick, reason=reason, decision='accept')
        write_json(r.output/f'camera_accept_{r.tick:06d}.json', state)
        r.external.pop('visual_review')
        r.external['view_acquired'] = True
        return r._with_next_candidate(dict(step_id=r.tick,physical_steps=0,visual_confirmation=state))
    if reviewing and operation == 'move' and relation_features is None and all(v is None for v in (target_xyz, main_pixel, region)):
        relation_features = review.get('relation_features')
        if relation_features is None:
            target_xyz = review['target']
    points = None
    relation_args = {}
    if relation_features is not None:
        if operation != 'move' or any((region, confirm_region, confirm_camera, main_pixel, target_xyz)) or surface_id is not None:
            raise InputError('Move with relation_features alone after locating both features.')
        if not r.meta.get('view_relation_version'):
            raise InputError('This simulator does not support two-feature wrist observations.')
        needs_pixels = isinstance(relation_features, list) and any(
            isinstance(f, dict) and 'pixel' in f for f in relation_features)
        frame = pixel_observation(r, 'observer_features') if needs_pixels else r.obs
        relation_features = measured_relation(frame, relation_features)
        points = relation_points(relation_features)
        relation_args = dict(relation_features=relation_features)
    if operation=='locate' or (operation=='move' and region):
        from .view_region import rectangle
        rectangle(r.obs,reference_camera,region)
        if confirm_region:
            rectangle(r.obs,confirm_camera,confirm_region)
            if confirm_camera==reference_camera:
                raise InputError('Choose a distinct confirmation camera.')
        if main_pixel or target_xyz:
            raise InputError('Choose image regions or an explicit point.')
        estimates = {}
        if r.meta.get('pixel_depth') == MODEL:
            estimates['ft7'] = depths(r, r.tick, r.obs, 'observer_region')
        located=r._rpc('wall_locate_region',camera=reference_camera,box=region,
                       confirm_camera=confirm_camera,confirm_box=confirm_region,**estimates)
        selection=(r.episode,r.tick,reference_camera,tuple(region),confirm_camera,tuple(confirm_region or ()))
        stale=surface_id is not None and getattr(r,'located_surface_selection',None)!=selection
        if operation=='locate' or stale or (surface_id is None and located['status']!='single_surface'):
            r.located_surface_selection=selection
            if stale:
                located=dict(located,selection_notice='Select a surface from this current frame and region.')
            img=Image.fromarray(r.obs[reference_camera]).copy()
            pen=ImageDraw.Draw(img);pen.rectangle(tuple(region),outline='yellow',width=2)
            for item in located['candidates']:
                x,y=item['pixel'];pen.ellipse((x-3,y-3,x+3,y+3),outline='red',width=2)
                pen.text((x+4,y),str(item['id']),fill='white',stroke_width=1,stroke_fill='black')
            from hashlib import sha256
            image_id=sha256(img.tobytes()).hexdigest()[:12]
            filename=r.observation_path.parent/f'located_surfaces_{image_id}.png'
            img.save(filename)
            return dict(located,physical_steps=0,next_call=r.next_call(),
                        images=[dict(camera='located_surfaces',path=str(filename))])
        choice=next((item for item in located['candidates'] if item['id']==(1 if surface_id is None else surface_id)),None)
        if choice is None:
            raise InputError('Selected surface is not in the current region.')
        target_xyz=choice['xyz']
    if operation=='describe':
        return dict(cameras=camera_summary(r.obs), next_call=r.next_call(),
                    available_arms=[a for a in ARMS if (not reviewing or a == r.external['arm']) and (reviewing or len(r.actions)) and eligible(r,a)],
                    observer=r.external['arm'] if r.external else None)
    if operation=='release':
        if not r.external:
            raise InputError('No observer is active')
        # Never execute a pending proposal made from the virtual observation.
        r.end_external()
        if reviewing:
            return r._with_next_candidate(dict(step_id=r.tick,physical_steps=0))
        if r.request.get('grasp_alarm'):
            # The current direct-recovery request already refers to both measured arms.
            r.request.pop('current_external_view', None)
            write_json(r.proposal_path, r.request)
            write_json(r.output/f'request_{len(r.history):03d}.json', r.request)
            return dict(step_id=r.tick, physical_steps=0, wall_candidate_status='grasp_recovery',
                        request_id=r.request['request_id'], next_call=r.next_call())
        r._retire_candidate(r.proposal_path.parent)
        return r._with_next_candidate(dict(step_id=r.tick,physical_steps=0))
    if arm not in ARMS:
        raise InputError('Choose left or right wrist')
    if operation=='preview':
        if (not main_fusion_enabled() or not r.external or r.external['arm'] != arm
                or not r.external.get('view_acquired', True)):
            images=[]
            for cam in ('cam_high',f'cam_{arm}_wrist'):
                path=r.observation_path.parent/f'raw_{cam}.png'
                Image.fromarray(r.obs[cam]).save(path)
                images.append(dict(camera=f'observed_{arm}_wrist' if cam!= 'cam_high' else cam,path=str(path)))
            return dict(images=images,main_view='raw',step_id=r.tick,next_call=r.next_call())
        packet = dict(step_id=r.tick, next_call=r.next_call())
        r._attach_external_view(packet)
        return packet
    if operation=='move' and not r.meta.get('view_visibility_version'):
        raise InputError('Update simulator for wrist target visibility checks')
    if operation=='move' and not r.meta.get('observer_main_sightline'):
        raise InputError('Observer moves require main-camera sightline checks on the simulator')
    if operation!='move' or not isinstance(reason, str) or not reason.strip() or (not reviewing and not len(r.actions)) or r.request.get('grasp_alarm'):
        raise InputError('Move requires observed occlusion, a current candidate and no pending grasp recovery')
    if (r.external and r.external['arm']!=arm) or not eligible(r,arm):
        raise InputError('Wrist must be free, open and stationary or returning home')
    frame = pixel_observation(r, 'observer_target') if main_pixel and not target_xyz else r.obs
    target = points.mean(axis=0) if points is not None else goal_point(frame,main_pixel,target_xyz)
    try:
        center = np.asarray(camera_center_xyz, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError('Choose a finite camera_center_xyz in environment metres.') from exc
    if center.shape != (3,) or not np.isfinite(center).all() or not in_view_distance(np.linalg.norm(center-target), close_inspection=close_inspection):
        raise InputError('Choose a finite optical center distinct from the target. For normal observation use 0.30–0.40 m; for fine inspection set close_inspection=true.')
    if close_inspection:
        relation_args['close_inspection'] = True
    camera = f'cam_{arm}_wrist'
    snapshot = r.external
    if snapshot is None:
        i = ARMS.index(arm)
        opening = measurements(r.obs)[arm]
        snapshot = dict(arm=arm,start=r.tick,rgb=r.obs[camera].copy(),opening=float(opening),
                        state=r.obs['states'][7*i:7*i+7].copy(),p=r.obs['eef_positions'][i].copy(),
                        q=r.obs['eef_quaternions_wxyz'][i].copy())
    return _move_observer_once(r, arm, target, points, relation_args, reason, snapshot, center)


class _RejectedView(InputError):
    """Geometric rejection during read-only preflight; no physical command was sent."""


def nearby_centers(center, target, current, main_eye):
    yield center
    # Stay on GPT's chosen side of the target and at the requested distance.
    radius = np.linalg.norm(center-target)
    radial = (center-target)/radius
    offsets = (current-center, sightline_offset(center,main_eye,target), np.array([0.,0.,1.]))
    tried = [center]
    for offset in offsets:
        lateral = offset - np.dot(offset,radial)*radial
        length = np.linalg.norm(lateral)
        if length < 1e-6:
            continue
        ray = radial*radius + lateral/length*min(.04, radius*.20)
        candidate = target + radius*ray/np.linalg.norm(ray)
        if all(np.linalg.norm(candidate-other) > .003 for other in tried):
            tried.append(candidate)
            yield candidate


def _observer_plan(r, arm, target, points, relation_args, center, source, cmds, remaining):
    timed_move = r.meta.get('observer_episode_budget', False)
    cam = f'cam_{arm}_wrist'
    features = np.asarray([target]) if points is None else points
    current = r.obs[cam+'_T_environment_camera']
    current_center = current[:3,3]
    main_eye = r.obs['cam_high_T_environment_camera'][:3,3]
    initial_clearance = sightline_distance(current_center, main_eye, target)
    # A closer view can have a smaller absolute distance to the main sightline.
    # Keep the native along-path main-view exclusion for every move.
    approaching = relation_args.get('close_inspection') and np.linalg.norm(center-target) < np.linalg.norm(current_center-target)
    reposition = not approaching and in_view_distance(np.linalg.norm(current_center-target)) and np.linalg.norm(center-current_center) > .005
    if reposition and sightline_distance(center, main_eye, target) < initial_clearance+.01:
        raise _RejectedView('insufficient clearance from the main sightline')
    focus = target if points is None else (points[0]+target)/2
    aim = focus-center
    yaw = np.arctan2(aim[1],aim[0]) if np.linalg.norm(aim[:2]) > 1e-7 else optical_angles(current)[0]
    camera_pose = np.eye(4)
    camera_pose[:3,3] = center
    camera_pose[:3,:3] = optical_rotation(yaw, np.arctan2(aim[2], np.linalg.norm(aim[:2])))
    proposed = pose(camera_pose @ np.linalg.inv(r.obs[cam+'_T_eef_camera']))
    dst={a:dict(position=source[a]['position'],quaternion_wxyz=source[a]['quaternion_wxyz'],
                gripper_closed=bool(cmds[a]<.5)) for a in ARMS}
    dst[arm].update(proposed)
    nodes = observer_waypoints(source, dst, arm, remaining,
                               control_dt=r.meta['control_dt'] if timed_move else None,
                               camera_mount=r.obs[cam+'_T_eef_camera'])
    if not nodes or (len(nodes)>1 and not r.meta.get('segmented_observer')):
        raise _RejectedView('insufficient controls for the checked observation segments')
    scope = dict(observer_arm=arm,main_view_points=features.tolist())
    if reposition:
        scope['main_clearance_floor'] = initial_clearance-.003
    if timed_move:
        scope['use_episode_budget'] = True
    report=r._rpc('check_eef_waypoints',waypoints=nodes,**scope)
    if not report['accepted']:
        raise _RejectedView(report.get('reason') or 'IK or collision check failed')
    # Native tracking can lag a preview that barely meets the endpoint tolerance.
    # Give only tight segments time to converge and validate the revised schedule.
    limits = report['limits']
    revised = []
    for node, prediction in zip(nodes, report['waypoints'], strict=True):
        arm_errors = prediction['arms'][arm]
        tight = (arm_errors['position_error_m'] > .65*limits['position_tolerance_m'] or
                 arm_errors['rotation_error_rad'] > .65*limits['rotation_tolerance_rad'])
        count = node['steps']
        revised.append(dict(node, steps=min(WALL_MAX_STEPS, count + (count+3)//4) if tight else count))
    if revised != nodes and sum(node['steps'] for node in revised) <= remaining:
        report = r._rpc('check_eef_waypoints',waypoints=revised,**scope)
        if not report['accepted']:
            raise _RejectedView(report.get('reason') or 'revised schedule failed preflight')
        nodes = revised
    positions={a:v['predicted_joint_positions'] for a,v in report['waypoints'][-1]['arms'].items()}
    sight=r._rpc('wall_view_visibility',arm=arm,target=target.tolist(),joints=positions,**relation_args)
    if not sight.get('main_view_clear') or not sight.get('distance_in_range') or abs(sight['roll_deg']) > WRIST_ROLL_TOLERANCE_DEG:
        raise _RejectedView('predicted pose fails main-view clearance, distance or roll checks')
    if reposition:
        predicted = report['waypoints'][-1]['arms'][arm]['predicted_pose']
        end_camera = transform(predicted['position'],predicted['quaternion_wxyz']) @ r.obs[cam+'_T_eef_camera']
        if sightline_distance(end_camera[:3,3],main_eye,target) < initial_clearance+.01:
            raise _RejectedView('checked endpoint is too close to the main sightline')
    return dst, nodes, scope


def _move_observer_once(r, arm, target, points, relation_args, reason, snapshot, center):
    source = r.current_eef()
    cmds = measurements(r.obs)
    if any(cmds.get(a) is None for a in ARMS):
        raise InputError('Cannot hold both gripper commands')
    remaining = int(r.obs['remaining_steps'])
    if remaining < 1:
        raise InputError('No remaining controls')
    cam = f'cam_{arm}_wrist'
    main_eye = r.obs['cam_high_T_environment_camera'][:3,3]
    prior_center = r.obs[cam+'_T_environment_camera'][:3,3].copy()
    initial_clearance = sightline_distance(prior_center, main_eye, target)
    rejected = []
    for chosen in nearby_centers(center, target, prior_center, main_eye):
        try:
            dst, nodes, scope = _observer_plan(r, arm, target, points, relation_args, chosen, source, cmds, remaining)
        except _RejectedView as error:
            rejected.append(str(error))
            continue
        break
    else:
        reasons = ', '.join(dict.fromkeys(rejected))
        raise InputError(f'No safe observation path among {len(rejected)} nearby centers; zero controls. {reasons}. Use a materially different view or continue with current evidence.')
    followup = r.phase == 'infer'
    if followup:
        r.begin_observer_followup()
    start=r.tick
    camera_key=f'cam_{arm}_wrist_T_environment_camera'
    features = np.asarray([target]) if points is None else points
    steps = sum(node['steps'] for node in nodes)
    response=dict(mode='eef',observer_arm=arm,request_id=r.request['request_id'],steps=steps,target=dst,waypoints=nodes if len(nodes)>1 else [],
        reason=reason,grasp_supervision=next((a for a in ARMS if a!=arm and cmds[a]<.5),'off'),
        assessment=dict(current_subgoal=r.subtask or r.obs['instruction'],
            execution_status='uncertain' if start else 'not_started',execution_evidence=reason,
            expected_next_intent='Inspect the occluded region',predicted_next_intent='Observe',
            intent_status='uncertain',intent_evidence=reason,task_progress=dict(
                verified_completed=[],currently_attempting='Inspect occlusion',remaining=[])))
    r.pending_view=dict(snapshot=snapshot, arm=arm, target=target.tolist(), start=start, defer_proposal=True,
                        review_on_entry=not relation_args.get('close_inspection') and not wrist_review_ready(r.obs, arm, features), **relation_args)
    if 'main_clearance_floor' in scope:
        r.pending_view['main_clearance_floor'] = scope['main_clearance_floor']
    r.request['host_view_move']=True
    r.request['host_observer_arm']=arm
    r.view_openings={a:float(cmds[a]) for a in ARMS}
    request=r.request
    try:
        result=r.execute_and_propose(proposal_path=str(r.proposal_path),
            output_dir=r.next_call()['output_dir'],response=response)
    finally:
        r.pending_view=None
        request.pop('host_view_move',None)
        request.pop('host_observer_arm',None)
        r.view_openings=None
        if followup and r.phase == 'execute' and r.request is request:
            # A rejected synthetic EEF request must never become the model's next proposal.
            r.phase = 'infer'
    result = dict(result)
    result['camera_move']=dict(arm=arm,start=start,end=r.tick,planned_steps=steps,executed_steps=r.tick-start,
                               segment_steps=[node['steps'] for node in nodes],target_xyz=target.tolist(),
                               requested_camera_center_m=center.tolist(), planned_camera_center_m=chosen.tolist(),
                               rejected_preflight_centers=len(rejected),
                               position_chosen_by='near_gpt_center' if rejected else 'gpt', **relation_args)
    if result.get('observer_check'):
        result['camera_move']['visibility']=result['observer_check']
    if result.get('observation_available',True):
        actual=r.obs[camera_key]
        result['camera_move'].update(camera_center_m=actual[:3,3].tolist(),
            main_sightline_before_m=round(initial_clearance,3),
            main_sightline_after_m=round(sightline_distance(actual[:3,3],main_eye,target),3),
            optical_forward=actual[:3,2].tolist(),translation_m=float(np.linalg.norm(actual[:3,3]-prior_center)),
            target_distance_before_m=round(float(np.linalg.norm(prior_center-target)), 3),
            target_distance_after_m=round(float(np.linalg.norm(actual[:3,3]-target)), 3))
        path=r.observation_path.parent/f'observed_{arm}_wrist.png'
        Image.fromarray(r.obs[f'cam_{arm}_wrist']).save(path)
        result['images']=[*result.get('images',[]),dict(camera=f'observed_{arm}_wrist',path=str(path))]
    write_json(r.output/f'camera_move_{start:06d}.json',result['camera_move'])
    if r.phase == 'infer' and not result.get('rollout_finished') and r.external and r.external.get('visual_review'):
        result.update(next_call=r.next_call(), visual_review_choices=['accept','move','release'],
                      wall_candidate_status='awaiting_visual_review',
                      camera_pose=camera_summary(r.obs)[cam])
        # Keep the saved observation consistent with the tool reply when reopening this step.
        r.observation_packet.update(next_call=result['next_call'], observer_check=result['observer_check'],
                                    wall_candidate_status='awaiting_visual_review', images=result['images'])
        write_json(r.observation_path, r.observation_packet)
    return result
