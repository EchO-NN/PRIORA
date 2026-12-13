"""Wrist target acquisition from calibrated optics, robot geometry and measured depth."""
import numpy as np
from ..io import InputError
from ..grasp_feedback import estimated_finger_joints
from .occlusion import robot_surfaces, rendered_robot_depth


CENTER_TOLERANCE = .10  # fraction of the full image dimension on each axis
WRIST_ROLL_TOLERANCE_DEG = 5.0  # IK and measured tracking tolerance around an upright image
MIN_VIEW_DISTANCE_M, MAX_VIEW_DISTANCE_M = .30, .40
NOMINAL_VIEW_DISTANCE_M = (MIN_VIEW_DISTANCE_M + MAX_VIEW_DISTANCE_M) / 2


def in_view_distance(distance, *, close_inspection=False):
    if close_inspection:
        return np.isfinite(distance) and distance > 1e-6
    return MIN_VIEW_DISTANCE_M - 1e-9 <= distance <= MAX_VIEW_DISTANCE_M + 1e-9


def optical_angles(camera):
    """World yaw, pitch and image roll (radians) for a CV right/down/forward camera."""
    right, down, forward = camera[:3, :3].T
    horizontal = np.hypot(*forward[:2])
    pitch = np.arctan2(forward[2], horizontal)
    if horizontal < 1e-7:
        # Looking straight up or down: use the current image right for heading.
        return np.array([np.arctan2(right[0], -right[1]), pitch, 0.])
    return np.array([np.arctan2(forward[1], forward[0]), pitch,
                     np.arctan2(right[2], -down[2])])


def check_wrist_pose(evidence, camera, target, *, close_inspection=False):
    _, pitch, roll = np.degrees(optical_angles(camera))
    distance = float(np.linalg.norm(camera[:3, 3] - target))
    in_range = in_view_distance(distance, close_inspection=close_inspection)
    result = dict(evidence, pitch_deg=round(float(pitch), 3), roll_deg=round(float(roll), 3),
                  target_distance_m=round(distance, 3), distance_in_range=bool(in_range))
    if not in_range or abs(roll) > WRIST_ROLL_TOLERANCE_DEG:
        issues = list(result.get('issues', []))
        if not issues and not (result.get('acquired') or result.get('predicted_clear')):
            issues.append(result['reason'])
        if not in_range:
            issues.append('wrist_outside_30_40_cm')
        if abs(roll) > WRIST_ROLL_TOLERANCE_DEG:
            issues.append('wrist_image_rolled')
        result.update(acquired=False, predicted_clear=False, reason=issues[0], issues=issues)
    return result

def projection(camera, intrinsic, shape, target):
    local = camera[:3,:3].T @ (np.asarray(target) - camera[:3,3])
    z = float(local[2])
    result = dict(depth_m=z, pixel=None, radius=float('inf'), centered=False, framed=False)
    if z <= 0:
        return result
    width, height = shape[1], shape[0]
    uv = (intrinsic @ local)[:2] / z
    center = np.array([width-1, height-1]) / 2
    # Reserve a border for the handle and its surroundings, not just its center.
    radius = float(np.max(np.abs((uv-center)/center)))
    centered = bool(np.all(np.abs(uv-center) <= CENTER_TOLERANCE*np.array([width,height])))
    return dict(depth_m=z, pixel=uv.tolist(), radius=radius, centered=centered, framed=.1<=z<=10 and radius<=.85)


def relation_points(features):
    """Two distinct, named surface anchors in environment coordinates."""
    if not isinstance(features, list) or len(features) != 2:
        raise InputError('Supply the two named surfaces whose relative position matters.')
    names, points = [], []
    for feature in features:
        if not isinstance(feature, dict) or not isinstance(feature.get('name'), str):
            raise InputError('Each feature needs a name and an observed XYZ.')
        name = feature['name'].strip().casefold()
        try:
            point = np.asarray(feature.get('xyz'), dtype=float)
        except (ValueError, TypeError) as exc:
            raise InputError('Invalid feature XYZ.') from exc
        if not name or name in names or point.shape != (3,) or not np.isfinite(point).all():
            raise InputError('Use distinct feature names and finite environment XYZ triples.')
        names.append(name)
        points.append(point)
    if np.array_equal(points[0], points[1]):
        raise InputError('Pick a distinct visible surface on each side of the relation.')
    return np.array(points)


def relation_framing(camera, intrinsic, shape, points):
    """Center the image-space extent. The space between features can be empty."""
    projected = [projection(camera, intrinsic, shape, point) for point in points]
    if any(item['pixel'] is None for item in projected):
        return dict(framed=False, both_in_frame=False, primary_centered=False, region_centered=False,
                    center_pixel=None, primary_offset_px=None, region_offset_px=None, center_offset=None)
    uv = np.array([item['pixel'] for item in projected])
    center = uv.mean(axis=0)
    size = np.array([shape[1], shape[0]])
    image_center = (size - 1) / 2
    offsets = np.array([uv[0], center]) - image_center
    # Each axis gets a tolerance of 10% of its full image dimension.
    errors = np.max(abs(offsets) / size, axis=1)
    primary_centered, region_centered = (bool(error <= CENTER_TOLERANCE) for error in errors)
    in_frame = all(item['framed'] for item in projected)
    return dict(framed=in_frame and primary_centered and region_centered, both_in_frame=in_frame,
                primary_centered=primary_centered, region_centered=region_centered,
                center_pixel=center.tolist(), primary_offset_px=offsets[0].tolist(),
                region_offset_px=offsets[1].tolist(), center_offset=float(max(errors)))


def image_shape(obs, camera):
    if camera in obs:
        return obs[camera].shape[:2]
    return obs[camera+'_depth_m'].shape


def relation_evidence(obs, arm, features, urdfs, episode, tick, *, measured):
    points = relation_points(features)
    cam = f'cam_{arm}_wrist'
    framing = relation_framing(obs[cam+'_T_environment_camera'], obs[cam+'_intrinsics_K'],
                               image_shape(obs, cam), points)
    evidence = [dict(name=f['name'], **target_evidence(obs, arm, point, urdfs, episode, tick,
                                                      measured=measured, require_center=False))
                for f, point in zip(features, points)]
    key = 'acquired' if measured else 'predicted_clear'
    both_clear = all(item.get(key, False) for item in evidence)
    passed = framing['framed'] and both_clear
    reasons = []
    if not framing['both_in_frame']:
        reasons.append('features_outside_working_field')
    if not (framing['primary_centered'] and framing['region_centered']):
        reasons.append('off_center')
    for item in evidence:
        if not item.get(key, False):
            reasons.append(f"{item['name']}: {item['reason']}")
    reason = (reasons[0] if reasons else
              'measured_both_features_visible_and_centered' if measured else 'predicted_both_clear_and_centered')
    return dict(**framing, acquired=bool(measured and passed), predicted_clear=bool(not measured and passed),
                reason=reason, issues=reasons, features=evidence)


def target_evidence(obs, arm, target, urdfs, episode, tick, *, measured, require_center=True):
    cam = f'cam_{arm}_wrist'
    k = obs[cam+'_intrinsics_K']
    depth = obs.get(cam+'_depth_m')
    height, width = image_shape(obs, cam)
    camera = obs[cam+'_T_environment_camera']
    result = projection(camera,k,(height,width),target)
    result.pop('radius')
    result.update(acquired=False, reason='target_outside_working_field')
    if not result['framed']:
        return result
    x,y = np.rint(result['pixel']).astype(int)
    # The camera sees a neighborhood of the requested 3D point, which can be
    # empty space inside a handle. Test the center ray and nearby real surfaces.
    radius = min(7, x, y, width-1-x, height-1-y)
    x0,y0=x-radius,y-radius
    local_k=k.copy()
    local_k[0,2]-=x0
    local_k[1,2]-=y0
    shape=(2*radius+1,2*radius+1)
    joints=estimated_finger_joints(obs)
    if not all(a in joints for a in ('left','right')):
        return dict(result,reason='finger_geometry_unavailable')
    # Target localization starts at 10 cm. The observer's own fingers can occlude
    # that target much closer to the lens, even in otherwise valid wrist RGB.
    model=rendered_robot_depth(list(robot_surfaces(urdfs,obs,joints)),local_k,camera,shape,near=0.)
    z=result['depth_m']
    margin=.004+.006*z
    mid=np.s_[max(0,radius-1):radius+2,max(0,radius-1):radius+2]
    if measured:
        center_value=float(depth[y,x])
        if np.isfinite(center_value) and center_value>0:
            result['raw_center_depth_m']=center_value
    if np.isfinite(model[radius,radius]):
        result['robot_center_depth_m']=float(model[radius,radius])
    if not np.all(model[mid]>z+margin):
        return dict(result,reason='robot_occludes_target')
    off_center = require_center and not result['centered']
    if not measured:
        return dict(result,reason='off_center' if off_center else 'predicted_robot_line_clear',
                    predicted_clear=not off_center)
    patch=depth[y0:y+radius+1,x0:x+radius+1]
    valid=np.isfinite(patch)&(patch>=.1)&(patch<=10)
    center=patch[mid][valid[mid]]
    if not len(center):
        raw_center=result.get('raw_center_depth_m')
        if raw_center is not None and raw_center<.1 and raw_center<z-margin:
            return dict(result,reason='near_field_foreground_blocks_target')
        return dict(result,reason='missing_target_depth')
    result['center_depth_m']=float(np.median(center))
    if result['center_depth_m'] < z-.025:
        return dict(result,reason='measured_foreground_blocks_target')
    support=valid & (abs(patch-z)<=.03) & (patch+margin<model)
    result['near_target_surface_pixels']=int(support.sum())
    if result['near_target_surface_pixels']<4:
        return dict(result,reason='no_local_surface_at_target_depth')
    return dict(result,acquired=not off_center,reason='off_center' if off_center else 'measured_target_region_visible')
