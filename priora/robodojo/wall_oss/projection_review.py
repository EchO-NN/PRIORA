"""Inspect a frozen candidate in the current calibrated RGB before moving the robot."""
from pathlib import Path
import hashlib

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull, QhullError

from ..io import InputError
from ..realtime_monitor.projection import CAMERAS, draw_tip_reticle, measured_midpoint_pixels
from ..robodojo_server.action_edit_kinematics import transform
from ..robodojo_server.fingertips import predict_fingertips

ARMS = ('left', 'right')
PIXEL = dict(type='array', minItems=2, maxItems=2, items=dict(type='integer'))
FOCUS_SCHEMA = dict(type='object', additionalProperties=False,
    required=['arm','camera','contact_body','moving_feature','target','target_box'],
    properties=dict(arm=dict(type='string', enum=list(ARMS)), camera=dict(type='string', enum=list(CAMERAS)),
        contact_body=dict(type='string', enum=['gripper','held_object'],
                          description='Which body must align with the target at the checked step?'),
        moving_feature=dict(type='string', enum=['link7','link8','tip_center','held_point']),
        feature_camera=dict(type='string', enum=list(CAMERAS), description='View of the held feature; defaults to camera.'),
        moving_pixel=dict(**PIXEL, description='Native image pixel identifying the moving feature on the held object.'),
        surface_camera=dict(type='string', enum=list(CAMERAS), description='View supplying optional surface samples; defaults to feature_camera.'),
        surface_pixels=dict(type='array', minItems=3, maxItems=8, items=PIXEL,
                            description='Optional coplanar depth samples spanning the selected point. Omit for a single FT7 pixel estimate. Depth may be inaccurate.'),
        axis_from_pixel=dict(**PIXEL, description='Optional native pixel on the visible approach axis, pointing from this pixel toward the target center.'),
        target=dict(type='string', description='Name the actual mating feature or its immediate staging point. Box that location in the image without shifting for the grasp.'),
        target_box=dict(type='array', minItems=4, maxItems=4, items=dict(type='integer'),
                        description='Tight native RGB pixel rectangle [left,top,right,bottom] around that point.'),
        contact_step=dict(type='integer', minimum=1, description='One-based control to check. Default is the last.')))


def pixels(value, size, n):
    if not isinstance(value, list) or len(value) != n or any(type(v) != int or not 0 <= v < size[i%2] for i,v in enumerate(value)):
        raise InputError('Use integer native RGB pixels inside the named camera.')
    return value


def world_to_pixels(points, intrinsic, camera):
    local = (np.asarray(points)-camera[:3,3]) @ camera[:3,:3]
    uvw = local @ intrinsic.T
    uv = np.full((len(local),2), np.nan)
    np.divide(uvw[:,:2], uvw[:,2,None], out=uv, where=uvw[:,2,None] > 1e-8)
    return uv


def in_frame(p, size):
    return bool(np.all(np.isfinite(p)) and np.all(p >= 0) and np.all(p < size))


def surface_points(obs, cam, points):
    size = obs[cam].shape[1::-1]
    uv = np.array([pixels(p,size,2) for p in points])
    depth = obs.get(cam+'_depth_m')
    if depth is None:
        raise InputError('The selected surface view has no depth.')
    z = depth[uv[:,1], uv[:,0]]
    if not np.all((z >= .1) & (z <= 10)):
        raise InputError('Selected material has no reliable depth (0.1-10 m). Choose another RGB view.')
    rays = np.linalg.solve(obs[cam+'_intrinsics_K'],np.c_[uv,np.ones(len(uv))].T).T
    ext = obs[cam+'_T_environment_camera']
    return (rays*z[:,None]) @ ext[:3,:3].T + ext[:3,3]


def point_on_plane(obs, cam, center, surface_camera, samples):
    if not isinstance(samples,list) or not 3 <= len(samples) <= 8:
        raise InputError('Provide 3-8 estimated surface pixels for a plane estimate.')
    points = surface_points(obs,surface_camera,samples)
    mean = points.mean(axis=0)
    _, spans, axes = np.linalg.svd(points-mean,full_matrices=False)
    normal = axes[-1]
    if (spans[1] <= max(1e-6,0.05*spans[0])
            or np.max(np.abs((points-mean) @ normal)) > min(.002,.1*spans[1])):
        raise InputError('The support pixels must span one flat surface.')
    k, ext = obs[cam+'_intrinsics_K'], obs[cam+'_T_environment_camera']
    uv = world_to_pixels(points,k,ext)
    if not np.isfinite(uv).all():
        raise InputError('The selected surface is behind the feature camera.')
    try:
        edges = ConvexHull(uv).equations
    except QhullError as error:
        raise InputError('The estimated surface is edge-on or undersampled.') from error
    if np.max(edges[:,:2] @ center + edges[:,2]) > 1:
        raise InputError('The surface samples must surround the selected point in the feature view.')
    ray = ext[:3,:3] @ np.linalg.solve(k,[*center,1])
    origin = ext[:3,3]
    incidence = np.dot(ray,normal)
    if abs(incidence) < .05*np.linalg.norm(ray):
        raise InputError('The estimated surface is too edge-on in this view.')
    distance = np.dot(mean-origin,normal) / incidence
    if not np.isfinite(distance) or distance <= 0:
        raise InputError('The selected ray has no forward intersection with the estimated surface.')
    return origin + distance*ray


def feature_track(focus, obs, path, tips):
    cam, arm, feature = (focus.get(k) for k in ('camera','arm','moving_feature'))
    if cam not in CAMERAS or arm not in ARMS or not isinstance(focus.get('target'), str) or not focus['target'].strip():
        raise InputError('Name the working arm, current camera and visible contact target.')
    size = obs[cam].shape[1::-1]
    x0,y0,x1,y1 = pixels(focus.get('target_box'), size, 4)
    if x1 < x0 or y1 < y0:
        raise InputError('Target rectangle has inverted bounds.')
    step = focus.get('contact_step',len(path))
    if type(step) != int or not 1 <= step <= len(path):
        raise InputError('Contact step is outside the submitted action prefix.')
    body = focus.get('contact_body')
    if body not in ('gripper','held_object'):
        raise InputError('Specify contact_body: gripper for direct grasp/touch, held_object for object-to-target alignment.')
    if body == 'held_object' and feature not in ('held_point','opening_center'):
        raise InputError('Select the actual held feature with held_point.')
    if body == 'gripper' and feature not in ('link7','link8','tip_center'):
        raise InputError('For direct gripper contact select link7, link8, or tip_center.')
    if feature in ('link7','link8'):
        track = tips[arm][feature]
    elif feature == 'tip_center':
        track = (tips[arm]['link7'] + tips[arm]['link8']) / 2
    else:
        view = focus.get('feature_camera',cam)
        surface = focus.get('surface_camera',view)
        if view not in CAMERAS or surface not in CAMERAS:
            raise InputError('Choose a calibrated feature and surface camera.')
        center = pixels(focus.get('moving_pixel'),obs[view].shape[1::-1],2)
        # Older saved requests used a separate feature name for the plane estimator.
        if 'surface_pixels' in focus or feature == 'opening_center':
            point = point_on_plane(obs,view,center,surface,focus.get('surface_pixels'))
        else:
            if 'surface_camera' in focus:
                raise InputError('surface_camera requires surface_pixels.')
            point = surface_points(obs,view,[center])[0]
        i = ARMS.index(arm)
        local = np.linalg.solve(transform(obs['eef_positions'][i],obs['eef_quaternions_wxyz'][i]),np.r_[point,1.])
        track = [(transform(row[arm]['position'],row[arm]['quaternion_wxyz']) @ local)[:3] for row in path]
    return track, step


def stroke(draw, uv, size, color):
    for a,b in zip(uv,uv[1:]):
        if in_frame(a,size) and in_frame(b,size):
            draw.line((tuple(a),tuple(b)), fill=color,width=2)
    if in_frame(uv[-1],size):
        x,y = uv[-1]
        draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=1)


def alignment_guides(draw, uv, step, box, axis_from, size):
    """Image-plane offsets only. Draw thin open marks to preserve the contact pixels."""
    center = (np.array(box[:2])+box[2:])/2
    point = uv[step-1]
    stats = {}
    if axis_from is not None:
        start = np.array(pixels(axis_from,size,2))
        direction = center-start
        length = np.linalg.norm(direction)
        if length < 1:
            raise InputError('Pick a distinct point on the visible approach axis.')
        axis = direction/length
        draw.line((tuple(start),tuple(center)), fill='#14321b', width=3)
        draw.line((tuple(start),tuple(center)), fill='#7fff84', width=1)
        # Compare the intended approach with the last visible nonzero movement;
        # endpoint settling may repeat the same pose many times.
        if in_frame(point,size):
            for before in uv[:step-1][::-1]:
                if not in_frame(before,size):
                    break
                delta = point-before
                if np.linalg.norm(delta) >= 1:
                    cosine = np.dot(delta/np.linalg.norm(delta),axis)
                    stats['approach_angle_deg_2d'] = round(float(np.degrees(np.arccos(np.clip(cosine,-1,1)))),3)
                    break
    if in_frame(point,size):
        delta = center-point
        length = np.linalg.norm(delta)
        stats['offset_to_center_px'] = np.round(delta,3).tolist()
        for start in np.arange(0,length,6):
            a,b = (point+delta*t/length for t in (start,min(start+3,length)))
            draw.line((tuple(a),tuple(b)), fill='#202020',width=3)
            draw.line((tuple(a),tuple(b)), fill='white',width=1)
    x,y = center
    draw.ellipse((x-2,y-2,x+2,y+2),outline='#5dff57')
    return stats


def render(obs, geometry, path, focus, directory, observer=None, *, current_eef=None):
    if not path or not geometry or any(a not in geometry for a in ARMS):
        raise InputError('Current calibrated fingertip geometry is unavailable. No motion.')
    if focus is not None and (not isinstance(focus,dict) or (observer and focus.get('arm') == observer)):
        raise InputError('Select the operating arm for fine alignment.')
    tips = {}
    for arm in ARMS:
        rows = [predict_fingertips(row[arm],geometry[arm]) for row in path]
        tips[arm] = {f:np.array([row[f] for row in rows]) for f in ('link7','link8')}
    active = []
    for i,arm in enumerate(ARMS):
        start = transform(obs['eef_positions'][i], obs['eef_quaternions_wxyz'][i])
        opening = obs['states'][7*i+6]
        if arm != observer and any(
                not np.allclose(transform(row[arm]['position'],row[arm]['quaternion_wxyz']),start,atol=1e-6,rtol=0)
                or abs(row[arm]['gripper_opening']-opening)>1e-6 for row in path):
            active.append(arm)
    check = {}
    if focus is not None:
        track,step = feature_track(focus,obs,path,tips)
    working = [focus['arm']] if focus is not None else active or [a for a in ARMS if a != observer]
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    images = []
    visible = []
    for cam in CAMERAS:
        image = Image.fromarray(obs[cam]).convert('RGB')
        raw = image.copy()
        draw = ImageDraw.Draw(image)
        k, ext = obs[cam+'_intrinsics_K'], obs[cam+'_T_environment_camera']
        if (k.shape != (3,3) or ext.shape != (4,4) or not np.isfinite(k).all()
                or not np.isfinite(ext).all() or min(k[0,0],k[1,1]) <= 0):
            raise InputError('Invalid current camera calibration.')
        seen = set()
        for arm,color in zip(ARMS,('#00caff','#ff9c28')):
            if arm not in working:
                continue
            for points in tips[arm].values():
                uv = world_to_pixels(points,k,ext)
                stroke(draw,uv,image.size,color)
                if in_frame(uv[-1],image.size):
                    seen.add(arm)
        if set(working) == seen:
            visible.append(cam)
        if focus is not None:
            uv = world_to_pixels(track,k,ext)
            stroke(draw,uv,image.size,'#ff47d1')
        evidence_view = False
        if focus and focus['contact_body'] == 'held_object':
            view = focus.get('feature_camera',focus['camera'])
            if cam == view:
                x,y = focus['moving_pixel']
                draw.ellipse((x-4,y-4,x+4,y+4),outline='#ff47d1',width=2)
                evidence_view = True
            if 'surface_pixels' in focus and cam == focus.get('surface_camera',view):
                for x,y in focus['surface_pixels']:
                    draw.ellipse((x-2,y-2,x+2,y+2),outline='#9cf8ff')
                evidence_view = True
        if focus is not None and cam == focus['camera']:
            p = uv[step-1]
            box = focus['target_box']
            aligned = in_frame(p,image.size) and box[0]<=p[0]<=box[2] and box[1]<=p[1]<=box[3]
            draw.rectangle(tuple(box),outline='#5dff57',width=1)
            if in_frame(p,image.size):
                x,y=p
                draw.line((x-4,y,x+4,y),fill='#202020',width=3)
                draw.line((x,y-4,x,y+4),fill='#202020',width=3)
                draw.line((x-4,y,x+4,y),fill='white',width=1)
                draw.line((x,y-4,x,y+4),fill='white',width=1)
            guides = alignment_guides(draw,uv,step,box,focus.get('axis_from_pixel'),image.size)
            check = dict(**focus, checked_step=step, inside_target=bool(aligned), **guides,
                         projected_pixel=[round(float(v),3) for v in p] if in_frame(p,image.size) else None)
        centers = measured_midpoint_pixels(current_eef,np.linalg.inv(ext),k)
        for arm in working:
            draw_tip_reticle(draw,centers.get(arm),image.size)
        if focus is not None and cam == focus['camera']:
            # Place unmarked evidence beside its identical annotated crop.
            pad = max(20,(box[2]-box[0])//2,(box[3]-box[1])//2)
            lo,hi = np.array(box[:2]),np.array(box[2:])
            if in_frame(p,image.size) and np.all(np.maximum(lo-p,p-hi) <= 2*pad):
                lo = np.minimum(lo,np.floor(p).astype(int))
                hi = np.maximum(hi,np.ceil(p).astype(int))
            bounds = (max(0,lo[0]-pad),max(0,lo[1]-pad),min(image.width,hi[0]+pad+1),min(image.height,hi[1]+pad+1))
            left,right = raw.crop(bounds),image.crop(bounds)
            tile = Image.new('RGB',(2*left.width,left.height))
            tile.paste(left); tile.paste(right,(left.width,0))
            scale = max(1,min(4,640//tile.width))
            if scale > 1:
                tile = tile.resize((tile.width*scale,tile.height*scale),Image.Resampling.NEAREST)
            save_image(images,tile,cam,directory,'detail')
        if seen or cam == 'cam_high' or evidence_view or (focus and cam == focus['camera']):
            save_image(images,image,cam,directory,'trajectory')
    return images, visible, check


def save_image(images, image, camera, directory, kind):
    filename = directory / f'{camera}_{kind}.png'
    image.save(filename)
    images.append(dict(camera=camera,kind=kind,path=str(filename),
                       file_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
                       pixel_digest=hashlib.sha256(image.tobytes()).hexdigest()))
