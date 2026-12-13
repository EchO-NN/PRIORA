"""Remove measured X5 visual surfaces and reproject synchronous wrist RGB-D."""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation

from ..camera_geometry import pose_matrix
from ..grasp_feedback import measured_finger_joints
from ..robodojo_server.kinematics import ArmFK
from .interarm import _origin
from .ray_visibility import covered_rays, EPS

NEAR, FAR = .1, 10.
ARMS = ('left', 'right')


@lru_cache(maxsize=4)
def _model(urdf):
    import trimesh
    import open3d as o3d

    root = ET.parse(urdf).getroot()
    edges = {j.find('child').get('link'): j for j in root.findall('joint')}
    fk = ArmFK(urdf, [f'joint{i}' for i in range(1, 7)])
    links = []
    solid_normals = {}
    for link in root.findall('link'):
        name = link.get('name')
        chain = []
        parent = name
        while parent in edges:
            j = edges[parent]
            axis = j.find('axis')
            chain.append((j.get('name'), j.get('type'), _origin(j),
                          np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else None))
            parent = j.find('parent').get('link')
        if parent != 'base_link':
            raise ValueError('Unexpected visual mesh root')
        for shape in link.findall('visual'):
            mesh = shape.find('geometry/mesh')
            if mesh is None:
                raise ValueError('Expected X5 visual mesh')
            tri = trimesh.load(Path(urdf).parent / mesh.attrib['filename'], force='mesh', process=False)
            scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            local = _origin(shape)
            v = (tri.vertices * scale) @ local[:3, :3].T + local[:3, 3]
            scene = o3d.t.geometry.RaycastingScene(nthreads=2)
            scene.add_triangles(o3d.core.Tensor(v.astype('f4')), o3d.core.Tensor(tri.faces.astype('uint32')))
            if any(j[0] == 'joint4' for j in chain):
                # Weld STL vertices for the topology check, retaining the
                # original face order for the raycaster's primitive IDs.
                mesh = trimesh.Trimesh(v, tri.faces, process=False)
                mesh.merge_vertices()
                if mesh.is_volume:
                    solid_normals[scene] = np.asarray(mesh.face_normals)
            box = np.array(np.meshgrid(*zip(v.min(axis=0), v.max(axis=0)))).reshape(3,-1).T
            links.append((list(reversed(chain)), scene, box))
    return fk, links, solid_normals


def _positioned_meshes(urdfs, obs, fingers):
    for index, arm in enumerate(ARMS):
        fk, links, _ = _model(str(urdfs[arm]))
        q = obs['states'][7*index:7*index+6]
        base = (pose_matrix(obs['eef_positions'][index], obs['eef_quaternions_wxyz'][index])
                @ np.linalg.inv(fk.matrix(q)))
        joints = dict(zip(fk.names, q))
        joints.update(fingers[arm])
        for chain, scene, box in links:
            frame = base.copy()
            for name, kind, origin, axis in chain:
                frame = frame @ origin
                if kind == 'revolute':
                    frame[:3,:3] = frame[:3,:3] @ Rotation.from_rotvec(axis*joints[name]).as_matrix()
                elif kind == 'prismatic':
                    frame[:3,3] += frame[:3,:3] @ (axis*joints[name])
                elif kind != 'fixed':
                    raise ValueError('Unsupported joint '+kind)
            yield arm, chain, (frame, scene, box)


def robot_surfaces(urdfs, obs, fingers):
    for _, _, surface in _positioned_meshes(urdfs, obs, fingers):
        yield surface


@lru_cache(maxsize=8)
def _rays(shape, intrinsics):
    v,u = np.indices(shape)
    return np.stack([u,v,np.ones(shape)], axis=-1) @ np.linalg.inv(np.reshape(intrinsics,(3,3))).T


def rendered_robot_depth(surfaces, K, camera, shape, *, near=NEAR):
    import open3d as o3d
    result = np.full(shape, np.inf, dtype='f4')
    rays = _rays(shape, tuple(K.flatten()))
    for frame, scene, box in surfaces:
        to_cam = np.linalg.solve(camera, frame)
        corners = box @ to_cam[:3,:3].T + to_cam[:3,3]
        if corners[:,2].max() < near:
            continue
        h,w = shape
        x,y = 0,0
        if corners[:,2].min() > near:
            uvz = corners @ K.T
            uv = uvz[:,:2]/uvz[:,2,None]
            x,y = np.maximum(0,np.floor(uv.min(axis=0)).astype(int)-1)
            w,h = np.minimum([w,h],np.ceil(uv.max(axis=0)).astype(int)+2)
        if x>=w or y>=h:
            continue
        local = np.linalg.inv(to_cam)
        direction = rays[y:h,x:w] @ local[:3,:3].T
        origins = local[:3,3] + near*direction
        arguments = np.concatenate([origins, direction],axis=2).astype('f4')
        hits = scene.cast_rays(o3d.core.Tensor(arguments),nthreads=2)['t_hit'].numpy() + near
        np.minimum(result[y:h,x:w], hits, out=result[y:h,x:w])
    return result


CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
FUSION_VERSION = 'dibr_v7_distal_zbuffer'
VERIFIED_FUSION_VERSION = 'dibr_v6_ray_visibility'


def _valid(z):
    return np.isfinite(z) & (z >= NEAR) & (z <= FAR)


def _matched_robot_surface(z, model):
    # Near fingers can contaminate adjacent RGB pixels even when their own
    # depth is too close to use for constructing a scene point.
    both = np.isfinite(z) & (z > 0) & (z <= FAR) & np.isfinite(model)
    matched = np.zeros(z.shape, dtype=bool)
    matched[both] = np.abs(model[both] - z[both]) <= .004 + .006 * z[both]
    return matched


def _robot_mask(z, model, matched=None, rgb=None):
    if matched is None:
        matched = _matched_robot_surface(z, model)
    measured = np.isfinite(z) & (z > 0) & (z <= FAR)
    tolerance = .004 + .006 * np.where(measured, z, 0)
    observed_z = np.where(measured, z, 0)
    # At silhouettes a mesh and the RGB-D raster can disagree by one pixel.
    # Accept a neighboring robot depth only from an originally matched ray.
    # A distinctly closer surface on the current ray may be a held object.
    eligible = measured & ~(np.isfinite(model) & (observed_z < model - tolerance))
    supported = np.pad(np.where(matched, model, np.inf), 1, constant_values=np.inf)
    if rgb is not None:
        colors = np.pad(rgb.astype(np.int16), ((1, 1), (1, 1), (0, 0)), mode='edge')
    expanded = matched.copy()
    h, w = z.shape
    for y in range(3):
        for x in range(3):
            neighbor = supported[y:y+h, x:x+w]
            same_depth = measured & (np.abs(neighbor - observed_z) <= tolerance)
            expanded |= eligible & same_depth
            if rgb is not None:
                # A foreground finger can border a much deeper wrist link.
                # In this ambiguous case require color agreement with the
                # same depth-supported robot pixel before removing anything.
                rows, cols = np.nonzero(same_depth & ~eligible & ~expanded)
                difference = colors[rows+y, cols+x] - colors[rows+1, cols+1]
                similar = np.all(np.abs(difference) <= 24, axis=1)
                expanded[rows[similar], cols[similar]] = True
    return expanded


def _project_wrist(view, excluded, main_k, main_pose, holes):
    rgb, z, k, pose = view
    valid = _valid(z) & ~excluded
    if not valid.any():
        return
    rays = _rays(z.shape, tuple(k.flatten()))
    local = rays * np.where(valid, z, 0)[..., None]
    # Spread a sample over adjacent main pixels only in continuous source
    # neighborhoods. At object edges retain a single nearest-pixel sample.
    hi = maximum_filter(np.where(valid, z, np.inf), size=3)
    lo = minimum_filter(np.where(valid, z, -np.inf), size=3)
    smooth = valid & (hi - lo < .012 + .006 * z)
    dy, dx = np.gradient(local, axis=(0, 1))
    normal = np.cross(dx, dy)
    norm = np.linalg.norm(normal, axis=-1) * np.linalg.norm(rays, axis=-1)
    cos = abs(np.einsum('ijk,ijk->ij', normal, rays)) / np.maximum(norm, 1e-12)
    # An incidence/depth quality heuristic, not a calibrated noise model.
    quality = np.where(smooth, np.clip(cos, .1, 1), .1)[valid] / (.004 + .006*z[valid])**2
    to_main = np.linalg.solve(main_pose, pose)
    points = local[valid] @ to_main[:3, :3].T + to_main[:3, 3]
    front = _valid(points[:, 2])
    xyz = points[front]
    z_main = xyz[:, 2]
    uv = (xyz @ main_k.T)[:, :2] / z_main[:, None]
    base = np.floor(uv).astype(int)
    delta = uv - base
    nearest = (delta >= .5).astype(int)
    pixels, soft, quality = rgb[valid][front], smooth[valid][front], quality[front]
    h, w = holes.shape
    for oy, ox in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, y = base[:, 0] + ox, base[:, 1] + oy
        bilinear = np.abs(1 - ox - delta[:, 0]) * np.abs(1 - oy - delta[:, 1])
        weight = np.where(soft, bilinear, (nearest[:, 0] == ox) & (nearest[:, 1] == oy))
        i = np.flatnonzero((weight > .001) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
        i = i[holes[y[i], x[i]]]
        if i.size:
            yield y[i]*w + x[i], z_main[i], pixels[i], weight[i]*quality[i]


def _wrist_source_exclusion(z, model, mask, direct):
    # Reject measured points behind a robot mesh on the source ray.
    blocked = model < .994*z - .004
    # The color of the adjacent background pixel can include a finger.
    # A measured foreground object closer than those fingers stays eligible.
    edge_depth = minimum_filter(np.where(direct, z, np.inf), size=3, mode='constant', cval=np.inf)
    mixed = _valid(z) & (edge_depth <= 1.006*z + .004)
    return mask | blocked | mixed


def fuse(views, robot_depths, *, protected_main_depth=None, removable_solids=(), verify_main_ray=False):
    """Fill the selected visible main surfaces using non-robot wrist samples."""
    rgb, depth, k, main = views['cam_high']
    direct = {cam: _matched_robot_surface(view[1], robot_depths[cam]) for cam, view in views.items()}
    masks = {cam: _robot_mask(view[1], robot_depths[cam], direct[cam], rgb=view[0])
             for cam, view in views.items()}
    if protected_main_depth is not None:
        target = robot_depths['cam_high']
        # Preserve nearer links, including at the one-pixel silhouette expansion.
        protected = np.isfinite(protected_main_depth) & (protected_main_depth <= target)
        protected |= _matched_robot_surface(depth, protected_main_depth)
        valid_depth = np.isfinite(depth) & (depth > 0)
        tolerance = .004 + .006 * np.where(valid_depth, depth, 0)
        foreground = valid_depth & np.isfinite(target) & (depth < target - tolerance)
        masks['cam_high'] &= ~(protected | foreground)
    removed = masks['cam_high'] & _valid(depth)
    # Missing background depth is not a reason to repaint visible RGB.
    holes = removed if protected_main_depth is not None else removed | ~_valid(depth)
    closest = np.full(depth.size, np.inf)
    samples = []
    sources_for_visibility = []
    for bit, cam in enumerate(CAMERAS[1:]):
        if cam not in views:
            continue
        source_z = views[cam][1]
        if verify_main_ray:
            _, _, source_k, source_pose = views[cam]
            projection = source_k @ np.linalg.solve(source_pose, main)[:3]
            free_depth = np.where(_valid(source_z), np.minimum(source_z, robot_depths[cam]), 0.)
            sources_for_visibility.append((projection, free_depth))
        excluded = _wrist_source_exclusion(source_z, robot_depths[cam], masks[cam], direct[cam])
        for idx, z, pixels, weight in _project_wrist(views[cam], excluded, k, main, holes):
            np.minimum.at(closest, idx, z)
            samples.append((1 << bit, idx, z, pixels, weight))
    total = np.zeros(depth.size)
    colors = np.zeros((3, depth.size))
    depths = np.zeros(depth.size)
    sources = np.zeros(depth.size, dtype='uint8')
    farthest = np.zeros(depth.size)
    for bit, idx, z, pixels, weight in samples:
        # The original robot depth is deliberately absent from the Z-buffer.
        nearest = closest[idx]
        same = (z - nearest) <= .003 + .004 * nearest
        dst, weights = idx[same], weight[same]
        np.maximum.at(farthest, dst, z[same])
        np.add.at(total, dst, weights)
        np.add.at(depths, dst, z[same] * weights)
        for channel in range(3):
            np.add.at(colors[channel], dst, pixels[same, channel] * weights)
        np.bitwise_or.at(sources, dst, bit)
    candidate = (total > 0).reshape(depth.shape)
    ids = np.flatnonzero(candidate)
    # The main measurement certifies only the foreground up to its first
    # return. Invalid main depth provides no such prefix.
    start = np.where(removed.ravel()[ids], depth.ravel()[ids], NEAR)
    eligible = closest[ids] >= start - EPS
    if protected_main_depth is not None:
        eligible &= farthest[ids] < protected_main_depth.ravel()[ids]
    ids, start = ids[eligible], start[eligible]
    if verify_main_ray:
        rays = _rays(depth.shape, tuple(k.flatten())).reshape(-1, 3)[ids]
        visible = covered_rays(rays, start, np.maximum(start, farthest[ids]), main,
                               sources_for_visibility, removable_solids, NEAR)
        ids = ids[visible]
    filled = np.zeros(depth.shape, dtype=bool)
    filled.flat[ids] = True
    sources[~filled.ravel()] = 0
    out = rgb.copy()
    out[holes] = 0
    measured = depth.astype(np.float32, copy=True)
    measured[~_valid(depth)] = np.nan
    measured[holes] = np.nan
    used = filled.ravel()
    out[filled] = np.rint(colors[:, used].T / total[used, None]).clip(0, 255).astype(np.uint8)
    measured[filled] = depths[used] / total[used]
    result = dict(rgb=out, depth=measured, removed=removed, filled=filled,
                  unknown=holes & ~filled, unverified_ray=(candidate & ~filled) if verify_main_ray else np.zeros_like(holes),
                  source_bits=sources.reshape(depth.shape))
    for cam, mask in masks.items():
        result['robot_mask_' + cam] = mask
    return result


def _array_intrinsics(sensor_k):
    """Convert Isaac aperture coordinates to zero-based array pixel centres."""
    k = np.array(sensor_k, dtype=np.float64)
    k[:2, 2] -= .5
    return k


def _main_render_intrinsics(surfaces, k, camera, depth):
    """Resolve Isaac's square-pixel render vs SDK aperture K against measured robot depth."""
    if np.isclose(k[0,0], k[1,1]):
        return k
    square = k.copy()
    square[1,1] = k[0,0]
    stride = 4
    sample = depth[::stride, ::stride]
    models = []
    for candidate in (k, square):
        reduced = candidate.copy()
        reduced[:2] /= stride
        models.append(rendered_robot_depth(surfaces, reduced, camera, sample.shape, near=0.))
    common = _valid(sample) & np.isfinite(models[0]) & np.isfinite(models[1])
    if common.sum() >= 32:
        agreement = [_matched_robot_surface(sample[common], model[common]).mean() for model in models]
        if agreement[1] > agreement[0] + .1:
            return square
    return k


def reconstruct(obs, urdfs, arm, episode, tick, *, verify_main_ray=False):
    if arm not in ARMS:
        raise ValueError('Expected the left or right observing arm')
    fingers = measured_finger_joints(obs,episode,tick)
    if any(a not in fingers for a in ARMS):
        raise ValueError('Same-step measured finger travel is unavailable')
    target, protected = [], []
    for side, chain, surface in _positioned_meshes(urdfs, obs, fingers):
        # X5 joint4 drives the large motor/link4 at the end of the white forearm.
        # Its descendants include the wrist camera mount and both moving fingers.
        distal = side != arm and any(joint[0] == 'joint4' for joint in chain)
        (target if distal else protected).append(surface)
    if not target:
        raise ValueError('Operating-arm joint4 subtree missing from X5 visual meshes')
    surfaces = target + protected
    views, robot = {}, {}
    for cam in CAMERAS:
        rgb, depth, k, pose = (obs[cam+suffix] for suffix in ('','_depth_m','_intrinsics_K','_T_environment_camera'))
        k = _array_intrinsics(k)
        if cam == 'cam_high':
            k = _main_render_intrinsics(surfaces, k, pose, depth)
            protected_depth = rendered_robot_depth(protected, k, pose, depth.shape, near=0.)
            robot[cam] = rendered_robot_depth(target, k, pose, depth.shape, near=0.)
        else:
            robot[cam] = rendered_robot_depth(surfaces, k, pose, depth.shape, near=0.)
        views[cam] = rgb, depth, k, pose
    working_arm = 'right' if arm == 'left' else 'left'
    normals = _model(str(urdfs[working_arm]))[2]
    solids = [(frame, scene, normals[scene]) for frame, scene, _ in target if scene in normals]
    return fuse(views, robot, protected_main_depth=protected_depth, removable_solids=solids,
                verify_main_ray=verify_main_ray)
