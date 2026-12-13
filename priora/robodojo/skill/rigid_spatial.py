"""Observation-only spatial geometry using known optics and fixed camera mounts.

No affine fitting, private scene poses, simulated calibration motions or action
execution occurs here. Every wrist transform is checked against the supplied
measured EEF pose and the fixed, episode-local camera mounting transform.
"""
import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

from ..camera_intrinsics import key as intrinsics_key, validate_k
from ..camera_geometry import from_observation as geometry_from_observation
from ..grounding import MODEL, depths
from ..dense_geometry import write_dense_geometry
from ..io import InputError, write_json
from ..teacher_history import recorded_rgbd
from .near_field_memory import NearFieldMemory

VERSION = 'rigid_spatial_v3'
GEOMETRY_VERSION = 'rigid_camera_geometry_v1'
DENSE_VERSION = 'dense_rgbd_xyz_v1'
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
ARMS = ('left', 'right')
SURFACE_WARNING = (
    'This is the currently visible surface point sampled from raw RGBD, not a grasp '
    'target or an EEF target. Contact offsets, approach direction, object identity, '
    'occlusion and reachability must be checked separately.'
)
ESTIMATE_WARNING = ('DA3 FT7 estimates depth from RGB. XYZ may be inaccurate, especially near '
                    'occlusion and edges. For visual alignment, prioritize the trajectory projection on RGB.')
ORIGIN_WARNING = (
    'This projects the measured link6/EEF coordinate origin, not a visible fingertip '
    'or gripper surface. In-frame projection does not establish visibility: another '
    'surface can occlude it. It is a computed prediction, not a new observation.'
)


class SurfaceDepthError(InputError):
    def __init__(self, message, hint):
        super().__init__(message)
        self.depth_hint = hint


class SurfaceCoverage:
    """Original-image pixels whose 3x3 raw-depth patch passes the surface test."""
    def __init__(self, depth):
        valid = np.isfinite(depth) & (depth >= .1) & (depth <= 10)
        low = minimum_filter(np.where(valid, depth, -np.inf), 3, mode='constant', cval=-np.inf)
        high = maximum_filter(np.where(valid, depth, np.inf), 3, mode='constant', cval=np.inf)
        self.valid = (high - low).astype(float) <= .02
        self.sent_overview = False
        self.samples = {}
        self.empty_boxes = []
        # Report broad holes compactly. Every included pixel fails the depth test.
        h, w = depth.shape
        for rows in np.array_split(np.arange(h), min(12, h)):
            empty = ~self.valid[rows[0]:rows[-1]+1].any(axis=0)
            edges = np.flatnonzero(np.diff(np.r_[False, empty, False]))
            if edges.size:
                start, stop = max(edges.reshape(-1, 2), key=lambda pair: pair[1] - pair[0])
                if stop - start >= max(8, w//16):
                    self.empty_boxes.append([int(start), int(rows[0]), int(stop-1), int(rows[-1])])

    def hint(self, camera, step, u, v):
        radius = 8
        x0, y0 = max(0, u-radius), max(0, v-radius)
        yy, xx = np.nonzero(self.valid[y0:v+radius+1, x0:u+radius+1])
        xx, yy = xx + x0, yy + y0
        d2 = (xx-u)**2 + (yy-v)**2
        nearby = np.argsort(d2, kind='stable')[:2]
        return dict(camera=camera, step_id=step, requested_pixel=[u,v],
                    no_depth_boxes_xyxy=self.empty_boxes,
                    nearby_depth_valid_pixels=[[int(xx[i]),int(yy[i])] for i in nearby if d2[i] <= radius**2],
                    recent_surface_samples=list(self.samples.values())[-4:])


def rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-3:
        raise InputError('Invalid measured unit wxyz quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def transform(value, name):
    """Validate an SE(3) transform rather than silently repair a bad matrix."""
    try:
        t = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise InputError(f'{name}: invalid rigid transform') from error
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise InputError(f'{name}: invalid rigid transform')
    r = t[:3, :3]
    if (not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=2e-5, rtol=0)
            or not np.isclose(np.linalg.det(r), 1, atol=2e-5, rtol=0)):
        raise InputError(f'{name}: matrix must be a proper rigid transform')
    return t


def measured_eef(packet, arm):
    try:
        pose = packet['current_eef'][arm]
        p = np.asarray(pose['position'], dtype=float)
        r = rotation(pose['quaternion_wxyz'])
        opening = float(pose['gripper_opening_command'])
    except InputError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise InputError(f'{arm}: measured EEF pose is required') from error
    if p.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(opening):
        raise InputError(f'{arm}: invalid measured EEF pose/opening')
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t, opening


def inverse(t):
    result = np.eye(4)
    result[:3, :3] = t[:3, :3].T
    result[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return result


def point(t, p):
    return t[:3, :3] @ p + t[:3, 3]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class RigidSpatial:
    def __init__(self, output):
        self.output = Path(output).resolve()
        self.directory = self.output/'spatial'
        self.directory.mkdir(exist_ok=True)
        self.path = self.directory/'state.json'
        self.state = dict(version=VERSION, episode_id=None, calibration=None,
                          last_step=None, last_observation_fingerprint=None,
                          landmarks={}, event_count=0,
                          scope='known fixed camera mounts plus current measured EEF poses; no fitted extrinsics')
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            if self.state.get('version') != VERSION:
                raise InputError('Spatial state version mismatch; use a fresh episode directory')
        self.near_field = NearFieldMemory(self.output)
        self._coverage_identity = None
        self._coverage_by_camera = {}

    def _save(self):
        write_json(self.path, self.state)

    @staticmethod
    def _key(camera, arm, landmark):
        if camera not in CAMERAS or arm not in ARMS:
            raise InputError('Unknown camera or arm')
        if not isinstance(landmark, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', landmark):
            raise InputError('Use a stable 1..64 character landmark name (letters/digits/_/-)')
        return '/'.join((camera, arm, landmark))

    def _packet(self, rollout, observation_path):
        expected = getattr(rollout, 'observation_path', None)
        if expected is None or Path(observation_path).resolve() != Path(expected).resolve():
            raise InputError('Spatial tools require the latest acknowledged observation_path')
        path = Path(expected).resolve()
        if not path.is_relative_to(self.output/'observations'):
            raise InputError('Observation is outside this episode')
        packet = json.loads(path.read_text())
        if packet.get('episode_id') != rollout.episode or packet.get('step_id') != rollout.tick:
            raise InputError('Observation episode/step mismatch')
        arrays = Path(packet['arrays_path']).resolve()
        if arrays.parent != path.parent or not arrays.is_relative_to(self.output/'observations'):
            raise InputError('Arrays must belong to the current observation in this episode')
        return packet, arrays

    def _geometry(self, packet, *, read_only=False):
        """Freeze calibration, check pose freshness and recompute dynamic transforms."""
        episode, step = packet.get('episode_id'), packet.get('step_id')
        if not isinstance(episode, str) or not episode or type(step) is not int or step < 0:
            raise InputError('Valid observation episode/step identity is required')
        if self.state['episode_id'] not in (None, episode):
            raise InputError('Spatial memory cannot cross episodes')
        geometry = packet.get('camera_geometry')
        if not isinstance(geometry, dict) or geometry.get('version') != GEOMETRY_VERSION:
            raise InputError('Known rigid camera geometry is required; no affine fallback')
        if geometry.get('episode_id') != episode or geometry.get('step_id') != step:
            raise InputError('Camera geometry episode/step mismatch or stale transforms')
        rig_id = geometry.get('rig_id')
        if not isinstance(rig_id, str) or not rig_id:
            raise InputError('Camera rig identity is required')
        cameras = geometry.get('cameras', {})
        if set(cameras) != set(CAMERAS):
            raise InputError('All three rigid camera transforms are required')
        eef = {arm: measured_eef(packet, arm) for arm in ARMS}
        frames, calibration = {}, dict(rig_id=rig_id, cameras={})
        intrinsics = packet.get('camera_intrinsics', {})
        for camera in CAMERAS:
            desc = cameras[camera]
            try:
                kdesc = intrinsics[camera]
                k = validate_k(kdesc['K'])
                size = kdesc['original_size_wh']
                if (not isinstance(size, list) or len(size) != 2
                        or any(type(x) is not int or x <= 0 for x in size)):
                    raise ValueError('invalid original calibrated resolution')
            except (KeyError, TypeError, ValueError) as error:
                raise InputError(f'{camera}: valid calibrated intrinsics are required') from error
            supplied = transform(desc.get('T_environment_camera'), camera)
            parent = desc.get('parent_frame')
            source = desc.get('source')
            if not source:
                raise InputError(f'{camera}: calibration source is required')
            if camera == 'cam_high':
                if parent != 'environment' or desc.get('T_eef_camera') is not None:
                    raise InputError('Head camera must have a fixed environment mounting transform')
                fixed = supplied
                current = supplied
            else:
                arm = 'left' if camera == 'cam_left_wrist' else 'right'
                if parent != arm+'_eef':
                    raise InputError(f'{camera}: incorrect camera-bearing EEF frame')
                fixed = transform(desc.get('T_eef_camera'), camera+' fixed mount')
                current = eef[arm][0] @ fixed
                if not np.allclose(current, supplied, atol=2e-5, rtol=0):
                    raise InputError(f'{camera}: stale transform disagrees with current measured EEF and fixed mount')
            if 'T_camera_environment' in desc and not np.allclose(
                    transform(desc['T_camera_environment'], camera+' inverse'), inverse(current), atol=2e-5, rtol=0):
                raise InputError(f'{camera}: inconsistent inverse camera transform')
            calibration['cameras'][camera] = dict(parent_frame=parent, fixed_transform=fixed.tolist(),
                K=k.tolist(), original_size_wh=size, source=source,
                intrinsics_source=kdesc.get('source', 'supplied camera intrinsics'))
            frames[camera] = dict(T_environment_camera=current, T_camera_environment=inverse(current),
                                 K=k, size=size, source=source,
                                 intrinsics_source=kdesc.get('source', 'supplied camera intrinsics'))
        frozen = self.state['calibration']
        # Known mounts and optics are immutable within an episode. Tolerances
        # allow numerical serialization noise, never a changed rig or optics.
        if frozen is not None:
            if frozen['rig_id'] != rig_id:
                raise InputError('Camera rig identity changed within the episode')
            for camera in CAMERAS:
                old, new = frozen['cameras'][camera], calibration['cameras'][camera]
                if (any(old[k] != new[k] for k in ('parent_frame', 'original_size_wh', 'source', 'intrinsics_source'))
                        or not np.allclose(old['K'], new['K'], atol=1e-7, rtol=0)
                        or not np.allclose(old['fixed_transform'], new['fixed_transform'], atol=2e-6, rtol=0)):
                    raise InputError(f'{camera}: frozen camera calibration changed within the episode')
                # Always compute from frozen parameters, not the caller's copy.
                fixed = np.asarray(old['fixed_transform'])
                current = fixed if camera == 'cam_high' else eef['left' if camera == 'cam_left_wrist' else 'right'][0] @ fixed
                frames[camera].update(T_environment_camera=current, T_camera_environment=inverse(current), K=np.asarray(old['K']))
        if read_only:
            return frames, eef
        observation_hash = fingerprint(dict(episode=episode, step=step,
            measured_eef=packet['current_eef'], calibration=calibration,
            matrices={camera: frames[camera]['T_environment_camera'].tolist() for camera in CAMERAS}))
        if self.state['last_step'] is not None:
            if step < self.state['last_step']:
                raise InputError('Stale observation step cannot update rigid spatial memory')
            if step == self.state['last_step'] and observation_hash != self.state['last_observation_fingerprint']:
                raise InputError('Measured geometry changed without a new observation step')
        self.state.update(episode_id=episode, calibration=frozen or copy.deepcopy(calibration),
                          last_step=step, last_observation_fingerprint=observation_hash)
        self._save()
        return frames, eef

    @staticmethod
    def _projection(frame, environment_point):
        camera_point = point(frame['T_camera_environment'], np.asarray(environment_point))
        z = float(camera_point[2])
        pixel = None
        inside = False
        if z > 0:
            p = frame['K'] @ camera_point
            pixel = (p[:2]/p[2]).tolist()
            inside = bool(0 <= pixel[0] < frame['size'][0] and 0 <= pixel[1] < frame['size'][1])
        return dict(pixel=pixel, optical_depth_m=z, in_front=z > 0,
                    within_depth_range=0.1 <= z <= 10, in_image=inside,
                    usable=inside and 0.1 <= z <= 10,
                    visibility='unknown; geometric projection does not prove lack of occlusion')

    @staticmethod
    def _dense_descriptor(packet, arrays, camera, frame):
        if 'dense_geometry' not in packet:
            return None
        dense = packet['dense_geometry']
        if not isinstance(dense, dict) or camera not in dense or not isinstance(dense[camera], dict):
            raise InputError(f'{camera}: declared dense geometry is missing')
        desc = dense[camera]
        expected = dict(version=DENSE_VERSION, camera=camera, episode_id=packet['episode_id'],
                        step_id=packet['step_id'], rig_id=packet['camera_geometry']['rig_id'],
                        xyz_key='xyz_environment', valid_key='valid', dtype='float32',
                        units='meters', frame='environment_origin',
                        original_size_wh=frame['size'], shape=[frame['size'][1], frame['size'][0], 3])
        if any(desc.get(key) != value for key, value in expected.items()):
            raise InputError(f'{camera}: dense geometry descriptor identity or geometry mismatch')
        try:
            path = Path(desc['path']).resolve()
        except (KeyError, TypeError, ValueError) as error:
            raise InputError(f'{camera}: dense geometry file path is required') from error
        if path.parent != Path(arrays).resolve().parent:
            raise InputError('Dense geometry must belong to the current observation directory')
        return dict(desc, path=str(path))

    @staticmethod
    def _cached_point(desc, frame, camera, u, v, recomputed):
        try:
            with np.load(desc['path'], allow_pickle=False) as data:
                for key in ('version', 'camera', 'episode_id', 'step_id', 'rig_id'):
                    if key not in data or data[key].shape != () or data[key].item() != desc[key]:
                        raise InputError(f'{camera}: dense archive identity mismatch for {key}')
                if any(key not in data for key in ('xyz_environment', 'valid', 'K', 'T_environment_camera')):
                    raise InputError(f'{camera}: incomplete dense coordinate archive')
                xyz, valid = data['xyz_environment'], data['valid']
                if (xyz.shape != tuple(desc['shape']) or xyz.dtype != np.float32
                        or valid.shape != tuple(desc['shape'][:2]) or valid.dtype != np.bool_):
                    raise InputError(f'{camera}: dense matrix shape or dtype mismatch')
                if (data['K'].shape != (3, 3) or not np.allclose(data['K'], frame['K'], atol=1e-7, rtol=0)
                        or data['T_environment_camera'].shape != (4, 4)
                        or not np.allclose(data['T_environment_camera'], frame['T_environment_camera'], atol=2e-5, rtol=0)):
                    raise InputError(f'{camera}: dense archive calibration disagrees with current geometry')
                cached = xyz[v, u].astype(np.float64)
                if not bool(valid[v, u]) or not np.isfinite(cached).all():
                    raise InputError(f'{camera}: dense surface pixel is invalid')
                if not np.allclose(cached, recomputed, atol=1e-5, rtol=0):
                    raise InputError(f'{camera}: dense surface point disagrees with current raw depth and calibration')
        except InputError:
            raise
        except (OSError, ValueError, KeyError) as error:
            raise InputError(f'{camera}: invalid dense coordinate archive') from error
        return cached

    def _surface(self, arrays, camera, pixel, frame, eef, packet, landmark, *, historical=False, rollout=None):
        try:
            uv = np.asarray(pixel, dtype=float)
        except (ValueError, TypeError) as error:
            raise InputError('pixel must contain finite original-resolution [u,v]') from error
        if uv.shape != (2,) or not np.isfinite(uv).all():
            raise InputError('pixel must contain finite original-resolution [u,v]')
        predicted = packet.get('pixel_depth') == MODEL
        w, h = frame['size']
        if np.any(uv < 1) or uv[0] >= w-1 or uv[1] >= h-1:
            raise InputError('Surface pixel must have a one-pixel image margin')
        u, v = np.rint(uv).astype(int)
        if not (1 <= u < w-1 and 1 <= v < h-1):
            raise InputError('Surface pixel must have a one-pixel image margin')
        with np.load(arrays, allow_pickle=False) as data:
            if camera not in data or intrinsics_key(camera) not in data:
                raise InputError('Archived RGB and camera intrinsics are required')
            rgb = data[camera]
            if not np.allclose(data[intrinsics_key(camera)], frame['K'], atol=1e-7, rtol=0):
                raise InputError('Archived RGB camera intrinsics disagree with observation')
            if predicted:
                depth = depths(rollout, packet['step_id'], data, 'spatial_query')[camera+'_depth_m']
            elif camera+'_depth_m' in data:
                depth = data[camera+'_depth_m']
            else:
                raise InputError('Raw aligned depth missing from archive without FT7 provider')
        h, w = rgb.shape[:2]
        if list(frame['size']) != [w, h]:
            raise InputError('RGB geometry differs from calibrated original resolution')
        if depth.shape == (h, w, 1):
            depth = depth[..., 0]
        if depth.shape != (h, w):
            raise InputError('RGB/depth image geometry mismatch')
        if historical:
            coverage = SurfaceCoverage(depth)
        else:
            identity = (packet['episode_id'], packet['step_id'], arrays, arrays.stat().st_mtime_ns)
            if identity != self._coverage_identity:
                self._coverage_identity = identity
                self._coverage_by_camera.clear()
            if camera not in self._coverage_by_camera:
                self._coverage_by_camera[camera] = SurfaceCoverage(depth)
            coverage = self._coverage_by_camera[camera]
        patch = depth[v-1:v+2, u-1:u+2]
        if not coverage.valid[v, u]:
            outside = not np.isfinite(patch).all() or np.any(patch < .1) or np.any(patch > 10)
            message = ('Invalid/out-of-range depth in the 3x3 patch'
                       if outside else 'Depth edge/discontinuity in the 3x3 patch')
            raise SurfaceDepthError(message, coverage.hint(camera, packet['step_id'], int(u), int(v)))
        z = float(depth[v, u])
        camera_point = z * np.linalg.solve(frame['K'], [u, v, 1])
        environment_point = point(frame['T_environment_camera'], camera_point)
        dense = None if predicted else self._dense_descriptor(packet, arrays, camera, frame)
        if predicted:
            source = dict(kind='estimated_depth_backprojection', model=MODEL, step_id=packet['step_id'])
        elif dense is not None:
            environment_point = self._cached_point(dense, frame, camera, u, v, environment_point)
            source = dict(kind='cached_dense_xyz', path=dense['path'], xyz_key=dense['xyz_key'],
                          valid_key=dense['valid_key'], matrix_index_vu=[int(v), int(u)],
                          version=DENSE_VERSION, sample_checked_against_raw_depth=True)
        else:
            source = dict(kind='raw_depth_backprojection', arrays_path=str(arrays),
                          reason='No dense geometry cache was supplied for this observation')
        coverage.samples[(int(u), int(v))] = dict(landmark=landmark, pixel=[int(u), int(v)],
            environment_xyz_m=np.round(environment_point, 3).tolist())
        overview = {}
        if not coverage.sent_overview and coverage.empty_boxes:
            overview['no_depth_boxes_xyxy'] = coverage.empty_boxes
            coverage.sent_overview = True
        return dict(**overview, requested_pixel=uv.tolist(), sampled_pixel=[int(u), int(v)],
                    pixel_sampling='nearest original pixel; backprojection uses sampled_pixel',
                    optical_depth_m=z, camera_position_m=camera_point.tolist(),
                    environment_position_m=environment_point.tolist(),
                    eef_positions_m={arm: point(inverse(eef[arm][0]), environment_point).tolist() for arm in ARMS},
                    depth_patch_span_m=float(np.ptp(patch)), geometry_source=source,
                    warning=ESTIMATE_WARNING if predicted else SURFACE_WARNING)

    def summary(self, packet):
        frames, eef = self._geometry(packet)
        cameras = {}
        for camera, frame in frames.items():
            cameras[camera] = dict(T_environment_camera=frame['T_environment_camera'].tolist(),
                T_camera_environment=frame['T_camera_environment'].tolist(),
                K=frame['K'].tolist(), original_size_wh=frame['size'],
                measured_eef_origin_projections={arm: self._projection(frame, eef[arm][0][:3, 3]) for arm in ARMS})
        result = dict(version=VERSION, usable=True, episode_id=packet['episode_id'],
            step_id=packet['step_id'], rig_id=self.state['calibration']['rig_id'],
            state_path=str(self.path), cameras=cameras,
            registered_landmarks=list(self.state['landmarks']),
            note='Camera mounting transforms and intrinsics are fixed for this episode. Wrist poses are recomputed '
                 'from the current measured EEF poses. No online affine calibration is fitted.',
            origin_warning=ORIGIN_WARNING, surface_warning=ESTIMATE_WARNING if packet.get('pixel_depth') == MODEL else SURFACE_WARNING)
        if 'dense_geometry' in packet:
            arrays = Path(packet['arrays_path']).resolve()
            if not arrays.is_relative_to(self.output/'observations'):
                raise InputError('Dense geometry observation must belong to this episode')
            result['dense_geometry'] = {
                camera: self._dense_descriptor(packet, arrays, camera, frame)
                for camera, frame in frames.items()}
            result['dense_geometry_note'] = (
                'Dense XYZ matrices are stored as per-camera NPZ files, not expanded into model text. '
                'spatial_query samples the cached surface XYZ and checks its identity, calibration, '
                'validity and agreement with current raw depth. Surface points are not grasp targets.')
        result['near_field_memory'] = self.near_field.summary(packet)
        write_json(self.directory/'latest.json', result)
        return result

    def remember(self, rollout, *, observation_path, camera, label, pixel, radius):
        """Store local scene evidence, independently of rigid robot registration."""
        packet, _ = self._packet(rollout, observation_path)
        self._geometry(packet)
        return self.near_field.remember(packet, camera=camera, label=label,
                                        pixel=pixel, radius=radius, rollout=rollout)

    def recall(self, rollout, *, observation_path, memory_id):
        """Read dated evidence without promoting it to current sensor geometry."""
        packet, _ = self._packet(rollout, observation_path)
        self._geometry(packet)
        return self.near_field.recall(packet, memory_id=memory_id)

    def _recorded_frame(self, rollout, current, step, camera):
        directory = self.directory/'history'/f'{step:06d}'/camera
        manifest = directory/'frame.json'
        arrays, rgb = directory/'rgbd.npz', directory/'rgb.png'
        predicted = current.get('pixel_depth') == MODEL
        if predicted:
            arrays = directory/'rgb_frames.npz'
        if manifest.is_file():
            packet = json.loads(manifest.read_text())
            if packet.get('pixel_depth') != current.get('pixel_depth'):
                raise InputError('Recorded frame has a different depth source')
            if (packet['episode_id'], packet['step_id'], packet['camera']) != (rollout.episode, step, camera):
                raise InputError('Recorded frame identity mismatch')
            return packet, arrays, rgb, manifest
        if predicted:
            receipt = rollout._rpc('recorded_rgb', source_step=step, camera=camera)
        elif rollout.meta.get('provides_recorded_rgbd'):
            receipt = rollout._rpc('recorded_rgbd', source_step=step, camera=camera)
        else:
            # Older simulator builds already wrote these files in the shared episode directory.
            if not re.fullmatch(r'[A-Za-z0-9_-]+', rollout.episode):
                raise InputError('Invalid recorded episode identity')
            receipt = recorded_rgbd(self.output.parent/'sim'/rollout.episode, rollout.tick, step, camera)
        if not receipt['available']:
            raise InputError(receipt['reason'])
        if (receipt['episode_id'], receipt['step_id'], receipt['camera']) != (rollout.episode, step, camera):
            raise InputError('Simulator returned a different historical observation')
        obs = receipt['arrays']
        try:
            geometry = geometry_from_observation(obs, rollout.meta['camera_calibration'], rollout.episode, step, required=True)
            if geometry['rig_id'] != current['camera_geometry']['rig_id']:
                raise InputError('Recorded geometry uses a different camera rig')
            intrinsics = current['camera_intrinsics']  # optics are fixed; check against the archived K
            if not np.allclose(obs[intrinsics_key(camera)], intrinsics[camera]['K'], atol=1e-7, rtol=0):
                raise InputError('Recorded camera intrinsics disagree with this episode')
            poses = {arm: dict(position=obs['eef_positions'][i].tolist(),
                         quaternion_wxyz=obs['eef_quaternions_wxyz'][i].tolist(),
                         gripper_opening_command=float(obs['states'][i*7+6])) for i, arm in enumerate(ARMS)}
            packet = dict(episode_id=rollout.episode, step_id=step, camera=camera, camera_geometry=geometry,
                          camera_intrinsics=intrinsics, current_eef=poses)
            self._geometry(packet, read_only=True)
            if predicted:
                packet['pixel_depth'] = MODEL
            else:
                packet['dense_geometry'] = write_dense_geometry(directory, obs, intrinsics, geometry, cameras=(camera,))
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise InputError(f'Invalid recorded camera geometry: {error}') from error
        directory.mkdir(parents=True, exist_ok=True)
        fields = ((*CAMERAS, 'eef_positions', 'eef_quaternions_wxyz', intrinsics_key(camera)) if predicted
                  else (camera, camera+'_depth_m', intrinsics_key(camera)))
        np.savez_compressed(arrays, **{k: obs[k] for k in fields})
        Image.fromarray(obs[camera]).save(rgb)
        write_json(manifest, packet)
        return packet, arrays, rgb, manifest

    def query(self, rollout, *, observation_path, camera, arm, pixel=None, landmark=None, step_id=None):
        if pixel is not None and (not isinstance(pixel, list) or len(pixel) not in (0, 2)):
            raise InputError('pixel must be [] for EEF-origin projection or [u,v] for a visible surface')
        if pixel is None and step_id is None:
            raise InputError('Supply pixel, or specify a step_id to inspect the recorded RGB frame')
        if step_id is not None and (type(step_id) is not int or not 0 <= step_id <= rollout.tick):
            raise InputError('step_id must be an acknowledged control step from this episode')
        if pixel or pixel is None:
            if landmark is None:
                landmark = 'surface'
            elif isinstance(landmark, str):
                landmark = re.sub(r'\s+', '_', landmark.strip())
        key = self._key(camera, arm, landmark)
        packet, arrays = self._packet(rollout, observation_path)
        if step_id is not None and (step_id != rollout.tick or pixel is None):
            if pixel == []:
                raise InputError('Historical queries accept [u,v], or omit pixel to view the frame')
            packet, arrays, rgb, manifest = self._recorded_frame(rollout, packet, step_id, camera)
            frames, eef = self._geometry(packet, read_only=True)
            evidence = dict(episode_id=rollout.episode, step_id=step_id, current_step_id=rollout.tick,
                camera=camera, source_frame_path=str(manifest), rgb_path=str(rgb),
                original_size_wh=frames[camera]['size'])
            if packet.get('pixel_depth') == MODEL:
                if pixel is None:
                    return dict(evidence, kind='recorded_rgb_frame', images=[dict(camera=camera, path=str(rgb),
                        step_id=step_id, recorded_rgb=True)])
            else:
                evidence.update(rgbd_path=str(arrays), raw_depth_key=camera+'_depth_m',
                                dense_xyz_path=packet['dense_geometry'][camera]['path'])
            if pixel is None:
                return dict(evidence, kind='recorded_rgbd_frame', images=[dict(camera=camera, path=str(rgb),
                    step_id=step_id, recorded_rgbd=True)])
            surface = self._surface(arrays, camera, pixel, frames[camera], eef, packet, landmark, historical=True, rollout=rollout)
            surface['warning'] += ' Visible surface and EEF frames at the source step. Verify that the object has stayed put before using this coordinate now.'
            return dict(evidence, usable=True, kind='historical_visible_surface_point', **surface)
        frames, eef = self._geometry(packet)
        frame = frames[camera]
        identity = dict(version=VERSION, key=key, camera=camera,
            episode_id=packet['episode_id'], step_id=packet['step_id'],
            rig_id=self.state['calibration']['rig_id'], observation_path=str(observation_path))
        if pixel:
            return dict(identity, usable=True, kind='visible_surface_point',
                        **self._surface(arrays, camera, pixel, frame, eef, packet, landmark, rollout=rollout))
        result = dict(identity, kind='measured_eef_origin_projection', arm=arm,
            environment_position_m=eef[arm][0][:3, 3].tolist(),
            **self._projection(frame, eef[arm][0][:3, 3]), warning=ORIGIN_WARNING)
        item = self.state['landmarks'].get(key)
        if item:
            if abs(eef[arm][1]-item['gripper_opening_command']) > 1e-6:
                result['registered_landmark_projection'] = dict(usable=False,
                    reason='gripper opening changed; rigid fingertip registration may no longer apply')
            else:
                position = point(eef[arm][0], np.asarray(item['local_eef_position_m']))
                result['registered_landmark_projection'] = dict(
                    **self._projection(frame, position), environment_position_m=position.tolist(),
                    recorded_at_step=item['step_id'], warning=item['registration_assumption'],
                    evidence_observation_path=item['observation_path'])
        return result


# Preserve the runtime constructor API while changing its implementation/version.
OnlineSpatial = RigidSpatial
