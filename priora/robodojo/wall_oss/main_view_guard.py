"""Keep the observing arm clear of the main camera's lines to the task region."""
import numpy as np
from scipy.spatial.transform import Rotation

from .interarm import _link_boxes


# Guard the nearby rim/surface as well as the selected pixel. The margin also
# accommodates tracking error and the spacing between adjacent rays.
PADDING_M = .025


def sightline_offset(position, eye, target):
    segment = target - eye
    t = np.clip(np.dot(position-eye, segment) / max(segment @ segment, 1e-12), 0., 1.)
    return position - (eye + t*segment)


def sightline_distance(position, eye, target):
    return float(np.linalg.norm(sightline_offset(position, eye, target)))


class MainViewGuard:
    def __init__(self, camera, points, robot, root, *, wrist_center=None, clearance_floor=None):
        points = np.asarray(points, float)
        if points.shape not in ((1, 3), (2, 3)) or not np.isfinite(points).all():
            raise ValueError('Expected one or two finite main-view anchors')
        self.eye = np.asarray(camera, float)[:3, 3]
        if np.any(np.linalg.norm(points-self.eye,axis=1)>10.):
            raise ValueError('Main-view anchor beyond the calibrated depth range')
        span = np.linalg.norm(points[-1] - points[0])
        samples = 1 + int(np.ceil(span / .01))
        self.rays = np.linspace(points[0], points[-1], samples) - self.eye
        self.root = root
        self.target = points.mean(axis=0)
        self.wrist_center = wrist_center
        if clearance_floor is not None and (not callable(wrist_center) or not np.isfinite(clearance_floor)):
            raise ValueError('Outward path checking requires wrist FK and a finite starting clearance')
        self.clearance_floor = clearance_floor
        self.boxes = _link_boxes(str(robot.urdf_path), robot.base_link, tuple(robot.arm_joints_name), visual=True)

    def blocked_rays(self, joints):
        # Test finite camera-to-feature segments in each link's local frame.
        # Geometry behind the target never intersects these segments.
        frames = []
        blocked = np.zeros(len(self.rays), dtype=bool)
        for parent, origin, index, axis, corners in self.boxes:
            frame = (self.root if parent is None else frames[parent]) @ origin
            if index is not None:
                frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis*joints[index]).as_matrix()
            frames.append(frame)
            camera = (self.eye - frame[:3, 3]) @ frame[:3, :3]
            delta = self.rays @ frame[:3, :3]
            lo = corners[0] - PADDING_M - camera
            hi = corners[-1] + PADDING_M - camera
            parallel = np.abs(delta) < 1e-10
            outside = np.any(parallel & ((lo > 0) | (hi < 0)), axis=1)
            divisor = np.where(parallel, 1., delta)
            first, last = lo/divisor, hi/divisor
            enter = np.maximum(0., np.where(parallel, -np.inf, np.minimum(first,last)).max(axis=1))
            leave = np.minimum(1., np.where(parallel, np.inf, np.maximum(first,last)).min(axis=1))
            blocked |= ~outside & (enter <= leave)
            if blocked.all():
                break
        return blocked

    def clear(self, joints):
        return not self.blocked_rays(joints).any()

    def clear_path(self, start, end):
        subdivisions = max(1, int(np.ceil(np.max(np.abs(end-start)) / np.radians(1))))
        # An already obstructing arm can retreat. Every sightline that has
        # become clear must stay clear. The final viewing pose is checked separately.
        previous = self.blocked_rays(start)
        for q in np.linspace(start, end, subdivisions+1)[1:]:
            if self.clearance_floor is not None and sightline_distance(
                    self.wrist_center(q), self.eye, self.target) < self.clearance_floor:
                return False
            blocked = self.blocked_rays(q)
            if np.any(blocked & ~previous):
                return False
            previous = blocked
        return True
