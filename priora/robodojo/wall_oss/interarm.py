"""Sample separation of the two X5 arms for simultaneous arm commands."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _origin(node):
    origin = node.find('origin')
    matrix = np.eye(4)
    if origin is not None:
        matrix[:3, :3] = Rotation.from_euler('xyz', np.fromstring(
            origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        matrix[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    return matrix


@lru_cache(maxsize=8)
def _link_boxes(urdf, base, names, visual=False):
    import trimesh
    path = Path(urdf)
    xml = ET.parse(path).getroot()
    links = {node.get('name'): node for node in xml.findall('link')}
    # Parent before child. Enclose each sliding finger's entire physical stroke.
    children = {}
    for joint in xml.findall('joint'):
        children.setdefault(joint.find('parent').attrib['link'], []).append(joint)
    queue = [(base, None, np.eye(4), None, None, None)]
    rows = []
    for link, parent, origin, index, axis, stroke in queue:
        node = links[link]
        shapes = node.findall('visual') if visual else (node.findall('collision') or node.findall('visual'))
        if not shapes:
            raise ValueError(f'Missing link geometry: {link}')
        vertices = []
        for shape in shapes:
            mesh = shape.find('geometry/mesh')
            if mesh is None:
                raise ValueError(f'Unsupported link geometry: {link}')
            points = trimesh.load(path.parent / mesh.attrib['filename'], force='mesh', process=False).vertices
            points = points * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            local = _origin(shape)
            vertices.append(points @ local[:3, :3].T + local[:3, 3])
        points = np.concatenate(vertices)
        if stroke is not None:
            points = np.concatenate([points + axis * limit for limit in stroke])
        corners = np.array(list(product(*zip(points.min(axis=0), points.max(axis=0)))))
        parent_index = len(rows)
        rows.append((parent, origin, index, axis, corners))
        for joint in children.get(link, ()):
            if stroke is not None:
                raise ValueError('Unsupported child of a sliding finger')
            kind = joint.get('type')
            direction = joint.find('axis')
            direction = None if direction is None else np.fromstring(direction.attrib['xyz'], sep=' ')
            joint_index = interval = None
            if kind == 'revolute':
                joint_index = names.index(joint.attrib['name'])
            elif kind == 'prismatic':
                interval = [float(joint.find('limit').attrib[k]) for k in ('lower', 'upper')]
            elif kind != 'fixed':
                raise ValueError(f'Unsupported joint: {kind}')
            queue.append((joint.find('child').attrib['link'], parent_index, _origin(joint),
                          joint_index, direction, interval))
    if len(rows) != len(links):
        raise ValueError('Incomplete arm geometry')
    return rows


def _world_bounds(boxes, root, joints):
    frames, lo, hi = [], [], []
    for parent, origin, index, axis, corners in boxes:
        frame = (root if parent is None else frames[parent]) @ origin
        if index is not None:
            frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis*joints[index]).as_matrix()
        frames.append(frame)
        points = corners @ frame[:3, :3].T + frame[:3, 3]
        lo.append(points.min(axis=0))
        hi.append(points.max(axis=0))
    return np.array(lo), np.array(hi)


def check_separation(robots, roots, states, commands, held):
    """Compare link bounding boxes at the same 9 samples as the native guard."""
    boxes = {arm: _link_boxes(str(r.urdf_path), r.base_link, tuple(r.arm_joints_name))
             for arm, r in robots.items()}
    moving = 'right' if held == 'left' else 'left'
    lo, hi = _world_bounds(boxes[held], roots[held], states[held])
    minimum = float('inf')
    fixed = np.array_equal(states[held], commands[held])
    for i, joints in enumerate(np.linspace(states[moving], commands[moving], 9)):
        if not fixed:
            q = states[held] + (i/8)*(commands[held]-states[held])
            lo, hi = _world_bounds(boxes[held], roots[held], q)
        other_lo, other_hi = _world_bounds(boxes[moving], roots[moving], joints)
        gap = np.maximum(lo[:, None] - other_hi, other_lo - hi[:, None])
        distance = float(np.linalg.norm(np.maximum(gap, 0.), axis=-1).min())
        if not np.isfinite(distance):
            raise ValueError('Invalid inter-arm geometry')
        minimum = min(minimum, distance)
    return dict(passed=minimum > 0, min_box_gap_m=minimum, samples=9)
