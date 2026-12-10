"""Chunk-relative EEF display for GPT's review of a native WALL proposal."""
from scipy.spatial.transform import Rotation

from ..skill.numeric_preview import DECIMAL_PLACES

GUIDE = (
    "current_eef gives the absolute measured wrist_position_m (link6) and rpy_deg for each arm. "
    "Every point in student_eef_trajectory uses the same reference: that arm's measured pose at the "
    "start of the current proposal. delta_position_m is net wrist displacement in environment XYZ meters. "
    "Add each row directly to the measured position; a return to the starting position gives zero. "
    "delta_rpy_deg is the rotation from the measured orientation to that target about fixed environment XYZ "
    "axes (degrees); compose it on the left of the measured orientation. fingertip_delta_m, when available, "
    "is each fingertip's displacement from its own measured starting position (link7 and link8). "
    "step is one-based. gripper_transition marks a change of commanded state on that step. Gripper opening and closed state are per-point target values. For mode eef, send absolute wrist waypoints; "
    "mode edit applies an offset to the proposed motion. Raw proposal files store absolute poses."
)


def displacement(origin, target):
    if origin is None or target is None:
        return None
    # Make anchor + displayed offset reproduce the target at the same display precision.
    return [round(round(b, DECIMAL_PLACES) - round(a, DECIMAL_PLACES), DECIMAL_PLACES)
            for a, b in zip(origin, target, strict=True)]


def orientation(pose):
    if pose.get('quaternion_wxyz') is not None:
        w, x, y, z = pose['quaternion_wxyz']
        return Rotation.from_quat([x, y, z, w])
    return Rotation.from_euler('xyz', pose['rpy_deg'], degrees=True)


def delta_from_start(origin, target):
    rotation = orientation(target) * orientation(origin).inv()
    step = dict(delta_position_m=displacement(origin['position'], target['position']),
                delta_rpy_deg=rotation.as_euler('xyz', degrees=True).tolist(),
                gripper_opening=target['gripper_opening'], gripper_closed=target['gripper_closed'])
    if 'fingertips_m' in target:
        before, after = origin.get('fingertips_m'), target['fingertips_m']
        step['fingertip_delta_m'] = (
            {finger: displacement(before[finger], after[finger]) for finger in ('link7', 'link8')}
            if before and after else None)
    return step


def review_packet(packet):
    """Convert only the teacher-facing copy. Each candidate has its own measured reference."""
    result = packet.copy()
    if packet.get('previous_observation'):
        result['previous_observation'] = review_packet(packet['previous_observation'])
    measured = packet.get('current_eef')
    if measured:
        result['current_eef'] = {}
        for arm, pose in measured.items():
            anchor = pose.copy()
            anchor['wrist_position_m'] = anchor.pop('position')
            result['current_eef'][arm] = anchor
    if packet.get('student_eef_trajectory'):
        result['student_eef_reference'] = 'measured_chunk_start'
        commands = packet.get('previous_gripper_closed', {})
        points = []
        previous = dict(commands)
        for arm in ('left', 'right'):
            anchor = measured[arm]
            if arm not in previous:
                closed = anchor.get('gripper_closed')
                if closed is None and anchor.get('gripper_opening_command') is not None:
                    closed = anchor['gripper_opening_command'] < .5
                previous[arm] = closed
        for row in packet['student_eef_trajectory']:
            point = dict(index=row['index'], step=row['index']+1)
            for arm in ('left', 'right'):
                target = row[arm]
                point[arm] = delta_from_start(measured[arm], target)
                closed = target['gripper_closed']
                if previous[arm] is not None and previous[arm] != closed:
                    point[arm]['gripper_transition'] = 'open_to_closed' if closed else 'closed_to_open'
                previous[arm] = closed
            points.append(point)
        result['student_eef_trajectory'] = points
    return result
