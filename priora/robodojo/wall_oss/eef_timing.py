"""Schedule GPT-authored EEF poses within the remaining native episode budget."""
import math
from copy import deepcopy

from ..robodojo_server.reachability import checked_targets, pose_errors


def seed_schedule(response, current, remaining, dt):
    """Estimate travel time. Explicit waypoint times reserve at least that many controls."""
    if type(remaining) is not int or remaining < 1 or not 0 < dt <= .1:
        raise ValueError('A live episode with a positive control period is required')
    result = deepcopy(response)
    stages = result.get('waypoints', [])
    if not isinstance(stages, list) or any(not isinstance(s, dict) for s in stages):
        raise ValueError('Expected an array of EEF waypoints')
    if stages and 'target' not in result:
        result['target'] = deepcopy(stages[-1]['target'])
    nodes = stages or [result]
    if len(nodes) > remaining:
        raise ValueError('Fewer controls remain than EEF waypoints')
    minimum, weights = [], []
    for node in nodes:
        target = checked_targets(node['target'])
        explicit = node.get('steps')
        if 'steps' in node and (type(explicit) is not int or not 1 <= explicit <= remaining):
            raise ValueError('EEF duration must fit the remaining episode budget')
        minimum.append(explicit or 1)
        # Nominal travel speeds seed the schedule; the joint solver verifies each control.
        duration = 0.
        for arm, goal in target.items():
            err = pose_errors(current[arm]['position'], current[arm]['quaternion_wxyz'], goal)
            duration = max(duration, err['position_error_m'] / .25, err['rotation_error_rad'] / 1.)
        if not math.isfinite(duration / dt):
            raise ValueError('EEF travel distance is out of range')
        weights.append(0 if explicit else max(1, math.ceil(duration / dt)) - 1)
        current = target
    requested = result.get('steps')
    if type(requested) is not int and 'steps' in result:
        raise ValueError('EEF steps must be a positive integer when supplied')
    base = sum(minimum)
    if base > remaining or (requested is not None and not base <= requested <= remaining):
        raise ValueError('EEF waypoint durations must fit the total and the remaining episode budget')
    if requested is not None and all('steps' in node for node in nodes) and requested != base:
        raise ValueError('EEF steps must equal the sum of explicit waypoint steps')
    extra = (requested if requested is not None else min(remaining, base + sum(weights))) - base
    if extra:
        if not sum(weights):
            weights = [int('steps' not in node) for node in nodes]
        total_weight = sum(weights)
        shares = [divmod(extra * w, total_weight) for w in weights]
        minimum = [n + whole for n, (whole, _) in zip(minimum, shares)]
        for i in sorted(range(len(nodes)), key=lambda i: -shares[i][1])[:base + extra - sum(minimum)]:
            minimum[i] += 1
    for node, count in zip(nodes, minimum):
        node['steps'] = count
    result['steps'] = sum(minimum)
    return result
