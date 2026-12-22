"""Derive public action labels from sent commands and half-open recording cuts.

A waypoint specifies targets, not completed subtasks. Never expose prompts from
controller logs, local filesystem paths or private notes in a public trace.
"""


def classify(event):
    args = event['args']
    points = args.get('points', [])
    keys = {k for point in points for k in point if k != 'steps'}
    hand = {arm for arm in ('left', 'right') if arm + '_hand' in keys}
    arm = {side for side in ('left', 'right') if side + '_arm' in keys}
    mode = args.get('mode', '')
    if event['tool'] == 'finish':
        return 'settle', 'Final hold', 'hold'
    if event['tool'] == 'drive_base':
        turning = abs(args.get('yaw_deg', 0)) > 0.01
        translating = abs(args.get('dx', 0)) + abs(args.get('dy', 0)) > 0.001
        return 'base', ('Drive and turn' if turning and translating else
                        'Turn base' if turning else 'Drive base'), 'base'
    if event['tool'] == 'move_together':
        upper = 'arms' if arm else 'head' if 'head' in keys else 'torso' if 'waist' in keys else 'upper body'
        return 'combined', 'Base + ' + upper, mode
    assert event['tool'] == 'write_upper'
    if hand:
        side = 'Both hands' if len(hand) == 2 else next(iter(hand)).title() + ' hand'
        return 'hand', side + (' + arms' if len(arm) == 2 else ' + ' + next(iter(arm)) + ' arm' if arm else ''), mode
    if len(arm) == 2:
        return 'both', 'Both arms', mode
    if arm:
        side = next(iter(arm))
        return side, side.title() + ' arm', mode
    return 'body', ('Head + torso' if {'head', 'waist'} <= keys else
                    'Head' if 'head' in keys else 'Torso' if 'waist' in keys else 'Hold position'), mode


def trace(events, cuts):
    """The terminal hold is played but excluded from the benchmark step count."""
    assert len(events) == len(cuts)
    cursor = 0
    actions = []
    for event, (start, stop) in zip(events, cuts):
        kind, label, mode = classify(event)
        duration = stop - start
        assert duration > 0
        actions.append(dict(frame=cursor, kind=kind, label=label, mode=mode,
                            steps=event['steps'], points=len(event['args'].get('points', [])),
                            sourceFrame=start))
        cursor += duration
    return actions
