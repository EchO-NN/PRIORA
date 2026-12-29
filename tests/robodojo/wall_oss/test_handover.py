import json

import pytest

from priora.robodojo.wall_oss.handover import Handover


def observe(guard, step, forces=(25, 21), width=66, target=.603, episode='e'):
    donor, receiver = guard.mode.split('_to_')
    name = receiver + '_arm'
    fingers = [dict(arm_name=name, status='available', joint_name=joint, resultant_magnitude=f)
               for joint, f in zip(('joint7', 'joint8'), forces) if f is not None]
    sensor = dict(status='available', units=['m', 'm'], value=[width/2000]*2) if width is not None else {}
    robots = [dict(arm_name=name, measured_joint_position=sensor,
                   commanded_position_in_command_coordinates=dict(status='available', value=target)),
              dict(arm_name=donor+'_arm', commanded_position_in_command_coordinates=dict(status='available', value=0))]
    raw = dict(episode_id=episode, step_id=step, contact=dict(fingers=fingers), robots=robots)
    guard.observe(dict(grasp_feedback_json=json.dumps(raw)), episode, step)


@pytest.mark.parametrize('direction', ['left_to_right', 'right_to_left'])
@pytest.mark.parametrize('target', [.01, .5, .85, None])
def test_stable_hold_allows_release_at_any_width(direction, target):
    guard = Handover()
    guard.mode = direction
    donor, receiver = direction.split('_to_')
    for step in (1, 2, 3):
        observe(guard, step, (25 + .1*step, 21 - .2*step), 66 + .1*step, target)
    assert guard.check({donor: 1, receiver: .75}, 'e', 3) is None
    assert guard.mode == 'off'


@pytest.mark.parametrize('change,reason', [
    (dict(forces=(None, 21)), 'missing_measurement'),
    (dict(width=None), 'missing_measurement'),
    (dict(forces=(25, 0)), 'insufficient_contact'),
    (dict(forces=(40, 21)), 'unstable_force'),
    (dict(forces=(25, 14)), 'unstable_force'),
    (dict(width=65), 'unstable_width'),
    (dict(width=67), 'unstable_width'),
])
def test_receiver_must_have_two_stable_contacts_and_width(change, reason):
    guard = Handover()
    guard.mode = 'left_to_right'
    observe(guard, 1)
    observe(guard, 2, **change)
    observe(guard, 3)
    assert guard.check(dict(left=0, right=0), 'e', 3) is None
    result = guard.check(dict(left=.02, right=0), 'e', 3)
    assert result['reason'] == 'receiver_contact_unconfirmed' and result['detail'] == reason
    assert guard.mode == 'left_to_right'
    observe(guard, 4)
    observe(guard, 5)
    assert guard.check(dict(left=1, right=0), 'e', 5) is None


def test_contact_must_be_fresh_consecutive_and_same_episode():
    guard = Handover()
    guard.mode = 'right_to_left'
    action = dict(left=0, right=1)
    for step in (1, 2, 2, 4, 5):
        observe(guard, step)
        assert guard.check(action, 'e', step)['detail'] == 'insufficient_samples'
    observe(guard, 6)
    assert guard.check(action, 'e', 7)['detail'] == 'stale_measurement'
    observe(guard, 7, episode='new')
    assert guard.check(action, 'new', 7)['detail'] == 'insufficient_samples'
