import json

import pytest

from .handover import Handover


def observe(guard, step, forces=(25, 21), width=66, command=0., episode='e'):
    donor, receiver = guard.mode.split('_to_')
    states = [0.0]*14
    states[6 if receiver == 'left' else 13] = width/108 if width is not None else None
    guard.observe(dict(states=states, grasp_feedback_json=json.dumps(forces)), episode, step,
                  {donor: 0., receiver: command})


@pytest.mark.parametrize('direction', ['left_to_right', 'right_to_left'])
@pytest.mark.parametrize('target', [.01, .5, .85, None])
def test_stable_hold_allows_release_at_any_width(direction, target):
    guard = Handover()
    guard.mode = direction
    donor, receiver = direction.split('_to_')
    for step in (1, 2, 3):
        observe(guard, step, (None, 0), 66 + .1*step if target is None else 108*target)
    assert guard.check({donor: 1, receiver: 0}, 'e', 3) is None
    assert guard.mode == 'off'


@pytest.mark.parametrize('change,reason', [
    (dict(width=None), 'missing_measurement'),
    (dict(width=65), 'unstable_width'),
    (dict(width=67), 'unstable_width'),
])
def test_receiver_must_have_stable_opening(change, reason):
    guard = Handover()
    guard.mode = 'left_to_right'
    observe(guard, 1)
    observe(guard, 2, **change)
    observe(guard, 3)
    assert guard.check(dict(left=0, right=0), 'e', 3) is None
    result = guard.check(dict(left=.02, right=0), 'e', 3)
    assert result['reason'] == 'receiver_opening_unconfirmed' and result['detail'] == reason
    assert guard.mode == 'left_to_right'
    observe(guard, 4)
    observe(guard, 5)
    assert guard.check(dict(left=1, right=0), 'e', 5) is None


def test_opening_must_be_fresh_consecutive_and_same_episode():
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


@pytest.mark.parametrize('direction', ['left_to_right', 'right_to_left'])
def test_receiver_close_before_and_during_release(direction, monkeypatch):
    from . import handover
    guard = Handover()
    guard.mode = direction
    donor, receiver = direction.split('_to_')
    release = {donor: 1, receiver: 0}
    both_open = {donor: 1, receiver: 1}
    for step in (1, 2, 3):
        observe(guard, step, width=108, command=1.)
    with monkeypatch.context() as patch:
        patch.setattr(handover, '_instability', lambda _: pytest.fail('checked unarmed receiver'))
        assert guard.check({donor: 0, receiver: 1}, 'e', 3) is None
        assert guard.check(both_open, 'e', 3)['detail'] == 'receiver_not_commanded_closed'
        assert guard.check(release, 'e', 3)['detail'] == 'receiver_close_not_executed'
    for i in (4, 5):
        observe(guard, i, width=96)
        assert guard.check(release, 'e', i)['detail'] == 'insufficient_samples'
    observe(guard, 6, width=96)
    assert guard.check(both_open, 'e', 6)['detail'] == 'receiver_not_commanded_closed'
    # A rejected command has no execution receipt and cannot modify history.
    assert guard.check(release, 'e', 6) is None


def test_reopening_and_forced_hold_break_close_history():
    guard = Handover()
    guard.mode = 'left_to_right'
    release = dict(left=1, right=0)
    for step in (1, 2, 3):
        observe(guard, step)
    observe(guard, 4, command=1.)
    observe(guard, 5)
    assert guard.check(release, 'e', 5)['detail'] == 'insufficient_samples'
    guard.observe(dict(states=[0.]*14), 'e', 6, commands={})
    assert guard.check(release, 'e', 6)['detail'] == 'receiver_close_not_executed'
    assert guard.check(dict(left=0, right=1), 'e', 6) is None


@pytest.mark.parametrize('source,guarded', [
    ('student', False), ('edit', False), ('eef', False), ('edit', True), ('eef', True),
])
def test_handoff_uses_executed_controls_across_chunks(tmp_path, source, guarded):
    from types import SimpleNamespace
    import numpy as np
    from .session import WallSession
    session = WallSession.__new__(WallSession)
    session.episode_id = 'e'
    session.episode_dir = session.output = tmp_path
    session.handover = Handover()
    session.shared_curobo = False
    session.guarded_ik = guarded
    session._pending_correction = None
    session._joint_path_report = lambda requested: dict(blocked=False)
    session.finished = session.terminated = session.truncated = False
    session.step_id = session.control_epoch = 0
    session.source = source
    session.grasp_supervisor = None
    env = session.env = SimpleNamespace(take_action_cnt=[0], end_flag=[False])

    def take_action(command):
        env.take_action_cnt[0] += 1

    env.take_action = take_action

    def observe_state(**kwargs):
        states = np.zeros(14)
        states[6], states[13] = .577, .8
        session.obs = dict(states=states)
        return session.obs

    session._observe = observe_state
    session.handover.observe(observe_state(), 'e', 0)
    session.handover.mode = 'left_to_right'

    def run(pairs):
        if source == 'student':
            actions = np.zeros((len(pairs), 16))
            actions[:, [3, 11]] = 1.
            actions[:, [7, 15]] = pairs
            return session.wall_eef_step(actions, 'prediction')
        actions = np.zeros((len(pairs), 14))
        actions[:, [6, 13]] = pairs
        return session.chunk_step(actions)

    result = run([(0, 1)]*3 + [(1, 1)])
    assert result['handover_block']['detail'] == 'receiver_not_commanded_closed'
    assert env.take_action_cnt == [3]
    result = run([(0, 0)]*2 + [(1, 0)])
    assert result['handover_block']['detail'] == 'insufficient_samples'
    assert env.take_action_cnt == [5]
    result = run([(0, 0), (1, 0)])
    assert 'handover_block' not in result
    assert env.take_action_cnt == [7]
    assert session.handover.mode == 'off'


def test_forced_receiver_hold_cannot_authorize_release():
    from .session import WallSession
    session = WallSession.__new__(WallSession)
    session.episode_id, session.step_id = 'e', 3
    session.handover = Handover()
    session.handover.mode = 'left_to_right'
    for step in (1, 2, 3):
        observe(session.handover, step)
    guard = dict(blocked=False, stationary_substitution=dict(applied=True, arm='right'))
    result = session._release_block([1., .1], (0, 1), guard)
    assert result['detail'] == 'receiver_not_commanded_closed'
    assert session.handover.mode == 'left_to_right'
