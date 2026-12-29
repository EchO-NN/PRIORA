from copy import deepcopy

import numpy as np
import pytest

from priora.robodojo.robodojo_server.eef_waypoints import expanded_waypoints, validated_waypoints
from ..test_eef_kinematic_reachability import native_fk, target_for
from priora.robodojo.wall_oss import motion_smoothing
from priora.robodojo.wall_oss.client import WallTools
from priora.robodojo.wall_oss.curobo_kinematics import VERSION
from priora.robodojo.wall_oss.eef_timing import seed_schedule
from .test_shared_curobo import adapter


def test_timing_reserves_explicit_dwell_and_long_travel(native_fk):
    kin, _ = native_fk
    start = target_for(kin)
    end = deepcopy(start)
    end['right']['position'][1] += .41
    cmd = dict(mode='eef', target=end, waypoints=[dict(label='travel', target=end),
                                                dict(label='wait', target=end, steps=5)])
    timed = seed_schedule(cmd, start, 100, .04)
    assert timed['steps'] > 32 and timed['waypoints'][-1]['steps'] == 5
    assert 'steps' not in cmd
    tight = seed_schedule(cmd, start, 10, .04)
    assert [n['steps'] for n in tight['waypoints']] == [5, 5]
    with pytest.raises(ValueError):
        seed_schedule(cmd, start, 5, .04)


def test_auto_timing_verified_schedule_and_replay(native_fk, monkeypatch):
    monkeypatch.setenv('WALL_MOTION_SMOOTHING', '1')
    kin, manager, _ = adapter(native_fk)
    for planner in kin.planners.values():
        planner.check_joint_path = lambda *args: dict(passed=True, elbow_path_ok=True)
    goal_joints = np.array([0., .24, 0., 0., 0., 0.])
    def solve(current, target, real_robot_pose):
        bound = kin.step_limits['joint_step_limit_rad']
        joints = current + np.clip(goal_joints-current, -bound, bound)
        return dict(status='Success', joint_value=joints,
                    motion_guard=dict(blocked=False, collision_path=dict(passed=True, elbow_path_ok=True)))
    for planner in kin.planners.values():
        planner.solve_ik_to_joint = solve
    target = target_for(kin, goal_joints)
    start = target_for(kin)
    host = object.__new__(WallTools)
    host.meta = dict(automatic_eef_timing=True, motion_smoothing=motion_smoothing.metadata(),
                     control_dt=.04, gpt_eef_solver=VERSION)
    host.tick = 0
    host.pending_view = None
    host.request = dict(request_id='one', current_eef=start, remaining_steps=70, execution_step_limits={'eef':70})
    host._rpc = lambda op, **kw: kin.check_waypoints(remaining_steps=70, **kw)
    raw = dict(mode='eef', request_id='one', reason='Move, then hold.', waypoints=[
        dict(label='approach', target=target, steps=1), dict(label='hold', target=target, steps=34)])
    seed = host.prepare_response(raw)
    assert 'target' not in raw and seed['target'] == target
    nodes = validated_waypoints(seed, host.request)
    action, resolved, report = host.preflight_eef(seed, nodes)
    host.verify_eef_report(report, nodes=resolved, expected_remaining_steps=70)
    assert report['accepted'] and report['physical_steps'] == 0
    assert resolved[0]['steps'] > 1 and resolved[1]['steps'] >= 34
    assert len(host.correction_targets(action)) == len(expanded_waypoints(action)) == action['steps'] > 35
    assert expanded_waypoints(action)[resolved[0]['steps']]['waypoint_label'] == 'hold'
    assert np.array_equal(manager.q['right'], np.zeros(6))
    assert not kin.check_waypoints(nodes, remaining_steps=35, automatic_timing=True)['accepted']


def test_auto_timing_stops_at_blocked_path(native_fk):
    kin, _, calls = adapter(native_fk,blocked=True)
    target = target_for(kin, np.ones(6)*.24)
    report = kin.check_waypoints([dict(label='goal',steps=1,target=target)],remaining_steps=800,automatic_timing=True)
    assert not report['accepted'] and report['physical_steps'] == 0
    assert report['total_steps'] == 1 and len(calls) == 2


def test_sparse_interpolation_with_joint_filter_disabled(native_fk, monkeypatch):
    monkeypatch.setenv('WALL_MOTION_SMOOTHING', '0')
    kin, _, _ = adapter(native_fk)
    goal = target_for(kin, np.ones(6)*.24)
    report = kin.check_waypoints([dict(label='approach', target=goal, steps=5)],
                                 remaining_steps=20, automatic_timing=True)
    assert report['accepted']
    detail = report['motion_smoothing']
    assert detail['joint_filter'] == 'off' and detail['joint_alpha'] is None
    schedule = detail['eef_schedule']
    assert schedule[0]['right']['position'] != goal['right']['position']
    assert schedule[-1]['right']['position'] == goal['right']['position']
