from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from ..test_eef_kinematic_reachability import native_fk, target_for
from ..robodojo_server.waypoint_guard import verify_report
from .curobo_kinematics import CuroboKinematics, VERSION, limits
from .client import curobo_instructions, CUROBO_GUIDE


def adapter(native_fk, blocked=False):
    kin,manager=native_fk; calls=[]
    class Planner:
        path_guard=SimpleNamespace(limits=np.array([[-2,2]]*6))
        def solve_ik_to_joint(self,current,target,real_robot_pose):
            calls.append((current.copy(),np.array(target),deepcopy(real_robot_pose)))
            desired=np.ones(6)*.24
            nxt=current+np.clip(desired-current,-.16,.16)
            return dict(status='Success',joint_value=current.copy() if blocked else nxt,
                motion_guard=dict(blocked=blocked,collision_path=dict(passed=not blocked,elbow_path_ok=not blocked)))
    manager.ik_solver={}
    for i,r in enumerate(manager.robot_list):
        r.robot_name='robot'+str(i);r.entity_origin_pose=[i,2,3,1,0,0,0]
        manager.ik_solver[r.robot_name]=Planner()
    return CuroboKinematics(kin.env,.04),manager,calls


def test_preview_and_actual_share_solver_transform_and_limits(native_fk):
    kin,manager,calls=adapter(native_fk);initial=deepcopy(manager.q)
    target=target_for(kin,np.ones(6)*.24);nodes=[dict(label='move',steps=2,target=target)]
    report=kin.check_waypoints(nodes,remaining_steps=20)
    verify_report(report,nodes=nodes,expected_remaining_steps=20,
                  expected_limits=limits(.04),expected_solver=VERSION)
    assert report['accepted'] and report['physical_steps']==0 and len(calls)==4
    for arm in manager.q:np.testing.assert_array_equal(manager.q[arm],initial[arm])
    preview_first=calls[:2];calls.clear()
    proposal=kin.target(target)
    assert len(calls)==2 and not proposal['motion_guard']['blocked']
    np.testing.assert_allclose(proposal['action'][:6],[.16]*6)
    for before,after in zip(preview_first,calls):
        for a,b in zip(before,after):np.testing.assert_array_equal(a,b)
    for arm in manager.q:manager.q[arm]=np.ones(6)*.16
    proposal=kin.target(target)
    np.testing.assert_allclose(proposal['action'][:6],report['waypoints'][0]['arms']['left']['predicted_joint_positions'])


def test_collision_rejection_is_consistent_and_holds_both_arms(native_fk):
    kin,manager,_=adapter(native_fk,blocked=True)
    target=target_for(kin,np.ones(6)*.24);nodes=[dict(label='blocked',steps=3,target=target)]
    report=kin.check_waypoints(nodes,remaining_steps=20)
    verify_report(report,nodes=nodes,expected_remaining_steps=20,
                  expected_limits=limits(.04),expected_solver=VERSION)
    assert not report['accepted']
    action=kin.target(target)
    assert action['motion_guard']['blocked']
    np.testing.assert_array_equal(action['action'][:6],manager.q['left'])
    bad=deepcopy(report);bad['waypoints'][0]['arms']['left'].pop('collision_path_ok')
    with pytest.raises(RuntimeError):verify_report(bad,nodes=nodes,expected_remaining_steps=20,
        expected_limits=limits(.04),expected_solver=VERSION)


def test_new_system_and_manual_replace_legacy_increments():
    from pathlib import Path
    base=Path(__file__).parents[1]/'skill'
    for name in ['SKILL.md','context/eef_control.md']:
        text=curobo_instructions((base/name).read_text())
        assert CUROBO_GUIDE.strip() in text
        assert '0.05 rad' not in text and 'No cuRobo planning' not in text


@pytest.mark.parametrize('held', ['left', 'right'])
def test_wall_stationary_substitution_checks_actual_commands(native_fk, monkeypatch, held):
    monkeypatch.setenv('WALL_MOTION_SMOOTHING','1')
    kin, manager, _ = adapter(native_fk)
    moving = 'right' if held == 'left' else 'left'
    kin.planners[held].solve_ik_to_joint = lambda current, *args, **kw: dict(
        status='Success', joint_value=current.copy(), motion_guard=dict(
            blocked=True, reason='no_continuous_collision_clear_ik_solution', feasible_candidates=0))
    for planner in kin.planners.values():
        planner.check_joint_path = lambda *args: dict(passed=True, elbow_path_ok=True, native_collision_ok=True)
    target = target_for(kin)
    openings = {held: (0.9999, 1.), moving: (0., 1.)}
    states = kin.measured_joints()
    kin.last_joint_commands[held] = np.full(6, .1)  # Hold must skip smoothing.
    # Same origin: overlapping arm bounds forbid a one-sided move.
    cmd, guard = kin.solve_step(states, target, wall_openings=openings)
    assert guard['blocked'] and not guard['stationary_substitution']['applied']
    assert guard['stationary_substitution']['interarm']['min_box_gap_m'] == 0.
    np.testing.assert_array_equal(cmd[moving], states[moving])

    root = np.eye(4)
    root[0,3] = 2.
    kin.root = lambda arm: root if arm == moving else np.eye(4)
    cmd, guard = kin.solve_step(states, target, wall_openings=openings)
    sub = guard['stationary_substitution']
    assert not guard['blocked'] and sub['applied'] and sub['arm'] == held
    assert sub['interarm']['samples'] == 9 and sub['interarm']['min_box_gap_m'] > 0
    assert guard['arms'][held]['requested_ik']['blocked']
    np.testing.assert_array_equal(cmd[held], states[held])
    np.testing.assert_allclose(cmd[moving], np.full(6,.08))
    assert not kin.solve_step(states, target)[1].get('stationary_substitution')  # GPT stays atomic.

    for gap, grip in [(0.003, 1.), (0., 0.)]:
        incompatible = deepcopy(target)
        incompatible[held]['position'][0] += gap
        cmd, guard = kin.solve_step(states, incompatible, wall_openings={**openings,held:(1.,grip)})
        assert guard['blocked'] and 'stationary_substitution' not in guard
        np.testing.assert_array_equal(cmd[moving], states[moving])
    kin.planners[held].check_joint_path = lambda *args: dict(passed=False)
    assert kin.solve_step(states,target,wall_openings=openings)[1]['blocked']
    kin.planners[held].check_joint_path = lambda *args: dict(passed=True)
    kin.planners[moving].check_joint_path = lambda *args: dict(passed=False)
    cmd, guard = kin.solve_step(states,target,wall_openings=openings)
    assert guard['blocked'] and not guard['stationary_substitution']['applied']
    np.testing.assert_array_equal(cmd[moving],states[moving])
