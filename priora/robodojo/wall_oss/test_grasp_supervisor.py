import json

import pytest

from .grasp_supervisor import GraspSupervisor
from .client import WallTools
from .test_wall import Student, WallSim, response, invoke, calibrate_review_fixture, approve_fixture
from ..io import InputError


def sample(step, force, width, command=0):
    # Simulate arbitrary legacy force messages. Only official opening can matter.
    states = [0.0]*14
    states[6] = width/108 if width is not None else float('nan')
    return dict(states=states, grasp_feedback_json=json.dumps(dict(force=force)))


def events(forces, widths, *, commands=None, mode='left'):
    guard = GraspSupervisor()
    guard.begin(mode, {}, 'episode', 0)
    found = []
    for i,(force,width) in enumerate(zip(forces,widths,strict=True), 1):
        opened = commands[i-1] if commands else 0
        read = guard.after_step(sample(i,force,width), 'episode', i, dict(left=opened,right=1))
        if read and read.get('alarm'):
            found.append(read['alarm'])
    return found


@pytest.mark.parametrize('forces,widths,expected', [
    ([5,5.1,4.9,2,2.1], [24]*5, []),
    ([20,20,17,17], [24]*4, []),
    ([20,20,17,17.1], [24]*4, []),
    ([4,4,3.4,3.4], [24]*4, []),
    ([3,12,19,7,6], [50,44,38,32,26], []),
    ([7,13,1,0], [None]*4, []),
    ([20.43,13.99,11.1,20.61,0,0], [58,51,40,30,20,5], []),
    ([7,13,0,13], [None]*4, []),                                 # isolated low on varying force

    ([0]*5, [24,24.1,24,21,21.1], ['narrowed_after_stable']),
    ([5,5,5,2,2], [24,24,24,21,21], ['narrowed_after_stable']),
    ([0,0,0,15,0,0,0], [24]*7, []),
    ([5,5,5,1,5,5], [24,24,24,19,24,24], []),          # transient dip
    ([5,5.1,4.8,5.2,4.85], [24,24.2,23.9,24.1,24], []),
    ([5-i*.12 for i in range(35)], [24-i*.2 for i in range(35)], []),
    ([0]*6, [50,44,38,32,26,20], []),                 # normal closing motion
    ([6,6,6,None,1,1], [None]*6, []),                 # missing feedback
])
def test_drop_filters(forces,widths,expected):
    alarms = events(forces, widths)
    assert [r for a in alarms for r in a['arms']['left']['reasons']] == expected


def test_release_and_disabled_arm_do_not_alarm():
    f, w = [5]*3+[0]*3, [24]*3+[18]*3
    assert not events(f, w, commands=[0,0,0,1,1,1])
    assert not events(f, w, mode='off')
    assert not events(f, w, mode='right')


def test_contiguous_chunks_preserve_reference_and_disabling_forgets_it():
    guard = GraspSupervisor()
    guard.begin('left',{},'episode',0)
    for i in range(1,4):
        guard.after_step(sample(i,5,24),'episode',i,dict(left=0))
    guard.begin('left',sample(3,5,24),'episode',3)
    assert 'alarm' not in guard.after_step(sample(4,1,20),'episode',4,dict(left=0))
    assert guard.after_step(sample(5,1,20),'episode',5,dict(left=0))['alarm']['step_id']==5
    guard.begin('off',{},'episode',5)
    guard.begin('left',sample(10,0,20),'episode',10)
    assert 'alarm' not in guard.after_step(sample(11,0,20),'episode',11,dict(left=0))


class AlarmSim(WallSim):
    limit = 100

    def _mock_limits(self):
        return dict(super()._mock_limits(),max_total_steps=32)

    def request(self, op, **args):
        if op == 'metadata':
            return dict(super().request(op,**args),grasp_supervisor_version=1,max_episode_steps=self.limit)
        if op == 'teacher_observation':
            return dict(super().request(op,**args),remaining_steps=self.limit-self.tick)
        if op == 'record_codex_decision':
            self.mode=args['response'].get('grasp_supervision','off')
        if op in ('wall_eef_step','chunk_step'):
            # Exercise the client ACK contract independently of the detector.
            rows=[]
            for a in args['actions']:
                self.tick+=1
                self._ack_action(a)
                row=dict(valid=True,step_id=self.tick,executed_action=a,obs=dict(states=a),
                         truncated=False,terminated=False,success=False)
                rows.append(row)
                if self.tick in (5,8) and self.mode=='left':
                    row['grasp_alarm']=dict(request_id='alarm-origin',step_id=self.tick,arms={'left':{}})
                    break
            return dict(step_id=self.tick,steps=rows)
        return super().request(op,**args)


def execute(rollout,mode,steps,monitor):
    args=rollout.next_call().copy()
    del args['tool']
    d=response(rollout.request,mode)
    if rollout.tick:
        d['assessment'].update(execution_status='uncertain',intent_status='uncertain')
    if mode == 'eef':
        calibrate_review_fixture(rollout)
    result = rollout.execute_and_propose(**dict(args,response=dict(d,steps=steps,grasp_supervision=monitor)))
    return approve_fixture(rollout,result) if mode == 'eef' else result


def test_alarm_handoff_no_stale_suffix_or_inference(tmp_path,monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT','rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES','0')
    monkeypatch.setenv('ROLLOUT_PI05_GRIPPER_MODE','hold_closed')
    rollout=WallTools(tmp_path,'arrange_largest_number',Student(),rpc_factory=AlarmSim)
    invoke(rollout);invoke(rollout)
    for start,end,mode in [(0,5,'student'), (5,8,'eef')]:
        packet=execute(rollout,mode,32,'left')
        assert packet['wall_candidate_status']=='grasp_recovery'
        assert packet['step_id']==end and packet['grasp_alarm']['step_id']==end
        assert packet['prediction_id'] is None and packet['student_eef_trajectory']==[]
        assert packet['images'] and packet['request_id'] != packet['executed_request_id']
        assert rollout.counters['predictions']==1
        assert rollout.history[-1]['executed_steps']==end-start
        assert rollout.history[-1]['source_detail']==mode
        with pytest.raises(InputError,match='direct EEF'):
            execute(rollout,'student',1,'off')
    packet=execute(rollout,'eef',32,'off')
    assert packet['wall_candidate_status']=='ready' and rollout.tick==40
    assert rollout.counters['predictions']==2
    assert rollout.history[-1]['prediction_id'] is None
    assert rollout.history[-1]['grasp_recovery_of']=='alarm-origin'
    assert rollout.counters['recovery_steps']==35


def test_step_gripper_changes():
    import copy
    from .delta_review import review_packet
    pose=dict(position=[0,0,0],rpy_deg=[0,0,0],gripper_opening=0,gripper_closed=True)
    start={side:copy.deepcopy(pose) for side in ('left','right')}
    rows=[]
    for i,flags in enumerate([(True,True),(True,False),(False,True)]):
        rows.append(dict(index=i,**{a:dict(pose,gripper_closed=c,gripper_opening=float(not c))
                                        for a,c in zip(start,flags)}))
    packet=review_packet(dict(current_eef=start,previous_gripper_closed=dict(left=False,right=True),
                              student_eef_trajectory=rows))
    changes=[(r['step'],a,r[a]['gripper_transition']) for r in packet['student_eef_trajectory']
             for a in start if 'gripper_transition' in r[a]]
    assert changes==[(1,'left','open_to_closed'),(2,'right','closed_to_open'),
                     (3,'left','closed_to_open'),(3,'right','open_to_closed')]


def test_close_after_drive_delay_is_not_width_loss():
    assert events([0]*9, [44,44,44,44,44,40,36,29,24],
                  commands=[1,0,0,0,0,0,0,0,0]) == []


@pytest.mark.parametrize('source', ['student','edit','eef'])
def test_native_rpc_stops_on_first_confirmed_drop(tmp_path,source):
    from types import SimpleNamespace
    import numpy as np
    from .session import WallSession

    session=WallSession.__new__(WallSession)
    session.shared_curobo=session.guarded_ik=False
    session.realtime=session.realtime_config=None
    session.finished=session.terminated=session.truncated=session.poisoned=False
    session.episode_dir=session.output=tmp_path
    session.episode_id='episode'
    session.step_id=session.control_epoch=0
    session.source='student' if source=='student' else 'gpt_eef'
    session.metadata={'student_action_horizon':32}
    from .handover import Handover
    session.handover=Handover()
    session.grasp_supervisor=GraspSupervisor()
    env=SimpleNamespace(take_action_cnt=[0],end_flag=[False])
    def take_action(command):
        env.take_action_cnt[0] += 1
    env.take_action=take_action
    session.env=env

    def observe(**kwargs):
        step=session.step_id
        session.obs = sample(step, 5, 20 if step<=3 else 17)
        session.obs['states'] = np.asarray(session.obs['states'], dtype=np.float32)
        return session.obs
    observe()
    args=dict(episode_id='episode', step_id=0,decision=0,prediction_id='p',
              response=dict(request_id='req',reason='Transport',steps=32,mode=source,grasp_supervision='left'))
    session.dispatch('record_codex_decision', args)
    session._observe=observe
    if source=='student':
        actions=np.zeros((32,16),np.float32);actions[:,[3,11]]=1
        rows=session.wall_eef_step(actions,'p')['steps']
    else:
        rows=[]
        for i in range(32):
            rows.extend(session.chunk_step(np.zeros((1,14)),teacher_request_id='req')['steps'])
            if rows[-1].get('grasp_alarm'):
                break
    alarm=rows[-1]['grasp_alarm']
    assert env.take_action_cnt==[5] and len(rows)==5
    assert alarm['mode']==source and alarm['requested_steps']==32 and alarm['executed_steps']==5
    assert json.loads((tmp_path/'grasp_alarm_000005.json').read_text())==alarm
    assert alarm['arms']['left']['reasons']==['narrowed_after_stable']
    assert not (tmp_path/'action_000005.json').exists()


def test_memory_only_bridge_preserves_frames_and_rng():
    from types import SimpleNamespace
    import sys
    from unittest.mock import patch
    from .policy_server import Engine
    from threading import Lock
    svc=Engine.__new__(Engine)
    svc.lock=Lock()
    svc.policy=SimpleNamespace(memory_config=SimpleNamespace(ring_span=8))
    s=dict(tick=1,prior={},state=dict(prev_sim_frame=1,mem_frame_ids=[1],rng_state=b'saved'),frames={1:'first'})
    svc.sessions={'episode':s}
    kwargs=dict(session_id='episode',after=1,until=33,
                frames=[dict(sim_frame=i,face_view=i) for i in range(2,34)])
    with patch.dict(sys.modules,torch=SimpleNamespace()):
        assert svc.request('observe_history',kwargs)=={'step_id':33}
        assert svc.request('observe_history',kwargs)=={'step_id':33}
        assert s['state']==dict(prev_sim_frame=33,mem_frame_ids=[1],rng_state=b'saved')
        assert set(s['frames'])=={1,*range(25,34)}
        with pytest.raises(ValueError,match='Non-contiguous'):
            svc.request('observe_history',dict(kwargs,until=34))


@pytest.mark.parametrize('target', [0., .49, .5, .604, .85, 1.0])
@pytest.mark.parametrize('arm', ['left', 'right'])
def test_only_commanded_arm_collects_width_at_any_measured_gap(target, arm):
    guard = GraspSupervisor()
    guard.begin('both', {}, 'episode', 0)
    for i, width in enumerate([96, 96, 96, 93, 93], 1):
        obs = sample(i, 0, width)
        obs['states'][13] = obs['states'][6]
        commands = dict(left=1., right=1.)
        commands[arm] = target
        row = guard.after_step(obs, 'episode', i, commands)
        assert row['coverage'] == ({arm: {'width': True}} if target < .5 else {})
        assert list(row.get('alarm', {}).get('arms', {})) == ([arm] if target < .5 and i == 5 else [])
        if i == 2:
            guard.begin('both', obs, 'episode', i)


def test_pre_command_observation_cannot_seed_stability():
    guard = GraspSupervisor()
    guard.begin('left', sample(0, 0, 66), 'e', 0)
    for i, width in enumerate([66, 66, 62, 62], 1):
        assert 'alarm' not in guard.after_step(sample(i, 0, width), 'e', i, dict(left=0))


@pytest.mark.parametrize('widths', [
    [33.688, 33.996, 33.798, 32.611, 32.015, 31.798, 31.687],
    [32.274, 32.197, 32.017, 31.669, 31.409, 31.154, 30.633, 30.158, 29.649],
    [63.587, 63.546, 63.379, 63.042, 62.343, 61.969, 61.595, 61.353, 61.255],
    [65, 65.1, 65, 61, 65, 65, 65, 64.3, 63.6, 62.9, 62.1],
])
def test_gradual_narrowing_does_not_interrupt(widths):
    assert not events([0]*len(widths), widths)


@pytest.mark.parametrize('transition,expected', [([], True), ([64.3], True), ([64.3, 63.6], False)])
def test_only_abrupt_narrowing_interrupts(transition, expected):
    widths = [65, 65.1, 65, *transition, 62.9, 62.1]
    alarms = events([0]*len(widths), widths)
    assert [alarm['step_id'] for alarm in alarms] == ([len(widths)] if expected else [])


def test_new_close_target_restarts_stability_sampling():
    assert not events([0]*5, [65, 65, 65, 61, 61], commands=[.2, .2, .2, 0, 0])


@pytest.mark.parametrize('break_kind', ['open', 'missing', 'gap', 'episode', 'unobserved', 'off'])
def test_close_interruptions_require_a_new_stable_window(break_kind):
    guard = GraspSupervisor()
    guard.begin('left', {}, 'episode', 0)
    episode = 'episode'
    for step in range(1, 4):
        guard.after_step(sample(step, 0, 65), episode, step, dict(left=0))
    if break_kind == 'episode':
        episode = 'next'
    elif break_kind == 'off':
        guard.begin('off', {}, episode, 3)
        guard.begin('left', {}, episode, 4)
    elif break_kind != 'gap':
        command = {'open': dict(left=1), 'missing': {}, 'unobserved': dict(left=0)}[break_kind]
        width = None if break_kind == 'unobserved' else 65
        guard.after_step(sample(4, 0, width), episode, 4, command)
    # After an explicit release the original drive filter waits for
    # motion on the new close. A lagging reading is not a stable sample.
    drive_delay = [65] if break_kind == 'open' else []
    for step, width in enumerate(drive_delay + [61, 61, 61, 58, 58], 5):
        row = guard.after_step(sample(step, 0, width), episode, step, dict(left=0))
        assert ('alarm' in row) == (step == 9 + len(drive_delay))


def test_immediate_reclose_cannot_reuse_settled_opening_during_drive_lag():
    widths = [65, 65, 65, 65, 61, 61, 61, 58, 58, 58, 55, 55]
    alarms = events([0]*len(widths), widths, commands=[0, 0, 0, 1] + [0]*8)
    assert [a['step_id'] for a in alarms] == [12]
    assert alarms[0]['arms']['left']['stable_opening'] == pytest.approx(58/108)


@pytest.mark.parametrize('guard', [
    dict(blocked=True),
    dict(blocked=False, stationary_substitution=dict(applied=True, arm='left')),
])
def test_forced_holds_do_not_count_as_close_commands(guard):
    from .session import WallSession
    from .handover import Handover
    session = WallSession.__new__(WallSession)
    session.episode_id = 'e'
    session.handover = Handover()
    session.handover.mode = 'right_to_left'
    session.grasp_supervisor = GraspSupervisor()
    session.grasp_supervisor.begin('left', {}, 'e', 0)
    for step, width in enumerate([65, 65, 65, 61, 61], 1):
        row = dict(measurement_available=True, step_id=step, motion_guard=guard if step == 4 else {})
        session.obs = sample(step, 0, width)
        session._check_grip(row, [0., 0.], (0, 1))
        assert 'grasp_alarm' not in row
        assert ('left' in row['grasp_supervision']['coverage']) == (step != 4)
    result = session.handover.check(dict(left=0, right=1), 'e', 5)
    assert result['detail'] == 'insufficient_samples'


def test_wide_grip_explicit_release_suppresses_contact_loss():
    assert not events([22, 22, 22, 0, 0], [66, 66, 66, 70, 78], commands=[.1, .1, .1, 1, 1])


def test_force_drop_cannot_trigger_at_stable_opening():
    guard = GraspSupervisor()
    guard.begin('left', {}, 'episode', 0)
    for i, force in enumerate([21, 21, 21, 12, 12], 1):
        request = .20 + .002*i
        row = guard.after_step(sample(i, force, 66), 'episode', i, dict(left=request))
        assert 'alarm' not in row and row['coverage']['left'] == {'width': True}


@pytest.mark.parametrize('widths, alarm', [
    ([44, 44.5, 44, 42, 42], True),
    ([44, 44.51, 44, 42, 42], False),
    ([44, 44, 44, 42.01, 42], False),
])
def test_width_limits_include_equal_float32_measurements(widths, alarm):
    import numpy as np
    normalized = [float(np.float32(w / 108)) * 108 for w in widths]
    assert bool(events([0] * 5, normalized)) == alarm


@pytest.mark.parametrize('widths', [
    [1, 1, 1, 1, .933, .890],
    [1, 1, 1, 1, .958, .925],
    [1, 1, 1, .985, .971, .964],
])
def test_reported_narrowing_under_open_commands_is_ignored(widths, monkeypatch):
    from . import grasp_supervisor
    monkeypatch.setattr(grasp_supervisor, 'opening_instability',
                        lambda _: pytest.fail('open arm must not reach stability checks'))
    assert not events([0]*len(widths), [w*108 for w in widths], commands=[1]*len(widths))
