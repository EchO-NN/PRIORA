"""Test native EEF semantics and independent episodes without pretending to test physics."""
import copy
import json
from types import SimpleNamespace
import numpy as np
import pytest
from .client import WallTools, WallCodexPolicy
from ..io import InputError
from ..test_support import Sim, response, invoke
from ..skill import run


class Student:
    metadata=dict(backend='WALL-OSS/native-EEF',config='wall',checkpoint='/test',
                  checkpoint_sha256='a'*64,action_horizon=32,action_dim=16)
    def infer(self,obs,path):
        self.prompt=obs['instruction']
        a=np.zeros((32,16),np.float32);a[:,[3,11]]=1;a[:,[7,15]]=.3
        np.savez_compressed(path,actions=a,raw_actions=a)
        return a,dict(prediction_id='wallprediction',inference_seconds=0)


class WallSim(Sim):
    def request(self,op,**args):
        if op=='wall_storage':return dict(free_bytes=100*2**30)
        if op=='wall_robot_geometry':return dict(measured_fk_check=dict(passed=True))
        if op=='wall_eef_step':
            assert args['actions'].shape[1]==16
            return super().request('chunk_step',**args)
        return super().request(op,**args)


def test_native16_ack_and_goal_scope(tmp_path,monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT','rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES','0')
    student=Student();r=WallTools(tmp_path,'arrange_largest_number',student,rpc_factory=WallSim,max_decisions=0)
    invoke(r);original=r.obs['instruction']
    assert r.set_subtask('Move the left digit into position.')['physical_steps']==0
    packet=invoke(r)
    assert student.prompt=='Move the left digit into position.'
    assert r.obs['instruction']==original and packet['execution_step_limits']['student']==16
    assert packet['student_eef_trajectory'][0]['left']['quaternion_wxyz']==[1,0,0,0]
    with pytest.raises(InputError):r.set_subtask('Change goal after inference')
    d=response(r.request);d['steps']=17
    with pytest.raises(InputError):invoke(r,response=d)
    assert r.tick==0
    result=invoke(r,response=response(r.request))
    assert result['rollout_finished'] and r.tick==2
    assert np.load(tmp_path/'execution_000.npz')['actions'].shape==(2,16)
    assert r.history[0]['executed_gripper_closed']==[dict(left=True,right=True)]*2


def test_teacher_reads_measured_and_candidate_fingertips(tmp_path, monkeypatch):
    from ..skill.run import content_items

    geometry = dict(gripper_scale=[0., .04], gripper_sign=1, base_joint='joint7',
        mimic=['joint8', 1., 0.], fingers={
            'link7': dict(joint='joint7', tip_at_zero_eef=[.1, .01, 0.],
                          axis_eef=[0., 1., 0.], joint_limits_m=[0., .04]),
            'link8': dict(joint='joint8', tip_at_zero_eef=[.1, -.01, 0.],
                          axis_eef=[0., -1., 0.], joint_limits_m=[0., .04])})

    class FingertipSim(WallSim):
        def request(self, op, **args):
            if op == 'wall_robot_geometry':
                return dict(fingertip_geometry={arm: geometry for arm in ('left', 'right')},
                            measured_fk_check=dict(passed=True))
            result = super().request(op, **args)
            if op == 'teacher_observation':
                result['eef_positions'] = np.array([[1., 2., 3.], [-1., 2., 3.]])
                result['eef_quaternions_wxyz'][:] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
                result['grasp_feedback_json'] = json.dumps(dict(
                    schema='justrua-gripper-v1', version='fixture', status='available', text='',
                    episode_id='episode', step_id=self.tick if self.tick == 0 else self.tick-1,
                    simulation_time_s=self.tick*.04,
                    robots=[dict(arm_name='left_arm', gripper_joint_names=['joint8','joint7'],
                        measured_joint_position=dict(status='available', units=['m','m'],
                                                     value=[.011, .022]))]))
            return result

    def wire(packet):
        return json.loads(content_items(packet, images=False)[0]['text'])

    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')
    tools = WallTools(tmp_path, 'arrange_largest_number', Student(), rpc_factory=FingertipSim)
    start = invoke(tools)
    measured = wire(start)['current_eef']
    assert 'position' not in measured['left'] and 'position' not in measured['right']
    assert measured['left']['fingertips_m'] == {'link7': [.968, 2.1, 3.], 'link8': [1.021, 2.1, 3.]}
    assert measured['right']['fingertips_m'] is None
    # The observed wrist remains available at full precision to the control/IK code.
    np.testing.assert_allclose(start['current_eef']['left']['position'], [1., 2., 3.])
    packet = invoke(tools)
    visible = wire(packet)
    assert visible['current_eef'] == measured
    assert len(visible['student_eef_trajectory']) == 32
    for row in visible['student_eef_trajectory']:
        for arm in ('left', 'right'):
            pose = row[arm]
            dy = .01 + .04 * pose['gripper_opening']
            assert 'position' not in pose and pose['fingertips_m'] == {
                'link7': [.1, round(dy, 3), 0.], 'link8': [.1, -round(dy, 3), 0.]}
    assert wire({'previous_observation': start})['previous_observation']['current_eef'] == measured
    acknowledgement = wire(invoke(tools, response=response(tools.request)))
    assert acknowledgement['current_eef']['left']['fingertips_m'] is None  # stale sensor sample


def test_full_chunk_edit(tmp_path, monkeypatch):
    class FullChunkSim(WallSim):
        def request(self, op, **args):
            result = super().request(op, **args)
            if op == 'metadata':
                result['max_episode_steps'] = 16
            elif op == 'teacher_observation':
                result['remaining_steps'] = 16 - self.tick
            elif op == 'chunk_step':
                for row in result['steps']:
                    row['truncated'] = self.tick >= 16
            return result

    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')
    rollout = WallTools(tmp_path, 'arrange_largest_number', Student(), rpc_factory=FullChunkSim)
    invoke(rollout)
    packet = invoke(rollout)
    limits = {'student': 16, 'edit': 16, 'eef': 30}
    assert packet['execution_step_limits'] == rollout.run['execution_step_limits'] == limits
    action = response(rollout.request, 'edit')
    action['edit']['left']['delta_position'] = [.016, 0., 0.]
    action['steps'] = 17
    with pytest.raises(InputError, match='1..16'):
        invoke(rollout, response=action)
    assert rollout.tick == 0
    action['steps'] = 16
    result = invoke(rollout, response=action)
    assert result['previous_result']['executed_steps'] == rollout.counters['edited_steps'] == 16
    rows = json.loads((tmp_path/'edit_000.json').read_text())
    np.testing.assert_allclose([row['target']['left']['position'][0] for row in rows],
                               np.arange(1, 17) / 1000)
    assert all(row['target']['right']['position'][0] == 0. for row in rows)


def test_whole_task_is_actual_default_without_initial_subtask_call(tmp_path,monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT','rgb')
    student=Student();r=WallTools(tmp_path,'arrange_largest_number',student,rpc_factory=WallSim,max_decisions=0)
    invoke(r)
    original=r.obs['instruction']
    assert r._policy_observation()['policy_instruction_context']['source']=='native_whole_task'
    invoke(r)
    assert student.prompt==original and r.subtask is None and not r.subtask_history
    assert r.obs['instruction']==original


def test_explicit_full_goal_and_decomposition_report_correct_scope(tmp_path,monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT','rgb')
    r=WallTools(tmp_path,'arrange_largest_number',Student(),rpc_factory=WallSim)
    invoke(r);original=r.obs['instruction']
    assert r.set_subtask(original)['policy_instruction_context']['source']=='native_whole_task'
    result=r.set_subtask('Move the left digit into position.')
    assert result['policy_instruction_context']['source']=='gpt_subtask'
    assert result['native_task_instruction']==original
    assert result['physical_steps']==0 and result['history_preserved']
    assert r.obs['instruction']==original


def test_required_whole_task_trial_prevents_premature_narrowing(tmp_path,monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT','rgb')
    monkeypatch.setenv('WALL_REQUIRE_WHOLE_TASK_TRIAL','1')
    student=Student();r=WallTools(tmp_path,'arrange_largest_number',student,rpc_factory=WallSim)
    invoke(r);original=r.obs['instruction']
    with pytest.raises(InputError,match='complete native task'):
        r.set_subtask('Move the left digit only.')
    assert r.subtask is None and not r.subtask_history
    assert r.set_subtask(original)['physical_steps']==0
    invoke(r)
    assert student.prompt==original and r.whole_task_trial_completed
    # Once back at the inference boundary, semantic-error recovery may narrow.
    r.phase='infer'
    assert r.set_subtask('Move the left digit only.')['policy_instruction']== 'Move the left digit only.'


def test_two_clients_never_share_goals_or_hold_state(tmp_path,monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT','rgb')
    monkeypatch.setenv('ROLLOUT_PI05_GRIPPER_MODE','hold_closed')
    for name in ('a','b'):(tmp_path/name).mkdir()
    a=WallTools(tmp_path/'a','arrange_largest_number',Student(),rpc_factory=WallSim)
    b=WallTools(tmp_path/'b','arrange_largest_number',Student(),rpc_factory=WallSim)
    assert a.gripper_hold is not b.gripper_hold and a.student.rollout is a and b.student.rollout is b
    invoke(a);invoke(b)
    a.set_subtask('Goal A');b.set_subtask('Goal B')
    assert a._policy_observation()['instruction']=='Goal A'
    assert b._policy_observation()['instruction']=='Goal B'
    x=np.zeros((32,16),np.float32);x[:,[3,11]]=1;x[:,[7,15]]=0.2
    y,_=a.preview_student_grippers(x)
    assert np.array_equal(y[:,[3,11]],x[:,[3,11]])
    assert np.all(y[:,[7,15]]==0)


def test_no_jev_and_account_thread_contract(tmp_path,monkeypatch):
    class Transport:
        def __init__(self,*a):self.process=SimpleNamespace(pid=0)
        def request(self,method,params,timeout):
            if method=='thread/start':
                self.params=params
                return dict(thread=dict(id='isolated-test'),model=run.MODEL,reasoningEffort=run.EFFORT)
            return {}
        def notify(self,*a):pass
        def close(self):pass
    monkeypatch.setenv('ROLLOUT_AUTH_PROFILE','desktop_chatgpt')
    monkeypatch.setattr(run.subprocess,'run',lambda *a,**k:SimpleNamespace(stdout='test'))
    monkeypatch.setattr('priora.robodojo.wall_oss.client.load_card',
                        lambda path, task: dict(text='Official task detail and scoring.'))
    monkeypatch.setenv('PRIORA_TASK_CARD', 'test.json')
    monkeypatch.setenv('PRIORA_TASK', 'build_tower')
    policy=WallCodexPolicy(tmp_path/'audit','unused',transport_factory=Transport)
    try:
        payload=policy.transport.params
        names=[t['name'] for t in payload['dynamicTools']]
        assert all(t.get('type')=='function' for t in payload['dynamicTools'])
        assert 'wall_set_subtask' in names and not any('onejev' in n or 'moss' in n for n in names)
        assert payload['allowProviderModelFallback'] is False
        assert 'WALL H32' in payload['developerInstructions'] and '1..16' in payload['developerInstructions']
        assert 'H50' not in payload['developerInstructions']
        instructions=payload['developerInstructions']
        assert 'For a single-object task, prioritize this whole-task input' in instructions
        assert 'Your internal task_progress/subgoals need not replace' in instructions
        assert 'not by itself evidence that WALL cannot follow the complete task' in instructions
        assert 'SEMANTIC' in instructions and 'uncertainty alone' in instructions
        assert 'After robodojo_start, use wall_set_subtask' not in instructions
        assert 'adjust 1..16 WALL controls' in instructions and 'edit: execute 1..5' not in instructions
        manual = policy.eef_manual.read_text()
        installed = list(policy.agent_workspace.rglob('eef_control.md'))
        assert len(installed) == 2 and all(p.read_text() == manual for p in installed)
        for installed_skill in [policy.workspace/'SKILL.md', *policy.agent_workspace.rglob('SKILL.md')]:
            text = installed_skill.read_text()
            assert 'H50' not in text and 'edit: execute 1..5' not in text
        assert 'WALL predicts 32 steps' in manual and 'two fingertips' in manual
        execute = next(t for t in payload['dynamicTools'] if t['name'] == 'robodojo_execute')
        assert 'student/edit 1..16' in execute['inputSchema']['properties']['response']['properties']['steps']['description']
        infer=next(t for t in payload['dynamicTools'] if t['name']=='pi05_infer')
        assert 'No initial wall_set_subtask call is required' in infer['description']
        assert 'For a single-object task' in (policy.workspace/'SKILL.md').read_text()
        assert json.loads((policy.workspace/'launch.json').read_text())['config']['forced_login_method']=='chatgpt'
    finally:policy.close()


@pytest.mark.parametrize('change_goal', [False, True])
def test_execute_returns_next_candidate_for_review(tmp_path, monkeypatch, change_goal):
    from ..skill.candidate_preview import add_candidate_images

    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')
    student = Student()
    rollout = WallTools(tmp_path, 'arrange_largest_number', student, rpc_factory=WallSim)
    execute = rollout.service_handlers['robodojo_execute']
    set_goal = rollout.service_handlers['wall_set_subtask']
    invoke(rollout)
    first = invoke(rollout)
    original_call = rollout.next_call()
    decision = response(rollout.request)
    arguments = dict(proposal_path=first['proposal_path'], output_dir=original_call['output_dir'])
    with pytest.raises(InputError):
        execute(**arguments, response=dict(decision, steps=17))
    assert rollout.tick == 0 and rollout.counters['predictions'] == 1

    combined = execute(**arguments, response=dict(decision, steps=1))
    assert rollout.tick == combined['step_id'] == 1
    assert rollout.counters['predictions'] == 2
    assert len(rollout.history) == 1 and rollout.sim.calls.count('chunk_step') == 1
    assert combined['previous_result']['executed_steps'] == 1
    assert combined['executed_request_id'] == combined['previous_result']['response']['request_id'] == first['request_id']
    assert combined['request_id'] != first['request_id']
    assert combined['images'] == rollout.observation_packet['images']
    assert combined['next_call'] == rollout.next_call()
    assert combined['next_call']['tool'] == 'robodojo_execute'
    rendered = add_candidate_images(rollout, combined, tool='robodojo_execute')
    assert rendered['candidate_trajectory']['request_id'] == combined['request_id']
    assert rendered['candidate_trajectory']['step_id'] == 1
    with pytest.raises(InputError):
        execute(**arguments, response=dict(decision, steps=1))
    assert rollout.tick == 1

    same = set_goal(rollout.obs['instruction'])
    assert same['request_id'] == combined['request_id'] and rollout.counters['predictions'] == 2
    if change_goal:
        old = rollout.next_call()
        replaced = set_goal('Put the right digit down.')
        assert student.prompt == 'Put the right digit down.'
        assert replaced['request_id'] != combined['request_id']
        assert replaced['proposal_path'] != combined['proposal_path']
        assert replaced['physical_steps'] == 0 and replaced['step_id'] == 1
        assert add_candidate_images(rollout, replaced, tool='wall_set_subtask')['candidate_trajectory']['request_id'] == replaced['request_id']
        assert json.loads((tmp_path/'proposals/001/request.json').read_text())['request_id'] == combined['request_id']
        assert (tmp_path/'proposals/001/actions.npz').is_file()
        assert (tmp_path/'proposal_001.npz').samefile(replaced['proposal_path'])
        with pytest.raises(InputError):
            execute(proposal_path=old['proposal_path'], output_dir=old['output_dir'], response=response(rollout.request))
        with pytest.raises(InputError):
            execute(proposal_path=replaced['proposal_path'], output_dir=old['output_dir'],
                    response=dict(response(rollout.request), request_id=combined['request_id']))
        assert rollout.tick == 1
    before = rollout.counters['predictions']
    last = response(rollout.request)
    last['steps'] = 1
    last['assessment']['execution_status'] = 'progressing'
    call = rollout.next_call()
    done = execute(proposal_path=call['proposal_path'], output_dir=call['output_dir'], response=last)
    assert done['rollout_finished'] and done['next_call'] is None and 'wall_candidate_status' not in done
    assert rollout.tick == 2 and rollout.counters['predictions'] == before


def test_new_candidate_failure_retries_only_inference(tmp_path, monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')
    rollout = WallTools(tmp_path, 'arrange_largest_number', Student(), rpc_factory=WallSim)
    invoke(rollout)
    invoke(rollout)
    call = rollout.next_call()
    decision = dict(response(rollout.request), steps=1)
    execute = rollout.service_handlers['robodojo_execute']
    # A late failure, after the root proposal link has already been published.
    with monkeypatch.context() as patch:
        def fail():
            raise RuntimeError('temporary FK failure')
        patch.setattr(rollout, 'preview_student_trajectory', fail)
        packet = execute(proposal_path=call['proposal_path'], output_dir=call['output_dir'], response=decision)
    assert packet['wall_candidate_status'] == 'unavailable' and 'temporary FK failure' in packet['candidate_error']
    assert packet['previous_result']['executed_steps'] == rollout.tick == 1
    assert packet['next_call']['tool'] == 'pi05_infer' and packet['next_call'] == rollout.next_call()
    assert not (tmp_path/'proposal_001.npz').exists()
    with pytest.raises(InputError):
        execute(proposal_path=call['proposal_path'], output_dir=call['output_dir'], response=decision)
    recovered = invoke(rollout)
    assert recovered['request_id'] != decision['request_id']
    assert (tmp_path/'proposal_001.npz').samefile(recovered['proposal_path'])
    assert rollout.tick == 1 and len(rollout.history) == 1
