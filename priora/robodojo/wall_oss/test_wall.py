"""Test native EEF semantics and independent episodes without pretending to test physics."""
import copy
import json
from types import SimpleNamespace
import numpy as np
import pytest
from .client import WallTools, WallCodexPolicy
from ..evaluation import full_case_specs
from ..io import InputError
from ..test_support import Sim, response as base_response, invoke
from ..skill import run


def response(request, mode='student'):
    return dict(base_response(request,mode),fine_operation=False)


def calibrate_review_fixture(rollout):
    # Synthetic camera looking at the mock robot origin from z=-1.
    for cam in rollout.camera_keys:
        rollout.obs[cam+'_intrinsics_K'] = np.array([[4.,0.,3.5],[0.,4.,3.5],[0.,0.,1.]])
        camera = np.eye(4)
        camera[2,3] = -1
        rollout.obs[cam+'_T_environment_camera'] = camera
    geometry = dict(gripper_scale=[0.,.04],gripper_sign=1,base_joint='j7',mimic=['j8',1.,0.],
        fingers={name:dict(joint=joint,axis_eef=[0,sign,0],tip_at_zero_eef=[.1,sign*.01,0],
                           joint_limits_m=[0,.04]) for name,joint,sign in [('link7','j7',1),('link8','j8',-1)]})
    rollout.finger_geometry = {a:geometry for a in ('left','right')}


def approve_fixture(rollout, packet):
    assert packet['physical_steps'] == 0 and packet['step_id'] == rollout.tick
    return rollout.review_projection(packet['projection_id'],'execute','cam_high','The projected endpoints are visible in the fixture.')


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
    assert r.obs['instruction']==original and packet['execution_step_limits']['student']==32
    assert packet['student_eef_trajectory'][0]['left']['quaternion_wxyz']==[1,0,0,0]
    with pytest.raises(InputError):r.set_subtask('Change goal after inference')
    d=response(r.request);d['steps']=33
    with pytest.raises(InputError):invoke(r,response=d)
    assert r.tick==0
    result=invoke(r,response=response(r.request))
    assert result['rollout_finished'] and r.tick==2
    assert np.load(tmp_path/'execution_000.npz')['actions'].shape==(2,16)
    assert r.history[0]['executed_gripper_closed']==[dict(left=True,right=True)]*2


def test_teacher_reads_opening_based_and_candidate_fingertips(tmp_path, monkeypatch):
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
                result['states'][6] = .5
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
    assert measured['left']['fingertips_m'] == {'link7': [.97, 2.1, 3.], 'link8': [1.03, 2.1, 3.]}
    assert measured['right']['fingertips_m'] is not None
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
    assert acknowledgement['current_eef']['left']['fingertips_m'] is not None  # stale sensor sample is ignored


def test_full_chunk_edit(tmp_path, monkeypatch):
    class FullChunkSim(WallSim):
        def request(self, op, **args):
            result = super().request(op, **args)
            if op == 'metadata':
                result['max_episode_steps'] = 32
            elif op == 'teacher_observation':
                result['remaining_steps'] = 32 - self.tick
            elif op == 'chunk_step':
                for row in result['steps']:
                    row['truncated'] = self.tick >= 32
            return result

    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')
    rollout = WallTools(tmp_path, 'arrange_largest_number', Student(), rpc_factory=FullChunkSim)
    invoke(rollout)
    packet = invoke(rollout)
    limits = {'student': 32, 'edit': 32, 'eef': 32}
    assert packet['execution_step_limits'] == rollout.run['execution_step_limits'] == limits
    action = response(rollout.request, 'edit')
    action['edit']['left']['delta_position'] = [.032, 0., 0.]
    action['steps'] = 33
    with pytest.raises(InputError, match='1..32'):
        invoke(rollout, response=action)
    assert rollout.tick == 0
    action['steps'] = 32
    calibrate_review_fixture(rollout)
    result = approve_fixture(rollout,invoke(rollout, response=action))
    assert result['previous_result']['executed_steps'] == rollout.counters['edited_steps'] == 32
    rows = json.loads((tmp_path/'edit_000.json').read_text())
    np.testing.assert_allclose([row['target']['left']['position'][0] for row in rows],
                               np.arange(1, 33) / 1000)
    assert all(row['target']['right']['position'][0] == 0. for row in rows)


def test_edit_uses_replacement_candidate_and_echoed_subtask(tmp_path, monkeypatch):
    from . import client

    goal = 'Move the right digit.'

    class PolicyRPC:
        sock = True

        def request(self, op, **args):
            if op == 'metadata':
                return Student.metadata
            if op == 'reset':
                return {}
            assert op == 'infer'
            prompt = args['observation']['instruction']
            actions = np.zeros((32, 16), np.float32)
            actions[:, [3, 11]] = 1
            actions[:, 0] = .08 if prompt == goal else .02
            return dict(received_prompt=prompt, actions=actions, seconds=0, memory={})

    class EditSim(WallSim):
        def request(self, op, **args):
            if op == 'wall_history':
                return dict(frames=[])
            result = super().request(op, **args)
            if op == 'metadata':
                result['max_episode_steps'] = 17
            elif op == 'teacher_observation':
                result['remaining_steps'] = 17 - self.tick
            elif op == 'chunk_step':
                for row in result['steps']:
                    row['truncated'] = self.tick >= 17
            return result

    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')
    monkeypatch.setattr(client, 'RPCClient', lambda *a, **kw: PolicyRPC())
    rollout = WallTools(tmp_path, 'arrange_largest_number', client.WallPolicyClient(), rpc_factory=EditSim)
    execute = rollout.service_handlers['robodojo_execute']
    invoke(rollout)
    first = invoke(rollout)
    advance = dict(response(rollout.request), steps=1)
    pending = execute(proposal_path=first['proposal_path'], output_dir=rollout.next_call()['output_dir'], response=advance)
    stale = response(rollout.request, 'edit')
    replacement = rollout.service_handlers['wall_set_subtask'](goal)
    assert replacement['step_id'] == pending['step_id'] == 1
    call = rollout.next_call()
    with pytest.raises(InputError, match='stale'):
        execute(proposal_path=replacement['proposal_path'], output_dir=call['output_dir'], response=stale)
    assert rollout.tick == 1
    decision = dict(response(rollout.request, 'edit'), steps=16)
    decision['assessment']['execution_status'] = 'progressing'
    decision['edit']['left']['delta_position'] = [.016, 0, 0]
    calibrate_review_fixture(rollout)
    preview = execute(proposal_path=replacement['proposal_path'], output_dir=call['output_dir'], response=decision)
    done = approve_fixture(rollout,preview)
    assert done['rollout_finished'] and rollout.counters['edited_steps'] == 16
    rows = json.loads((tmp_path / 'edit_001.json').read_text())
    np.testing.assert_allclose([row['target']['left']['position'][0] for row in rows],
                               .08 + np.arange(1, 17) / 1000)
    receipts = [json.loads(line) for line in (tmp_path / 'wall_instructions.jsonl').read_text().splitlines()]
    native = rollout.obs['instruction']
    assert [(r['step'], r['issued'], r['received']) for r in receipts] == [
        (0, native, native), (1, native, native), (1, goal, goal)]
    assert all(r['native'] == native for r in receipts)
    assert [r['source'] for r in receipts] == ['native_whole_task', 'native_whole_task', 'gpt_subtask']
    assert len({r['prediction_id'] for r in receipts}) == 3
    assert receipts[-1]['prediction_id'] == replacement['prediction_id'] == rollout.history[-1]['prediction_id']


@pytest.mark.parametrize('task', sorted({case['runtime_task'] for case in full_case_specs()}))
def test_initial_observation_uses_native_instruction_without_task_notes(tmp_path, monkeypatch, task):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')

    class TaskSim(WallSim):
        def request(self, op, **args):
            result = super().request(op, **args)
            if op == 'metadata':
                result['task'] = task
            return result

    tools = WallTools(tmp_path, task, Student(), rpc_factory=TaskSim)
    first = invoke(tools)
    saved = json.loads((tmp_path/'observations/000/observation.json').read_text())
    visible = json.loads(run.content_items(first, images=False)[0]['text'])
    for obs in (first, saved, visible):
        assert obs['instruction'] == 'Arrange the digits.'
        assert 'task_context' not in obs and 'requires_arm_return' not in obs
    assert json.loads((tmp_path/'run.json').read_text())['context_version'] == 'v5'


def test_policy_uses_only_short_instruction_or_active_subtask(tmp_path, monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.delenv('WALL_REQUIRE_WHOLE_TASK_TRIAL', raising=False)
    detail = '## Description\nArrange the digits.\n## Scoring\n' + 'criteria ' * 100

    class PairedSim(WallSim):
        def request(self, op, **kwargs):
            result = super().request(op, **kwargs)
            if op == 'teacher_observation':
                result['detailed_instruction'] = detail
            return result

    student = Student()
    r = WallTools(tmp_path, 'arrange_largest_number', student, rpc_factory=PairedSim)
    kwargs = r.next_call().copy()
    kwargs.pop('tool')
    first = r.start_and_propose(**kwargs)
    assert first['instruction'] == detail
    short = 'Arrange the digits.'
    assert student.prompt == short
    assert r._policy_observation()['instruction'] == short
    assert 'detailed_instruction' not in r._policy_observation()
    for goal in ('Move the left digit.', 'Move the right digit.'):
        revised = r.set_subtask(goal)
        assert student.prompt == revised['policy_instruction'] == goal
        assert r._policy_observation()['instruction'] == goal
        assert r.request['instruction'] == detail
    with pytest.raises(InputError):
        r.set_subtask('Other goal\n## Scoring\n- 100')
    assert r.set_subtask(detail)['policy_instruction'] == short
    assert r.request['instruction'] == detail
    assert student.prompt == short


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
    monkeypatch.setenv('PRIORA_TASK_CARD', 'test.json')
    monkeypatch.setenv('PRIORA_TASK', 'build_tower')
    policy=WallCodexPolicy(tmp_path/'audit','unused',transport_factory=Transport)
    try:
        payload=policy.transport.params
        names=[t['name'] for t in payload['dynamicTools']]
        assert all(t.get('type')=='function' for t in payload['dynamicTools'])
        assert 'wall_set_subtask' in names and not any('onejev' in n or 'moss' in n for n in names)
        assert payload['allowProviderModelFallback'] is False
        assert 'WALL H32' in payload['developerInstructions'] and '1..32' in payload['developerInstructions']
        assert 'H50' not in payload['developerInstructions']
        instructions=payload['developerInstructions']
        assert 'official detailed instruction supplied by robodojo_start' in instructions
        assert 'DA3 FT7' in instructions and 'can be inaccurate' in instructions
        assert 'prioritize the trajectory projection for visual alignment' in instructions
        policy_material = '\n'.join([instructions, json.dumps(payload['dynamicTools']),
                                     *(p.read_text() for p in policy.agent_workspace.rglob('*.md'))]).lower()
        for hint in ('task_context','requires_arm_return','prong and slot','plug tip','peg tip','socket opening','for a hole',
                     'opening_center','hole rim','opening lines up with a protrusion'):
            assert hint not in policy_material
        assert 'For a single-object task, prioritize this whole-task input' in instructions
        assert 'Your internal task_progress/subgoals need not replace' in instructions
        assert 'not by itself evidence that WALL cannot follow the complete task' in instructions
        assert 'SEMANTIC' in instructions and 'uncertainty alone' in instructions
        assert 'After robodojo_start, use wall_set_subtask' not in instructions
        assert 'adjust 1..32 WALL controls' in instructions and 'edit: execute 1..5' not in instructions
        manual = policy.eef_manual.read_text()
        installed = list(policy.agent_workspace.rglob('eef_control.md'))
        assert len(installed) == 2 and all(p.read_text() == manual for p in installed)
        for installed_skill in [policy.workspace/'SKILL.md', *policy.agent_workspace.rglob('SKILL.md')]:
            text = installed_skill.read_text()
            assert 'H50' not in text and 'edit: execute 1..5' not in text
        for text in (manual, instructions, *(p.read_text() for p in installed)):
            assert 'delta_position_m' in text and 'delta_rpy_deg' in text and 'fingertip_delta_m' in text
        assert 'WALL predicts 32 steps' in manual
        execute = next(t for t in payload['dynamicTools'] if t['name'] == 'robodojo_execute')
        assert 'student/edit 1..32' in execute['inputSchema']['properties']['response']['properties']['steps']['description']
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
        execute(**arguments, response=dict(decision, steps=33))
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


def test_start_service_returns_reviewable_candidate_without_controls(tmp_path, monkeypatch):
    from ..skill.candidate_preview import add_candidate_images

    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')
    class CalibratedTools(WallTools):
        def start(self, **arguments):
            packet = super().start(**arguments)
            calibrate_review_fixture(self)
            return packet

    robot = CalibratedTools(tmp_path, 'arrange_largest_number', Student(), rpc_factory=WallSim)
    args = robot.next_call().copy()
    start = robot.service_handlers[args.pop('tool')](**args)
    assert start['wall_candidate_status'] == 'ready'
    assert robot.tick == 0 and not robot.history and robot.counters['predictions'] == 1
    assert start['next_call']['tool'] == 'robodojo_execute'
    shown = add_candidate_images(robot, start, tool='robodojo_start')
    assert shown['candidate_trajectory']['request_id'] == start['request_id']
    assert shown['candidate_trajectory_images']
    new = robot.set_subtask('Move the left digit into position.')
    assert new['request_id'] != start['request_id'] and robot.tick == 0
    assert robot.counters['predictions'] == 2


def test_persistent_robot_geometry_is_asset_scoped(tmp_path, monkeypatch):
    import hashlib
    from .robot_geometry_store import save_robot_geometry

    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path))
    xml = b'<robot name="test"/>'
    sha = hashlib.sha256(xml).hexdigest()
    arms = ('left', 'right')
    source = dict(urdf_sha256=sha)
    cams = {f'cam_{a}_wrist': dict(source=source, T_eef_camera=np.eye(4).tolist()) for a in arms}
    cams['cam_high'] = dict(T_environment_camera=np.eye(4).tolist())
    optics = {c:dict(K=np.eye(3).tolist(), original_size_wh=[32,24]) for c in cams}
    obs = dict(episode_id='one', camera_geometry=dict(cameras=cams), camera_intrinsics=optics)
    tips = {a:dict(urdf_sha256=sha, fingers={}) for a in arms}
    r = save_robot_geometry(obs, tips, lambda:dict.fromkeys(arms, xml))
    initial_mtime = r.stat().st_mtime_ns
    obs['episode_id'] = 'two'
    cams['cam_high']['T_environment_camera'][1][3] = 99.
    cached = save_robot_geometry(obs, tips, lambda:pytest.fail('Unexpected URDF transfer'))
    assert cached == r and cached.stat().st_mtime_ns == initial_mtime
    j = json.loads(r.read_text())
    assert (r.parent/j['arms']['left']['urdf']).read_bytes() == xml
    assert 'episode_id' not in j and 'T_environment_camera' not in j['optics']['cam_high']
    cams['cam_left_wrist']['T_eef_camera'][0][3] = .1
    assert save_robot_geometry(obs, tips, lambda:pytest.fail()) != r
    tips['left']['urdf_sha256'] = '0'*64
    with pytest.raises(ValueError, match='identities disagree'):
        save_robot_geometry(obs, tips, lambda:pytest.fail())


def test_start_inference_retry_preserves_reset_and_goal_choice(tmp_path, monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES', '0')

    class InterruptedStudent(Student):
        attempts = 0

        def infer(self, obs, path):
            self.attempts += 1
            if self.attempts == 1:
                raise OSError('test policy interruption')
            return super().infer(obs, path)

    robot = WallTools(tmp_path, 'arrange_largest_number', InterruptedStudent(), rpc_factory=WallSim)
    args = robot.next_call().copy()
    packet = robot.service_handlers[args.pop('tool')](**args)
    assert packet['wall_candidate_status'] == 'unavailable'
    assert packet['next_call'] == robot.next_call() and robot.next_call()['tool'] == 'pi05_infer'
    assert robot.tick == 0 and not robot.history
    proposal = invoke(robot)
    assert proposal['next_call']['tool'] == 'robodojo_execute'
    assert robot.sim.calls.count('reset') == 1
    assert robot.set_subtask('Move the left digit.')['request_id'] != proposal['request_id']
