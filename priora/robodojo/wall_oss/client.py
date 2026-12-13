"""WALL proposals keep their native 16D EEF format through observation and ACK."""
import copy
import json
import hashlib
import os
import shutil
from pathlib import Path
import time
import uuid

import numpy as np
from PIL import Image

from ..grounding import pixel_observation
from ..io import InputError, write_json
from ..robodojo_server.fingertips import predict_fingertips
from ..robodojo_server.client import RoboDojoTools, ARMS
from ..robodojo_server.protocol import RPCClient
from ..pi05_server.gripper_hold import GripperHold
from ..skill.run import CodexPolicy
from . import delta_review, projection_review, view_tools
from .robot_geometry_store import save_robot_geometry
from .handover import DIRECTIONS
from .grasp_supervisor import MODES, measurements, supervision_mode


class WallGripperHold(GripperHold):
    def metadata(self):
        result=super().metadata()
        result['note']=result['note'].replace('Pi05','WALL').replace('pi05','WALL')
        return result


class WallPolicyClient:
    def __init__(self, port=19660):
        self.rpc = RPCClient('127.0.0.1', port, timeout=600)
        self.metadata = self.rpc.request('metadata')
        if self.metadata.get('backend') != 'WALL-OSS/native-EEF':
            raise RuntimeError('Wrong student service')
        self.port = port
        self.session_id=None;self.index=0;self.last_frame=-1

    def infer(self, observation, output):
        r=self.rollout
        if self.rpc.sock is None:
            # Inference can be retried at the same tick. Keep the server's episode memory.
            self.rpc = RPCClient('127.0.0.1', self.port, timeout=600)
        if self.session_id is None:
            self.session_id=r.episode
            self.rpc.request('reset',session_id=self.session_id)
        state={}
        for i,arm in enumerate(ARMS):
            state[arm+'_arm_joint_state']=observation['states'][7*i:7*i+6]
            state[arm+'_ee_joint_state']=observation['states'][7*i+6:7*i+7]
            state[arm+'_ee_pose']=np.r_[observation['eef_positions'][i],observation['eef_quaternions_wxyz'][i]]
        while self.last_frame >= 0 and r.tick-self.last_frame > 32:
            until = self.last_frame + 32
            history = r._rpc('wall_history', after=self.last_frame, until=until)['frames']
            ack = self.rpc.request('observe_history', session_id=self.session_id, after=self.last_frame,
                                   until=until, frames=history)
            if ack['step_id'] != until:
                raise RuntimeError('WALL history advance was not acknowledged')
            if hasattr(r, 'observe_wall_frames'):
                r.observe_wall_frames(history)
            self.last_frame = until
        frames=r._rpc('wall_history',after=self.last_frame)['frames']
        obs=dict(vision={key:dict(color=observation[key]) for key in r.camera_keys},
                 state=state,instruction=observation['instruction'])
        result=self.rpc.request('infer',session_id=self.session_id,tick=r.tick,task=r.task,
                                observation=obs,frames=frames)
        if result['received_prompt'] != observation['instruction']:
            raise RuntimeError('WALL received a different subtask')
        self.last_frame=r.tick
        raw=np.asarray(result['actions'],np.float32); actions=raw.copy()
        actions[:,[7,15]]=np.clip(actions[:,[7,15]],0,1)
        np.savez_compressed(output,raw_actions=raw,actions=actions,
                            **{k:observation[k] for k in (*r.camera_keys,'states','eef_positions','eef_quaternions_wxyz')})
        self.index+=1
        prediction=dict(prediction_id=uuid.uuid4().hex,inference_index=self.index-1,
            inference_seconds=result['seconds'],policy_instruction=observation['instruction'],
            frame_transport='controller_rpc',
            policy_server_received_prompt=result['received_prompt'],
            policy_instruction_context=observation.get('policy_instruction_context'),
            wall_memory=result['memory'],student_backend=self.metadata['backend'])
        write_json(Path(output).with_name('wall_memory.json'),dict(
            session_id=self.session_id,step_id=r.tick,**result['memory']))
        with (r.output / 'wall_instructions.jsonl').open('a', encoding='utf-8') as audit:
            audit.write(json.dumps(dict(
                step=r.tick, session=self.session_id, native=r.obs['instruction'],
                issued=prediction['policy_instruction'], received=result['received_prompt'],
                source=observation['policy_instruction_context']['source'],
                prediction_id=prediction['prediction_id'], inference_index=prediction['inference_index'],
            ), ensure_ascii=False) + '\n')
        return actions,prediction

    def close(self):
        try:
            if self.session_id is not None and self.rpc.sock is not None:
                self.rpc.request('close',session_id=self.session_id)
        finally:self.rpc.close()


class WallTools(RoboDojoTools):
    student_max_steps = 32
    step_limits = dict(RoboDojoTools.step_limits, student=student_max_steps, edit=student_max_steps, eef=student_max_steps)

    @classmethod
    def validate(cls, response, request):
        supervision_mode(response)
        if response.get("handover","off") not in DIRECTIONS:
            raise ValueError("Expected off, left_to_right or right_to_left")
        if request.get('grasp_alarm') and response.get('mode') != 'eef':
            raise ValueError('Inspect the grasp alarm and submit a direct EEF correction.')
        super().validate(response, request)

    def execution_step_limits(self):
        result = super().execution_step_limits()
        if getattr(self, 'meta', {}).get('automatic_eef_timing'):
            result['eef'] = int(getattr(self, 'obs', {}).get('remaining_steps', self.meta['max_episode_steps']))
        return result

    def prepare_response(self, response):
        if (isinstance(response, dict) and response.get('mode') == 'eef'
                and self.meta.get('automatic_eef_timing') and not self.pending_view):
            from .eef_timing import seed_schedule
            return seed_schedule(response, self.request['current_eef'], self.request['remaining_steps'],
                                 self.meta['control_dt'])
        return response

    def preflight_eef(self, response, nodes):
        if not self.meta.get('automatic_eef_timing') or self.pending_view:
            return super().preflight_eef(response, nodes)
        report = self._rpc('check_eef_waypoints', waypoints=nodes, automatic_timing=True)
        travel = [node['steps'] for node in nodes]
        checks = report.get('waypoints', [])
        if (report.get('travel_steps') != travel or len(checks) != len(nodes) or
                report.get('motion_smoothing', {}).get('travel_steps') != travel):
            raise RuntimeError('EEF preflight changed the requested travel schedule')
        durations = [check.get('requested_steps') for check in checks]
        if (any(type(n) is not int or n < start for n,start in zip(durations,travel))
                or sum(durations) > self.request['remaining_steps']):
            raise RuntimeError('Invalid automatic EEF duration from simulator')
        nodes = [dict(node, steps=n) for node,n in zip(nodes,durations)]
        response = dict(response, steps=sum(durations), eef_timing='automatic')
        if response.get('waypoints'):
            response['waypoints'] = nodes
        return response, nodes, report

    def verify_eef_report(self, report, **kwargs):
        from .curobo_kinematics import VERSION, limits
        from ..robodojo_server.waypoint_guard import verify_report
        if self.meta.get('gpt_eef_solver') == VERSION:
            expected = limits(self.meta['control_dt'])
            if kwargs.get('nodes') is not None and (self.meta.get('automatic_eef_timing') or
                    (getattr(self, 'pending_view', None) and self.meta.get('observer_episode_budget'))):
                expected['max_total_steps'] = kwargs['expected_remaining_steps']
            kwargs.update(expected_limits=expected,expected_solver=VERSION)
        elif self.meta.get('grasp_supervisor_version') == 1:
            from ..robodojo_server.reachability import limits as native_limits
            kwargs['expected_limits'] = dict(native_limits(), max_total_steps=32)
        verified=verify_report(report, **kwargs)
        if kwargs.get('nodes') is not None and (self.meta.get('motion_smoothing') or 'travel_steps' in report):
            from . import motion_smoothing as smooth
            from ..robodojo_server.reachability import checked_targets
            # The simulator validates/canonicalizes targets before hashing them.
            # Match that representation, including integer-to-float conversion.
            nodes=[dict(n,target=checked_targets(n['target'])) for n in kwargs['nodes']]
            detail=report.get('motion_smoothing') or {}
            if (detail.get('version') != smooth.VERSION or
                    detail.get('joint_alpha') != (smooth.JOINT_ALPHA if self.meta.get('motion_smoothing') else None) or
                    detail.get('nodes_sha256') != smooth.digest(nodes)):
                raise RuntimeError('EEF smoothing metadata differs between client and simulator')
            schedule=smooth.verified_schedule(nodes,detail)
            self._verified_smooth_eef=(self.tick,smooth.digest(kwargs['nodes']),schedule)
            # The archived RPC contains the exact controls. Keep the model's
            # reachability result compact for both accepted and rejected plans.
            verified=dict(verified,motion_smoothing={k:v for k,v in detail.items() if k!='eef_schedule'})
        return verified

    def correction_targets(self,response):
        if response['mode']=='eef' and (self.meta.get('motion_smoothing') or response.get('eef_timing') == 'automatic'):
            from .motion_smoothing import digest
            from ..robodojo_server.eef_waypoints import validated_waypoints
            nodes=validated_waypoints(response,self.request)
            verified=getattr(self,'_verified_smooth_eef',None)
            if verified is None or verified[:2] != (self.tick,digest(nodes)):
                raise RuntimeError('No matching smoothed EEF preflight for this step')
            return copy.deepcopy(verified[2])
        return super().correction_targets(response)

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        previous=self.gripper_hold
        self.gripper_hold=WallGripperHold(previous.mode,previous.close_threshold,previous.release_threshold)
        self.student.rollout=self
        self.subtask=None;self.subtask_history=[]
        self.finger_geometry = None
        self.require_whole_task_trial=os.environ.get('WALL_REQUIRE_WHOLE_TASK_TRIAL')=='1'
        self.whole_task_trial_completed=False
        self._combined_decision = None
        self._proposal_revision = 0
        self.external = None
        self.view_openings = None
        self.pending_view = None
        self.pending_projection = None
        self.service_handlers = {'robodojo_start': self.start_and_propose, 'wall_review_projection': self.review_projection, 'wall_camera_view': lambda **kw: view_tools.view_tool(self, **kw), 'wall_set_subtask': self.set_subtask,
                                 'robodojo_execute': self.submit_action}

    def _rpc(self,op,**kwargs):
        if (op in ('check_eef_waypoints','eef_joint_target') and self.pending_view
                and self.meta.get('segmented_observer')):
            kwargs['observer_arm'] = self.pending_view['arm']
            kwargs['main_view_points'] = ([f['xyz'] for f in self.pending_view['relation_features']]
                if 'relation_features' in self.pending_view else [self.pending_view['target']])
            if 'main_clearance_floor' in self.pending_view:
                kwargs['main_clearance_floor'] = self.pending_view['main_clearance_floor']
            if op == 'check_eef_waypoints' and self.meta.get('observer_episode_budget'):
                kwargs['use_episode_budget'] = True
        if op == 'chunk_step' and self.pending_view and self.pending_view.get('review_on_entry') and self.meta.get('observer_visual_checkpoint'):
            view = self.pending_view
            kwargs['observer_review'] = dict(arm=view['arm'], points=(
                [f['xyz'] for f in view['relation_features']] if 'relation_features' in view else [view['target']]))
        if op in ('wall_eef_step','chunk_step'):
            reserve=int(os.environ.get('WALL_MIN_FREE_BYTES',str(int(1.5*2**30))))
            waited=False
            while True:
                native=self.sim.request('wall_storage',episode_id=self.episode,step_id=self.tick)
                local=shutil.disk_usage(self.output).free
                if min(local,native['free_bytes']) >= reserve:break
                waited=True
                write_json(self.output/'storage_wait.json',dict(state='waiting',step_id=self.tick,
                    controller_free_bytes=local,simulator_free_bytes=native['free_bytes'],reserve_bytes=reserve))
                time.sleep(5)
            if waited:
                write_json(self.output/'storage_wait.json',dict(state='resumed',step_id=self.tick))
        return super()._rpc(op,**kwargs)

    def end_external(self):
        self.external = None

    def current_external_view(self):
        observer = self.external
        if not observer or not observer.get('view_acquired', True) or not view_tools.main_fusion_enabled():
            return None
        cached = observer.get('decision_view')
        if cached and cached['episode_id'] == self.episode and cached['step_id'] == self.tick:
            return cached
        arm = observer['arm']
        steps = {0, observer.get('reference_step', observer['start'])}
        if cached and cached['episode_id'] == self.episode:
            steps.add(cached['step_id'])
        refs = sorted(s for s in steps if 0 <= s < self.tick)[-2:]
        reply = self._rpc('wall_fused_view', arm=arm, reference_steps=refs)
        frame = dict(episode_id=self.episode, step_id=self.tick, observer=arm)
        if (reply.get('episode_id'), reply.get('step_id')) != (self.episode, self.tick):
            frame.update(source='raw', unavailable='External view identity mismatch')
        elif reply.get('unavailable'):
            frame.update(source='raw', unavailable=reply['unavailable'])
        else:
            version = reply.get('fusion_version', 'legacy')
            path = self.observation_path.parent / f'external_main_{arm}_{version}_{self.tick:06d}.png'
            Image.fromarray(reply['rgb']).save(path)
            frame.update(reply, path=str(path))
            # Older fusion services provide geometry only.
            frame.setdefault('source', 'measured_reprojection')
        observer['decision_view'] = frame
        return frame

    def _attach_external_view(self, packet):
        frame = self.current_external_view()
        if frame is not None:
            packet['current_external_view'] = {k: v for k, v in frame.items() if k != 'rgb'}

    def start(self, **arguments):
        result = super().start(**arguments)
        self.home_eef=self.obs['eef_positions'].copy()
        geometry_path = save_robot_geometry(result, self.finger_geometry,
            lambda: self._rpc('wall_robot_urdfs')['urdfs'])
        if geometry_path is not None:
            fixed = json.loads(geometry_path.read_text())
            self.finger_geometry = {arm: model['fingertips'] for arm, model in fixed['arms'].items()}
            result['robot_geometry_file'] = str(geometry_path)
            self.run['robot_geometry_file'] = str(geometry_path)
            write_json(self.audit_dir/'run.json', self.run)
        return result

    def start_and_propose(self, **arguments):
        observation = self.start(**arguments)
        self._combined_decision = len(self.history)
        return self._with_next_candidate(observation)

    def target_proposal(self,target):
        if self.view_openings:
            target={a:dict(t,gripper_opening=self.view_openings[a]) if a in self.view_openings else t for a,t in target.items()}
        return super().target_proposal(target)

    def current_eef(self):
        poses = super().current_eef()
        if self.finger_geometry is None:
            self.finger_geometry = self._rpc('wall_robot_geometry').get('fingertip_geometry', {})
        for arm, pose in poses.items():
            pose['fingertips_m'] = None
            if self.finger_geometry.get(arm):
                opening = np.clip(pose['gripper_opening_command'], 0, 1)
                tips = predict_fingertips(dict(pose, gripper_opening=opening), self.finger_geometry[arm])
                pose['fingertip_source'] = 'URDF and reported opening (estimated)'
                pose['fingertips_m'] = tips
                pose['tip_center_m'] = np.mean(list(tips.values()), axis=0).tolist()
        return poses

    def trajectory(self):
        rows = super().trajectory()
        geometry = self.fk.get('fingertip_geometry') or {}
        for row in rows:
            for arm in ARMS:
                pose = row[arm]
                pose['fingertips_m'] = (predict_fingertips(pose, geometry[arm])
                                        if arm in geometry else None)
        return rows

    def next_call(self):
        observer = getattr(self, 'external', None)
        review = (observer or {}).get('visual_review')
        if self.phase == 'infer' and review and review['step_id'] == self.tick:
            return dict(tool='wall_camera_view', arm=observer['arm'], observed_step=self.tick)
        call = super().next_call()
        if self.phase == 'infer' and self._proposal_revision:
            directory = Path(call['output_dir'])
            call['output_dir'] = str(directory.with_name(f'{directory.name}_r{self._proposal_revision}'))
        if self.phase == 'execute' and self.request.get('grasp_alarm'):
            call['response'] = 'Inspect current evidence and supply a direct EEF correction.'
        elif self.phase == 'execute' and not self.history:
            call['response'] = 'Review this first prefix now. For a coarse WALL approach or ordinary grasp, use student, fine_operation=false and appropriate grip monitoring. Shorten before precise contact.'
        return call

    def _retire_candidate(self, directory):
        # Keep every version's arrays and request in its own directory. The two
        # decision-number aliases are reserved for the candidate actually reviewed.
        self.phase = 'infer'
        self._proposal_revision += 1
        decision = len(self.history)
        request = self.output / f'request_{decision:03d}.json'
        if request.exists():
            request.rename(directory / 'request.json')
        (self.output / f'proposal_{decision:03d}.npz').unlink(missing_ok=True)

    def _infer_proposal(self, directory):
        try:
            packet = super()._infer_proposal(directory)
            self.request['student_backend'] = 'WALL-OSS/native-EEF'
            packet['student_backend'] = self.request['student_backend']
            prior = {arm: opening < .5 for arm, opening in measurements(self.obs).items()}
            if self.history and self.history[-1]['executed_gripper_closed']:
                prior.update(self.history[-1]['executed_gripper_closed'][-1])
            self.request['previous_gripper_closed'] = packet['previous_gripper_closed'] = prior
            self._attach_external_view(packet)
            if 'current_external_view' in packet:
                self.request['current_external_view'] = packet['current_external_view']
            write_json(self.output/f'request_{len(self.history):03d}.json', self.request)
            write_json(directory/'proposal.json', packet)
        except Exception as error:
            # Also releases a partially published candidate for an inference-only retry.
            self._retire_candidate(directory)
            raise InputError(f'WALL proposal unavailable: {error}. Retry inference from the current observation.') from error
        if self.subtask is None or self.subtask == self.obs['instruction']:
            self.whole_task_trial_completed = True
        return packet

    def _with_next_candidate(self, packet):
        call = self.next_call()
        try:
            proposal = self.infer(observation_path=call['observation_path'], output_dir=call['output_dir'])
        except InputError as error:
            # Only proposal generation failed. The preceding action or goal change stands.
            return dict(packet, wall_candidate_status='unavailable', candidate_error=str(error),
                        next_call=self.next_call())
        return {**packet, **proposal, 'wall_candidate_status': 'ready'}

    def begin_observer_followup(self):
        """Bind a host-only camera movement to this measured observation, with no WALL prediction."""
        if self.phase != 'infer':
            raise InputError('Observer follow-up requires a fresh post-action observation')
        decision = len(self.history)
        self.proposal_path = self.output / f'request_{decision:03d}.json'
        self.request = dict(request_id=uuid.uuid4().hex, episode_id=self.episode, step_id=self.tick,
                            decision=decision, current_eef=self.current_eef(),
                            current_state=self.observation_packet['current_state'],
                            images=self.observation_packet['images'],
                            gate_policy='failure-or-intent', execution_step_limits=self.execution_step_limits(),
                            remaining_steps=int(self.obs['remaining_steps']), student_eef_trajectory=[],
                            policy_instruction=self.subtask or self.obs['instruction'],
                            source='gpt_observer_followup', prediction_id=None)
        write_json(self.proposal_path, self.request)
        self.actions = np.empty((0, 16), np.float32)
        self.prediction = {'prediction_id': None}
        self.phase = 'execute'

    def submit_action(self, revise_projection=None, next_wrist_rgb=None, **arguments):
        self._check_next_wrist(next_wrist_rgb)
        response = arguments.get('response')
        if not isinstance(response, dict) or type(response.get('fine_operation')) is not bool:
            raise InputError('Classify this action prefix with fine_operation=true or false.')
        if response['fine_operation'] != isinstance(response.get('alignment'), dict):
            raise InputError('For a fine action supply the visible alignment feature and its target box.')
        if revise_projection is not None:
            if (not isinstance(revise_projection, dict)
                    or set(revise_projection) != {'projection_id','camera','evidence'}):
                raise InputError('Identify the projection being revised, its camera and visual evidence.')
            if response.get('mode') not in ('eef','edit') and not (
                    response.get('mode') == 'student' and response['fine_operation']):
                raise InputError('The replacement must generate a new projection before motion.')
            self._check('robodojo_execute', arguments)
            self.review_projection(verdict='revise', **revise_projection)
        start = self.tick
        packet = self.execute_and_propose(**arguments)
        if self.pending_projection is not None:
            self.pending_projection['next_wrist_rgb'] = next_wrist_rgb
        return self._with_requested_wrist(packet, start, next_wrist_rgb)

    @staticmethod
    def _check_next_wrist(camera):
        if camera not in (None, 'cam_left_wrist', 'cam_right_wrist'):
            raise InputError('Choose a left or right wrist RGB image.')

    def _with_requested_wrist(self, packet, start, camera):
        if camera and self.tick > start and not packet.get('rollout_finished') and packet.get('step_id') == self.tick:
            return dict(packet, requested_wrist_rgb=camera)
        return packet

    def _projection_identity(self):
        return (self.episode, self.tick, self.request['request_id'], self.prediction['prediction_id'],
                self.phase, (self.external or {}).get('arm'), self.subtask,
                hashlib.sha256(np.asarray(self.actions).tobytes()).hexdigest())

    def execute(self, **arguments):
        self.pending_projection = None
        prepared = self._prepare_action(arguments)
        response = prepared[1]
        mode = response['mode']
        if self.pending_view or (mode not in ('eef','edit') and not response.get('fine_operation')):
            return self._execute_prepared(*prepared)
        targets = self.correction_targets(response) if mode != 'student' else None
        if targets is not None:
            path = []
            for target in targets:
                row = {}
                for arm, pose in target.items():
                    opening = (self.view_openings or {}).get(arm)
                    if opening is None:
                        opening = pose['gripper_opening'] if 'gripper_opening' in pose else float(not pose['gripper_closed'])
                    row[arm] = dict(pose, gripper_opening=opening)
                path.append(row)
        else:
            path = self.trajectory()[:response['steps']]
        if len(path) != response['steps']:
            raise InputError('Incomplete action trajectory; no controls executed.')
        token = uuid.uuid4().hex
        directory = self.output/'action_projections'/token
        try:
            focus = response.get('alignment') or {}
            if not isinstance(focus, dict):
                raise InputError('Expected an alignment object')
            needs_surface = focus.get('moving_feature') in ('held_point', 'opening_center')
            projected = pixel_observation(self, 'alignment') if needs_surface else self.obs
            images, visible, alignment = projection_review.render(
                projected, self.finger_geometry or self.fk.get('fingertip_geometry'), path,
                response.get('alignment'), directory, (self.external or {}).get('arm'),
                current_eef=self.current_eef())
        except InputError:
            raise
        except (KeyError, ValueError, np.linalg.LinAlgError) as error:
            raise InputError(f'Projection unavailable: {error}. No controls executed.') from error
        packet = dict(episode_id=self.episode, request_id=self.request['request_id'], step_id=self.tick,
                      projection_id=token, action_mode=mode, planned_steps=len(path), physical_steps=0,
                      projection_images=images, alignment=alignment, endpoint_visible_in=visible,
                      next_call=dict(tool='wall_review_projection',projection_id=token))
        write_json(directory/'preview.json',packet)
        self.pending_projection = dict(identity=self._projection_identity(), arguments=copy.deepcopy(arguments),
            prepared=prepared, targets=targets, packet=packet)
        return packet

    def review_projection(self, projection_id, verdict, camera, evidence, next_wrist_rgb=None):
        self._check_next_wrist(next_wrist_rgb)
        pending = self.pending_projection
        if (not pending or projection_id != pending['packet']['projection_id']
                or pending['identity'] != self._projection_identity()):
            raise InputError('Stale or missing action projection. Submit the action for a new preview.')
        packet = pending['packet']
        check = packet['alignment']
        if (verdict not in ('execute','revise') or not isinstance(evidence,str) or not evidence.strip()
                or camera not in {item['camera'] for item in packet['projection_images']}):
            raise InputError('Inspect one returned view and give a verdict and visual evidence.')
        if verdict == 'execute':
            if check and (not check['inside_target'] or camera != check['camera']):
                raise InputError('The reviewed functional point must land in the named target in that view. Revise the path or acquire a clearer view.')
            if not check and camera not in packet['endpoint_visible_in']:
                raise InputError('The endpoint is outside this view. Inspect a visible view or revise.')
        self.pending_projection = None
        write_json(self.output/'action_projections'/projection_id/'review.json',
                   dict(step_id=self.tick,verdict=verdict,camera=camera,evidence=evidence))
        if verdict == 'revise':
            return dict(step_id=self.tick,physical_steps=0,next_call=self.next_call())
        self._check('robodojo_execute',pending['arguments'])
        pending['prepared'][1]['projection_review'] = dict(projection_id=projection_id,camera=camera,
                                                          evidence=evidence,verdict=verdict)
        start = self.tick
        result = self._execute_and_propose(pending['arguments'], reviewed=pending)
        return self._with_requested_wrist(result, start, next_wrist_rgb or pending.get('next_wrist_rgb'))

    def execute_and_propose(self, **arguments):
        return self._execute_and_propose(arguments)

    def _execute_and_propose(self, arguments, reviewed=None):
        # Let ordinary validation reject the action before attempting any inference.
        response = arguments.get('response')
        if isinstance(response,dict) and response.get('handover','off')!='off' and not self.meta.get('handover_version'):
            raise InputError('Update simulator before enabling handover')
        if (isinstance(response, dict) and response.get('grasp_supervision', 'off') != 'off'
                and self.meta.get('grasp_supervisor_version') != 1):
            raise InputError('This simulator does not advertise grasp supervision. Update the simulator before arming it.')
        initial = self.tick
        before=self.view_openings
        parked = (self.external and not before and isinstance(response, dict)
                  and response.get('mode') in ('edit', 'eef'))
        if parked:
            arguments = copy.deepcopy(arguments)
            response = arguments['response']
            arm = self.external['arm']
            working = 'right' if arm == 'left' else 'left'
            if response['mode'] == 'edit':
                targets = [response.get('edit')]
                hold = dict(delta_position=[0, 0, 0], delta_rotation_vector=[0, 0, 0], gripper='keep')
            else:
                nodes = response.get('waypoints', [])
                if not isinstance(nodes, list) or not all(isinstance(node, dict) for node in nodes):
                    raise InputError('Expected an array of EEF waypoints')
                targets = [node.get('target') for node in nodes]
                if not nodes or 'target' in response:
                    targets.append(response.get('target'))
                hold = dict(position=self.external['park_position'].tolist(),
                            quaternion_wxyz=self.external['park_quaternion'].tolist(),
                            gripper_closed=bool(self.external['opening'] < .5))
            for target in targets:
                if not isinstance(target, dict) or working not in target or set(target) - set(ARMS):
                    raise InputError(f'Supply the working {working} arm. Release the {arm} observer to use it for the task.')
                target[arm] = hold.copy()
            self.view_openings = {arm: self.external['opening']}
        try:
            if reviewed is None:
                observation=self.execute(**arguments)
            else:
                observation=self._execute_prepared(*reviewed['prepared'], reviewed_targets=reviewed['targets'])
        finally:
            self.view_openings=before
        if observation.get('projection_id'):
            return observation
        if parked:
            observation['parked_observer_arm'] = arm
        pending = getattr(self, 'pending_view', None)
        if pending and self.tick > initial and observation.get('observation_available', True):
            relation = dict(relation_features=pending['relation_features']) if 'relation_features' in pending else {}
            if pending.get('close_inspection'):
                relation['close_inspection'] = True
            check=self._rpc('wall_view_visibility',arm=pending['arm'],target=pending['target'],**relation)
            if 'distance_in_range' not in check:
                # Older simulators supply depth visibility only; use the same measured optical pose.
                from .view_visibility import check_wrist_pose
                camera = self.obs[f"cam_{pending['arm']}_wrist_T_environment_camera"]
                check = check_wrist_pose(check, camera, pending['target'], close_inspection=pending.get('close_inspection', False))
            # Depth/URDF feature samples are diagnostics. GPT reads the actual wrist RGB.
            check = dict(check)
            if check.get('geometry_only'):
                check['depth_check_passed'] = None
            else:
                check['depth_check_passed'] = check.pop('acquired')
            check['acquired'] = False
            observation['observer_check'] = check
            i = ARMS.index(pending['arm'])
            snapshot = pending['snapshot']
            reference_step = snapshot.get('reference_step', snapshot.get('start', initial))
            pose_ok = (check['distance_in_range'] and abs(check['roll_deg']) <= view_tools.WRIST_ROLL_TOLERANCE_DEG
                       and check.get('main_view_clear') is True)
            self.external = dict(snapshot, start=self.tick, reference_step=reference_step,
                                 view_acquired=False, decision_view=None, close_inspection=pending.get('close_inspection', False),
                                 visual_review=dict(step_id=self.tick, pose_ok=pose_ok, target=pending['target'], **relation),
                                 park_position=self.obs['eef_positions'][i].copy(),
                                 park_quaternion=self.obs['eef_quaternions_wxyz'][i].copy())
        if self.phase != 'infer' or observation.get('rollout_finished'):
            return observation
        self._proposal_revision = 0
        alarm = self.history[-1].get('grasp_alarm') or self.history[-1].get('handover_block')
        if alarm:
            # Bind a new EEF-only request to the actual interrupted state. Never
            # present the unused WALL suffix as a current candidate.
            if self.external:
                self.external.pop('visual_review', None)
            self._combined_decision = None
            self.actions = np.empty((0, 16), np.float32)
            self.gripper_preview_states = []
            self.prediction = {'prediction_id': None}
            self.phase = 'execute'
            self.proposal_path = self.output/f'grasp_recovery_{len(self.history):03d}.json'
            self.request = dict(observation, request_id=uuid.uuid4().hex,
                decision=len(self.history), gate_policy='failure-or-intent',
                execution_step_limits=self.execution_step_limits(), student_eef_trajectory=[],
                prediction_id=None, grasp_alarm=alarm, policy_instruction=self.subtask or self.obs['instruction'])
            self.request.update(proposal_path=str(self.proposal_path), next_call=self.next_call(),
                executed_request_id=arguments['response']['request_id'], wall_candidate_status='grasp_recovery')
            self._attach_external_view(self.request)
            write_json(self.proposal_path, self.request)
            write_json(self.output/f'request_{len(self.history):03d}.json', self.request)
            return self.request
        self._combined_decision = len(self.history)
        packet = dict(observation, executed_request_id=arguments['response']['request_id'])
        if pending and pending.get('defer_proposal'):
            return packet
        return self._with_next_candidate(packet)

    def set_subtask(self, goal):
        pending = self.phase == 'execute' and self._combined_decision == len(self.history)
        if self.phase != 'infer' and not pending:
            raise InputError('Set a subtask when reviewing a combined candidate or before inference; follow next_call.')
        # A request to restore the full objective must restore its short form.
        if isinstance(goal, str) and goal.strip() and goal.strip() == self.obs.get('detailed_instruction', '').strip():
            goal = self.obs['instruction']
        if isinstance(goal, str) and '## Scoring' in goal:
            raise InputError('Pass only the current action instruction to WALL.')
        if not isinstance(goal,str) or not 1<=len(goal.strip())<=800:
            raise InputError('Provide one concise achievable subtask, 1..800 characters')
        goal=goal.strip()
        if (self.require_whole_task_trial and not self.whole_task_trial_completed
                and goal!=self.obs['instruction']):
            raise InputError('This experiment first tests the complete native task. '
                'Call pi05_infer without changing the goal; review the full-task proposal '
                'and prefer action correction. Decompose only after clear semantic intent errors.')
        changed = goal != (self.subtask or self.obs['instruction'])
        if pending and changed:
            self._retire_candidate(self.proposal_path.parent)
        if goal != self.subtask:
            self.subtask=goal
            self.subtask_history.append(dict(step_id=self.tick,goal=goal))
            write_json(self.output/'subtasks.json',self.subtask_history)
        packet = dict(step_id=self.tick,policy_instruction=self.subtask,
            native_task_instruction=self.obs['instruction'],physical_steps=0,
            next_call=self.next_call(),history_preserved=True,
            policy_instruction_context=self._instruction_context())
        if pending:
            if changed:
                return self._with_next_candidate(packet)
            packet.update(request_id=self.request['request_id'], proposal_path=str(self.proposal_path))
        return packet

    def _instruction_context(self):
        native = self.obs['instruction']
        return dict(source='native_whole_task' if (self.subtask or native) == native else 'gpt_subtask',
                    native_goal=native)

    def _policy_observation(self):
        obs = dict(self.obs)
        obs.pop('detailed_instruction', None)
        if '## Scoring' in (self.subtask or self.obs['instruction']):
            raise InputError('WALL requires the official short instruction or a current subtask.')
        if self.external:
            e = self.external
            i = ARMS.index(e['arm'])
            frame = self.current_external_view()
            if frame and 'rgb' in frame:
                obs['cam_high'] = frame['rgb']
            obs[f"cam_{e['arm']}_wrist"] = e['rgb']
            for key in ('states','eef_positions','eef_quaternions_wxyz'):
                obs[key] = obs[key].copy()
            obs['states'][7*i:7*i+7] = e['state']
            obs['eef_positions'][i],obs['eef_quaternions_wxyz'][i] = e['p'],e['q']
        return dict(obs, instruction=self.subtask or self.obs['instruction'],
                    policy_instruction_context=self._instruction_context())

    def preview_student_grippers(self,actions):
        if actions.shape != (32,16):raise ValueError('Expected WALL H32x16 proposal')
        proxy=np.zeros((len(actions),14),np.float32)
        proxy[:,[6,13]]=actions[:,[7,15]]
        proxy,states=self.gripper_hold.preview(proxy)
        result=actions.copy();result[:,[7,15]]=proxy[:,[6,13]]
        if self.external:
            i=ARMS.index(self.external['arm'])
            result[:,8*i:8*i+7]=np.r_[self.external['park_position'],self.external['park_quaternion']]
            result[:,8*i+7]=self.external['opening']
            states[:,i]=self.external['opening']<.5
        return result,states

    def preview_student_trajectory(self):
        geometry=self._rpc('wall_robot_geometry', include_fingertips=False)
        geometry['fingertip_geometry'] = self.finger_geometry
        trajectory=[dict(index=i,**{arm:dict(position=row[offset:offset+3].tolist(),
            quaternion_wxyz=row[offset+3:offset+7].tolist(),
            gripper_opening=float(row[offset+7]),gripper_closed=bool(row[offset+7]<.5))
            for arm,offset in (('left',0),('right',8))}) for i,row in enumerate(self.actions)]
        return dict(geometry,trajectory=trajectory,frame='environment_origin',
                    interpretation='native_WALL_EEF_targets_not_object_future')

    def student_diagnostics(self):
        return dict(action_format='H32x16 absolute EEF xyz+wxyz+opening per arm',
            native_action_horizon=32,maximum_executable_prefix=self.student_max_steps,
            gripper_opening_range=[float(self.actions[:,[7,15]].min()),float(self.actions[:,[7,15]].max())],
            note='Pose targets are proposed commands, not predicted object motion or grasp success.')

    def execute_student(self,steps):
        return self._rpc('wall_eef_step',actions=self.actions[:steps],
                         student_prediction_id=self.prediction['prediction_id'])

    def gripper_history(self,executed):
        columns=(7,15) if executed.ndim==2 and executed.shape[1]==16 else (6,13)
        return [{arm:bool(row[column]<.5) for arm,column in zip(ARMS,columns)} for row in executed]


WALL_GUIDE='''
WALL backend and task decomposition:
The student is WALL-OSS 1.0 Lite RoboDojo, not pi0.5. The legacy tool name
WALL proposes 32 absolute wrist poses and gripper openings per arm internally.
The candidate sent for your review uses cumulative EEF deltas from the measured chunk start.
Choose 1..32 controls for WALL or an edit. For direct EEF give one goal pose, or sparse waypoints only where the path or gripper command changes. Python interpolates and times the controls. Omit steps for ordinary motion. End the plan where new visual or contact evidence is needed.
Choose grasp_supervision off, left, right or both for this chunk. Enable it for a grasp or carry. Only executed close commands count. A confirmed sudden opening decrease after stabilization interrupts the chunk for direct EEF correction. Check RGB for a possible slip. No contact sensor is available.
'''+delta_review.GUIDE+'''
No Jev or other automatic reviewer is running. You review each proposal.
Approve a coarse WALL prefix directly from the supplied evidence, including the first approach or ordinary grasp. Arm grasp or handover supervision as appropriate. Use spatial queries and alignment guides for fine work; stop a coarse prefix before precision is needed.
robodojo_start returns the unexecuted first WALL candidate, its images and next_call. Review that candidate immediately. Use pi05_infer only when next_call requests it. robot_geometry_file references the permanent URDF, fingertip and camera-mount geometry. Use it on demand. Review the first action without rewriting this geometry or preparing startup notes.
When no grasp alarm interrupts, a nonterminal robodojo_execute returns
the execution outcome, fresh observation and the next unexecuted WALL candidate
together. Review it directly using the new request_id and proposal_path. To
change its goal, call wall_set_subtask; review the replacement it returns at the
same physical step. Never execute a superseded candidate. If candidate generation
fails after motion, follow next_call to retry inference only; never replay motion.
When a separate demonstration or opponent arm is performing its move, keep both
controlled arms still in their waiting poses. Resume only after the other arm
has completed its move, including any return motion, and come to rest. A brief
pause to grasp or release is part of its move. This also applies to reaching
for or picking up the next object away from the shared work area.
When the observation reports an enabled IK motion_guard, it keeps continuous
joint solutions and screens upper-arm/forearm interference. WALL can keep an
already-positioned arm still while the other proceeds after path checks. A blocked action
holds both arms and grippers, stops the remaining prefix and returns fresh
feedback; use that feedback to choose a reachable correction. Rate-limited
EEF targets may not be reached in one control. This is not a full collision
planner and does not certify object contact or successful grasping.
WALL starts with the simulator's short instruction for the whole task.
Use the detailed description and scoring rules for your review. Send WALL only
the current action instruction when splitting or replanning.
For a single-object task, prioritize this whole-task input before decomposing.
Judge scope from the task and scene, not the count of all visible objects:
containers, destinations, supports and background clutter alone do not make
it a multi-object task. Do not invent a new scope-classification tool call.
Your internal task_progress/subgoals need not replace WALL's instruction.

Prefer action correction while preserving the whole-task goal. A missed grasp,
slip, inaccurate placement, awkward pose or rejected IK is an execution/geometry
problem, not by itself evidence that WALL cannot follow the complete task.
Apply the existing outcome/intent gate; normal intermediate progress and
uncertainty alone do not justify either takeover or task decomposition.
If observed behavior or the candidate provides clear evidence of a SEMANTIC
intent error (wrong target object, wrong destination, wrong required operation
or violated prerequisite/order), treat it as evidence that WALL is not handling
the whole-task instruction in the current state. Then GPT may decompose it into
concise subtask goals using wall_set_subtask, and continue supervising/correcting.
This is a recovery decision, not proof of the base model's general incapability.
For genuinely multi-object tasks, a coherent object or object-category subtask
may be selected when needed; do not force every task into microscopic phases.

Match every selected goal to the native whole-task requirements. KEEP the
existing instruction by default, whether whole-task or subtask. Do not prioritize
changing or rewording it when reviewing a proposal. If its target object/category,
destination and required outcome are unchanged, reuse the exact existing goal.
A routine intermediate approach/grasp/transport phase or GPT corrective action
does not by itself require changing the instruction. Once decomposition is
needed, during a failed attempt or retry reassess the observed scene: if an object dropped, moved, or otherwise
changed state so that the previous instruction no longer fits, you MAY revise
the subtask to match the recovery needed. Do not automatically rewrite every
failure, and do not force an obsolete instruction to stay unchanged. Call
wall_set_subtask for such a state-grounded retry, after completion to select
the next goal, or when the intended semantic goal truly changes;
call it before executing a candidate for an obsolete goal. The exact goal string
is passed to WALL and echoed as policy_instruction. Native success criteria
and task budgets are unchanged. Stage changes preserve GPT whole-episode
dialogue and 2 Hz image history. WALL maintains independent per-episode memory.
'''


CUROBO_GUIDE = """Per control step (25 Hz, 0.04 s), WALL and GPT EEF/edit share native cuRobo
32-seed IK, world/base conversion, nearest continuous joint-branch selection
and joint limits. Each arm joint command changes by at most 0.20 rad from
its measured position (5 rad/s × 0.04 s). Actual motion can lag the proposal.
There is no artificial 2 cm Cartesian DLS increment cap. Native self/table
collision constraints are sampled at 9 positions along each commanded joint
segment, with an additional elbow mesh exclusion. Other objects and inter-arm
collisions are not certified. Preflight uses this same solver without stepping
physics. Actual execution recomputes from measured joints after every ACK.
The host schedules EEF travel and settling within the native budget; verify arrival and grasp from feedback. A blocked correction holds both arms and returns feedback.
When motion_smoothing is enabled, each existing GPT EEF target uses eased
Cartesian position and shortest-arc orientation interpolation over exactly its
planned travel controls, with a gentle start and slowdown near the target. No new stage is added. Python holds the endpoint for additional checked controls if needed.
Only GPT edits and EEF corrections use joint smoothing. Direct WALL execution
skips this filter. Joint limits and collision checks apply to both paths.
Gripper commands switch at the first control of each stage. A blocked IK path or exhausted episode budget returns the preflight failure.

Avoid unintended collisions along the WHOLE motion, not only at its endpoint.
Use RGB and grasp feedback to consider both arms, fingers and the full extent
of a held object. Preserve already placed objects
and structures. Clear obstacles before lateral travel or rotation, leave visible
clearance, and use slower/shorter movement near contact. Only intentional task
contact is acceptable. If objects or supports shift unexpectedly,
stop pushing and reassess before continuing. A cuRobo pass does NOT certify
clearance from scene objects, the other arm or the object being carried.
"""


def curobo_instructions(text):
    import re
    text = re.sub(r'Per control step \(25 Hz, 0\.04 s\), EEF/edit uses bounded local IK:.*?numerical preflight verifies the allocation\.',
                  CUROBO_GUIDE.strip(), text, flags=re.S)
    text = re.sub(r'- EEF corrections use local damped least-squares IK,.*?inspect after-execution RGB and measured pose\.',
                  '- '+CUROBO_GUIDE.strip(), text, flags=re.S)
    text = text.replace('pi05_infer produces a fresh H50 proposal plus robot-only FK',
                        'pi05_infer produces a fresh WALL H32 proposal displayed as EEF offsets from the measured chunk start')
    text = text.replace('Inspect the\nreturned observation before the next inference.',
                        'Inspect the returned outcome and next candidate before approving more motion.')
    text = text.replace('- student: execute 1..30 original controls of the current proposal.',
                        '- student: execute 1..32 original WALL controls.')
    text = text.replace(
        '- eef: 1..30 TOTAL controls, optionally ordered waypoints with label, steps and\n'
        '  explicit left/right targets. Node steps sum to steps; top-level target equals\n'
        '  the final node. Empty waypoints means one fixed target; other modes use [].',
        '- eef: give a goal pose or sparse labeled waypoints for changes in path or grip. '
        'With waypoints omit the duplicate final target. Python interpolates and times each segment.')
    text = text.replace('No extra controls or GPT image checks occur inside a sequence.', 'Execution follows the verified travel and settling schedule.')
    text = text.replace('- edit: execute 1..5,', '- edit: adjust 1..32 WALL controls,')
    return text.replace('bounded robot-only IK checks every node',
                        'shared cuRobo IK checks every node').replace(
                        'Actual motion uses bounded local IK.', 'Actual motion uses shared cuRobo IK.')


class WallCodexPolicy(CodexPolicy):
    review_packet = staticmethod(delta_review.review_packet)
    eef_manual = Path(__file__).with_name('eef_control.md')

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        path=self.workspace/'SKILL.md'
        text=curobo_instructions(path.read_text())
        path.write_text(text if WALL_GUIDE in text else text+'\n'+WALL_GUIDE)

    def customize_prompt(self,prompt):
        prompt=curobo_instructions(prompt)
        relation_skill = Path(__file__).with_name('skills')/'observe-spatial-relation'
        installed = self.agent_workspace/'.agents/skills'/relation_skill.name
        for path in self.agent_workspace.rglob('SKILL.md'):
            if path.parent == installed:
                continue
            text = curobo_instructions(path.read_text())
            if WALL_GUIDE not in text:
                text += '\n' + WALL_GUIDE
            path.write_text(text)
        shutil.copytree(relation_skill, installed, dirs_exist_ok=True)
        import sys
        template = Path(__file__).with_name('teacher.md').read_text()
        base = template.replace('{EPISODE_CONTROLLER}', str(self.workspace.parent))
        base = base.replace('{EPISODE_PYTHON}', sys.executable)
        if not view_tools.main_fusion_enabled():
            base += '\nExternal wrist observation is available for occlusions. Inspect the real observer image. This episode uses raw main RGB for WALL at every step, including its history.\n'
        if self.whole_trial_required():
            base += '\nFor this layout, test the complete task on WALL before setting a subtask.\n'
        return base + '\nUse the official detailed instruction supplied by robodojo_start, including any scoring conditions.\n'

    @staticmethod
    def whole_trial_required():
        return os.getenv('WALL_REQUIRE_WHOLE_TASK_TRIAL') == '1'

    def customize_tool_specs(self,specs):
        specs=copy.deepcopy(specs)
        query = next(s for s in specs if s['name']=='spatial_query')['inputSchema']
        query['required'].remove('landmark')
        query['properties']['landmark'] = dict(type='string', description='Optional label for a surface pixel. For an EEF/registered landmark projection provide its identifier.')
        next(s for s in specs if s['name']=='robodojo_start')['description'] = (
            'Start once and return the first unexecuted WALL candidate, projected images and next_call. Review the first prefix directly; use fine alignment only when the selected controls require it.')
        next(s for s in specs if s['name']=='pi05_infer')['description']=(
            'Infer a fresh WALL H32 proposal with the current instruction. Review each EEF target relative to the measured chunk start. '
            'Call only if next_call requests inference. No initial wall_set_subtask call is required. '
            'The tool retains its legacy name. No simulation step is executed.')
        execute=next(s for s in specs if s['name']=='robodojo_execute')
        execute['description'] += (' Approve a clear coarse WALL prefix directly with fine_operation=false; the reply includes the action feedback. Fine WALL prefixes and all GPT edits/EEF return a projection for visual confirmation. If a correction is ready, include revise_projection to reject the old preview and obtain its replacement in this call. After nonterminal execution, also returns the next unexecuted WALL '
                                   'candidate for review unless a grasp alarm requests direct EEF recovery; follow next_call.')
        execute['inputSchema']['properties']['revise_projection'] = dict(type='object', additionalProperties=False,
            required=['projection_id','camera','evidence'], properties=dict(
                projection_id=dict(type='string'), camera=dict(type='string', enum=list(projection_review.CAMERAS)),
                evidence=dict(type='string')))
        fields = execute['inputSchema']['properties']['response']['properties']
        schema = execute['inputSchema']['properties']['response']
        schema['required'].remove('steps')
        schema['required'].remove('target')
        fields['steps'].pop('maximum', None)
        stages = fields['waypoints']
        stages.pop('maxItems', None)
        stages['items']['required'].remove('steps')
        stages['items']['properties']['steps'].pop('maximum', None)
        stages['description'] = 'Sparse EEF waypoints in order. Specify only a turn, clearance point, or gripper change. Python interpolates and times the controls. Omit the duplicate final target. Optional steps reserve a minimum duration.'
        fields['fine_operation'] = dict(type='boolean', description='Classify this prefix only. False for coarse reaching, ordinary grasp or clear transport; true for precise alignment or fine contact within these steps.')
        schema['required'].append('fine_operation')
        fields['alignment'] = projection_review.FOCUS_SCHEMA
        wrist_rgb = dict(type='string', enum=['cam_left_wrist','cam_right_wrist'],
            description='On demand: attach this fresh wrist RGB at native pixel dimensions with the post-action observation.')
        execute['inputSchema']['properties']['next_wrist_rgb'] = wrist_rgb
        specs.append(dict(type='function', name='wall_review_projection',
            description='Inspect the returned unexecuted action projection. Execute the exact frozen plan once or revise with zero motion.',
            inputSchema=dict(type='object',additionalProperties=False,
                required=['projection_id','verdict','camera','evidence'],properties=dict(
                    projection_id=dict(type='string'),verdict=dict(type='string',enum=['execute','revise']),next_wrist_rgb=wrist_rgb,
                    camera=dict(type='string',enum=list(projection_review.CAMERAS)),
                    evidence=dict(type='string',description='What the projected endpoint and visible target show, including depth or occlusion uncertainty.')))))
        fields['grasp_supervision'] = dict(type='string', enum=list(MODES),
            description='For grasp or carry, monitor opening only while the selected arm is commanded closed. Confirmed abrupt narrowing after stability stops the chunk for direct EEF correction. Use off to disable.')
        execute['inputSchema']['properties']['response']['required'].append('grasp_supervision')
        fields['target']['required']=[]
        fields['edit']['required']=[]
        fields['waypoints']['items']['properties']['target']['required']=[]
        fields['handover']=dict(type='string',enum=list(DIRECTIONS),
            description='For an object handoff choose donor_to_receiver. Keep the receiver commanded closed during release and for three completed controls with stable opening beforehand. Check RGB before release. For normal grip/transport use grasp_supervision.')
        specs.append(dict(type='function',name='wall_camera_view',
            description='For an occluded fine operation choose a wrist center (normally 0.30–0.40 m, closer with close_inspection). Give two visible features as native camera pixels or estimated XYZ in the move call. Python checks that center and nearby alternatives, executes at most one path and returns the real wrist RGB. Accept the observed_step when the relation is clear.',
            inputSchema=dict(type='object',additionalProperties=False,required=['operation'],
                properties=dict(operation=dict(type='string',enum=['describe','locate','preview','move','accept','release']),
                reference_camera=dict(type='string',enum=['cam_high','cam_left_wrist','cam_right_wrist']),
                region=dict(type='array',minItems=4,maxItems=4,items=dict(type='integer')),
                confirm_camera=dict(type='string',enum=['cam_high','cam_left_wrist','cam_right_wrist']),
                confirm_region=dict(type='array',minItems=4,maxItems=4,items=dict(type='integer')),
                surface_id=dict(type='integer',minimum=1),
                camera_center_xyz=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'),
                                       description='Requested wrist optical center in environment metres, required for move.'),
                close_inspection=dict(type='boolean',description='Fine occluded work: choose a closer viewpoint freely. Check the actual wrist RGB after moving.'),
                observed_step=dict(type='integer',minimum=0,description='Step of the wrist image being reviewed.'),

                relation_features=dict(type='array',minItems=2,maxItems=2,
                    description='Primary then reference. For each give a name and either camera + native surface pixel (looked up in this move) or current environment XYZ in metres.',
                    items=dict(type='object',additionalProperties=False,required=['name'],
                               properties=dict(name=dict(type='string',minLength=1), camera=dict(type='string',enum=list(projection_review.CAMERAS)),
                                               pixel=projection_review.PIXEL,
                                               xyz=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'))))),
                arm=dict(type='string',enum=['left','right']),main_pixel=dict(type='array',maxItems=2,items=dict(type='integer')),
                target_xyz=dict(type='array',maxItems=3,items=dict(type='number')),reason=dict(type='string')))))
        fields['steps']['description']=(
            'WALL student/edit 1..32 steps required. For direct EEF omit steps for automatic timing; optionally reserve a minimum duration.')
        fields['edit']['description'] = (
            'Offset the current WALL candidate. Over N selected controls, apply 1/N through N/N '
            'of each arm\'s translation (environment XYZ meters) and rotation vector (radians). '
            'A gripper override starts on the first control. With an external observer, '
            'send only the working arm for edit or EEF. The observer holds its acquired pose and opening '
            'even if included. Release it with wall_camera_view before commanding it for the task.')
        specs.append(dict(type='function',name='wall_set_subtask',description='Optionally select a concise WALL subtask. The first candidate uses the complete native task; prefer action correction and decompose only after clear semantic intent errors. Multiple-object tasks may use coherent object/category goals when needed. Keep the current goal by default; once decomposed, change for the next completed-stage goal or state-grounded recovery. Do not rewrite on ordinary execution failure alone. Use on a pending combined candidate when its semantic goal needs changing. A goal change replaces that pending candidate at the same step. No motion.',
            inputSchema=dict(type='object',properties=dict(goal=dict(type='string')),required=['goal'],additionalProperties=False)))
        return specs
