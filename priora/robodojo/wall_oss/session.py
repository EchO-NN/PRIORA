"""Native WALL EEF actions and robot observations only; no task truth RPC."""
import time
import shutil
import os
from pathlib import Path

import numpy as np

from ..grounding import CAMERAS, MODEL
from ..io import require, write_json
from ..robodojo_server.session import RoboDojoSession
from .view_tools import main_fusion_enabled, main_view_mode
from .occlusion import FUSION_VERSION, VERIFIED_FUSION_VERSION
from .handover import Handover, DIRECTIONS
from .ik_guard import VERSION, joint_step_limit_rad
from .grasp_supervisor import GraspSupervisor, supervision_mode


class WallSession(RoboDojoSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.metadata.update(student_backend='WALL-OSS/native-EEF',student_action_dim=16,
            student_action_horizon=32,student_max_steps=32, handover_version=2, external_view_version=1, grasp_supervisor_version=1,native_eef_ik_enabled=True)
        self.shared_curobo = os.environ.get('WALL_SHARED_CUROBO') == '1'
        self.metadata['automatic_eef_timing'] = self.shared_curobo
        self.metadata['segmented_observer'] = self.shared_curobo
        self.metadata['observer_episode_budget'] = self.shared_curobo
        self.metadata['view_joint_candidates'] = self.shared_curobo
        self.metadata['view_visibility_version'] = 1
        self.metadata['view_relation_version'] = 1
        self.metadata['observer_visual_checkpoint'] = self.shared_curobo
        self.metadata['observer_main_sightline'] = self.shared_curobo
        self.metadata['external_main_view'] = main_view_mode()
        self.motion_smoothing = os.environ.get('WALL_MOTION_SMOOTHING') == '1'
        if self.motion_smoothing and not self.shared_curobo:
            raise RuntimeError('Motion smoothing requires shared cuRobo preflight and execution')
        if self.motion_smoothing:
            from .motion_smoothing import metadata
            self.metadata['motion_smoothing'] = metadata()
        self.guarded_ik = self.shared_curobo or os.environ.get('WALL_IK_GUARD') == '1'
        self._pending_correction = None
        if self.shared_curobo:
            from .curobo_kinematics import VERSION as SHARED_VERSION, limits
            self.metadata.update(gpt_eef_solver=SHARED_VERSION,
                eef_reachability_limits=limits(self.metadata['control_dt']),
                collision_scope='native_self_collision_and_table_plus_elbow_mesh',
                collision_path_samples_per_control=9)
        if self.guarded_ik:
            for planner in self.env.robot_manager.ik_solver.values():
                planner.control_dt = self.metadata['control_dt']
            self.metadata['ik_guard'] = dict(version=VERSION,
                scope='link2/link3 mesh interference and joint-command continuity',
                maximum_joint_step_rad=joint_step_limit_rad(self.metadata['control_dt']),
                full_scene_collision_checked=False)
        self._release_idle_cache()

    def reset(self, **kwargs):
        self.handover = Handover()
        result = super().reset(**kwargs)
        self.handover.observe(self.obs, self.episode_id, self.step_id)
        self.grasp_supervisor = GraspSupervisor()
        self._pending_correction = None
        if self.shared_curobo:
            from .curobo_kinematics import CuroboKinematics
            self.kinematics = CuroboKinematics(self.env, self.metadata['control_dt'])
        elif self.guarded_ik:
            self.kinematics.joint_path_guards = {arm:
                self.env.robot_manager.ik_solver[robot.robot_name].path_guard
                for arm, robot in self.kinematics.robots.items()}
        self.kinematics.max_eef_steps = 32
        return result

    @staticmethod
    def _release_idle_cache():
        if os.environ.get('WALL_NATIVE_IK_ONLY') == '1':
            import torch
            torch.cuda.empty_cache()

    def _fused_frame(self, row, tick, arm):
        require(main_fusion_enabled(), 'Main-view fusion is disabled for this episode')
        from .occlusion import reconstruct
        require(arm in ('left','right'), 'Unknown observer arm')
        verified = main_view_mode() == 'fused_verified'
        folder = self.episode_dir/'virtual_main'/(VERIFIED_FUSION_VERSION if verified else FUSION_VERSION)/arm
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f'{tick:06d}.npz'
        if not path.exists():
            urdfs = {a:r.urdf_path for a,r in self.kinematics.robots.items()}
            fused = reconstruct(row, urdfs, arm, self.episode_id, tick, verify_main_ray=verified)
            temporary = path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **fused)
            temporary.replace(path)
        return path

    def _current_external_image(self, arm, reference_steps):
        from .propainter import complete

        require(isinstance(reference_steps, list) and len(reference_steps) <= 2 and
                all(type(s) is int and 0 <= s < self.step_id for s in reference_steps) and
                reference_steps == sorted(set(reference_steps)), 'Invalid external-view reference steps')
        verified = main_view_mode() == 'fused_verified'
        with np.load(self._fused_frame(self.obs, self.step_id, arm)) as frame:
            rgb, unknown = frame['rgb'], frame['unknown']
            unverified = frame['unverified_ray']
            display = np.where(unverified[..., None], self.obs['cam_high'], rgb) if verified else rgb.copy()
            paint = frame['removed'] & unknown
            if verified:
                paint &= ~unverified
            result = dict(rgb=display, fusion_version=VERIFIED_FUSION_VERSION if verified else FUSION_VERSION,
                          verify_main_ray=verified, operating_arm='right' if arm=='left' else 'left',
                          removed=int(frame['removed'].sum()),
                          filled=int((frame['filled'] & frame['removed']).sum()),
                          unknown=int(unknown.sum()), unverified_ray_pixels=int(unverified.sum()),
                          generated_pixels=0, reference_steps=[],
                          source='measured_reprojection', step_id=self.step_id, episode_id=self.episode_id)
        if not paint.any():
            return result
        frames, masks = [], []
        try:
            for step in reference_steps:
                path = self.episode_dir / 'observations' / f'{step:06d}.npz'
                if not path.is_file():
                    continue
                with np.load(path) as obs:
                    cached = self._fused_frame(obs, step, arm)
                with np.load(cached) as past:
                    frames.append(past['rgb'])
                    masks.append(past['unknown'])
                result['reference_steps'].append(step)
            if frames:
                estimated = complete([*frames, rgb], [*masks, unknown])
                display[paint] = estimated[paint]
                result.update(source='propainter', generated_pixels=int(paint.sum()))
            else:
                result['completion_unavailable'] = 'No earlier measured reference available'
        except (RuntimeError, OSError, ImportError, ValueError, KeyError) as error:
            result['completion_unavailable'] = str(error)
        return result

    @staticmethod
    def _issued_gripper_commands(commands, guard):
        """A solver hold is not an intentional gripper command, even at a small gap."""
        if not guard:
            return commands
        if guard.get('blocked'):
            return {}
        hold = guard.get('stationary_substitution') or {}
        if hold.get('applied'):
            return {arm: value for arm, value in commands.items() if arm != hold['arm']}
        return commands

    def _release_block(self, action, indices, guard=None):
        handover = getattr(self, 'handover', None)
        if handover is None:
            return None
        commands = dict(left=float(action[indices[0]]), right=float(action[indices[1]]))
        return handover.check(self._issued_gripper_commands(commands, guard), self.episode_id, self.step_id)

    def _observer_main_guard(self, arm, points, floor=None):
        from .main_view_guard import MainViewGuard
        root = self.kinematics.root(arm)
        mount = self.obs[f'cam_{arm}_wrist_T_eef_camera']
        def wrist_center(q):
            return (root @ self.kinematics.fk[arm].matrix(q) @ mount)[:3,3]
        return MainViewGuard(self.obs['cam_high_T_environment_camera'], points,
                             self.kinematics.robots[arm], root, wrist_center=wrist_center, clearance_floor=floor)

    def dispatch(self, op, args):
        if op == 'record_codex_decision':
            mode = supervision_mode(args['response'])
            direction = args['response'].get('handover', 'off')
            require(direction in DIRECTIONS, 'Unknown handover direction')
            receipt = super().dispatch(op, args)
            self.handover.mode = direction
            self.grasp_supervisor.begin(mode, self.obs, self.episode_id, self.step_id)
            self.grasp_decision = dict(decision=args['decision'], request_id=args['response']['request_id'],
                prediction_id=args.get('prediction_id'), mode=args['response']['mode'],
                monitored=mode, start_step=self.step_id, requested_steps=args['response']['steps'])
            return receipt
        if op == 'wall_locate_region':
            from .view_region import locate
            self._check_identity(args['episode_id'],args['step_id'])
            urdfs={a:r.urdf_path for a,r in self.kinematics.robots.items()}
            frame = self.obs
            if self.metadata.get('pixel_depth') == MODEL:
                estimated = args.get('ft7', {})
                require(set(estimated) == {c+'_depth_m' for c in CAMERAS}
                        and all(estimated[c+'_depth_m'].shape == self.obs[c].shape[:2]
                                and estimated[c+'_depth_m'].dtype == np.float32 for c in CAMERAS),
                        'Expected FT7 estimates for the selected region')
                frame = {**frame, **estimated}
            return locate(frame,urdfs,self.episode_id,self.step_id,args['camera'],args['box'],
                          args.get('confirm_camera'),args.get('confirm_box'))
        if op == 'wall_view_visibility':
            from .view_visibility import check_wrist_pose, relation_evidence, target_evidence
            from ..robodojo_server.action_edit_kinematics import pose
            self._check_identity(args['episode_id'],args['step_id'])
            arm=args['arm']
            require(arm in ('left','right'), 'Invalid observing arm')
            obs=dict(self.obs)
            joints=args.get('joints')
            if joints is not None:
                obs['states']=obs['states'].copy()
                obs['eef_positions']=obs['eef_positions'].copy()
                obs['eef_quaternions_wxyz']=obs['eef_quaternions_wxyz'].copy()
                for i,a in enumerate(('left','right')):
                    q=np.asarray(joints[a],float)
                    t=self.kinematics.root(a) @ self.kinematics.fk[a].matrix(q)
                    wrist=pose(t)
                    obs['states'][i*7:i*7+6]=q
                    obs['eef_positions'][i]=wrist['position']
                    obs['eef_quaternions_wxyz'][i]=wrist['quaternion_wxyz']
                    cam=f'cam_{a}_wrist'
                    obs[cam+'_T_environment_camera']=t @ obs[cam+'_T_eef_camera']
            urdfs={a:r.urdf_path for a,r in self.kinematics.robots.items()}
            has_depth = f'cam_{arm}_wrist_depth_m' in obs
            if 'relation_features' in args:
                evidence = relation_evidence(obs,arm,args['relation_features'],urdfs,self.episode_id,
                                             self.step_id,measured=joints is None and has_depth)
            else:
                evidence = target_evidence(obs,arm,args['target'],urdfs,self.episode_id,self.step_id,measured=joints is None and has_depth)
            if not has_depth:
                evidence['geometry_only'] = True
            evidence = check_wrist_pose(evidence, obs[f'cam_{arm}_wrist_T_environment_camera'], args['target'],
                                        close_inspection=args.get('close_inspection', False))
            if self.shared_curobo:
                points = [f['xyz'] for f in args['relation_features']] if 'relation_features' in args else [args['target']]
                offset = 0 if arm == 'left' else 7
                evidence['main_view_clear'] = self._observer_main_guard(arm, points).clear(obs['states'][offset:offset+6])
                if not evidence['main_view_clear']:
                    evidence.update(acquired=False, predicted_clear=False, reason='observer_blocks_main_view')
            return evidence
        if op == 'wall_view_candidates':
            from .view_tools import joint_view_candidates
            self._check_identity(args['episode_id'], args['step_id'])
            require(self.shared_curobo and args['arm'] in ('left', 'right'), 'Unknown camera arm or solver')
            target = np.asarray(args['target'], float)
            require(target.shape == (3,) and np.isfinite(target).all(), 'Invalid observation point')
            from .view_visibility import relation_points
            points = relation_points(args['relation_features']) if 'relation_features' in args else None
            from .occlusion import _array_intrinsics
            k = _array_intrinsics(self.obs['cam_high_intrinsics_K'])
            return dict(poses=joint_view_candidates(self.kinematics, self.obs, args['arm'], target, points),
                        main_render_intrinsics=k.tolist(),physical_steps=0, episode_id=self.episode_id, step_id=self.step_id)
        if op == 'wall_fused_view':
            self._check_identity(args['episode_id'],args['step_id'])
            try:
                return self._current_external_image(args['arm'], args.get('reference_steps', []))
            except (RuntimeError, ValueError, KeyError, ImportError, OSError) as error:
                return dict(unavailable=str(error), step_id=self.step_id, episode_id=self.episode_id)
        if op == 'check_eef_waypoints' and args.get('automatic_timing'):
            self._check_identity(args['episode_id'], args['step_id'])
            require(self.shared_curobo and args.get('observer_arm') is None, 'Invalid automatic EEF preflight')
            return self.kinematics.check_waypoints(args['waypoints'],
                remaining_steps=self.metadata['max_episode_steps']-self.step_id, automatic_timing=True)
        if op == 'check_eef_waypoints' and args.get('observer_arm') is not None:
            self._check_identity(args['episode_id'], args['step_id'])
            require(self.shared_curobo and args['observer_arm'] in ('left','right'), 'Invalid observer preflight')
            return self.kinematics.check_waypoints(args['waypoints'],
                remaining_steps=self.metadata['max_episode_steps']-self.step_id, observer_arm=args['observer_arm'],
                main_view_guard=self._observer_main_guard(args['observer_arm'], args['main_view_points'],
                                                         args.get('main_clearance_floor')),
                use_episode_budget=args.get('use_episode_budget', False))
        if self.shared_curobo and op == 'eef_joint_target':
            self._check_identity(args['episode_id'], args['step_id'])
            arm = args.get('observer_arm')
            guard = self._observer_main_guard(arm,args['main_view_points'],args.get('main_clearance_floor')) if arm else None
            result = self.kinematics.target(args['targets'], observer_arm=arm, main_view_guard=guard)
            self._pending_correction = dict(step_id=self.step_id, **result)
            return result
        if op not in ('wall_eef_step', 'wall_history', 'wall_robot_geometry', 'wall_robot_urdfs', 'wall_storage'):
            return super().dispatch(op, args)
        self._check_identity(args['episode_id'], args['step_id'])
        if op == 'wall_storage':
            self._release_idle_cache()
            import torch
            return dict(free_bytes=shutil.disk_usage(self.output).free,physical_steps=0,
                        cuda_allocated_bytes=torch.cuda.memory_allocated(),
                        cuda_reserved_bytes=torch.cuda.memory_reserved())
        if op == 'wall_robot_urdfs':
            return dict(urdfs={a: Path(robot.urdf_path).read_bytes()
                               for a, robot in self.kinematics.robots.items()}, physical_steps=0)
        if op == 'wall_robot_geometry':
            result = dict(measured_fk_check=self.kinematics.check(), physical_steps=0)
            if args.get('include_fingertips', True):
                result['fingertip_geometry'] = self.kinematics.fingertip_geometry
            return result
        if op == 'wall_history':
            after = args['after']
            require(type(after) is int and -1 <= after <= self.step_id, 'Invalid history cursor')
            until = args.get('until', self.step_id)
            require(type(until) is int and after <= until <= self.step_id and until-after <= 48,
                    'Invalid WALL history window')
            frames = []
            for tick in range(after+1, until+1):
                with np.load(self.episode_dir/'observations'/f'{tick:06d}.npz') as row:
                    frames.append(dict(sim_frame=tick, face_view=row['cam_high']))
            return dict(frames=frames, physical_steps=0)
        return self.wall_eef_step(args['actions'], args.get('student_prediction_id'))

    def _joint_path_report(self, action):
        arms = {}
        for arm, offset in (('left', 0), ('right', 7)):
            robot = self.kinematics.robots[arm]
            planner = self.env.robot_manager.ik_solver[robot.robot_name]
            current = self.env.robot_manager.get_joint(robot)[0]
            arms[arm] = (planner.check_joint_path(current, action[offset:offset+6])
                         if self.shared_curobo else
                         planner.path_guard.check_path(current, action[offset:offset+6]))
        return dict(version=VERSION, blocked=not all(v['passed'] for v in arms.values()), arms=arms)

    def _check_grip(self, row, action, indices):
        if not row.get('measurement_available'):
            return
        commands = dict(left=float(action[indices[0]]), right=float(action[indices[1]]))
        issued = self._issued_gripper_commands(commands, row.get('motion_guard'))
        handover = getattr(self, 'handover', None)
        if handover is not None:
            handover.observe(self.obs, self.episode_id, row['step_id'], issued)
        monitor = getattr(self, 'grasp_supervisor', None)
        if not monitor or not monitor.active:
            return
        reading = monitor.after_step(self.obs, self.episode_id, row['step_id'], commands,
                                     held=commands.keys() - issued.keys())
        row['grasp_supervision'] = reading
        if reading.get('alarm'):
            alarm = dict(reading['alarm'], **self.grasp_decision,
                executed_steps=row['step_id']-self.grasp_decision['start_step'],
                observation=f"observations/{row['step_id']:06d}.npz")
            row['grasp_alarm'] = alarm
            write_json(self.episode_dir/f"grasp_alarm_{row['step_id']:06d}.json", alarm)

    def chunk_step(self, actions, *, observer_review=None, **kwargs):
        a = np.asarray(actions, np.float32)
        require(a.ndim == 2 and a.shape[1] == 14 and 1 <= len(a) <= 32 and
                np.isfinite(a).all(), 'Invalid joint action')
        require(np.all((a[:, [6, 13]] >= 0) & (a[:, [6, 13]] <= 1)), 'Invalid gripper opening')
        rows = []
        pending = self._pending_correction if self.guarded_ik else None
        if self.shared_curobo and self.source in ('gpt_eef', 'gpt_joint'):
            require(pending is not None and pending['step_id'] == self.step_id and len(a) == 1 and
                    np.array_equal(a[0], np.asarray(pending['action'], np.float32)),
                    'GPT correction must use the current shared-cuRobo target')
        self._pending_correction = None
        for requested in a:
            guard = self._joint_path_report(requested) if self.guarded_ik else None
            if pending is not None:
                guard['solver_report'] = pending['motion_guard']
                guard['blocked'] |= pending['motion_guard']['blocked']
            actual = np.asarray(self.obs['states'], np.float32) if guard and guard['blocked'] else requested
            blocked = self._release_block(actual, (6, 13), guard)
            if blocked:
                return dict(episode_id=self.episode_id, step_id=self.step_id, steps=rows, handover_block=blocked)
            result = super().chunk_step([actual], **kwargs)
            if self.shared_curobo and result['steps']:
                # Commit exactly the acknowledged command, including a forced
                # hold. Merely requesting an IK target must not advance filters.
                acknowledged=np.asarray(result['steps'][-1]['executed_action'])
                self.kinematics.commit_commands({arm:acknowledged[offset:offset+6]
                    for arm,offset in (('left',0),('right',7))})
            for row in result['steps']:
                if guard is not None:
                    row['motion_guard'] = guard
                self._check_grip(row, row['executed_action'], (6, 13))
                write_json(self.episode_dir/f"action_{row['step_id']-1:06d}.json", dict(row,
                    executed_action=np.asarray(row['executed_action']).tolist(),
                    requested_joint_action=requested.tolist(),
                    obs=dict(states=np.asarray(row['obs']['states']).tolist())))
            rows.extend(result['steps'])
            if (guard and guard['blocked']) or any(r.get('grasp_alarm') or r['terminated'] or r['truncated'] for r in result['steps']):
                break
        reply = dict(episode_id=self.episode_id, step_id=self.step_id, steps=rows)
        if guard is not None:
            reply['motion_guard'] = guard
        if observer_review and rows:
            from .view_tools import wrist_review_ready
            reply['observer_review_ready'] = wrist_review_ready(self.obs, observer_review['arm'], observer_review['points'])
        return reply

    def wall_eef_step(self, actions, prediction):
        require(not self.finished and not self.terminated and not self.truncated, 'Episode finished')
        a = np.asarray(actions, np.float32)
        require(a.ndim == 2 and a.shape[1] == 16 and 1 <= len(a) <= 32
                and np.isfinite(a).all(), 'Expected 1..32 finite absolute WALL EEF actions')
        require(np.all((a[:, [7, 15]] >= 0) & (a[:, [7, 15]] <= 1)), 'Invalid gripper opening')
        for columns in (slice(3, 7), slice(11, 15)):
            require(np.allclose(np.linalg.norm(a[:, columns], axis=1), 1, atol=1e-3), 'Invalid quaternion')
        rows = []
        for action in a:
            requested = action.copy()
            guard = None
            command = {key: value for arm, offset in (('left', 0), ('right', 8))
                for key, value in ((f'{arm}_ee_pose', action[offset:offset+7]),
                                  (f'{arm}_ee_joint_state', action[offset+7:offset+8]))}
            if self.guarded_ik:
                # Solve both arms before submitting either. Explicit joint hold
                # on failure avoids native EEF failure retaining an old target.
                if self.shared_curobo:
                    states=self.kinematics.measured_joints()
                    targets={arm:dict(position=action[offset:offset+3].tolist(),
                        quaternion_wxyz=action[offset+3:offset+7].tolist())
                        for arm,offset in (('left',0),('right',8))}
                    openings = {arm: (float(self.obs['states'][state_idx]), float(action[cmd_idx]))
                                for arm, state_idx, cmd_idx in (('left',6,7), ('right',13,15))}
                    joint_commands,guard=self.kinematics.solve_step(states,targets,wall_openings=openings)
                else:
                    solutions = {arm: self.env.robot_manager.solve_ik(
                        target_pose=command[f'{arm}_ee_pose'], env_idx=0, robot=self.kinematics.robots[arm])
                        for arm in ('left', 'right')}
                    guard = dict(version=VERSION, arms={arm: value['motion_guard']
                        for arm, value in solutions.items()})
                    guard['blocked'] = any(v['blocked'] for v in guard['arms'].values())
                    joint_commands={arm:value['joint_value'] for arm,value in solutions.items()}
                command = {}
                action = action.copy()
                substitute = guard.get('stationary_substitution', {})
                for arm, offset, state_offset in (('left', 0, 0), ('right', 8, 7)):
                    q = (self.env.robot_manager.get_joint(self.kinematics.robots[arm])[0]
                         if guard['blocked'] else joint_commands[arm])
                    hold_opening = guard['blocked'] or (substitute.get('applied') and substitute['arm']==arm)
                    opening = self.obs['states'][state_offset+6] if hold_opening else action[offset+7]
                    command[f'{arm}_arm_joint_state'] = np.asarray(q, np.float32)
                    command[f'{arm}_ee_joint_state'] = np.asarray([opening], np.float32)
                    # Audit the actual commanded FK target, separately from the
                    # student's desired EEF target. Neither claims real arrival.
                    from ..robodojo_server.action_edit_kinematics import pose
                    target = pose(self.kinematics.root(arm) @ self.kinematics.fk[arm].matrix(q))
                    action[offset:offset+7] = target['position']+target['quaternion_wxyz']
                    action[offset+7] = opening
            blocked = self._release_block(action, (7, 15), guard)
            if blocked:
                return dict(episode_id=self.episode_id,step_id=self.step_id,steps=rows,handover_block=blocked)
            before = int(self.env.take_action_cnt[0]); begin = time.perf_counter_ns()
            self.env.take_action(command)
            require(int(self.env.take_action_cnt[0]) == before+1, 'Native action ACK mismatch')
            if self.shared_curobo:
                self.kinematics.commit_commands({arm:command[f'{arm}_arm_joint_state']
                                                for arm in ('left','right')})
            elapsed = time.perf_counter_ns()-begin
            self.step_id += 1
            ended = bool(self.env.end_flag[0])
            self.success = bool(ended and self.env.success[0])
            self.truncated = bool(ended and not self.success and self.step_id >= self.env.step_lim)
            self.terminated = bool(ended and not self.truncated)
            row = dict(valid=True, executed_action=action.copy(),
                action_format='left_xyz_wxyz_opening_right_xyz_wxyz_opening',
                native_action_elapsed_ns=elapsed, step_id=self.step_id,
                terminated=self.terminated, truncated=self.truncated, success=self.success,
                source=self.source, control_epoch=self.control_epoch, student_prediction_id=prediction,
                obs=dict(states=np.full(14, np.nan)), measurement_available=False)
            rows.append(row)
            if guard is not None:
                row.update(motion_guard=guard, requested_eef_action=requested.tolist(),
                    commanded_arm_joints={arm: command[f'{arm}_arm_joint_state'].tolist()
                                           for arm in ('left', 'right')})
            # A post-ACK error must not erase or replay physical execution.
            try:
                obs = self._observe(record=True)
                row.update(obs=dict(states=obs['states']), measurement_available=True)
                self._check_grip(row, action, (7, 15))
                write_json(self.episode_dir/f'action_{self.step_id-1:06d}.json',
                    dict(row, executed_action=action.tolist(), obs=dict(states=obs['states'].tolist())))
            except Exception as error:
                self.poisoned = True
                fault = dict(error=str(error), after_ack=True, step_id=self.step_id, no_action_retry=True)
                write_json(self.output/'wall_capture_fault.json', fault)
                return dict(episode_id=self.episode_id, step_id=self.step_id,
                            steps=rows, infrastructure_fault=fault)
            if ended:
                self._write_summary('terminal')
                break
            if row.get('grasp_alarm') or (guard is not None and guard['blocked']):
                break  # Return the real hold ACK and fresh observation to GPT.
        result = dict(episode_id=self.episode_id, step_id=self.step_id, steps=rows)
        if self.guarded_ik:
            result['motion_guard'] = dict(version=VERSION,
                blocked=any(r['motion_guard']['blocked'] for r in rows),
                stationary_hold_controls=sum(bool(r['motion_guard'].get('stationary_substitution', {}).get('applied'))
                                             for r in rows),
                rate_limited_controls=sum(any(v.get('rate_limited', False)
                    for v in r['motion_guard']['arms'].values()) for r in rows),
                last=rows[-1]['motion_guard'],
                note='A verified stationary-arm hold can accompany the other WALL arm. '
                     'A blocked control holds both arms and grippers and ends the prefix.')
        return result
