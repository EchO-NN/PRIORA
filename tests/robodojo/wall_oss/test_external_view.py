from types import SimpleNamespace
import numpy as np
import pytest
from priora.robodojo.wall_oss.occlusion import fuse
from priora.robodojo.wall_oss.client import WallTools
from priora.robodojo.wall_oss.view_tools import candidate_camera_poses, goal_point
from priora.robodojo.robodojo_server.action_edit_kinematics import transform


@pytest.mark.parametrize('observer', ['left', 'right'])
@pytest.mark.parametrize('x_steps,openings,initial_closed,keep,events', [
    ([0,.15], [1,1], False, True, []),
    ([0,2], [0,0], True, False, []),
    ([0,2], [0,0], False, True, [(1,'close')]),
    ([2,0], [0,1], True, True, [(2,'open')]),
    ([0,2], [0,1], True, False, []),
])
def test_observer_wrist_candidate_attachment(tmp_path, observer, x_steps, openings, initial_closed, keep, events):
    from PIL import Image
    from priora.robodojo.realtime_monitor.projection import CAMERAS, GRIPPER_COLORS
    from PIL.ImageColor import getrgb
    from priora.robodojo.skill.candidate_preview import add_candidate_images
    from priora.robodojo.skill.run import content_items
    worker = 'right' if observer == 'left' else 'left'
    camera = f'cam_{observer}_wrist'
    obs = dict(remaining_steps=32)
    for cam in CAMERAS:
        obs[cam] = np.full((64,96,3), 72, np.uint8)
        obs[cam+'_intrinsics_K'] = np.array([[50.,0,48],[0,50,32],[0,0,1.]])
        obs[cam+'_T_environment_camera'] = np.eye(4)
    geometry = dict(gripper_scale=[0.,.04], gripper_sign=1, base_joint='a', mimic=['b',1.,0.],
        fingers={name:dict(joint=name, tip_at_zero_eef=[0,y,0], axis_eef=[0,1,0],
                           joint_limits_m=[0.,.04]) for name,y in [('a',.03), ('b',-.03)]})
    def pose(x, opening):
        return dict(position=[x,0,1], quaternion_wxyz=[1,0,0,0], gripper_opening=opening,
                    gripper_opening_command=opening)
    current = {observer:pose(-.6,1), worker:pose(0,0 if initial_closed else 1)}
    trajectory = [{observer:current[observer], worker:pose(x,g)} for x,g in zip(x_steps, openings)]
    request = dict(step_id=7, episode_id='episode', request_id='candidate',
                   previous_gripper_closed={worker:initial_closed})
    host = SimpleNamespace(phase='execute', tick=7, episode='episode', obs=obs, request=request,
        actions=np.zeros((len(trajectory),16)), proposal_path=tmp_path/'actions.npz', meta=dict(control_dt=.04),
        external=dict(arm=observer, rgb=np.full_like(obs[camera],200)),
        current_eef=lambda:current, trajectory=lambda:trajectory, fk=dict(fingertip_geometry=dict.fromkeys(current,geometry)))
    packet = add_candidate_images(host, dict(request,wall_candidate_status='ready'), tool='wall_camera_view')
    selection = packet['candidate_trajectory']['observer_wrist']
    assert selection['kept'] == keep and selection['projected_arm'] == worker
    assert [(e['step'],e['command']) for e in selection['in_frame_events']] == events
    selected = [image for image in packet['candidate_trajectory_images'] if image['camera'] == camera]
    assert len(selected) == int(keep)
    assert not any('candidate_trajectory' in k for k in add_candidate_images(host, {}, tool='wall_camera_view'))
    if keep:
        img = np.asarray(Image.open(selected[0]['path']))
        # Live background, with no marks at the parked wrist's projected x=18.
        assert np.all(img[:,:30] == 72) and np.any(img[:,40:65] != 72)
        if events:
            color = getrgb(GRIPPER_COLORS['closed' if events[0][1]=='close' else 'open'])
            assert np.array_equal(img[32 if events[0][1]=='close' else 34,48], color)
        default = content_items(packet, images=True)
        assert not any(f'projected working arm={worker}' in row.get('text','') for row in default)
        attachments = content_items(dict(packet, requested_wrist_rgb=camera), images=True)
        assert any(f'projected working arm={worker}' in row.get('text','') for row in attachments)


def test_robot_edge_matches_adjacent_depth_without_erasing_closer_foreground():
    from priora.robodojo.wall_oss.occlusion import _robot_mask
    depth = np.full((7, 7), 1.5)
    model = np.full_like(depth, np.inf)
    model[3, 3] = depth[3, 3] = .5
    depth[3, 4] = .502
    depth[4, 3] = .43
    depth[3, 5] = .502
    mask = _robot_mask(depth, model)
    assert mask[3, 3] and mask[3, 4]
    assert not mask[4, 3] and not mask[3, 5] and not mask[2, 3]


def test_wrist_silhouette_rejects_mixed_background_but_keeps_foreground():
    k = np.eye(3)
    pose = np.eye(4)
    main = np.full((9, 9), .3)
    wrist = np.full_like(main, 1.4)
    model = np.full_like(main, np.inf)
    wrist[4, 4] = model[4, 4] = .5
    wrist[4, 5] = .4
    wrist[1, 1] = model[1, 1] = .08
    rgb = np.full((*main.shape, 3), 64, dtype=np.uint8)
    out = fuse({'cam_high': (rgb, main, k, pose), 'cam_left_wrist': (rgb, wrist, k, pose)},
               {'cam_high': main, 'cam_left_wrist': model})
    assert out['unknown'][4, 3] and out['unknown'][1, 2]
    assert out['filled'][4, 5] and np.isclose(out['depth'][4, 5], .4)
    assert out['filled'][4, 2] and np.isclose(out['depth'][4, 2], 1.4)


def test_finger_on_deeper_link_requires_evidence_from_a_same_color_neighbor():
    from priora.robodojo.wall_oss.occlusion import _robot_mask
    depth = np.full((5, 5), .5)
    model = np.full_like(depth, .8)
    model[2, 2] = .5
    rgb = np.full((*depth.shape, 3), 32, dtype=np.uint8)
    rgb[2, 1] = 200
    mask = _robot_mask(depth, model, rgb=rgb)
    assert mask[2, 3] and not mask[2, 1] and not mask[2, 4]


def test_occluder_subtraction_respects_real_foreground_and_keeps_holes_unknown():
    k=np.eye(3); t=np.eye(4); shape=(9,9)
    main=np.full(shape,1.1,np.float32); main[2,2]=.9
    wrist=np.full(shape,1.4,np.float32); wrist[6,6]=np.nan
    rgb=np.full((*shape,3),42,np.uint8)
    out=fuse({'cam_high':(rgb,main,k,t),'cam_left_wrist':(rgb+20,wrist,k,t)},
             {'cam_high':np.full(shape,1.1),'cam_left_wrist':np.full(shape,np.inf)})
    assert np.all(out['rgb'][4,4]==62) and np.isclose(out['depth'][4,4],1.4)
    assert np.all(out['rgb'][2,2]==42) and not out['removed'][2,2]
    assert np.isnan(out['depth'][6,6]) and not out['filled'][6,6]


def test_distal_removal_preserves_other_links_foreground_and_rgb_with_missing_depth():
    shape = (6, 8)
    raw = np.full((*shape, 3), 80, np.uint8)
    z = np.full(shape, 2.)
    target = np.full(shape, np.inf)
    protected = np.full(shape, np.inf)
    target[2, 2:5] = 1.
    z[2, 2] = 1.                         # Working wrist.
    z[2, 3] = protected[2, 3] = .998      # Overlapping retained link within depth tolerance.
    z[2, 4] = .85                        # Object in front of the wrist.
    z[4, 6] = np.nan                     # Unrelated sensor hole.
    views = {'cam_high': (raw, z, np.eye(3), np.eye(4))}
    fused = fuse(views, {'cam_high': target}, protected_main_depth=protected)
    assert np.argwhere(fused['removed']).tolist() == [[2, 2]]
    np.testing.assert_array_equal(fused['unknown'], fused['removed'])
    np.testing.assert_array_equal(fused['rgb'][~fused['removed']], raw[~fused['removed']])


def test_isaac_sensor_centre_and_array_rays_agree_on_subpixel_features():
    from priora.robodojo.wall_oss.occlusion import _array_intrinsics, _rays
    sensor = np.array([[240., 0., 320.], [0., 250., 240.], [0., 0., 1.]])
    k = _array_intrinsics(sensor)
    rays = _rays((480, 640), tuple(k.flatten()))
    for u, v in ((0, 0), (320, 240), (639, 479)):
        np.testing.assert_allclose(sensor @ rays[v, u], [u + .5, v + .5, 1.])
        np.testing.assert_allclose(k @ rays[v, u], [u, v, 1.], atol=1e-12)
    assert sensor[0, 2] == 320. and sensor[1, 2] == 240.


def test_freeze_only_wall_and_hold_physical_observer(monkeypatch, tmp_path):
    from priora.robodojo.skill.run import content_items
    monkeypatch.setenv("PRIORA_EXTERNAL_MAIN_VIEW","fused")
    t=object.__new__(WallTools)
    t.episode='example'
    t.observation_path=tmp_path/'observation.json'
    t.subtask=None;t.tick=12;t.obs=dict(states=np.arange(14,dtype=float),instruction='task',
        eef_positions=np.zeros((2,3)),eef_quaternions_wxyz=np.tile([1.,0,0,0],(2,1)),
        cam_left_wrist='new left',cam_right_wrist='live right',cam_high='main')
    t.external=dict(arm='left',start=10,rgb='earlier left',state=np.ones(7),p=[4,5,6],
                    q=[0,1,0,0],opening=.92,park_position=np.array([.1,.2,.3]),
                    park_quaternion=np.array([1.,0,0,0]))
    fused = np.full((12, 16, 3), 90, dtype=np.uint8)
    calls = []
    def render(op, **args):
        calls.append((op, args))
        return dict(episode_id=t.episode, step_id=t.tick, source='propainter', rgb=fused)
    t._rpc=render
    v=t._policy_observation()
    assert v['cam_left_wrist']=='earlier left' and v['cam_right_wrist']=='live right' and v['cam_high'] is fused
    packet = dict(episode_id=t.episode, step_id=t.tick)
    t._attach_external_view(packet)
    items = content_items(packet, images=True)
    assert [item['type'] for item in items] == ['inputText','inputText','inputImage']
    assert 'CURRENT auxiliary' in items[1]['text'] and len(calls) == 1
    assert list(v['eef_positions'][0])==[4,5,6] and not t.obs['eef_positions'].any()
    np.testing.assert_equal(v['states'][7:], t.obs['states'][7:])
    assert t.obs['cam_high']=='main' and t.obs['cam_left_wrist']=='new left'
    monkeypatch.setenv("PRIORA_EXTERNAL_MAIN_VIEW","raw")
    def unexpected_rpc(op, **kwargs):
        raise AssertionError(op)
    t._rpc=unexpected_rpc
    raw=t._policy_observation()
    assert raw['cam_high'] is t.obs['cam_high']
    assert raw['cam_left_wrist']=='earlier left' and raw['cam_right_wrist']=='live right'
    np.testing.assert_equal(raw['states'][:7], t.external['state'])
    t.gripper_hold=SimpleNamespace(preview=lambda a:(a,np.ones((32,2),bool)))
    actions,_=t.preview_student_grippers(np.ones((32,16)))
    np.testing.assert_allclose(actions[:,:7], np.tile([.1,.2,.3,1,0,0,0], (32,1)))
    assert np.allclose(actions[:,7],.92) and np.all(actions[:,8:]==1)
    monkeypatch.setenv("PRIORA_EXTERNAL_MAIN_VIEW","fused")
    t.end_external()
    packet = {}
    t._attach_external_view(packet)
    assert not packet and t._policy_observation()['cam_high'] == 'main'


def test_wall_history_uses_original_rgb_even_for_legacy_external_periods(tmp_path, monkeypatch):
    from priora.robodojo.wall_oss.session import WallSession
    monkeypatch.setenv("PRIORA_EXTERNAL_MAIN_VIEW","fused")
    session = object.__new__(WallSession)
    session.episode_dir, session.episode_id, session.step_id = tmp_path, 'e', 3
    session.shared_curobo = False
    session.poisoned = False
    folder = tmp_path / 'observations'
    folder.mkdir()
    for tick in range(4):
        np.savez(folder/f'{tick:06d}.npz', cam_high=np.full((4,4,3), tick, np.uint8))
    args = dict(episode_id='e', step_id=3, after=-1, external_views=[dict(start=1,end=2,arm='left')])
    packet = session.dispatch('wall_history', args)
    assert [r['sim_frame'] for r in packet['frames']] == list(range(4))
    for tick, row in enumerate(packet['frames']):
        np.testing.assert_array_equal(row['face_view'], np.full((4,4,3), tick, np.uint8))


def test_main_sightline_uses_a_segment_and_checks_between_waypoints():
    from priora.robodojo.wall_oss.main_view_guard import MainViewGuard, sightline_distance
    eye, target = np.zeros(3), np.array([0., 0., 1.])
    assert sightline_distance(np.array([.1, 0., .4]), eye, target) == pytest.approx(.1)
    assert sightline_distance(np.array([0., 0., 1.2]), eye, target) == pytest.approx(.2)
    guard = object.__new__(MainViewGuard)
    guard.clearance_floor = None
    guard.rays = np.array([[0., 0., 1.]])
    guard.eye, guard.root = eye, np.eye(4)
    box = np.array([[.29,-.01,-.01],[.31,.01,.01]])
    origin = np.eye(4)
    origin[:3,3] = [-.3,0.,.4]
    guard.boxes = [(None,origin,0,np.array([0.,0.,1.]),box)]
    clear, other_clear, blocked = np.array([-.3]), np.array([.3]), np.array([0.])
    assert guard.clear(clear) and guard.clear(other_clear) and not guard.clear(blocked)
    assert not guard.clear_path(clear, other_clear)
    assert guard.clear_path(blocked, clear)
    origin[2,3] = 1.5
    assert guard.clear(blocked)
    guard.target = target
    guard.clearance_floor = .2
    guard.wrist_center = lambda q: np.array([q[0], 0., .4])
    assert guard.clear_path(np.array([.2]), np.array([.3]))
    assert not guard.clear_path(np.array([.3]), np.array([.1]))


def test_view_move_uses_camera_mount_and_metric_depth():
    eye=np.eye(4)
    obs=dict(cam_high_depth_m=np.full((5,5),.5),cam_high_intrinsics_K=np.eye(3),
             cam_high_T_environment_camera=eye,cam_left_wrist_T_environment_camera=eye,
             cam_left_wrist_T_eef_camera=eye.copy())
    obs['cam_left_wrist_T_eef_camera'][0,3]=.04
    point=goal_point(obs,[0,0],[])
    pose=next(candidate_camera_poses(obs,'left',point))
    camera=transform(pose['position'],pose['quaternion_wxyz'])@obs['cam_left_wrist_T_eef_camera']
    ray=point-camera[:3,3];ray/=np.linalg.norm(ray)
    assert camera[:3,2]@ray>.999
    assert np.linalg.norm(camera[:3,3]-point) == pytest.approx(.35)


@pytest.mark.parametrize('arm', ['left', 'right'])
@pytest.mark.parametrize('start_distance', [.08, .36, .65])
@pytest.mark.parametrize('pitch', [-.12, np.pi/2])
def test_wrist_views_cover_all_directions_at_working_distance(arm, start_distance, pitch):
    from priora.robodojo.wall_oss.view_tools import optical_rotation
    wrist = f'cam_{arm}_wrist'
    camera = np.eye(4)
    camera[:3,:3] = optical_rotation(.3, pitch)
    mount = np.eye(4)
    mount[:3,3] = [.02, 0, -.03]
    obs = {wrist+'_T_environment_camera': camera, wrist+'_T_eef_camera': mount}
    target = camera[:3,2]*start_distance
    directions = set()
    for p in candidate_camera_poses(obs, arm, target):
        expected = transform(p['position'],p['quaternion_wxyz']) @ mount
        sightline = target - expected[:3,3]
        distance = np.linalg.norm(sightline)
        assert .30 <= distance <= .40
        assert expected[2,0] == pytest.approx(0., abs=1e-7)
        np.testing.assert_allclose(expected[:3,2], sightline / distance, atol=1e-6)
        # Direction around the target from an upright camera, independent of wrist mount.
        side, down = (expected[:3,3]-target) @ camera[:3,:2]
        if np.hypot(side, down) > .15:
            directions.add(round(np.arctan2(-down, side)/(np.pi/4)) % 8)
    assert directions == set(range(8))


@pytest.mark.parametrize('distance,in_range', [(.2999, False), (.30, True), (.35, True),
                                               (.40, True), (.4001, False)])
def test_out_of_range_blocks_both_predicted_and_measured_acquisition(distance, in_range):
    from priora.robodojo.wall_oss.view_visibility import check_wrist_pose
    cam = np.eye(4)
    target = np.array([1., .5, .8])
    cam[:3,3] = target + np.array([.6, .8, 0.])*distance
    for field in ('acquired', 'predicted_clear'):
        result = check_wrist_pose({field: True, 'reason': 'clear'}, cam, target)
        assert result[field] is in_range
        assert result['distance_in_range'] is in_range
        if not in_range:
            assert result['reason'] == 'wrist_outside_30_40_cm'


def test_depth_favors_sightline_around_foreground_and_treats_missing_as_unknown():
    from priora.robodojo.wall_oss.view_tools import sightline_cost
    depth = np.ones((101,101))
    depth[48:53,48:53] = .50
    obs = dict(cam_high_T_environment_camera=np.eye(4), cam_high_depth_m=depth,
               cam_high_intrinsics_K=np.array([[200.,0,50],[0,200.,50],[0,0,1]]))
    features = np.array([[0,0,.65]])
    frontal = sightline_cost(obs, np.zeros(3), features)
    side = sightline_cost(obs, np.array([.20,0,0]), features)
    depth[:] = np.nan
    unknown = sightline_cost(obs, np.zeros(3), features)
    assert side < unknown < frontal


def test_view_choice_detects_thin_foreground_on_either_feature():
    from priora.robodojo.wall_oss.view_tools import observed_surfaces, foreground_cost
    depth = np.full((81, 81), np.nan)
    depth[39:42, 39:42] = .5
    obs = dict(cam_high_depth_m=depth, cam_high_T_environment_camera=np.eye(4),
               cam_high_intrinsics_K=np.array([[180.,0,40.5],[0,180.,40.5],[0,0,1]]))
    features = np.array([[.09,0,.65], [0,0,.65]])
    scene = observed_surfaces(obs, features)
    straight = foreground_cost(scene, np.array([0.,0.,.3]), features)
    across = foreground_cost(scene, np.array([.18,0.,.35]), features)
    assert straight > .75 and across == 0.
    depth[:] = np.nan
    assert observed_surfaces(obs, features) is None


def test_candidate_bearings_require_observed_feature_depth():
    from priora.robodojo.wall_oss.view_tools import measured_view_directions
    features = np.array([[0., 0., .5], [0., 0., .65]])
    depth = np.full((19, 19), .5)
    obs = dict(cam_high_depth_m=depth, cam_high_T_environment_camera=np.eye(4),
               cam_high_intrinsics_K=np.array([[80., 0, 9.5], [0, 80., 9.5], [0,0,1]]))
    near, hidden = measured_view_directions(obs, features, None)
    np.testing.assert_allclose(near, [[0., 0., -1.]])
    assert not hidden
    depth[8:11,8:11] = .25
    assert not any(measured_view_directions(obs, features, None))


@pytest.mark.parametrize('pitch_deg', [-90, -65, 0, 48, 90])
def test_upright_view_allows_pitch_and_checks_both_roll_directions(pitch_deg):
    from priora.robodojo.wall_oss.view_tools import optical_rotation
    from priora.robodojo.wall_oss.view_visibility import check_wrist_pose, optical_angles
    camera = np.eye(4)
    for roll_deg in (0, -4, 4, -25, 25, 179):
        camera[:3, :3] = optical_rotation(.65, *np.radians([pitch_deg, roll_deg]))
        yaw, pitch, roll = optical_angles(camera)
        np.testing.assert_allclose(optical_rotation(yaw, pitch, roll), camera[:3, :3], atol=1e-12)
        evidence = check_wrist_pose(dict(acquired=True, reason='visible'), camera, camera[:3,2]*.35)
        assert evidence['pitch_deg'] == pitch_deg
        # At the pole there is no visible horizon. Preserve the heading under the wrist.
        assert evidence['acquired'] == (abs(pitch_deg) == 90 or abs(roll_deg) <= 5)


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_upright_path_keeps_camera_level_while_panning_and_tilting(arm):
    from priora.robodojo.wall_oss.view_tools import observer_waypoints, optical_rotation
    from priora.robodojo.wall_oss.view_visibility import optical_angles
    from priora.robodojo.robodojo_server.action_edit_kinematics import pose
    mount = np.eye(4)
    mount[:3, :3] = optical_rotation(-1.0, .1, .4)
    mount[:3, 3] = [.02, .01, -.035]
    start, end = {}, {}
    for state, yaw, pitch in ((start, .6, -.45), (end, 1.95, .25)):
        camera = np.eye(4)
        camera[:3, :3] = optical_rotation(yaw, pitch)
        state[arm] = pose(camera @ np.linalg.inv(mount))
    nodes = observer_waypoints(start, end, arm, 200, control_dt=.04, camera_mount=mount)
    assert len(nodes) > 2
    pitches = []
    for node in nodes:
        wrist = node['target'][arm]
        camera = transform(wrist['position'], wrist['quaternion_wxyz']) @ mount
        _, pitch, roll = optical_angles(camera)
        assert abs(roll) < 1e-8
        pitches.append(pitch)
    assert np.all(np.diff(pitches) > 0)
    assert pitches[-1] == pytest.approx(.25)


def test_two_wrist_zbuffer_ignores_removed_main_depth_and_rejects_wrist_robot():
    shape = (9, 9)
    robot = np.full(shape, .6)
    clear = np.full(shape, np.inf)
    k, t = np.eye(3), np.eye(4)
    def view(color, z):
        return np.full((*shape, 3), color, np.uint8), np.full(shape, z), k, t
    views = {'cam_high': view(25, .6), 'cam_left_wrist': view(80, 1.5),
             'cam_right_wrist': view(200, .8)}
    masks = {'cam_high': robot, 'cam_left_wrist': clear, 'cam_right_wrist': clear.copy()}
    masks['cam_right_wrist'][4, 4] = .8
    result = fuse(views, masks)
    assert result['source_bits'][4, 4] == 1 and np.isclose(result['depth'][4, 4], 1.5)
    assert result['source_bits'][2, 2] == 2 and np.isclose(result['depth'][2, 2], .8)
    views['cam_right_wrist'] = view(200, 1.501)
    result = fuse(views, masks)
    assert result['source_bits'][2, 2] == 3 and 80 < result['rgb'][2, 2, 0] < 200
    assert 1.5 <= result['depth'][2, 2] <= 1.501


def test_bilinear_splat_fills_projected_gaps_without_crossing_an_edge():
    shape = (9, 9)
    k = np.eye(3)
    k[0, 0] = k[1, 1] = 20
    main_k = k.copy()
    main_k[0, 0] *= 2
    main_k[0, 2] = .5
    rgb = np.full((*shape, 3), 100, np.uint8)
    depth = np.full(shape, 1.5)
    views = {'cam_high': (rgb, np.ones(shape), main_k, np.eye(4)),
             'cam_left_wrist': (rgb, depth, k, np.eye(4))}
    masks = {'cam_high': np.ones(shape), 'cam_left_wrist': np.full(shape, np.inf)}
    result = fuse(views, masks)
    assert result['filled'][4, 4] and result['filled'][4, 5]
    depth[:, 3:] = 2.5
    result = fuse(views, masks)
    assert result['unknown'][4, 4] and np.isnan(result['depth'][4, 4])
    assert result['filled'][4, 5] and np.isclose(result['depth'][4, 5], 1.5)


def test_camera_move_requires_current_frame_surface_evidence(monkeypatch):
    from priora.robodojo.wall_oss import view_visibility as vv
    k = np.array([[30., 0, 10], [0, 30., 10], [0, 0, 1.]])
    d = np.full((21, 21), .4)
    obs = dict(cam_left_wrist_intrinsics_K=k, cam_left_wrist_depth_m=d,
               cam_left_wrist_T_environment_camera=np.eye(4))
    robot_depth = np.full(d.shape, np.inf)
    monkeypatch.setattr(vv, 'measured_finger_joints', lambda *_: {'left': {}, 'right': {}})
    monkeypatch.setattr(vv, 'robot_surfaces', lambda *_: ())
    monkeypatch.setattr(vv, 'rendered_robot_depth', lambda _, K, t, size, **kwargs: robot_depth[:size[0], :size[1]])
    def inspect(point):
        return vv.target_evidence(obs, 'left', point, {}, 'test', 1, measured=True)
    assert inspect((.5, 0, .4))['reason'] == 'target_outside_working_field'
    assert inspect((0, 0, .4))['acquired']
    d[:] = .15
    assert inspect((0, 0, .4))['reason'] == 'measured_foreground_blocks_target'
    d[:] = np.nan
    assert inspect((0, 0, .4))['reason'] == 'missing_target_depth'
    d[:] = .4
    robot_depth[:] = .2
    assert inspect((0, 0, .4))['reason'] == 'robot_occludes_target'


def test_relation_checks_both_real_surfaces_and_leaves_empty_gap_alone(monkeypatch):
    from priora.robodojo.wall_oss import view_visibility as vv
    k = np.array([[60., 0, 30.], [0, 60., 20.], [0, 0, 1.]])
    obs = {}
    for side in ('left', 'right'):
        cam = f'cam_{side}_wrist'
        obs[cam+'_T_environment_camera'] = np.eye(4)
        obs[cam+'_intrinsics_K'] = k
        obs[cam+'_depth_m'] = np.full((41,61), np.nan)
    features = [dict(name='edge', xyz=[-.04,0,.5]), dict(name='tip', xyz=[.04,0,.5])]
    monkeypatch.setattr(vv,'measured_finger_joints',lambda *_: dict(left={},right={}))
    monkeypatch.setattr(vv,'robot_surfaces',lambda *_: ())
    monkeypatch.setattr(vv,'rendered_robot_depth',lambda _,K,t,shape,**kwargs: np.full(shape,np.inf))
    for arm in ('left','right'):
        depth = obs[f'cam_{arm}_wrist_depth_m']
        depth[17:24,23:28] = .5
        depth[17:24,33:38] = .25
        def inspect(measured):
            return vv.relation_evidence(obs,arm,features,{},'e',1,measured=measured)
        assert inspect(False)['predicted_clear']
        blocked = inspect(True)
        assert blocked['framed'] and not blocked['acquired']
        assert [(r['name'],r['acquired']) for r in blocked['features']] == [('edge',True),('tip',False)]
        depth[17:24,33:38] = .5
        assert np.isnan(depth[20,30]) and inspect(True)['acquired']
        obs[f'cam_{arm}_wrist_T_environment_camera'][0,3] = .22
        assert not inspect(False)['predicted_clear']
        obs[f'cam_{arm}_wrist_T_environment_camera'][0,3] = .025
        off_center = inspect(True)
        assert off_center['both_in_frame'] and off_center['region_centered']
        assert not off_center['primary_centered'] and not off_center['acquired']


@pytest.mark.parametrize('depth_ok', [True, False])
def test_visual_review_accepts_current_rgb_independently_of_anchor_depth(tmp_path, depth_ok):
    from unittest.mock import Mock
    from priora.robodojo.wall_oss.view_tools import view_tool
    from priora.robodojo.io import InputError
    host = object.__new__(WallTools)
    host.tick, host.phase, host.output = 313, 'execute', tmp_path
    host.episode, host.history = 'trial', [{}]
    host.external = None
    host.meta = {'external_view_version': 1}
    host.view_openings = {'left': 1.}
    host.pending_view = dict(arm='left', target=[0., 0., .5], defer_proposal=True,
                             snapshot=dict(arm='left', start=254))
    host.obs = dict(eef_positions=np.zeros((2,3)), eef_quaternions_wxyz=np.tile([1.,0,0,0], (2,1)))
    for arm in ('left','right'):
        host.obs[f'cam_{arm}_wrist_T_environment_camera'] = np.eye(4)
    host._rpc = Mock(return_value=dict(acquired=depth_ok, distance_in_range=True, roll_deg=0., main_view_clear=True))
    def ack(**kw):
        host.tick += 1
        host.phase = 'infer'
        return dict(step_id=host.tick)
    host.execute = ack
    host._with_next_candidate = Mock(side_effect=lambda data: data)
    out = host.execute_and_propose(response=dict(mode='eef',request_id='move'))
    host.pending_view = None
    assert out['observer_check']['depth_check_passed'] is depth_ok
    assert host.external['reference_step'] == 254
    assert not host.external['view_acquired'] and host.next_call()['tool'] == 'wall_camera_view'
    assert host.current_external_view() is None
    host._with_next_candidate.assert_not_called()
    def accept(tick):
        return view_tool(host, 'accept', arm='left', observed_step=tick, reason='The tip is below the opening.')
    with pytest.raises(InputError, match='314'):
        accept(313)
    host.external['visual_review']['pose_ok'] = False
    with pytest.raises(InputError, match='range'):
        accept(314)
    host.external['visual_review']['pose_ok'] = True
    assert accept(314)['physical_steps'] == 0 and host.external['view_acquired']
    assert (tmp_path/'camera_accept_000314.json').is_file()
    host._with_next_candidate.assert_called_once()
    with pytest.raises(InputError):
        accept(314)


def test_in_range_checkpoint_needs_framing_and_level_camera_but_no_matching_depth():
    from priora.robodojo.wall_oss.view_tools import optical_rotation, wrist_review_ready
    cam = np.eye(4)
    cam[:3,:3] = optical_rotation(0., 0.)
    obs = dict(cam_left_wrist_T_environment_camera=cam, cam_left_wrist=np.zeros((80,120,3)),
               cam_left_wrist_intrinsics_K=np.array([[100.,0,60],[0,100,40],[0,0,1.]]))
    points = np.array([[.35,.02,0],[.35,-.02,0]])
    assert wrist_review_ready(obs, 'left', points)
    assert not wrist_review_ready(obs, 'left', points + [.1,0,0])
    assert not wrist_review_ready(obs, 'left', [[.35,.5,0],[.35,-.5,0]])
    cam[:3,:3] = optical_rotation(0.,0.,.2)
    assert not wrist_review_ready(obs, 'left', points)


def test_observer_followup_preserves_inputs_for_next_wall_proposal(tmp_path):
    from priora.robodojo.robodojo_server.gate_assessment import previous_observation
    host = object.__new__(WallTools)
    host.tick, host.episode, host.phase = 313, 'mugs', 'infer'
    host.history, host.output, host.subtask = [{}], tmp_path, 'hang mug'
    host.obs = dict(remaining_steps=400, instruction='hang the mugs')
    host.current_eef = lambda: {'left': {}, 'right': {}}
    host.observation_packet = dict(images=[dict(camera='cam_high', path='313.png')], current_state=[1.])
    host.begin_observer_followup()
    assert host.phase == 'execute' and host.actions.shape == (0, 16)
    assert host.proposal_path.is_file() and host.request['prediction_id'] is None
    previous = previous_observation(host.request, dict(executed_steps=32, executed_gripper_closed=[],
                                                     source_detail='eef'))
    assert previous['step_id'] == 313 and previous['images'] == host.observation_packet['images']
    assert previous['current_state'] == [1.]


def test_external_observer_is_parked_for_edits_and_all_eef_waypoints():
    from copy import deepcopy
    for observer, worker in [('left','right'), ('right','left')]:
        host = object.__new__(WallTools)
        host.external = dict(arm=observer, opening=.84, park_position=np.array([.1,.2,.3]),
                             park_quaternion=np.array([1.,0,0,0]))
        host.phase, host.tick, host.view_openings = 'done', 10, None
        hold = dict(position=[.1,.2,.3], quaternion_wxyz=[1.,0,0,0], gripper_closed=False)
        move = dict(position=[1,2,3], quaternion_wxyz=[0,1,0,0], gripper_closed=True)
        change = dict(delta_position=[.05,0,0], delta_rotation_vector=[0,.1,0], gripper='closed')
        def execute(response):
            assert host.view_openings == {observer: .84}
            if response['mode'] == 'eef':
                for target in [response['target'], *(w['target'] for w in response['waypoints'])]:
                    assert target == {worker:move, observer:hold}
            else:
                assert response['edit'][worker] == change
                assert response['edit'][observer] == dict(delta_position=[0,0,0],
                    delta_rotation_vector=[0,0,0], gripper='keep')
            host.tick += 1
            return {}
        host.execute = execute
        for response in [dict(mode='edit',edit={worker:change,observer:change}),
                         dict(mode='edit',edit={worker:change}),
                         dict(mode='eef',target={worker:move,observer:move},
                              waypoints=[dict(target={worker:move}),dict(target={worker:move,observer:move})])]:
            original = deepcopy(response)
            reply = host.execute_and_propose(response=response)
            assert reply['parked_observer_arm'] == observer and host.external['arm'] == observer
            assert host.view_openings is None and original == response


def test_release_during_grasp_recovery_preserves_direct_recovery(tmp_path):
    import json
    from priora.robodojo.wall_oss.view_tools import view_tool
    host = object.__new__(WallTools)
    host.phase, host.tick, host.output, host.history = 'execute', 12, tmp_path, []
    host.meta = {'external_view_version':1}
    host.obs = {f'cam_{side}_wrist_T_environment_camera':np.eye(4) for side in ('left','right')}
    host.external = dict(arm='left')
    host.proposal_path = tmp_path/'grasp_recovery_000.json'
    host.require_native_termination = True
    host.request = dict(request_id='recovery', grasp_alarm={'reason':'slip'},
                        current_external_view={'source':'propainter'})
    reply = view_tool(host, 'release')
    assert host.external is None and reply['physical_steps'] == 0
    assert reply['next_call']['tool'] == 'robodojo_execute'
    assert reply['wall_candidate_status'] == 'grasp_recovery'
    assert 'current_external_view' not in host.request and host.request['grasp_alarm']
    assert json.loads(host.proposal_path.read_text()) == host.request


def test_near_field_finger_blocks_farther_feature_even_inside_frame(monkeypatch):
    from priora.robodojo.wall_oss import view_visibility as vv
    cam = 'cam_left_wrist'
    K = np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
    depth = np.full((101,101), .4)
    obs = {cam+'_intrinsics_K':K, cam+'_T_environment_camera':np.eye(4), cam+'_depth_m':depth}
    monkeypatch.setattr(vv,'measured_finger_joints',lambda *_: dict(left={},right={}))
    monkeypatch.setattr(vv,'robot_surfaces',lambda *_: ())
    def gripper(surfaces,k,pose,shape,*,near):
        assert near < .08
        return np.full(shape,.08)
    monkeypatch.setattr(vv,'rendered_robot_depth',gripper)
    depth[:,65:75]=.08
    result=vv.target_evidence(obs,'left',[.08,0,.4],{},'e',2,measured=True)
    assert result['framed'] and not result['centered'] and not result['acquired']
    assert result['reason']=='robot_occludes_target'
    assert result['raw_center_depth_m']==result['robot_center_depth_m']==.08


@pytest.mark.parametrize('observer', ['left', 'right'])
def test_only_camera_motion_can_accumulate_a_large_turn(observer):
    from copy import deepcopy
    from scipy.spatial.transform import Rotation
    from priora.robodojo.wall_oss.view_tools import observer_waypoints
    from priora.robodojo.robodojo_server.eef_waypoints import validated_waypoints
    from priora.robodojo.robodojo_server.validation import MAX_EEF_ROTATION_RAD
    start = {arm: dict(position=[.2, 0., .8], quaternion_wxyz=[1., 0., 0., 0.],
                       gripper_closed=arm != observer) for arm in ('left', 'right')}
    end = deepcopy(start)
    rotation = Rotation.from_euler('z', 67.739, degrees=True)
    end[observer].update(position=[.3, .04, .85],
                         quaternion_wxyz=rotation.as_quat()[[3, 0, 1, 2]].tolist())
    nodes = observer_waypoints(start, end, observer, 32)
    assert [node['steps'] for node in nodes] == [8, 8, 8, 8]
    assert observer_waypoints(start, end, observer, 3) == []
    request = dict(request_id='review', current_eef=start, execution_step_limits={'eef':32})
    response = dict(request_id='review', mode='eef', steps=32, reason='Observe', target=end, waypoints=nodes)
    with pytest.raises(ValueError, match='0.35 rad'):
        validated_waypoints(response, request)
    authorized = dict(request, host_view_move=True, host_observer_arm=observer)
    assert validated_waypoints(response, authorized) == nodes
    worker = 'right' if observer == 'left' else 'left'
    previous = Rotation.identity()
    for node in nodes:
        assert node['target'][worker] == start[worker]
        current = Rotation.from_quat(np.array(node['target'][observer]['quaternion_wxyz'])[[1,2,3,0]])
        assert (previous.inv()*current).magnitude() < MAX_EEF_ROTATION_RAD
        previous = current
    bad = deepcopy(response)
    bad['waypoints'][1]['target'][observer] = deepcopy(end[observer])
    with pytest.raises(ValueError, match='0.35 rad'):
        validated_waypoints(bad, authorized)


@pytest.mark.parametrize('travel_m,turn_deg,expected', [(0.105, 14., 18), (.012, 12., 11)])
def test_short_observer_move_uses_time_for_translation_and_rotation(travel_m, turn_deg, expected):
    from copy import deepcopy
    from priora.robodojo.wall_oss.view_tools import observer_waypoints
    from scipy.spatial.transform import Rotation
    start = {arm: dict(position=[0., 0., .8], quaternion_wxyz=[1., 0., 0., 0.],
                       gripper_closed=arm == 'right') for arm in ('left', 'right')}
    end = deepcopy(start)
    end['left'].update(position=[travel_m, 0., .8], quaternion_wxyz=Rotation.from_euler(
        'y', turn_deg, degrees=True).as_quat()[[3, 0, 1, 2]].tolist())
    nodes = observer_waypoints(start, end, 'left', 100, control_dt=.04)
    assert [node['steps'] for node in nodes] == [expected]
    assert nodes[-1]['target'] == end


@pytest.mark.parametrize('rotation_deg,travel_m', [(68.,.10), (0.,.35)])
def test_long_observer_budget_is_separate_from_task_actions(rotation_deg, travel_m):
    from copy import deepcopy
    from scipy.spatial.transform import Rotation
    from priora.robodojo.wall_oss.view_tools import observer_waypoints
    from priora.robodojo.robodojo_server.eef_waypoints import validated_waypoints, expanded_waypoints, target_at_step
    start = {arm:dict(position=[.2,0.,.8], quaternion_wxyz=[1.,0.,0.,0.],
                      gripper_closed=arm == 'left') for arm in ('left','right')}
    dest = deepcopy(start)
    dest['right'].update(position=[.2+travel_m,0.,.8],
                         quaternion_wxyz=Rotation.from_euler('z',rotation_deg,degrees=True).as_quat()[[3,0,1,2]].tolist())
    nodes = observer_waypoints(start, dest, 'right', 200, control_dt=.04)
    total = sum(n['steps'] for n in nodes)
    assert 32 < total < 200 and all(1 <= n['steps'] <= 32 for n in nodes)
    assert all(n['target']['left'] == start['left'] for n in nodes)
    request = dict(request_id='camera', remaining_steps=200, current_eef=start, execution_step_limits={'eef':32})
    reply = dict(request_id='camera', mode='eef', steps=total, target=dest, waypoints=nodes, reason='Inspect')
    with pytest.raises(ValueError):
        validated_waypoints(reply, request)
    reply['observer_arm'] = 'right'
    with pytest.raises(ValueError, match='Only the host camera tool'):
        validated_waypoints(reply,request)
    authorized = dict(request,host_view_move=True,host_observer_arm='right')
    assert validated_waypoints(reply,authorized) == nodes
    assert len(expanded_waypoints(reply)) == total and target_at_step(reply,total-1)==dest
    with pytest.raises(ValueError):
        validated_waypoints(reply,dict(authorized,remaining_steps=total-1))
    short = observer_waypoints(start,dest,'right',17,control_dt=.04)
    assert sum(n['steps'] for n in short)==17 and short[-1]['target']==dest


def test_two_native_pixels_resolve_in_one_move_without_guessing_at_depth_edges():
    from priora.robodojo.wall_oss.view_tools import measured_relation
    from priora.robodojo.io import InputError
    obs = {}
    for cam in ('cam_high','cam_left_wrist'):
        obs[cam+'_intrinsics_K'] = np.array([[20.,0,4],[0,20.,4],[0,0,1.]])
        obs[cam+'_depth_m'] = np.full((9,9),.5)
        obs[cam+'_T_environment_camera'] = np.eye(4)
    obs['cam_left_wrist_T_environment_camera'][0,3] = .2
    pair = [dict(name='moving tip',camera='cam_high',pixel=[4,4]),
            dict(name='rim',camera='cam_left_wrist',pixel=[5,4])]
    xyz = measured_relation(obs, pair)
    np.testing.assert_allclose([p['xyz'] for p in xyz], [[0,0,.5],[.225,0,.5]])
    assert measured_relation(obs, xyz) == xyz
    obs['cam_left_wrist_depth_m'][4,6] = .8
    with pytest.raises(InputError, match='continuous measured surface'):
        measured_relation(obs, pair)


@pytest.mark.parametrize('outcome',['first_ok','second_ok','all_rejected','transport_error'])
def test_observer_fallback_checks_before_exactly_one_execution(tmp_path, monkeypatch, outcome):
    from priora.robodojo.wall_oss import view_tools as vt
    from priora.robodojo.io import InputError
    from unittest.mock import Mock
    cam = 'cam_left_wrist'
    eye = np.eye(4)
    eye[:3,3] = [-.1,-.4,.15]
    obs = {cam+'_T_environment_camera': np.eye(4), 'cam_high_T_environment_camera': eye, 'remaining_steps': 100}
    r = SimpleNamespace(episode='trial', tick=12, phase='execute', output=tmp_path,
        obs=obs, request={'request_id':'r'}, subtask='inspect', meta={},
        current_eef=lambda: {}, next_call=lambda: {'output_dir':'out'}, proposal_path='proposal')
    monkeypatch.setattr(vt,'measurements',lambda *a: {side:(0,0,1) for side in vt.ARMS})
    tried=[]
    def plan(r, arm, target, points, args, center, source, commands, remaining):
        tried.append(center.copy())
        if outcome=='all_rejected' or (outcome=='second_ok' and len(tried)==1):
            raise vt._RejectedView('blocked')
        return {}, [dict(steps=3)], {}
    monkeypatch.setattr(vt,'_observer_plan',plan)
    r.execute_and_propose=Mock(return_value=dict(observation_available=False))
    if outcome=='transport_error':
        r.execute_and_propose.side_effect=InputError('connection lost after dispatch')
    target,center = np.array([.2,0,.4]), np.array([.35,.1,.4])
    def move():
        return vt._move_observer_once(r,'left',target,None,{'close_inspection':True},'inspect',{},center)
    if outcome=='all_rejected':
        with pytest.raises(InputError,match='zero controls'):
            move()
        assert 1 < len(tried) <= 4 and not r.execute_and_propose.called
    elif outcome=='transport_error':
        with pytest.raises(InputError,match='connection lost'):
            move()
        assert len(tried)==1 and r.execute_and_propose.call_count==1
    else:
        record = move()['camera_move']
        assert r.execute_and_propose.call_count==1 and len(tried)==(2 if outcome=='second_ok' else 1)
        np.testing.assert_allclose(record['planned_camera_center_m'],tried[-1])
        np.testing.assert_allclose(record['requested_camera_center_m'],center)
        assert record['rejected_preflight_centers']==len(tried)-1
    for alternative in tried:
        assert np.linalg.norm(alternative-center) <= .040001
        assert np.isclose(np.linalg.norm(alternative-target), np.linalg.norm(center-target))
