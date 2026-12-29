import numpy as np
import pytest

from priora.robodojo.io import InputError
from priora.robodojo.skill.run import content_items
from priora.robodojo.wall_oss.client import WallTools
from priora.robodojo.wall_oss.projection_review import alignment_guides, feature_track
from .test_wall import Student, WallSim, calibrate_review_fixture, invoke, response
from priora.robodojo.wall_oss.view_visibility import check_wrist_pose, in_view_distance
from PIL import Image, ImageDraw


def live(tmp_path,monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT','rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES','0')
    r = WallTools(tmp_path,'arrange_largest_number',Student(),rpc_factory=WallSim)
    invoke(r)
    invoke(r)
    calibrate_review_fixture(r)
    return r


def submit(r,mode,**updates):
    args = {k:v for k,v in r.next_call().items() if k not in ('tool','response')}
    return r.service_handlers['robodojo_execute'](**args,response=dict(response(r.request,mode),**updates))


@pytest.mark.parametrize('mode',['eef','student','edit'])
def test_fine_projection_requires_matching_point_and_visual_confirmation(tmp_path,monkeypatch,mode):
    r = live(tmp_path,monkeypatch)
    focus = dict(camera='cam_left_wrist',arm='left',contact_body='gripper',moving_feature='tip_center',target='grasp site',
                 target_box=[0,0,1,1],axis_from_pixel=[1,3])
    bad = submit(r,mode,fine_operation=True,alignment=focus)
    assert r.tick == 0 and not r.history and not bad['alignment']['inside_target']
    assert r.sim.calls.count('record_codex_decision') == 0
    default = content_items(bad,images=True)
    assert sum(a['type']=='inputImage' for a in default)==sum(
        'wrist' not in img['camera'] for img in bad['projection_images'])
    attachments = content_items(dict(bad,requested_wrist_rgb=focus['camera']), images=True)
    assert sum(a['type']=='inputImage' for a in attachments)==sum(
        img['camera'] in ('cam_high',focus['camera']) for img in bad['projection_images'])
    assert any('raw | overlay' in a.get('text','') for a in attachments)
    review = r.service_handlers['wall_review_projection']
    with pytest.raises(InputError,match='target'):
        review(bad['projection_id'],'execute','cam_left_wrist','The path misses.')
    assert r.tick == 0
    good = submit(r,mode,fine_operation=True,alignment=dict(focus,target_box=[3,3,4,4]))
    with pytest.raises(InputError,match='Stale'):
        review(bad['projection_id'],'execute','cam_left_wrist','Old pose.')
    with pytest.raises(InputError,match='named target'):
        review(good['projection_id'],'execute','cam_high','Incorrect view.')
    n_checks = r.sim.calls.count('check_eef_waypoints')
    assert good['alignment']['inside_target'] and r.tick == 0
    done = review(good['projection_id'],'execute','cam_left_wrist','Contact feature aligned in the current view.')
    assert r.tick == 2 and done['rollout_finished']
    assert r.sim.calls.count('check_eef_waypoints') == n_checks
    assert len(r.history) == 1 and r.sim.calls.count('record_codex_decision') == 1
    assert r.history[0]['response']['projection_review']['projection_id'] == good['projection_id']
    with pytest.raises(InputError,match='Stale'):
        review(good['projection_id'],'execute','cam_left_wrist','Already consumed.')


def test_routine_eef_revise_and_stale_goal(tmp_path,monkeypatch):
    r = live(tmp_path,monkeypatch)
    p = submit(r,'eef')
    assert r.review_projection(p['projection_id'],'revise','cam_high','Change the approach.')['physical_steps']==0
    p = submit(r,'eef')
    r.request['request_id'] = 'different-at-the-same-step'
    with pytest.raises(InputError,match='Stale'):
        r.review_projection(p['projection_id'],'execute','cam_high','Old target.')
    assert r.tick == 0 and not r.history


def test_first_coarse_wall_prefix_needs_one_action_call(tmp_path, monkeypatch):
    r = live(tmp_path, monkeypatch)
    monkeypatch.setattr('priora.robodojo.wall_oss.projection_review.render',
                        lambda *a, **kw: pytest.fail('coarse approval requested an alignment projection'))
    packet = submit(r, 'student', fine_operation=False)
    assert r.tick == 2 and packet['rollout_finished'] and len(r.history) == 1


def test_reject_and_replace_returns_fresh_preview_without_motion(tmp_path, monkeypatch):
    r = live(tmp_path, monkeypatch)
    old = submit(r, 'eef')
    args = {k:v for k,v in r.next_call().items() if k not in ('tool','response')}
    change = dict(projection_id=old['projection_id'], camera='cam_high', evidence='Change the approach.')
    with pytest.raises(InputError, match='new projection'):
        r.submit_action(revise_projection=change, response=response(r.request,'student'), **args)
    assert r.pending_projection['packet']['projection_id'] == old['projection_id']
    new = r.submit_action(revise_projection=change, response=response(r.request,'eef'), **args)
    assert r.tick == 0 and len(r.history) == 0 and new['physical_steps'] == 0
    assert new['projection_id'] != old['projection_id']
    with pytest.raises(InputError, match='Stale'):
        r.submit_action(revise_projection=change, response=response(r.request,'eef'), **args)
    assert r.pending_projection['packet']['projection_id'] == new['projection_id']
    completed = r.review_projection(new['projection_id'],'execute','cam_high','Revised path is clear.')
    assert completed['rollout_finished'] and len(r.history) == 1


def test_held_point_and_guides_use_camera_depth_and_wrist_rotation():
    obs = dict(cam_high=np.zeros((20,20,3),np.uint8),cam_high_intrinsics_K=np.eye(3),
               cam_high_T_environment_camera=np.eye(4),cam_high_depth_m=np.ones((20,20)),
               eef_positions=np.zeros((2,3)),eef_quaternions_wxyz=np.tile([1.,0.,0.,0.],(2,1)))
    path = [dict(left=dict(position=[.2,0,0],quaternion_wxyz=[0.,0.,0.,1.]))]
    focus = dict(camera='cam_high',arm='left',contact_body='held_object',moving_feature='held_point',moving_pixel=[1,0],
                 target_box=[1,1,2,2],target='slot')
    track,_ = feature_track(focus,obs,path,None)
    np.testing.assert_allclose(track,[[-.8,0,1.]])
    obs['cam_high_depth_m'][0,1] = np.nan
    with pytest.raises(InputError,match='depth'):
        feature_track(focus,obs,path,None)
    canvas = Image.new('RGB',(80,60))
    stats = alignment_guides(ImageDraw.Draw(canvas),np.array([[10.,30.],[16.,30.],[16.,30.]]),
                             3,[28,28,32,32],[4,30],canvas.size)
    assert stats == dict(approach_angle_deg_2d=0.,offset_to_center_px=[14.,0.])


@pytest.mark.parametrize('mode',['student','edit','eef'])
def test_object_alignment_cannot_pass_on_the_finger_center(tmp_path,monkeypatch,mode):
    r = live(tmp_path,monkeypatch)
    focus = dict(camera='cam_high',arm='left',moving_feature='tip_center',
                 target='peg tip',target_box=[3,3,4,4])
    with pytest.raises(InputError,match='contact_body'):
        submit(r,mode,fine_operation=True,alignment=focus)
    with pytest.raises(InputError,match='actual held feature'):
        submit(r,mode,fine_operation=True,alignment=dict(focus,contact_body='held_object'))
    assert r.tick == 0 and not r.history and r.pending_projection is None


@pytest.mark.parametrize('feature',['held_point','opening_center'])
def test_feature_uses_plane_samples_across_views_and_ignores_background(feature):
    # The hole looks through to a different surface. The wrist sees the hole,
    # but only the main camera supplies valid depth on the held material.
    k = np.array([[100.,0.,10.],[0.,100.,10.],[0.,0.,1.]])
    obs = dict(eef_positions=np.zeros((2,3)),eef_quaternions_wxyz=np.tile([1.,0.,0.,0.],(2,1)))
    for cam in ('cam_high','cam_left_wrist'):
        obs[cam] = np.zeros((21,21,3),np.uint8)
        obs[cam+'_intrinsics_K'] = k
        obs[cam+'_T_environment_camera'] = np.eye(4)
    obs['cam_left_wrist_T_environment_camera'][0,3] = .04
    obs['cam_left_wrist_depth_m'] = np.full((21,21),.08)
    obs['cam_left_wrist_depth_m'][10,8] = 3.
    x = np.indices((21,21))[1]
    obs['cam_high_depth_m'] = 1 / (1 - .3*(x-10)/100)
    samples = [[8,5],[16,5],[16,15],[8,15]]
    focus = dict(camera='cam_high',arm='left',contact_body='held_object',target='post tip',
                 target_box=[5,5,15,15], moving_feature=feature,feature_camera='cam_left_wrist',
                 surface_camera='cam_high',moving_pixel=[8,10],surface_pixels=samples)
    path = [dict(left=dict(position=[.1,0.,0.],quaternion_wxyz=[0.,0.,0.,1.]))]
    z = (1+.3*.04)/(1+.3*.02)
    expected = [.1-(.04-.02*z),0.,z]
    track,step = feature_track(focus,obs,path,None)
    np.testing.assert_allclose(track[0],expected,atol=1e-9)
    assert step == 1
    for update,reason in [
        (dict(moving_pixel=[0,0]),'surround'),
        (dict(surface_pixels=[[5,5],[10,10],[15,15]]),'span'),
        (dict(surface_camera='cam_left_wrist'),'depth'),
    ]:
        with pytest.raises(InputError,match=reason):
            feature_track(dict(focus,**update),obs,path,None)
    obs['cam_high_depth_m'][5,8] += .8
    with pytest.raises(InputError,match='flat'):
        feature_track(focus,obs,path,None)


def test_measured_reticle_is_independent_of_future_controls(tmp_path, monkeypatch):
    from priora.robodojo.realtime_monitor import projection
    from priora.robodojo.wall_oss import projection_review

    # Different finger depths make averaging their image pixels measurably wrong.
    def fingers(pose, geometry):
        x = pose['position'][0]
        return dict(link7=[x-.2, 0., 1.], link8=[x+.2, 0., 2.])

    monkeypatch.setattr(projection, 'predict_fingertips', fingers)
    monkeypatch.setattr(projection_review, 'predict_fingertips', fingers)
    obs = dict(eef_positions=np.zeros((2,3)), eef_quaternions_wxyz=np.tile([1.,0.,0.,0.],(2,1)),
               states=np.zeros(14))
    for cam in projection.CAMERAS:
        obs[cam] = np.zeros((100,160,3), np.uint8)
        obs[cam+'_intrinsics_K'] = np.array([[100,0,50],[0,100,50],[0,0,1]])
        obs[cam+'_T_environment_camera'] = np.eye(4)
    pose = dict(position=[0.,0.,0.], quaternion_wxyz=[1.,0.,0.,0.], gripper_opening=0.)
    path = [dict(left=dict(pose,position=[x,0.,0.]), right=pose) for x in (.3, .9)]
    geometry = dict(left={},right={})
    measured = {'left': {'tip_center_m':[.12,0.,1.5]}}
    yellow = [255,242,74]
    for prefix in (path[:1],path):
        candidate = projection.project_candidate_views(obs,prefix,geometry,current_eef=measured)
        assert candidate['views']['cam_high']['measured_midpoint_pixels'] == {'left':[58.,50.]}
        marked = projection.annotated_views(obs,candidate)
        assert all((marked[cam][50,66] == yellow).all() for cam in projection.CAMERAS)
    missing = projection.project_candidate_views(obs,path,geometry)
    assert not np.all(projection.annotated_views(obs,missing)['cam_high'] == yellow,axis=2).any()

    obs['cam_right_wrist_T_environment_camera'][2,3] = 3.
    for step in (1,2):
        focus = dict(arm='left',camera='cam_high',contact_body='gripper',moving_feature='tip_center',target='grasp site',
                     target_box=[69,48,71,52],contact_step=step)
        directory = tmp_path/f'review{step}'
        _,_,check = projection_review.render(obs,geometry,path,focus,directory,current_eef=measured)
        assert check['inside_target'] == (step==1)
        assert check['projected_pixel'] == [70. if step==1 else 110.,50.]
        for cam in ('cam_high','cam_left_wrist'):
            rgb = np.array(Image.open(directory/f'{cam}_trajectory.png'))
            assert (rgb[50,66] == yellow).all()
            assert not (rgb[50,118] == yellow).all()
        assert not (directory/'cam_right_wrist_trajectory.png').exists()


def test_close_observer_has_no_fixed_standoff():
    optical=np.eye(4)
    optical[:3,:3]=[[1,0,0],[0,0,1],[0,-1,0]]
    for d in [.08,.17,.35,.50]:
        assert in_view_distance(d,close_inspection=True)
        evidence = check_wrist_pose(dict(acquired=True,reason='visible'),optical,np.array([0,d,0]),close_inspection=True)
        assert evidence['acquired'] and evidence['distance_in_range']
    assert not in_view_distance(.17) and not in_view_distance(.50)
    assert not in_view_distance(0,close_inspection=True)


def test_requested_native_wrist_arrives_with_fresh_action_outcome(tmp_path, monkeypatch):
    from priora.robodojo.skill.run import content_items
    r = live(tmp_path,monkeypatch)
    args = {k:v for k,v in r.next_call().items() if k not in ('tool','response')}
    decision = dict(response(r.request,'student'), steps=1)
    with pytest.raises(InputError, match='wrist'):
        r.submit_action(next_wrist_rgb='invalid', response=decision, **args)
    assert r.tick == 0
    p = r.submit_action(next_wrist_rgb='cam_left_wrist', response=decision, **args)
    assert p['requested_wrist_rgb'] == 'cam_left_wrist' and p['step_id'] == 1
    # Exercise the real attachment boundary under a forced small preview size.
    from PIL import Image
    items=[]
    for side in ('left','right'):
        path=tmp_path/f'{side}.png'
        Image.new('RGB',(200,100)).save(path)
        items.append(dict(camera=f'cam_{side}_wrist',path=str(path)))
    selected = content_items(dict(images=items,step_id=1,requested_wrist_rgb=p['requested_wrist_rgb']),images=True,max_image_edge=128)
    assert sum(x['type']=='inputImage' for x in selected)==1
    import base64, io
    data=next(x['imageUrl'].split(',',1)[1] for x in selected if x['type']=='inputImage')
    assert Image.open(io.BytesIO(base64.b64decode(data))).size==(200,100)
    assert all(x['type']!='inputImage' for x in content_items(dict(images=items),images=True))
