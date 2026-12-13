"""RGB-only live input, on-demand same-episode grounding and model warnings."""
from types import SimpleNamespace

import numpy as np
import pytest

from . import grounding as ft
from .camera_geometry import from_observation
from .camera_intrinsics import from_observation as intrinsics
from .io import InputError
from .rgbd import configure_depth, main_camera_input
from .robodojo_server.session import RoboDojoSession
from .test_camera_geometry import calibration
from .test_rigid_spatial import Episode


def native():
    state = {}
    for arm in ('left', 'right'):
        state[arm+'_arm_joint_state'] = np.zeros(6)
        state[arm+'_ee_joint_state'] = [.4]
        state[arm+'_ee_pose'] = [0., .2, .3, 1., 0., 0., 0.]
    k = np.array([[350, 0, 320], [0, 350, 240], [0, 0, 1.]])
    return dict(instruction='Arrange the digits.', extra_info={
        'detailed_instruction': 'Official resolved description\n## Scoring\n- 100: success'},
        state=state, vision={c: dict(color=np.zeros((480, 640, 3), np.uint8),
                                   intrinsic_matrix=k, depth=object(), approximate_depth=object())
                            for c in ft.CAMERAS})


def session(tmp_path):
    raw = native()
    s = RoboDojoSession.__new__(RoboDojoSession)
    s.env = SimpleNamespace(get_obs=lambda:raw)
    s.metadata = dict(provides_camera_geometry=True, max_episode_steps=400)
    s.poisoned, s.main_camera_input = False, 'rgb'
    s.step_id, s.episode_id = 30, 'episode-one'
    s.camera_calibration = calibration(tmp_path)
    s.episode_dir = tmp_path/'sim'/s.episode_id
    (s.episode_dir/'observations').mkdir(parents=True)
    return s


def test_live_fields_only(tmp_path, monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT', 'rgbd_all')
    assert main_camera_input() == 'rgb'
    vision = SimpleNamespace(depth=True, approximate_depth=True)
    configure_depth(SimpleNamespace(eval_cfg=SimpleNamespace(observation=SimpleNamespace(vision=vision))))
    assert not vision.depth and not vision.approximate_depth and vision.intrinsic_matrix
    s = session(tmp_path)
    obs = s._observe()
    raw = s.env.get_obs()
    assert obs['instruction'] == raw['instruction']
    assert obs['detailed_instruction'] == raw['extra_info']['detailed_instruction']
    for bad in ('', None, raw['extra_info']['detailed_instruction']):
        raw['instruction'] = bad
        with pytest.raises((ValueError, RuntimeError), match='short instruction'):
            s._observe()
    raw['instruction'] = obs['instruction']
    assert set(ft.inputs(obs)) == set(ft.KEYS)
    assert not any('depth' in k or 'grasp_feedback' in k for k in obs)
    del raw['extra_info']['detailed_instruction']
    with pytest.raises((ValueError, RuntimeError), match='detailed_instruction'):
        s._observe()


def test_lazy_current_historical_and_local_patch(tmp_path, monkeypatch):
    s = session(tmp_path)
    earlier = s._observe()
    np.savez(s.episode_dir/'observations/000013.npz', **earlier)
    s.env.get_obs()['vision']['cam_high']['color'].fill(1)
    obs = s._observe()
    e = Episode(tmp_path)
    e.observation(step=s.step_id, opening=.4)
    r = e.rollout
    r.obs, r.output = obs, tmp_path
    r.meta = dict(camera_calibration=s.camera_calibration, pixel_depth=ft.MODEL)
    r._rpc = lambda op, **params: s.dispatch(op, dict(episode_id=r.episode, step_id=r.tick, **params))
    poses = {a:dict(position=obs['eef_positions'][i].tolist(), quaternion_wxyz=[1.,0.,0.,0.],
                   gripper_opening_command=.4) for i,a in enumerate(('left','right'))}
    e.packet.update(pixel_depth=ft.MODEL, current_eef=poses, camera_intrinsics=intrinsics(obs),
                    camera_geometry=from_observation(obs,s.camera_calibration,r.episode,r.tick,required=True))
    e.save()
    np.savez(e.arrays, **obs)
    calls = []

    def fake(frame):
        frame = ft.inputs(frame)
        marker = int(frame['cam_high'][0,0,0])
        calls.append(marker)
        return {cam: np.full((480,640), (marker+1)*.5, np.float32) for cam in ft.CAMERAS}

    monkeypatch.setattr(ft, 'predict', fake)
    kw = dict(observation_path=str(r.observation_path))
    e.spatial.summary(e.packet)
    e.query()
    previous = e.spatial.query(r, **kw, camera='cam_left_wrist', arm='left', step_id=13)
    assert previous['kind'] == 'recorded_rgb_frame'
    with pytest.raises(InputError):
        e.query(pixel=[-1, 300])
    with pytest.raises(InputError):
        e.query(pixel=[50,50], step_id=31)
    assert not calls
    for camera in ft.CAMERAS:
        point = e.query(camera=camera, pixel=[32,47])
        assert point['optical_depth_m'] == 1 and point['geometry_source']['model'] == ft.MODEL
        assert 'inaccurate' in point['warning']
        assert e.query(camera=camera, pixel=[40,33], step_id=13)['optical_depth_m'] == .5
    saved = e.spatial.remember(r, **kw, camera='cam_high', label='patch', pixel=[34, 34], radius=4)
    assert e.spatial.recall(r, **kw, memory_id=saved['memory_id'])['depth_source'] == ft.MODEL
    with np.load(saved['archive_path']) as patch:
        assert 'estimated_depth_m' in patch and 'raw_depth_m' not in patch
    assert ft.pixel_observation(r, 'alignment')['cam_high_depth_m'][0,0] == 1
    assert not any('depth' in key for key in r.obs)
    assert calls == [1,0] and not list(tmp_path.rglob('dense*.npz'))
    assert len((tmp_path/'grounding.jsonl').read_text().splitlines()) == 2


def test_cache_has_episode_boundary_and_fail_closed(tmp_path, monkeypatch):
    r = SimpleNamespace(meta={'pixel_depth': ft.MODEL}, output=tmp_path, tick=0, episode='a')
    obs = {c: np.zeros((1,1,3), np.uint8) for c in ft.CAMERAS}
    obs['cam_high_depth_m'] = np.ones((1,1), np.float32)
    monkeypatch.setattr(ft, 'predict', lambda frame: {c: np.full((1,1), .5, np.float32) for c in ft.CAMERAS})
    assert ft.depths(r, 0, obs, 'query')['cam_high_depth_m'][0,0] == .5
    r.episode = 'b'
    monkeypatch.setattr(ft, 'predict', lambda frame: {})
    with pytest.raises(InputError, match='FT7'):
        ft.depths(r, 0, obs, 'query')
