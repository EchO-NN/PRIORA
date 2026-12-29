import numpy as np
import pytest

from priora.robodojo.wall_oss.occlusion import fuse
from priora.robodojo.wall_oss.ray_visibility import covered_rays


def test_visible_endpoint_requires_continuous_evidence_along_the_main_ray():
    shape = (9, 9)
    rgb = np.full((*shape, 3), 42, np.uint8)
    k = np.diag([10., 10., 1.])
    main = np.eye(4)
    wrist = main.copy()
    wrist[0, 3] = .4
    front = np.ones(shape)
    robot = np.full(shape, np.inf)
    robot[3, 6] = 1.
    side = np.full(shape, 2.)
    views = {'cam_high': (rgb, front, k, main), 'cam_left_wrist': (rgb+60, side, k, wrist)}
    masks = {'cam_high': robot, 'cam_left_wrist': np.full(shape, np.inf)}
    # Main pixel (6,3) crosses wrist columns 2 through 4 after the robot.
    def check(visible, protected_depth=None):
        r = fuse(views, masks, protected_main_depth=protected_depth, verify_main_ray=True)
        assert bool(r['filled'][3, 6]) == visible
        assert bool(r['unverified_ray'][3, 6]) != visible
        if visible:
            assert r['source_bits'][3, 6] and np.isclose(r['depth'][3, 6], 2.)
        else:
            assert r['unknown'][3, 6] and np.isnan(r['depth'][3, 6])
            assert not r['source_bits'][3, 6] and not r['rgb'][3, 6].any()
        np.testing.assert_equal(r['rgb'][~r['removed']], rgb[~r['removed']])
    check(True)
    side[:, 3] = np.nan
    check(False)  # The endpoint is visible in wrist column 4 throughout.
    default = fuse(views, masks, protected_main_depth=np.full(shape, np.inf))
    assert default['filled'][3, 6] and (default['rgb'][3, 6] == rgb[3, 6] + 60).all()
    assert not default['unverified_ray'].any()
    np.testing.assert_array_equal(default['rgb'][~default['removed']], rgb[~default['removed']])
    side[:, 3] = .6
    check(False)  # A valid return in front of that segment cannot clear it.
    side[:, 3] = np.nan
    other = np.full(shape, np.nan)
    other[:, 3] = 2.
    views['cam_right_wrist'] = (rgb+60, other, k, wrist)
    masks['cam_right_wrist'] = np.full(shape, np.inf)
    check(True)   # Different views may certify different segments.
    protected = np.full(shape, np.inf)
    protected[3, 6] = 1.7
    check(False, protected)
    assert not fuse(views, masks, protected_main_depth=protected)['filled'][3, 6]


def test_unknown_one_source_pixel_wide_cannot_be_skipped():
    # This missing cell spans less than one millimetre along the main ray.
    ray = np.array([[0., 0., 1.]])
    start, end = np.array([1.]), np.array([1.1])
    projection = np.array([[2000., 0., 600., -500.], [0., 1., 1., 0.], [0., 0., 1., 0.]])
    depth = np.full((3, 200), 2.)
    def visible():
        return covered_rays(ray, start, end, np.eye(4), [(projection, depth)], [], .1)[0]
    assert visible()
    depth[1, 124] = 0.  # The invalid-depth sentinel used by fuse.
    assert not visible()


def test_only_individual_closed_robot_interiors_can_be_skipped():
    o3d = pytest.importorskip('open3d')
    ray = np.array([[0., 0., 1.]])
    def box(z, extent):
        mesh = o3d.geometry.TriangleMesh.create_box(.4, .4, extent)
        mesh.translate([-.19, -.17, z])
        mesh.compute_triangle_normals()
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        return np.eye(4), scene, np.asarray(mesh.triangle_normals)
    def visible(solids):
        return covered_rays(ray, np.array([1.]), np.array([1.8]), np.eye(4), [], solids, .1)[0]
    assert visible([box(1., .8)])
    assert visible([box(1., .5), box(1.4, .4)])
    assert not visible([box(1., .3), box(1.5, .3)])  # Gap between the two fingers.


@pytest.mark.parametrize('mode', ['fused', 'fused_verified'])
def test_decision_view_paints_only_allowed_operating_arm_pixels(tmp_path, monkeypatch, mode):
    from priora.robodojo.wall_oss.session import WallSession
    from priora.robodojo.wall_oss import propainter
    monkeypatch.setenv('PRIORA_EXTERNAL_MAIN_VIEW', mode)
    obs_dir = tmp_path/'observations'
    obs_dir.mkdir()
    np.savez(obs_dir/'000000.npz', cam_high=0)
    rgb = np.full((3, 3, 3), 7, np.uint8)
    unknown = np.eye(3, dtype=bool)
    rejected = np.zeros((3, 3), bool)
    rejected[1, 1] = True
    cache = tmp_path/'geometry.npz'
    strict = mode == 'fused_verified'
    np.savez(cache, rgb=rgb, unknown=unknown, removed=unknown, filled=~unknown,
             unverified_ray=rejected if strict else np.zeros_like(rejected))
    session = object.__new__(WallSession)
    session.step_id, session.episode_id, session.episode_dir = 1, 'test', tmp_path
    session.obs = {'cam_high': rgb+50}
    session._fused_frame = lambda *args: cache
    monkeypatch.setattr(propainter, 'complete', lambda *args: np.full_like(rgb, 235))
    out = session._current_external_image('left', [0])
    assert out['verify_main_ray'] == strict
    assert out['unverified_ray_pixels'] == int(strict) and out['generated_pixels'] == 3-int(strict)
    assert np.all(out['rgb'][rejected] == (57 if strict else 235))
    assert np.all(out['rgb'][unknown & ~rejected] == 235)
    assert np.all(out['rgb'][~unknown] == 7)
