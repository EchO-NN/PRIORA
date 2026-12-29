import copy
import json
import numpy as np
from scipy.spatial.transform import Rotation

from priora.robodojo.skill.run import content_items
from priora.robodojo.wall_oss.client import WallCodexPolicy, WallTools
from .test_wall import Student, WallSim
from ..test_support import invoke, response


def wire(packet):
    return json.loads(content_items(WallCodexPolicy.review_packet(packet), images=False)[0]['text'])


def test_each_review_point_reconstructs_from_the_same_measured_anchor():
    def pose(x, angles, sign):
        xyz = [x, .1, -.52]
        rotation = Rotation.from_euler('xyz', angles, degrees=True)
        q = (rotation.as_quat()[[3, 0, 1, 2]] * sign).tolist()
        return dict(position=xyz, quaternion_wxyz=q, gripper_opening=.4, gripper_closed=True,
                    fingertips_m={'link7': [x, .14, -.52], 'link8': [x, .06, -.52]})

    def arms(i):
        return {name: pose(.3+i*.0004*sign, [10+i*sign*.13, 20, 179+i*sign], (-1)**i)
                for name, sign in [('left', 1), ('right', -1)]}

    packet = dict(current_eef=arms(0), student_eef_trajectory=[dict(index=i, **arms(i+1)) for i in range(32)])
    packet['current_eef']['right']['fingertips_m'] = None
    original = copy.deepcopy(packet)
    shown = wire(packet)
    assert shown['student_eef_reference'] == 'measured_chunk_start'
    for arm in ('left','right'):
        anchor = shown['current_eef'][arm]
        p = np.array(anchor['wrist_position_m'])
        rot = Rotation.from_euler('xyz', anchor['rpy_deg'], degrees=True)
        for row, raw in zip(shown['student_eef_trajectory'], packet['student_eef_trajectory'], strict=True):
            step, target = row[arm], raw[arm]
            assert 'position' not in step and 'rpy_deg' not in step and 'fingertips_m' not in step
            assert step['gripper_opening'] == .4 and step['gripper_closed']
            position = p + step['delta_position_m']
            np.testing.assert_allclose(position, [round(x, 3) for x in target['position']], atol=1e-12)
            reconstructed = Rotation.from_euler('xyz', step['delta_rpy_deg'], degrees=True) * rot
            expected = Rotation.from_quat(np.roll(target['quaternion_wxyz'], -1))
            assert np.degrees((reconstructed * expected.inv()).magnitude()) < .025
            if arm == 'left':
                tip = np.array(anchor['fingertips_m']['link7']) + step['fingertip_delta_m']['link7']
                np.testing.assert_allclose(tip, [round(v, 3) for v in target['fingertips_m']['link7']], atol=1e-12)
    assert shown['student_eef_trajectory'][0]['right']['fingertip_delta_m'] is None
    assert all(row['right']['fingertip_delta_m'] is None for row in shown['student_eef_trajectory'])
    # A closed path returns to zero net translation and rotation, even after a large prior move.
    returned = dict(packet, student_eef_trajectory=[*packet['student_eef_trajectory'], dict(index=32, **arms(0))])
    last = wire(returned)['student_eef_trajectory'][-1]
    for arm in ('left','right'):
        assert last[arm]['delta_position_m'] == [0, 0, 0]
        np.testing.assert_allclose(last[arm]['delta_rpy_deg'], 0, atol=1.e-12)
    assert packet == original


def test_original_controller_reanchors_replaced_and_next_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv('ROLLOUT_MAIN_CAMERA_INPUT','rgb')
    monkeypatch.setenv('WALL_MIN_FREE_BYTES','0')
    robot = WallTools(tmp_path, 'arrange_largest_number', Student(), rpc_factory=WallSim)
    start = invoke(robot)
    first = invoke(robot)
    view = wire(first)
    assert len(view['student_eef_trajectory']) == 32
    assert wire(start)['current_eef'] == view['current_eef']
    decision = response(robot.request)
    decision['steps'] = 1
    args = {k:v for k,v in robot.next_call().items() if k not in ('tool','response')}
    second = robot.execute_and_propose(**args, response=decision)
    replacement = robot.set_subtask('Move the left digit into position.')
    for packet in [second, replacement]:
        assert first['request_id'] != packet['request_id']
        for arm in ('left','right'):
            measured = packet['current_eef'][arm]['position']
            target = packet['student_eef_trajectory'][0][arm]['position']
            expected = [round(round(b,3)-round(a,3),3) for a,b in zip(measured,target)]
            assert wire(packet)['student_eef_trajectory'][0][arm]['delta_position_m'] == expected
            assert 'position' in robot.request['student_eef_trajectory'][0][arm]
