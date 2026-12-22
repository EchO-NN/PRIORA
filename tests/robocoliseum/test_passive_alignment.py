"""Test passive geometry without simulator, account or depth model."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from priora.robocoliseum.controller import decide


def image(x, y):
    pose = np.eye(4)
    pose[:2, 3] = (x, y)
    return {
        "width": 640,
        "height": 480,
        "encoding": "JPEG",
        "image_data": b"unused",
        "snapshot_id": "now",
        "calibration": {
            "width": 640,
            "height": 480,
            "snapshot_id": "now",
            "units": "m",
            "available": True,
            "frame": "base_link",
            "model": "pinhole",
            "fx": 500,
            "fy": 500,
            "cx": 320,
            "cy": 240,
            "optical_to_frame": pose.tolist(),
        },
    }


@pytest.fixture
def frame():
    return {
        "images": {
            "head": image(0, 0),
            "hand_left": image(0.1, 0),
            "hand_right": image(0, 0.08),
        }
    }


def pixels():
    # Known base_link positions in mm: (0,0,250), (3,-2,250)
    return [
        {"view": "head", "a": [320, 240], "b": [326, 236]},
        {"view": "hand_left", "a": [120, 240], "b": [126, 236]},
        {"view": "hand_right", "a": [320, 80], "b": [326, 76]},
    ]


def query(frame, samples, estimator=None, obs=1):
    # This stub deliberately has no arm, controller, or camera movement methods.
    m = SimpleNamespace(h=1, native=False, route={"robot": "test"})
    motion, output = decide(
        m,
        frame,
        1,
        "spatial_query",
        {"observation": obs, "samples": samples},
        estimator,
    )
    assert motion is None
    assert len(output) == 1 and output[0]["type"] == "inputText"
    return json.loads(output[0]["text"])


@pytest.mark.parametrize("count", [2, 3])
def test_passive_geometry_only(frame, count):
    (result,) = query(frame, pixels()[:count])
    assert result["a"]["status"] == result["b"]["status"] == "ok"
    np.testing.assert_allclose(result["b_minus_a_mm"], [3, -2, 0])
    assert result["a"]["xyz_m"] == [0, 0, 0.25]


def test_distinct_pairs(frame):
    samples = pixels()
    del samples[1]["a"], samples[2]["b"]
    (result,) = query(frame, samples)
    assert result["b_minus_a_px"] == {"head": [6, -4]}
    np.testing.assert_allclose(result["b_minus_a_mm"], [3, -2, 0])


def test_no_history_or_inferred_match(frame):
    frame["history"] = {"images": [frame["images"]]}
    samples = pixels()[:2]
    del samples[1]["b"]
    (result,) = query(frame, samples)
    assert result["a"]["status"] == "ok"
    assert result["b"] == {"status": "single_view"}
    assert result["b_minus_a_px"] == {"head": [6, -4]}
    assert "b_minus_a_mm" not in result


def test_no_cross_snapshot_geometry(frame):
    img = frame["images"]["hand_left"]
    img["calibration"]["snapshot_id"] = img["snapshot_id"] = "old"
    (result,) = query(frame, pixels())
    assert result["status"] == "unsynchronized"
    assert "b_minus_a_mm" not in result
    with pytest.raises(ValueError, match="Stale observation"):
        query(frame, pixels(), obs=2)


@pytest.mark.parametrize(
    ("pixel", "expected"),
    [
        ([320, 240], "insufficient_parallax"),
        ([120, 290], "inconsistent_views"),
        ([420, 240], "invalid_intersection"),
        ([246, 240], "pixel_sensitive"),
    ],
)
def test_bad_geometry_never_releases_3d_offset(frame, pixel, expected):
    samples = pixels()[:2]
    samples[1]["a"] = pixel
    (result,) = query(frame, samples)
    assert result["a"]["status"] == expected
    assert "xyz_m" not in result["a"] and "b_minus_a_mm" not in result


def test_same_camera_twice_is_not_stereo(frame):
    with pytest.raises(ValueError, match="one entry"):
        query(frame, pixels()[:1] * 2)


def test_combined_query_only_estimates_explicit_depth(frame):
    class Depth:
        def __init__(self):
            self.views = []

        def get(self, robot, p, v):
            self.views.append(v)
            return np.ones((480, 640)), {"source": "estimate", "calibrated": True}

    est = Depth()
    samples = pixels()[:2]
    samples[0]["pixels"] = [[320, 240]]
    result, depth = query(frame, samples, est)
    assert result["source"] == "passive_triangulation"
    assert depth["xyz_m"] == [[0, 0, 1]]
    assert est.views == ["head"]


def test_missing_calibration_and_pixel_bounds(frame):
    samples = pixels()[:2]
    frame["images"]["hand_left"].pop("calibration")
    (result,) = query(frame, samples)
    assert result["a"] == {"status": "unavailable_geometry"}
    assert "b_minus_a_mm" not in result
    samples[0]["a"] = [640, 150]
    with pytest.raises(ValueError, match="integer"):
        query(frame, samples)


def test_ordinary_pixels_never_assumed_to_be_matches(frame):
    class Depth:
        def get(self, robot, p, v):
            return np.ones((480, 640)), {"source": "estimate", "calibrated": True}

    samples = [{"view": s["view"], "pixels": [s["a"], s["b"]]} for s in pixels()]
    output = query(frame, samples, Depth())
    assert len(output) == 3
    assert all(r["source"] == "estimate" and len(r["xyz_m"]) == 2 for r in output)
