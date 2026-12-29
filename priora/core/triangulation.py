"""Passive geometry on explicitly matched pixels in one RGB observation."""

import cv2
import numpy as np

from priora.core.geometry import triangulate

from . import vision
from .actions import clean, index


def alignment(p, samples):
    """No depth inference, controller access, new frames, or cross-frame state."""
    groups = {"a": {}, "b": {}}
    result = {"source": "passive_triangulation"}
    offsets = {}
    snapshots = set()
    for sample in samples:
        if not ("a" in sample or "b" in sample):
            continue
        view = sample["view"]
        if not isinstance(view, str) or view not in vision.views(p):
            raise ValueError("Expected a current RGB view")
        im = p["images"][view]
        # Adapters may tag each image and its calibration with a camera-specific
        # snapshot_id. Legacy RoboColiseum packets share one snapshot_id instead.
        field = "observation_id" if "observation_id" in im else "snapshot_id"
        capture = im.get(field)
        if (
            not isinstance(capture, (str, int))
            or isinstance(capture, bool)
            or capture == ""
        ):
            return dict(result, status="unsynchronized")
        snapshots.add((field, capture))
        for key, matches in groups.items():
            if key not in sample:
                continue
            uv = sample[key]
            if not isinstance(uv, list) or len(uv) != 2:
                raise ValueError("Expected [u,v] at original resolution")
            index(uv[0], 0, im["width"] - 1)
            index(uv[1], 0, im["height"] - 1)
            matches[view] = np.asarray(uv)
        if "a" in sample and "b" in sample:
            offsets[view] = (groups["b"][view] - groups["a"][view]).tolist()
    if offsets:
        result["b_minus_a_px"] = offsets
    if len(snapshots) != 1:
        return dict(result, status="unsynchronized")
    for key, matches in groups.items():
        if not matches:
            continue
        try:
            cameras = {name: vision.camera(p, name) for name in matches}
            result[key] = triangulate(matches, cameras)
        except (ValueError, TypeError, KeyError, cv2.error, np.linalg.LinAlgError):
            result[key] = {"status": "unavailable_geometry"}
    if all("xyz_m" in result.get(key, {}) for key in groups):
        result["b_minus_a_mm"] = 1000 * (result["b"]["xyz_m"] - result["a"]["xyz_m"])
    return clean(result)
