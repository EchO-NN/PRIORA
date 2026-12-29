"""RGB views in one reference frame. An adapter supplies calibration and capture IDs."""

import base64
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from priora.core.geometry import project_xyz, triangulate


@dataclass(frozen=True)
class View:
    rgb: np.ndarray
    capture_id: str
    K: np.ndarray | None = None
    optical_to_reference: np.ndarray | None = None
    distortion: np.ndarray | None = None

    def calibration(self):
        K = np.asarray(self.K, dtype=float)
        T = np.asarray(self.optical_to_reference, dtype=float)
        d = (
            np.zeros(5)
            if self.distortion is None
            else np.asarray(self.distortion, dtype=float).ravel()
        )
        if (
            K.shape != (3, 3)
            or T.shape != (4, 4)
            or d.size not in (4, 5, 8, 12, 14)
            or not all(np.isfinite(x).all() for x in (K, T, d))
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=0.003)
            or np.linalg.det(T[:3, :3]) <= 0
        ):
            raise ValueError("Missing or invalid camera calibration")
        return K, T, d


def image_item(rgb):
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a nonempty RGB8 image")
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Image encoding failed")
    uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return {"type": "inputImage", "imageUrl": uri}


def locate(views, matches):
    """Match one or two physical features without mixing captures."""
    if not isinstance(matches, list) or len(matches) < 2:
        raise ValueError("Match the same point in at least two views")
    ids, cameras = set(), {}
    points = {"a": {}, "b": {}}
    for match in matches:
        name = match["view"]
        if set(match) - {"view", "a", "b"} or not set(match).intersection(points):
            raise ValueError("Expected a, b or both for each view")
        view = views[name]
        if (
            name in cameras
            or not isinstance(view.capture_id, str)
            or not view.capture_id.strip()
        ):
            raise ValueError(
                "Distinct synchronized cameras with explicit capture IDs required"
            )
        ids.add(view.capture_id)
        cameras[name] = view.calibration()
        for key, coords in points.items():
            if key not in match:
                continue
            uv = match[key]
            if (
                not isinstance(uv, list)
                or len(uv) != 2
                or not all(
                    type(x) is int and 0 <= x < limit
                    for x, limit in zip(uv, view.rgb.shape[1::-1])
                )
            ):
                raise ValueError("Use integer pixels on the original image")
            coords[name] = np.asarray(uv)
    if len(ids) != 1:
        raise ValueError("Unsynchronized views")
    result = {
        key: triangulate(coords, cameras) for key, coords in points.items() if coords
    }
    if all("xyz_m" in result.get(k, {}) for k in points):
        result["b_minus_a_mm"] = (
            1000 * (result["b"]["xyz_m"] - result["a"]["xyz_m"])
        ).tolist()
    for key in points:
        if "xyz_m" in result.get(key, {}):
            result[key]["xyz_m"] = result[key]["xyz_m"].tolist()
    return result


def overlay(view, tracks):
    """Draw the adapter's predicted tracks, clipping at image boundaries."""
    image = view.rgb.copy()
    for i, (name, xyz) in enumerate(tracks.items()):
        path = np.asarray(xyz, dtype=float)
        if (
            path.ndim != 2
            or path.shape[1] != 3
            or len(path) < 2
            or not np.isfinite(path).all()
        ):
            raise ValueError("Expected finite Nx3 paths including the measured start")
        uv = project_xyz(path, *view.calibration())
        color = [(255, 140, 0), (0, 215, 255), (250, 80, 205)][i % 3]
        for a, b in pairwise(uv):
            if np.isfinite([a, b]).all():
                p, q = np.clip(np.rint([a, b]), -1e7, 1e7).astype(np.int32)
                cv2.line(image, tuple(p), tuple(q), color, 2, cv2.LINE_AA)
        u, v = uv[-1]
        if 0 <= u < image.shape[1] and 0 <= v < image.shape[0]:
            tip = (int(u), int(v))
            cv2.drawMarker(image, tip, color, cv2.MARKER_CROSS, 12, 2)
            cv2.putText(
                image, name, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
            )
    return image_item(image)
