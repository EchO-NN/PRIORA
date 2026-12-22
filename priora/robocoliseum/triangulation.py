"""Passive geometry on explicitly matched pixels in one RGB observation."""

from itertools import combinations

import cv2
import numpy as np

from . import vision
from .actions import clean, index

# Conservative diagnostics, not a guarantee of either correspondence or accuracy.
MIN_ANGLE_DEG = 5.0
MAX_RAY_GAP_MM = 2.0
MAX_RESIDUAL_PX = 3.0
MAX_PIXEL_SHIFT_MM = 2.0


def _solve(centers, rays):
    # Intersect rays by minimizing squared perpendicular distances in base_link.
    normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    return np.linalg.solve(normal.sum(axis=0), np.einsum("ijk,ik->j", normal, centers))


def _estimate(p, matches):
    if len(matches) < 2:
        return {"status": "single_view"}, None
    origins, directions = [], []
    offsets = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    for view, uv in matches.items():
        K, T, d = vision.camera(p, view)
        xy = cv2.undistortPoints((uv + offsets)[:, None, :], K, d)[:, 0]
        rays = np.column_stack((xy, np.ones(len(xy)))) @ T[:3, :3].T
        origins.append(T[:3, 3])
        directions.append(rays / np.linalg.norm(rays, axis=1, keepdims=True))
    centers = np.array(origins)
    rays = np.array(directions)[:, 0, :]
    if not np.isfinite(directions).all():
        return {"status": "invalid_ray"}, None
    cosine = min(abs(u @ v) for u, v in combinations(rays, 2))
    angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    if angle < MIN_ANGLE_DEG:
        return {"status": "insufficient_parallax", "angle_deg": angle}, None
    point = _solve(centers, rays)
    along = np.sum((point - centers) * rays, axis=1)
    if not np.isfinite(point).all() or np.any(along <= 0):
        return {"status": "invalid_intersection"}, None
    feet = centers + along[:, None] * rays
    gap = max(np.linalg.norm(a - b) for a, b in combinations(feet, 2))
    residuals = [
        np.linalg.norm(vision.project(p, name, [point])[0] - uv)
        for name, uv in matches.items()
    ]
    if not np.isfinite(residuals).all():
        return {"status": "invalid_projection"}, None
    # Worst displacement when a single input pixel changes by one in either axis.
    shift = 0.0
    for i, options in enumerate(directions):
        perturbed = rays.copy()
        for ray in options[1:]:
            perturbed[i] = ray
            dist = np.linalg.norm(_solve(centers, perturbed) - point)
            if not np.isfinite(dist):
                return {"status": "unstable_geometry"}, None
            shift = max(shift, dist)
    quality = {
        "angle_deg": angle,
        "ray_gap_mm": gap * 1000,
        "max_reprojection_px": max(residuals),
        "one_pixel_shift_mm": shift * 1000,
    }
    if gap * 1000 > MAX_RAY_GAP_MM or max(residuals) > MAX_RESIDUAL_PX:
        return dict(status="inconsistent_views", **quality), None
    if shift * 1000 > MAX_PIXEL_SHIFT_MM:
        return dict(status="pixel_sensitive", **quality), None
    return dict(status="ok", xyz_m=point, **quality), point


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
        snapshots.add(im.get("snapshot_id"))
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
    if len(snapshots) != 1 or not all(snapshots):
        return dict(result, status="unsynchronized")
    points = {}
    for key, matches in groups.items():
        if not matches:
            continue
        try:
            result[key], points[key] = _estimate(p, matches)
        except (ValueError, TypeError, KeyError, cv2.error, np.linalg.LinAlgError):
            result[key], points[key] = {"status": "unavailable_geometry"}, None
    if points.get("a") is not None and points.get("b") is not None:
        result["b_minus_a_mm"] = 1000 * (points["b"] - points["a"])
    return clean(result)
