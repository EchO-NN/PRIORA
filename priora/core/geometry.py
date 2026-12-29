"""Calibrated geometry in one reference frame, independent of the control loop."""

from itertools import combinations

import cv2
import numpy as np


def project_xyz(points, K, T, d):
    """Project reference-frame XYZ with an optical-to-reference transform T."""
    cam = (np.asarray(points, float) - T[:3, 3]) @ T[:3, :3]
    uv = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), K, d)[0][:, 0]
    uv[cam[:, 2] <= 1e-5] = np.nan
    return uv


def _solve(centers, rays):
    # Fit the point of minimum squared distance to the lines. Solve the
    # stacked system directly to avoid squaring its condition number.
    normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    target = np.einsum("ijk,ik->ij", normal, centers)
    point, _, rank, _ = np.linalg.lstsq(
        normal.reshape(-1, 3), target.ravel(), rcond=None
    )
    if rank < 3 or not np.isfinite(point).all():
        return None
    return point


def _sensitivity_mm(point, centers, directions):
    """Worst shift over single-pixel perturbations. None means unbounded/invalid."""
    perturbed = directions[:, 0].copy()
    shift = 0.0
    for i, options in enumerate(directions):
        for ray in options[1:]:
            perturbed[i] = ray
            try:
                trial = _solve(centers, perturbed)
            except np.linalg.LinAlgError:
                return None
            if trial is None or np.any(
                np.sum((trial - centers) * perturbed, axis=1) <= 0
            ):
                return None
            dist = np.linalg.norm(trial - point)
            if not np.isfinite(dist):
                return None
            shift = max(shift, dist)
        perturbed[i] = options[0]
    return shift * 1000


def triangulate(matches, cameras):
    """Estimate one feature from synchronized {view: [u, v]} observations.

    cameras maps each view to (K, optical_to_reference in metres, distortion).
    The caller validates synchronization and calibration. Diagnostics describe
    the fit, not ground-truth accuracy. No task-dependent acceptance thresholds.
    """
    if len(matches) < 2:
        return {"status": "single_view"}
    origins, directions = [], []
    offsets = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    for view, uv in matches.items():
        K, T, d = cameras[view]
        xy = cv2.undistortPoints((uv + offsets)[:, None, :], K, d)[:, 0]
        rays = np.column_stack((xy, np.ones(len(xy)))) @ T[:3, :3].T
        origins.append(T[:3, 3])
        directions.append(rays / np.linalg.norm(rays, axis=1, keepdims=True))
    centers = np.array(origins)
    directions = np.array(directions)
    rays = directions[:, 0]
    if not np.isfinite(directions).all():
        return {"status": "invalid_ray"}
    cosine = min(abs(u @ v) for u, v in combinations(rays, 2))
    angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    point = _solve(centers, rays)
    if point is None or np.all(centers == centers[0]):
        return {"status": "insufficient_parallax", "angle_deg": angle}
    along = np.sum((point - centers) * rays, axis=1)
    if np.any(along <= 0):
        return {"status": "invalid_intersection"}
    feet = centers + along[:, None] * rays
    gap = max(np.linalg.norm(a - b) for a, b in combinations(feet, 2))
    residuals = [
        np.linalg.norm(project_xyz([point], *cameras[name])[0] - uv)
        for name, uv in matches.items()
    ]
    if not np.isfinite(residuals).all():
        return {"status": "invalid_projection"}
    return {
        "status": "ok",
        "xyz_m": point,
        "angle_deg": angle,
        "ray_gap_mm": gap * 1000,
        "max_reprojection_px": max(residuals),
        "one_pixel_shift_mm": _sensitivity_mm(point, centers, directions),
    }
