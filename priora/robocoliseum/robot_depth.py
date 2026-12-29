"""Ray depths of robot-only geometry. FK is a function of the observation, never scene state."""

import json
import xml.etree.ElementTree as ET
from functools import lru_cache

import cv2
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from .catalog import REF


@njit(cache=True)
def raster(z, uv, depth, faces):
    height, width = z.shape
    for a, b, c in faces:
        if min(depth[a], depth[b], depth[c]) < 0.025:
            continue
        x0, y0 = uv[a]
        x1, y1 = uv[b]
        x2, y2 = uv[c]
        left = max(0, int(np.ceil(min(x0, x1, x2))))
        right = min(width - 1, int(np.floor(max(x0, x1, x2))))
        top = max(0, int(np.ceil(min(y0, y1, y2))))
        bottom = min(height - 1, int(np.floor(max(y0, y1, y2))))
        if left > right or top > bottom:
            continue
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-10:
            continue
        for v in range(top, bottom + 1):
            for u in range(left, right + 1):
                alpha = ((y1 - y2) * (u - x2) + (x2 - x1) * (v - y2)) / det
                beta = ((y2 - y0) * (u - x2) + (x0 - x2) * (v - y2)) / det
                gamma = 1 - alpha - beta
                if min(alpha, beta, gamma) < -1e-7:
                    continue
                value = 1 / (alpha / depth[a] + beta / depth[b] + gamma / depth[c])
                z[v, u] = min(z[v, u], value)


@lru_cache(maxsize=2)
def kinematics(name):
    root = REF / "geometry"
    cfg = json.loads((root / (name + ".json")).read_text())
    tree = ET.parse(root / cfg["urdf"] / (cfg["urdf"] + ".urdf"))
    return cfg, tree.findall("joint")


@lru_cache(maxsize=2)
def model(name):
    cfg, joints = kinematics(name)
    root = REF / "geometry"
    with np.load(root / (name + ".npz")) as parts:
        meshes = {
            key[2:]: (parts[key], parts["f_" + key[2:]])
            for key in parts.files
            if key.startswith("v_")
            and ("arm" in key or "gripper" in key or "hand_" in key or "finger_" in key)
        }
    return cfg, joints, meshes


def link_transforms(robot, s, *, root="base_link"):
    cfg, joints = kinematics(robot)
    q = {}
    for key in ["head", "arm", "waist", "gripper"]:
        names = cfg[key + "_joints"]
        values = s.get(
            "gripper_states" if key == "gripper" else key + "_joint_states", []
        )
        if key == "gripper":
            scale = {"arx": -0.044 / 3.5, "agilex": -0.04 / 3.5}.get(
                robot, -1.0 if "omnipicker" in robot else 1.0
            )
            values = np.array(values) * scale
        if len(values) == len(names):
            q.update(zip(names, values))

    def vector(elem, key):
        return np.fromstring(
            elem.get(key, "0 0 0") if elem is not None else "0 0 0", sep=" "
        )

    # Recover linked finger joints only when the URDF defines the coupling.
    for _ in range(4):
        for j in joints:
            mimic = j.find("mimic")
            if mimic is None:
                continue
            k = j.get("name")
            other = mimic.get("joint")
            scale = float(mimic.get("multiplier", "1"))
            off = float(mimic.get("offset", "0"))
            if other in q:
                q.setdefault(k, scale * q[other] + off)
            if k in q and scale:
                q.setdefault(other, (q[k] - off) / scale)
    transforms = {root: np.eye(4)}
    # Do not assume a default angle for a missing movable joint.
    for _ in range(len(joints)):
        count = len(transforms)
        for j in joints:
            parent = j.find("parent").get("link")
            child = j.find("child").get("link")
            kind = j.get("type")
            if parent not in transforms or child in transforms:
                continue
            if kind != "fixed" and j.get("name") not in q:
                continue
            T = np.eye(4)
            o = j.find("origin")
            T[:3, :3] = Rotation.from_euler("xyz", vector(o, "rpy")).as_matrix()
            T[:3, 3] = vector(o, "xyz")
            if kind != "fixed":
                ax = vector(j.find("axis"), "xyz") * float(q[j.get("name")])
                if kind == "prismatic":
                    T[:3, 3] += T[:3, :3] @ ax
                else:
                    T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(ax).as_matrix()
            transforms[child] = transforms[parent] @ T
        if len(transforms) == count:
            break
    return transforms


def link_poses(robot, s):
    transforms = link_transforms(robot, s)
    _, _, meshes = model(robot)
    return {k: (T, *meshes[k]) for k, T in transforms.items() if k in meshes}


def render(robot, s, K, T, d, shape, *, links=None):
    z = np.full(shape, np.inf, dtype=np.float32)
    base_to_optical = np.linalg.inv(T)
    h, w = shape
    corners = np.array(
        [[i, j] for i in (0, w / 2, w - 1) for j in (0, h / 2, h - 1)], float
    )
    rays = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, d).reshape(-1, 2)
    extent = (
        np.maximum(abs(rays).max(axis=0), [w / (2 * K[0, 0]), h / (2 * K[1, 1])]) * 1.08
    )
    for link, (t, v, f) in (links or link_poses)(robot, s).items():
        # Don't use the decorative dummy arm of single-arm embodiments.
        if robot in ("arx", "agilex") and ("_l_" in link or "_fl_" in link):
            continue
        A = base_to_optical @ t
        pts = v @ A[:3, :3].T + A[:3, 3]
        # Exclude geometry behind the optics, in particular wrist-camera housing.
        if np.max(pts[:, 2]) < 0.04:
            continue
        norm = np.max(abs(pts[:, :2]) / extent, axis=1) / np.maximum(0.001, pts[:, 2])
        ok = (norm < 1.0) & (pts[:, 2] > 0.025)
        f = f[ok[f].all(axis=1)]
        if not len(f):
            continue
        uv = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, d)[0][:, 0]
        raster(z, uv, pts[:, 2], f)
    return z


def correct(pred, robot_z):
    """Fit a robust multiplicative scale in optical Z on interior robot surfaces."""
    mask = (
        np.isfinite(robot_z)
        & (robot_z > 0.06)
        & (robot_z < 3.0)
        & np.isfinite(pred)
        & (pred > 0.02)
    )
    safe = np.where(mask, robot_z, 10.0).astype("f4")
    kernel = np.ones((5, 5), np.uint8)
    mask &= (cv2.dilate(safe, kernel) - cv2.erode(safe, kernel)) < 0.018
    y, x = np.nonzero(mask)
    # Median per tile, then across tiles. Reduce leverage from a single dense patch.
    ratios = robot_z[mask] / pred[mask]
    valid = (ratios > 0.5) & (ratios < 2.0)
    cell = (y // 16) * (1 + pred.shape[1] // 16) + x // 16
    cell = cell[valid]
    ratios = ratios[valid]
    scale = 1.0
    stats = {"anchors": len(cell), "source": "Depth Pro 2-H", "calibrated": False}
    if len(cell) >= 128:
        idx = np.argsort(cell)
        starts = np.flatnonzero(np.diff(cell[idx])) + 1
        slopes = np.array(
            [
                np.median(group)
                for group in np.split(ratios[idx], starts)
                if len(group) >= 8
            ]
        )
        if len(slopes) >= 4:
            mid = np.median(slopes)
            mad = np.median(np.abs(slopes - mid))
            stats.update(tiles=len(slopes), relative_mad=float(mad / mid))
            good = np.abs(slopes - mid) <= max(3 * mad, 0.035 * mid)
            if mad / mid < 0.15 and good.sum() >= 4:
                scale = float(np.median(slopes[good]))
                stats.update(calibrated=True, source="Depth Pro 2-H + URDF")
    stats["scale"] = scale
    if not stats["calibrated"]:
        return pred, stats
    # A nearby hand is not evidence for the scale of a distant wall.
    # Beyond the fitted anchor band let the absolute offset decay as 1/z.
    keep = np.abs(ratios - scale) <= max(3 * mad, 0.035 * scale)
    if not keep.any():
        return pred, dict(stats, calibrated=False, scale=1.0, source="Depth Pro 2-H")
    radius = float(np.median(pred[mask][valid][keep]))
    stats["anchor_z_m"] = radius
    weight = np.minimum(1.0, radius / np.maximum(pred, 0.001)) ** 2
    return pred * (1 + (scale - 1) * weight), stats
