"""Use only camera bytes and calibration from the current CoRobot message."""

import base64
import itertools

import cv2
import numpy as np

from .actions import clean, compose_poses, index


def data_uri(data):
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def views(p):
    return {
        k: v
        for k, v in p["images"].items()
        if v.get("encoding") == "JPEG" and v.get("image_data")
    }


def camera(p, name):
    if name not in views(p):
        raise ValueError("Unknown camera")
    im = p["images"][name]
    c = im.get("calibration") or {}
    if (
        not c.get("available")
        or not im.get("snapshot_id")
        or c.get("snapshot_id") != im["snapshot_id"]
        or c.get("frame") != "base_link"
        or c.get("units") != "m"
        or c.get("model") not in ("opencv_pinhole", "pinhole")
        or any(c.get(k) != im[k] for k in ("width", "height"))
    ):
        raise ValueError("Missing or incompatible camera calibration")
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]], float)
    T = np.asarray(c["optical_to_frame"], float)
    d = np.asarray(c.get("distortion") or [0] * 5, float)
    if (
        T.shape != (4, 4)
        or not np.isfinite(T).all()
        or not np.isfinite(K).all()
        or not np.isfinite(d).all()
        or min(K[0, 0], K[1, 1]) <= 0
    ):
        raise ValueError("Invalid calibration")
    return K, T, d


def supported(p, func):
    names = []
    for k in views(p):
        try:
            func(p, k)
        except (ValueError, KeyError, TypeError):
            continue
        names.append(k)
    return names


def query(p, view, pixels, *, values):
    if not isinstance(pixels, list) or not 1 <= len(pixels) <= 64:
        raise ValueError("Use 1-64 pixels")
    K, T, d = camera(p, view)
    mat = np.asarray(values)
    im = p["images"][view]
    if mat.shape != (im["height"], im["width"]) or mat.dtype.kind != "f":
        raise ValueError(
            "Expected estimated optical Z in metres on the current RGB grid"
        )
    result = []
    for x, y in pixels:
        index(x, 0, mat.shape[1] - 1)
        index(y, 0, mat.shape[0] - 1)
        z = float(mat[y, x])
        xy = cv2.undistortPoints(np.array([[[x, y]]], float), K, d).ravel()
        xyz = T[:3, :3] @ np.r_[xy, 1.0] * z + T[:3, 3]
        result.append(
            {
                "uv": [x, y],
                "xyz_m": clean(xyz) if np.isfinite(z) and z > 0 else None,
            }
        )
    return result


def project(p, name, points):
    K, T, d = camera(p, name)
    cam = (np.asarray(points, float) - T[:3, 3]) @ T[:3, :3]
    uv = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), K, d)[0][:, 0]
    uv[cam[:, 2] <= 1e-5] = np.nan
    return uv


def preview(m, p, points, view, base=None, continuous=False):
    # Project commanded EEF origins in the current camera, never infer future contacts.
    if any("waist" in row or "head" in row for row in points):
        raise ValueError("Preview assumes a fixed head and torso")
    packet = (
        m.upper(mode="eef", points=points, continuous=continuous)
        if base is None
        else m.together(mode="eef", points=points, base=base, continuous=continuous)
    )["result"]
    return preview_packet(m, p, packet, view, points=points, base=base)


def preview_packet(m, p, packet, view, *, points=None, base=None):
    """Project an EEF packet, including an optional, uncommitted proposal."""
    camera(p, view)
    img = cv2.imdecode(
        np.frombuffer(p["images"][view]["image_data"], np.uint8), cv2.IMREAD_COLOR
    )
    for side, color in [("left_arm", (235, 210, 45)), ("right_arm", (0, 140, 255))]:
        if (
            points is not None
            and base is None
            and not any(side in row for row in points)
        ):
            continue
        poses = np.asarray(packet[side]["values"])
        if m.h == 20:
            from .wuji import convert

            poses = convert(side, poses, to_palm=True)
        if base is not None:
            progress = (
                m.base_progress(base, len(poses))
                if hasattr(m, "base_progress")
                else None
            )
            poses = compose_poses(poses, base, progress)
        xyz = np.vstack([m.pose[side][:3], poses[:, :3]])
        uv = project(p, view, xyz)
        for a, b in itertools.pairwise(uv):
            if np.isfinite([a, b]).all():
                line = np.round(np.clip([a, b], -1e6, 1e6)).astype(int)
                cv2.line(img, tuple(line[0]), tuple(line[1]), color, 3, cv2.LINE_AA)
        if np.isfinite(uv[-1]).all() and np.abs(uv[-1]).max() < 1e6:
            cv2.drawMarker(
                img, tuple(uv[-1].round().astype(int)), color, cv2.MARKER_CROSS, 15, 2
            )
    return data_uri(cv2.imencode(".jpg", img)[1])
