"""Read-only R1Pro base target overlay, using only this observation's RGB + calibration."""

import json
import math

import cv2
import numpy as np

from priora.robocoliseum import vision

from . import base_motion

# Millimetres, ground projection of the R1Pro base_link visual mesh.
# approxPolyDP(convexHull(vertices[:, :2]), 0.002 m). Excludes arms and payloads.
OUTLINE = (
    np.array(
        [
            [213, 319],
            [198, 332],
            [173, 337],
            [-81, 337],
            [-106, 333],
            [-360, 142],
            [-375, 126],
            [-384, 107],
            [-391, 47],
            [-392, -21],
            [-387, -94],
            [-383, -111],
            [-373, -129],
            [-357, -144],
            [-106, -333],
            [-81, -337],
            [173, -337],
            [193, -334],
            [206, -326],
            [218, -311],
            [224, -294],
            [235, -116],
            [232, 173],
            [223, 295],
        ]
    )
    / 1000.0
)
ARROW = np.array(
    [
        [0.32, 0],
        [0.20, 0.073],
        [0.20, 0.027],
        [0.03, 0.027],
        [0.03, -0.027],
        [0.20, -0.027],
        [0.20, -0.073],
    ]
)
INK, YELLOW, CYAN = (50, 40, 10), (50, 195, 255), (220, 255, 60)
AA = cv2.LINE_AA


def transform(poly, target):
    x, y, a = target
    c, s = math.cos(a), math.sin(a)
    return poly @ np.array([[c, s], [-s, c]]) + [x, y]


def project_polygon(poly, K, T, distortion):
    # Clip in camera coordinates before perspective division. Crossing the
    # camera plane must never reflect the rear of the polygon into the image.
    cam = (np.c_[poly, np.zeros(len(poly))] - T[:3, 3]) @ T[:3, :3]
    clipped = []
    near = 0.01
    for a, b in zip(cam, np.roll(cam, -1, axis=0)):
        if a[2] >= near:
            clipped.append(a)
        if (a[2] >= near) != (b[2] >= near):
            clipped.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
    if len(clipped) < 3:
        return None
    uv = cv2.projectPoints(
        np.asarray(clipped), np.zeros(3), np.zeros(3), K, distortion
    )[0][:, 0]
    return np.rint(np.clip(uv, -1e6, 1e6)).astype(np.int32)


def draw_goal(rgb, target, calibration):
    K, T, d = calibration
    h, w = rgb.shape[:2]
    polygon = project_polygon(transform(OUTLINE, target), K, T, d)
    if polygon is not None:
        fill = rgb.copy()
        cv2.fillConvexPoly(fill, polygon, CYAN, AA)
        cv2.addWeighted(fill, 0.18, rgb, 0.82, 0, dst=rgb)
        for width, color in [(5, INK), (2, CYAN)]:
            cv2.polylines(rgb, [polygon], True, color, width, AA)
    arrow = project_polygon(transform(ARROW, target), K, T, d)
    if arrow is not None:
        cv2.fillPoly(rgb, [arrow], YELLOW, AA)
        cv2.polylines(rgb, [arrow], True, INK, 2, AA)
    xyz = (np.r_[target[:2], 0.0] - T[:3, 3]) @ T[:3, :3]
    if xyz[2] < 0.01:
        return "behind_or_near_camera", None
    u, v = cv2.projectPoints(xyz.reshape(1, 3), np.zeros(3), np.zeros(3), K, d)[
        0
    ].ravel()
    if not (0 <= u < w and 0 <= v < h):
        return "outside_image", None
    point = (min(w - 1, round(float(u))), min(h - 1, round(float(v))))
    for r, color in [(12, INK), (10, YELLOW), (5, (255, 255, 255)), (3, INK)]:
        cv2.circle(rgb, point, r, color, -1, AA)
    return "in_frame", point


def overhead(target, height, status, ticks, cap):
    # Same initial frame, x up and y left. Approximate swept area on the floor.
    width = 324
    view = np.full((height, width, 3), (248, 246, 240), np.uint8)
    panel = min(height - 188, width - 30)
    mid = 65 + panel // 2 + max(0, height - 530) // 3
    count = max(
        1, math.ceil(math.hypot(*target[:2]) / 0.03), math.ceil(abs(target[2]) / 0.05)
    )
    poses = np.linspace(0.0, 1.0, count + 1)[:, None] * target
    sweep = np.array([transform(OUTLINE, t) for t in poses])
    cloud = np.vstack([sweep.reshape(-1, 2), ARROW, transform(ARROW, target)])
    center = (cloud.max(axis=0) + cloud.min(axis=0)) / 2
    scale = (panel - 24) / np.max(np.ptp(cloud, axis=0))

    def top(points):
        return np.rint([width // 2, mid] - (points - center)[..., ::-1] * scale).astype(
            np.int32
        )

    def text(y, value, size=0.48, color=INK):
        cv2.putText(view, value, (18, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, AA)

    text(29, "BASE  /  TOP VIEW", 0.58)
    text(50, "+X up     +Y left", 0.43)
    for poly in top(sweep):
        cv2.fillConvexPoly(view, poly, (231, 222, 192), AA)
    start, end = top(sweep[[0, -1]])
    grey, teal = (126, 111, 92), (120, 125, 0)
    cv2.polylines(view, [start], True, grey, 2, AA)
    origin, goal = top(poses[[0, -1], :2])
    cv2.line(view, origin, goal, grey, 1, AA)
    cv2.circle(view, origin, 5, grey, -1, AA)
    cv2.polylines(view, [end], True, teal, 2, AA)
    cv2.fillPoly(view, [top(transform(ARROW, target))], teal, AA)
    cv2.circle(view, goal, 7, INK, -1, AA)
    cv2.circle(view, goal, 5, YELLOW, -1, AA)
    y = mid + panel // 2
    text(y + 18, "Start", 0.44, grey)
    cv2.putText(
        view, "Goal", (111, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, teal, 1, AA
    )
    cv2.putText(
        view,
        "Sweep",
        (199, y + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (132, 114, 65),
        1,
        AA,
    )
    x, left, a = target
    text(y + 47, f"X {x:+.3f} m    Y {left:+.3f} m", 0.48)
    text(y + 71, f"Yaw {math.degrees(a):+.1f} deg    Min {ticks} steps", 0.46)
    text(
        y + 98,
        ("Split required" if ticks > cap else "Goal: " + status.replace("_", " ")),
        0.46,
    )
    return view


def render(p, view, target, cap):
    if not isinstance(view, str):
        raise TypeError("Expected a camera name")
    calibration = vision.camera(p, view)
    ticks = base_motion.min_steps(target)
    if ticks > 4 * cap:
        raise ValueError(
            "Base delta too large for a local preview. Supply a shorter segment."
        )
    im = p["images"][view]
    rgb = cv2.imdecode(np.frombuffer(im["image_data"], np.uint8), cv2.IMREAD_COLOR)
    if (
        rgb is None
        or rgb.shape[:2] != (im["height"], im["width"])
        or rgb.shape[0] < 400
    ):
        raise ValueError("Incompatible RGB or camera dimensions")
    status, uv = draw_goal(rgb, target, calibration)
    panel = overhead(target, len(rgb), status, ticks, cap)
    ok, jpg = cv2.imencode(
        ".jpg", np.hstack([rgb, panel]), [cv2.IMWRITE_JPEG_QUALITY, 92]
    )
    if not ok:
        raise ValueError("Base preview encoding failed")
    info = {
        "view": view,
        "goal": status,
        "goal_uv": uv,
        "min_steps": ticks,
        "split_required": ticks > cap,
        "assumption": "Level ground z=0. Chassis only. Occlusion and clearance unchecked.",
    }
    return [
        {"type": "inputText", "text": json.dumps(info, separators=(",", ":"))},
        {"type": "inputImage", "imageUrl": vision.data_uri(jpg)},
    ]
