"""CPU-only, orthographic Wuji mesh views. Only URDF links distal to the wrist."""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .robot_depth import model, raster
from .wuji import FINGERS, ROBOT, hand_fk

# sRGB, one persistent identity per finger in both projections.
COLORS = np.array(
    [
        (137, 157, 180),
        (221, 97, 45),
        (22, 151, 154),
        (52, 108, 207),
        (139, 87, 192),
        (204, 75, 126),
    ],
    np.float32,
)
INK = (31, 48, 73)
BG = (247, 249, 252)
W, H = 316, 308


def text(draw, xy, label, size=15, ink=INK, bold=False):
    try:
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
    except OSError:
        font = ImageFont.load_default()
    draw.text(xy, label, font=font, fill=ink, anchor="lm")


def parts(side, q):
    meshes = model(ROBOT)[2]
    for name, T in hand_fk(side, q).items():
        key = f"hand_{side[0]}_{name}"
        if key not in meshes:  # pad frames mark a point and have no visual mesh
            continue
        idx = 0 if name == "base_link" else 1 + FINGERS.index(name.split("_")[0])
        v, f = meshes[key]
        if idx == 0:
            # The stock palm visual contains the camera mount below the wrist.
            # Hide only that proximal geometry in the isolated display.
            f = f[v[f, 2].max(axis=1) >= 0]
        yield idx, np.einsum("ij,kj->ki", T[:3, :3], v) + T[:3, 3], f


def view(parts, side, oblique):
    # Orthographic Z buffer. The view plane stays parallel to the finger axes.
    angle = np.deg2rad((1 if side == "right" else -1) * 68 if oblique else 0)
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[-s, c, 0], [0, 0, -1], [c, s, 0]])
    scale = 2 * H / 0.283
    center = np.array([W, H]) - scale * (R[:2] @ [0.018, 0, 0.024])
    z = np.full((2 * H, 2 * W), 2.0, np.float32)
    labels = np.zeros_like(z, dtype=np.uint8)
    for idx, v, f in parts:
        xyz = np.einsum("ij,kj->ki", R, v)
        uv = np.ascontiguousarray(scale * xyz[:, :2] + center)
        local = np.full_like(z, 2.0)
        raster(local, uv, 1.0 - xyz[:, 2], f)
        mask = local < z
        labels[mask] = idx
        z[mask] = local[mask]
    # Depth normals and silhouettes keep each finger readable through occlusion.
    dx = cv2.Sobel(z, cv2.CV_32F, 1, 0, scale=scale / 8)
    dy = cv2.Sobel(z, cv2.CV_32F, 0, 1, scale=scale / 8)
    light = np.clip(
        (0.83 - 0.33 * dx - 0.44 * dy) / np.sqrt(1 + dx * dx + dy * dy), 0, 1
    )
    rgb = COLORS[labels] * (0.59 + 0.62 * light[:, :, None])
    edge = (np.abs(dx) + np.abs(dy)) > 9
    rgb[edge] *= 0.54
    rgb[z == 2.0] = BG
    img = cv2.resize(
        np.clip(rgb, 0, 255).astype("uint8"), (W, H), interpolation=cv2.INTER_AREA
    )
    # A small white-bordered cross is the projected palm origin, even if covered.
    xy = tuple(np.round(center / 2).astype(int))
    for color, width in [((255, 255, 255), 4), (INK, 2)]:
        cv2.drawMarker(img, xy, color, cv2.MARKER_CROSS, 13, width, cv2.LINE_AA)
    return Image.fromarray(img)


def render(hands, label):
    if not hands or set(hands) - {"left_hand", "right_hand"}:
        raise ValueError("Missing Wuji hand")
    width, height = 2 * W + 36, H + 51
    canvas = Image.new("RGB", (width, height * len(hands) + 70), "white")
    draw = ImageDraw.Draw(canvas)
    text(draw, (14, 19), "WUJI   /   " + label, 16, bold=True)
    text(draw, (width - 146, 19), "+  Palm center", 14)
    for i, (finger, x) in enumerate(zip(FINGERS, (14, 148, 273, 404, 525)), 1):
        draw.rounded_rectangle((x, 39, x + 13, 52), 4, tuple(COLORS[i].astype(int)))
        text(draw, (x + 19, 46), finger.title(), 14)
    for row, (key, q) in enumerate(sorted(hands.items())):
        side = key.split("_")[0]
        meshes = list(parts(side, q))
        y = 64 + row * height
        for j, title in enumerate(("Palm", "Thumb side")):
            x = 12 + j * (W + 12)
            canvas.paste(view(meshes, side, j), (x, y + 32))
            text(draw, (x + 4, y + 15), side.upper() + "   /   " + title, 15, bold=True)
    return cv2.imencode(
        ".jpg",
        cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 93],
    )[1].tobytes()
