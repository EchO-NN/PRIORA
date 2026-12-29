"""Wuji hand geometry and per-observation drafts. No simulator queries or stepping."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .actions import clean, vec
from .robot_depth import kinematics, link_transforms, model

ROBOT = "G2_crsB_wuji"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
HANDS = ("left_hand", "right_hand")


@lru_cache(maxsize=2)
def geometry(side):
    """End-link to palm transform. Place the origin on the central palmar surface."""
    prefix = "hand_" + side[0] + "_"
    cfg, joints = kinematics(ROBOT)
    names = [prefix + f + "_joint" + str(i) for f in FINGERS for i in range(1, 5)]
    if [k for k in cfg["gripper_joints"] if k.startswith(prefix)] != names:
        raise ValueError("Unexpected Wuji joint order")
    limits = {j.get("name"): j.find("limit") for j in joints}
    bounds = np.array(
        [[float(limits[n].get(k)) for k in ("lower", "upper")] for n in names]
    )
    # Local +X is the flexion side. Trace short parallel rays through the
    # middle of the palm at z=50 mm. Only the rigid palm mesh participates.
    vertices, faces = model(ROBOT)[2][prefix + "base_link"]
    a, b, c = vertices[faces].transpose(1, 0, 2).astype(float)
    u, v = b - a, c - a
    det = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
    heights = []
    for y in (-0.003, 0.0, 0.003):
        for z in (0.047, 0.050, 0.053):
            with np.errstate(divide="ignore", invalid="ignore"):
                s = ((y - a[:, 1]) * v[:, 2] - (z - a[:, 2]) * v[:, 1]) / det
                t = ((z - a[:, 2]) * u[:, 1] - (y - a[:, 1]) * u[:, 2]) / det
                hit = (np.abs(det) > 1e-14) & (s >= 0) & (t >= 0) & (s + t <= 1)
            if hit.any():
                heights.append(
                    (a[hit, 0] + s[hit] * u[hit, 0] + t[hit] * v[hit, 0]).max()
                )
    if len(heights) < 5:
        raise ValueError("Cannot determine Wuji palm surface")
    origin = np.array([np.median(heights), 0.0, 0.050])
    mount = link_transforms(ROBOT, {}, root=f"arm_{side[0]}_end_link")[
        prefix + "base_link"
    ].copy()
    mount[:3, 3] += mount[:3, :3] @ origin
    return mount, origin, bounds


def convert(side, poses, *, to_palm):
    """Compose an SE(3) offset at every sample, even during rotation."""
    T = geometry(side)[0]
    if not to_palm:
        T = np.linalg.inv(T)
    x = np.asarray(poses, dtype=float)
    rows = x.reshape(-1, 7)
    r = Rotation.from_quat(rows[:, 3:])
    return np.c_[
        rows[:, :3] + r.apply(T[:3, 3]), (r * Rotation.from_matrix(T[:3, :3])).as_quat()
    ].reshape(x.shape)


def hand_fk(side, q):
    prefix = f"hand_{side[0]}_"
    values = np.zeros(40)
    i = 0 if side == "left" else 20
    values[i : i + 20] = vec(q, 20)
    transforms = link_transforms(
        ROBOT, {"gripper_states": values}, root=prefix + "base_link"
    )
    for t in transforms.values():
        t[:3, 3] -= geometry(side)[1]
    return {k[len(prefix) :]: v for k, v in transforms.items()}


def pads(side, q):
    frames = hand_fk(side, q)
    return {f: frames[f + "_pad_link"][:3, 3] for f in FINGERS}


def finger_limits(side, contract):
    b = geometry(side)[2].copy()
    if contract.get("bounds") is not None:
        limits = np.asarray(contract["bounds"], float)
        if limits.shape != (54, 2):
            raise ValueError("Unexpected Wuji bound order")
        off = 14 if side == "left" else 34
        b[:, 0] = np.maximum(b[:, 0], limits[off : off + 20, 0])
        b[:, 1] = np.minimum(b[:, 1], limits[off : off + 20, 1])
    # Display only achievable values when the interface rounds to milliradians.
    b[:, 0] = np.ceil(b[:, 0] * 1000) / 1000
    b[:, 1] = np.floor(b[:, 1] * 1000) / 1000
    return b


def describe(m):
    limits = {k: finger_limits(k, m.contract) for k in HANDS}
    if np.array_equal(*limits.values()):
        limits = {"both": limits["left_hand"]}
    return {
        "eef_frame": "Palm surface center. Local +X out of palm, +Z toward extended fingers, +Y toward right thumb or left pinky. RPY describes these axes in base_link.",
        "hand_controls": "Each hand: thumb/index/middle/ring/pinky, 4 absolute radians each, proximal to distal. For non-thumbs order = root curl, spread, middle curl, tip curl. Use preview_hand before changing any fingers.",
        "finger_limits_rad": {
            k: dict(zip(FINGERS, b.reshape(5, 4, 2))) for k, b in limits.items()
        },
        "measured_pads_in_palm_m": {k: pads(k, m.q[k]) for k in HANDS},
    }


class Drafts:
    """Pose ids are valid only within one observation. Never overwrite a preview."""

    def __init__(self, m, n):
        self.m = m
        self.n = n
        self.targets = {}

    def lookup(self, key, token):
        if not isinstance(token, str) or key not in self.targets.get(token, {}):
            raise ValueError(
                f"Use a preview_hand ID for {key} in observation {self.n}; omit to keep held command."
            )
        return self.targets[token][key].copy()

    def prepare(self, changes):
        if not changes or set(changes) - set(HANDS):
            raise ValueError("Specify left_hand or right_hand, or both")
        hands = {}
        for key, patch in changes.items():
            if (
                not isinstance(patch, dict)
                or not patch
                or set(patch) - set(FINGERS) - {"from_pose"}
            ):
                raise ValueError("Use named fingers with four angles each")
            q = (
                self.lookup(key, patch["from_pose"])
                if "from_pose" in patch
                else self.m.holds[key].copy()
            )
            bounds = finger_limits(key, self.m.contract)
            for i, f in enumerate(FINGERS):
                if f not in patch:
                    continue
                v = vec(patch[f], 4)
                lo, hi = bounds[i * 4 : i * 4 + 4].T
                if (v < lo).any() or (v > hi).any():
                    raise ValueError(
                        f"{key}.{f} outside {clean(np.c_[lo, hi])} radians"
                    )
                q[4 * i : 4 * i + 4] = v
            hands[key] = q
        token = f"H{self.n}-{len(self.targets) + 1}"
        return token, hands

    def resolve(self, points):
        if not isinstance(points, list) or not all(isinstance(p, dict) for p in points):
            raise ValueError("Expected a list of waypoints")
        return [
            {k: self.lookup(k, v).tolist() if k in HANDS else v for k, v in p.items()}
            for p in points
        ]
