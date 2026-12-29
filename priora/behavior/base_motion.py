"""BEHAVIOR R1Pro holonomic velocity schedule, in the initial base_link frame."""

import math

import numpy as np

from priora.robocoliseum.actions import index, vec

HZ = 30
V_MAX = 0.75
W_MAX = 1.0
RAMP = 18  # ticks per half-cosine at full speed, 0.6 s at 30 Hz


def delta(dx, dy, yaw_deg):
    target = vec([dx, dy, yaw_deg], 3)
    target[2] = math.radians(target[2])
    return target


def min_steps(target):
    """Minimum duration for a rest-to-rest command including both zero samples."""
    x, y, a = target
    load = HZ * max(math.hypot(x, y) / V_MAX, abs(a) / W_MAX)
    if not math.isfinite(load):
        raise ValueError("Base displacement is too large")
    if load == 0:
        return 1
    # Sum of unit weights = n-1-r. On short moves r=(n-1)/2.
    # Limit both peak speed and slope (normalized peak speed / r <= 1/RAMP).
    span = load + RAMP if load >= RAMP else 2 * math.sqrt(load * RAMP)
    return max(4, 1 + math.ceil(span - 1e-10))


def schedule(target, durations, cap):
    """Stretch the shared timeline when needed. All waypoint boundaries stay ordered."""
    requested = [index(n, 1, cap) for n in durations]
    total = index(sum(requested), 1, cap)
    n = max(total, min_steps(target))
    if n > cap:
        raise ValueError(
            f"Smooth base motion needs {n} steps, above {cap} per dispatch. Split the move."
        )
    ends = np.rint(np.cumsum(requested) * n / total).astype(int)
    return {
        "profile": "cosine18",
        "requested": requested,
        "scheduled": np.diff(ends, prepend=0).tolist(),
    }


def weights(n):
    """Fraction of the requested delta per control tick. Keeps 1 Hz cuts invisible."""
    if n < 4:
        raise ValueError("Moving base needs acceleration and braking time")
    k = np.arange(n)
    r = min(RAMP, (n - 1) / 2)
    u = np.minimum(1.0, np.minimum(k, n - 1 - k) / r)
    w = 0.5 * (1.0 - np.cos(np.pi * u))
    return w / w.sum()


def progress(target, n):
    if not np.any(target):
        return np.zeros(n)
    return weights(n).cumsum()


def velocities(target, n):
    """Rotate start-frame differences into the body frame *before* each tick."""
    if n < min_steps(target):
        raise ValueError("Base motion scheduled without sufficient ramp time")
    if not np.any(target):
        return np.zeros((n, 3))
    dx, dy, a = target
    w = weights(n)
    theta = a * np.r_[0.0, np.cumsum(w[:-1])]
    c, s = np.cos(theta), np.sin(theta)
    v = np.column_stack(
        [(dx * c + dy * s) / V_MAX, (dy * c - dx * s) / V_MAX, np.full(n, a / W_MAX)]
    )
    return HZ * w[:, None] * v
