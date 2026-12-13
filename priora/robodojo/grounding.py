"""On-demand three-view metric depth for selected pixels, independent of WALL."""
from collections import OrderedDict
import json
import os
from pathlib import Path
import socket
import time

import numpy as np

from .io import InputError
from .robodojo_server.protocol import receive_packet, send_packet

MODEL = 'da3_ft7'
SHA256 = '3d9b442eed5bc4cb21c59178ac4e4a88e03798fc97f3f8574077adb6576143fe'
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
KEYS = (*CAMERAS, 'eef_positions', 'eef_quaternions_wxyz')


def socket_path():
    root = Path(os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}'))
    return Path(os.environ.get('PRIORA_FT7_SOCKET', root/'priora-ft7.sock'))


def inputs(obs):
    """Send only unmodified RGB and same-step physical poses, including a parked wrist."""
    obs = {k: obs[k] for k in KEYS}
    p = np.asarray(obs['eef_positions'])
    q = np.asarray(obs['eef_quaternions_wxyz'])
    if (p.shape != (2, 3) or q.shape != (2, 4) or not np.isfinite(p).all()
            or not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3)):
        raise InputError('FT7 requires two finite EEF poses with unit wxyz quaternions')
    for camera in CAMERAS:
        a = obs[camera]
        if a.shape != (480, 640, 3) or a.dtype != np.uint8:
            raise InputError(f'FT7 requires 640x480 RGB bytes for {camera}')
    return obs


def predict(obs):
    frame = inputs(obs)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(150)
            conn.connect(str(socket_path()))
            send_packet(conn, frame)
            response = receive_packet(conn)
    except (OSError, EOFError, ValueError) as exc:
        raise InputError(f'FT7 depth service unavailable ({exc}). No point estimated.') from exc
    if response.get('sha256') != SHA256:
        raise InputError('FT7 prediction failed: '+response.get('error', 'unexpected checkpoint'))
    return response['depth']


def depths(rollout, step, frame, purpose):
    """Cache bounded per-episode depth only. Never build a scene-wide XYZ array."""
    if type(step) is not int or not 0 <= step <= rollout.tick or not rollout.episode:
        raise InputError('Pixel lookup requires an acknowledged episode step')
    if rollout.meta.get('pixel_depth') != MODEL:
        raise InputError('No FT7 provider for this episode')
    key = (rollout.episode, step)
    cache = getattr(rollout, '_ft7_cache', None)
    if cache is None:
        cache = rollout._ft7_cache = OrderedDict()
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    start = time.monotonic()
    result = predict(frame)
    maps = {}
    for c in CAMERAS:
        d = result.get(c)
        if not isinstance(d, np.ndarray) or d.shape != frame[c].shape[:2] or d.dtype != np.float32:
            raise InputError(f'Invalid FT7 dimensions or dtype for {c}')
        if not np.any(np.isfinite(d) & (d > 0)):
            raise InputError(f'No usable FT7 measurements for {c}')
        d.setflags(write=False)
        maps[c+'_depth_m'] = d
    with (Path(rollout.output)/'grounding.jsonl').open('a') as log:
        print(json.dumps(dict(model=MODEL, sha256=SHA256, episode_id=key[0],
              step_id=step, requested_at=rollout.tick, purpose=purpose,
              seconds=round(time.monotonic()-start, 3))), file=log)
    cache[key] = maps
    if len(cache) > 8:
        cache.popitem(last=False)
    return maps


def pixel_observation(rollout, purpose):
    """Supply a transient view to geometry code without changing the public observation."""
    if getattr(rollout, 'meta', {}).get('pixel_depth') != MODEL:
        return rollout.obs
    return {**rollout.obs, **depths(rollout, rollout.tick, rollout.obs, purpose)}
