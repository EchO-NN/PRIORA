"""One private, socket-activated FT7 worker shared by local controllers."""
import json
import os
from pathlib import Path
import socket
import traceback

import numpy as np

from .grounding import CAMERAS, SHA256, inputs, socket_path
from .io import sha256
from .robodojo_server.protocol import receive_packet, send_packet

CONFIG_SHA256 = 'cc3c0ee0a230a2a4dcd928c8000f233bce792f2e31dacccf82aa67129780280d'
NAMES = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def load():
    import torch
    from omegaconf import OmegaConf
    from rd_depth import DepthEstimator, model
    from depth_anything_3.cfg import create_object

    if sha256(model.CONFIG) != CONFIG_SHA256 or sha256(model.WEIGHTS) != SHA256:
        raise RuntimeError('BennuFork FT7 checkpoint/config checksum mismatch')
    ck = torch.load(model.WEIGHTS, map_location='cpu', weights_only=True, mmap=True)
    if tuple(ck['proc_wh']) != (644, 476):
        raise RuntimeError('Unexpected FT7 input resolution')
    # Load directly on CUDA to avoid a second 5 GB host-side copy.
    with torch.device('cuda'):
        net = create_object(OmegaConf.create(json.loads(Path(model.CONFIG).read_text())['config']))
    net.load_state_dict(ck.get('state_dict', ck), strict=True)
    model.PROC_W, model.PROC_H = ck['proc_wh']
    est = DepthEstimator.__new__(DepthEstimator)
    est.device, est.torch, est.M = torch.device('cuda'), torch, model
    est.weights, est.weights_sha256 = str(model.WEIGHTS), SHA256
    est.net = net.eval()
    return est


def infer(est, frame):
    data = inputs(frame)
    obs = dict(vision={name: dict(color=data[c]) for c, name in zip(CAMERAS, NAMES)},
               state={arm+'_ee_pose': np.r_[data['eef_positions'][i], data['eef_quaternions_wxyz'][i]]
                      for i, arm in enumerate(('left', 'right'))})
    prediction = est.predict(obs)
    return dict(sha256=prediction['weights_sha256'],
                depth={c: prediction['depth'][name] for c, name in zip(CAMERAS, NAMES)})


def serve(listener):
    est = load()
    while True:
        try:
            conn, _ = listener.accept()
        except socket.timeout:
            return
        with conn:
            conn.settimeout(45)
            try:
                answer = infer(est, receive_packet(conn))
            except Exception as exc:
                traceback.print_exc()
                answer = dict(error=str(exc)[:300])
            try:
                send_packet(conn, answer)
            except OSError:
                continue


def main():
    if os.getenv('LISTEN_PID') == str(os.getpid()) and os.getenv('LISTEN_FDS') == '1':
        with socket.socket(fileno=3) as listener:
            listener.settimeout(300)
            serve(listener)
        return
    path = socket_path()
    os.umask(0o077)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        try:
            listener.listen(32)
            serve(listener)
        finally:
            path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
