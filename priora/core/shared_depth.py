"""One local, stateless GPU model for all fleet clients. No pose, history or object labels cross clients."""

import json
import os
import socket
import socketserver
import traceback

import numpy as np

from .estimate import Estimator


def recv_image(sock, size):
    result = bytearray(size)
    chunk = memoryview(result)
    while chunk:
        n = sock.recv_into(chunk)
        if not n:
            raise ConnectionError("Short read from local depth service")
        chunk = chunk[n:]
    return result


def predict(path, jpeg, fx, shape):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(85)
        sock.connect(str(path))
        meta = json.dumps([len(jpeg), float(fx), list(shape)]).encode()
        sock.sendall(len(meta).to_bytes(2, "big") + meta + jpeg)
        return np.frombuffer(
            recv_image(sock, int(np.prod(shape)) * 4), dtype="<f4"
        ).reshape(shape)


class Query(socketserver.BaseRequestHandler):
    def handle(self):
        c = self.request
        c.settimeout(80)
        count = int.from_bytes(recv_image(c, 2), "big")
        n, fx, shape = json.loads(recv_image(c, count))
        if (
            len(shape) != 2
            or not all(0 < int(dim) <= 8192 for dim in shape)
            or not 0 < n < 32 << 20
        ):
            raise ValueError("Invalid image")
        jpeg = recv_image(c, n)
        try:
            z = self.server.model.predict(bytes(jpeg), fx, shape)
        except (OSError, ValueError, RuntimeError):
            self.server.model.close()
            traceback.print_exc()
            return
        c.sendall(z.tobytes())


class Server(socketserver.UnixStreamServer):
    def __init__(self, path):
        self.model = Estimator(path.parent)
        os.environ.pop("RUA_DEPTH_SOCKET", None)
        if path.is_socket():
            path.unlink()
        super().__init__(str(path), Query)
        os.chmod(path, 0o600)
        self.timeout = 240

    def handle_timeout(self):
        self.model.close()

    def server_close(self):
        self.model.close()
        super().server_close()
