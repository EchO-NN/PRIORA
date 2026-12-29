import msgpack
import numpy as np
from websockets.sync.server import serve


def unpack(d):
    if b"__ndarray__" in d:
        dtype = np.dtype(d[b"dtype"])
        if dtype.kind not in "biuf":
            raise ValueError(dtype)
        return np.frombuffer(d[b"data"], dtype=dtype).reshape(d[b"shape"])
    if b"__npgeneric__" in d:
        dtype = np.dtype(d[b"dtype"])
        if dtype.kind not in "biuf":
            raise ValueError(dtype)
        return dtype.type(d[b"data"])
    return d


def pack(a):
    if not isinstance(a, np.ndarray):
        raise ValueError(type(a))
    return {
        b"__ndarray__": True,
        b"data": a.tobytes(),
        b"dtype": a.dtype.str,
        b"shape": a.shape,
    }


def decode(raw):
    return msgpack.unpackb(raw, raw=False, strict_map_key=False, object_hook=unpack)


def reply(arr, obs):
    a = np.asarray(arr, dtype=np.float32)
    if not (
        np.isfinite(a).all()
        and a.shape == (len(a), 23)
        and 0 < len(a) <= int(obs.get("__action_chunk_size__", 1))
    ):
        raise ValueError("Invalid R1Pro action chunk")
    if obs["robot_r1::proprio"].ndim == 2:
        a = a[None, ...]
    return msgpack.packb({"action": a[..., 0, :], "action_chunk": a}, default=pack)


def ws(handler, port):
    return serve(
        handler,
        "127.0.0.1",
        port,
        max_size=64 * 1024**2,
        compression=None,
        ping_interval=None,
        process_request=lambda conn, r: (
            conn.respond(200, "OK\n") if r.path == "/healthz" else None
        ),
    )
