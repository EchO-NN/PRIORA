"""Simulator-side transport filter for the CoRobot coupled depth/calibration flag."""

import msgpack
from websockets.exceptions import ConnectionClosedError
from websockets.sync.client import connect


def rgb_only(wire):
    request = msgpack.unpackb(wire, raw=False)
    p = request["params"]

    def rgb(images):
        return {
            k: v
            for k, v in images.items()
            if v.get("encoding") == "JPEG" and not k.endswith("_depth")
        }

    p["images"] = rgb(p["images"])
    if (p.get("history") or {}).get("images"):
        p["history"]["images"] = [
            {k: v for k, v in rgb(frame).items() if k == "head"}
            for frame in p["history"]["images"]
        ]
    return msgpack.packb(request, use_bin_type=True)


def relay(client, port):
    with connect(
        "ws://127.0.0.1:" + str(port),
        compression=None,
        ping_interval=None,
        max_size=64 << 20,
        proxy=None,
    ) as upstream:
        terminal = False
        try:
            for wire in client:
                msg = rgb_only(wire)
                terminal = bool(
                    msgpack.unpackb(msg, raw=False)["params"].get("episode_done")
                )
                upstream.send(msg)
                client.send(upstream.recv())
        except ConnectionClosedError:
            # Some Isaac clients exit without a WebSocket close handshake.
            if not terminal:
                raise
