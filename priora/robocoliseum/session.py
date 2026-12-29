"""One independent policy context per simulator episode, including repeated instructions."""

import json
import threading
import time
import traceback

import msgpack
from websockets.exceptions import ConnectionClosed

from ..core.actions import FINISH_HOLD_STEPS
from .actions import Motion
from .finish import terminal_hold
from .history import History


class Session:
    def __init__(self, route, folder, policy, chunks, episodes=1, capture=False):
        self.route, self.folder, self.policy = route, folder, policy
        self.chunks, self.limit, self.capture = chunks, episodes, capture
        self.lock = threading.Lock()
        self.agent = self.key = None
        self.episodes = self.calls = self.final_packets = self.frames = 0
        self.error = None
        self.budget_stops = 0
        self.hand = {}
        self.n = 0
        self.stopping = False
        self.idle_hold = None
        self.last_command = {}
        self.timeline = History(route["backend"]) if policy == "gpt" else None
        self.started = time.monotonic()

    def log(self, event, **info):
        record = dict(
            t=round(time.monotonic() - self.started, 3),
            event=event,
            episode=self.episodes,
            frame=self.frames,
            **info,
        )
        with (self.folder / "events.jsonl").open("a") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)
        print(event, self.episodes, self.frames, info.get("tool", ""), flush=True)

    def close(self):
        if self.agent:
            agent, self.agent = self.agent, None
            agent.close()

    def on_frame(self, p):
        self.frames += 1
        key = (p.get("episode_idx"), p["prompt"])
        if p.get("episode_done"):
            self.final_packets += 1
            self.log("terminal_feedback")
            self.close()
            self.key = None
            ack = Motion(self.route, p, self.hand).hold()
            ack["result"].pop("need_depth", None)
            ack["result"]["episode_done"] = True
            return ack
        if self.key != key:
            self.close()
            self.key = key
            self.episodes += 1
            self.n = 0
            self.stopping = False
            self.idle_hold = None
            self.last_command = {}
            self.hand = {}
            self.log("begin", prompt=p["prompt"], index=p.get("episode_idx"))
        m = Motion(self.route, p, self.hand)
        if self.limit and self.episodes > self.limit:
            raise RuntimeError(
                "Requested episode limit reached before the next instruction"
            )
        if self.stopping:
            if self.idle_hold is not None and self.route["backend"] == "newton":
                # Newton discards any action bundled with the stop flag.
                self.idle_hold = None
                self.log("finish_ack")
                return {"result": {"episode_done": True}}
            raise RuntimeError(
                "Backend requested extra motion after episode stop; ended without another command"
            )
        if self.n >= self.chunks:
            native_stop = self.policy == "gpt" and self.route["backend"] == "libuipc"
            tool, args, packet = (
                "budget_end",
                {},
                m.hold(FINISH_HOLD_STEPS if native_stop else 1),
            )
        elif self.policy == "combined-probe":
            if not m.mobile or not m.pose:
                raise ValueError("Combined probe requires mobile EEF")
            from ..core.preflight import check

            tool = "move_together"
            xyz = m.pose["right_arm"][:3] + [0, 0, 0.018]
            args = {
                "base": {"dx": 0.035, "dy": 0.012, "yaw_deg": 3},
                "mode": "eef",
                "points": [{"steps": 40, "right_arm": xyz.tolist()}],
            }
            packet = check(m, p, m.together(**args))
        elif self.policy == "probe":
            if m.mobile and self.n == 0:
                tool, args = (
                    "drive_base",
                    {"dx": 0.015, "dy": 0, "yaw_deg": 0, "steps": 18},
                )
                packet = m.drive(**args)
            else:
                tool = "write_upper"
                target = m.q["right_arm"].copy()
                target[-1] += 0.006
                args = {
                    "mode": "joint",
                    "points": [{"steps": 5, "right_arm": target.tolist()}],
                }
                packet = m.upper(**args)
        else:
            from ..core.controller import Controller

            if self.agent is None:
                self.agent = Controller(
                    self.folder / f"agent_{self.episodes:03d}", m, self.log
                )
            tool, args, packet = self.agent.act(m, p, self.n + 1, self.chunks - self.n)
        if tool in ("finish", "budget_end"):
            self.budget_stops += int(tool == "budget_end")
            self.stopping = True
            if self.policy == "gpt" and self.route["backend"] == "isaac":
                packet = terminal_hold(m, self.last_command)
            elif tool == "finish" and self.route["backend"] == "newton":
                self.idle_hold = packet
            else:
                # MuJoCo and the local libuipc runner stop after these rows.
                packet["result"]["episode_done"] = True
        else:
            if not m.native:
                self.last_command = packet["result"]
            self.n += 1
            self.calls += 1
            for side in ("left", "right"):
                if any(side + "_hand" in point for point in args.get("points", [])):
                    self.hand[side + "_hand"] = packet["result"][side + "_effector"][-1]
        self.log(
            "send",
            tool=tool,
            args=args,
            wire=packet["result"]["right_arm"]["kind"],
            steps=len(packet["result"]["right_arm"]["values"]),
        )
        return packet

    def __call__(self, sock):
        if not self.lock.acquire(blocking=False):
            sock.close(code=1013)
            return
        try:
            for wire in sock:
                p = msgpack.unpackb(wire, raw=False)["params"]
                frames = [p["images"], *((p.get("history") or {}).get("images") or [])]
                if any(
                    k.endswith("_depth")
                    or not isinstance(im, dict)
                    or im.get("encoding") == "RAW_UINT16"
                    for frame in frames
                    for k, im in frame.items()
                    if not (k == "seconds" and type(im) in (int, float))
                ):
                    raise ValueError("Unexpected simulator depth in the RGB transport")
                if self.timeline:
                    self.timeline.receive(p)
                    wire = msgpack.packb({"params": p}, use_bin_type=True)
                if self.capture:
                    (self.folder / f"{self.frames + 1}.msgpack").write_bytes(wire)
                packet = self.on_frame(p)
                if self.timeline and not self.stopping:
                    packet = self.timeline.dispatch(packet, p)
                sock.send(msgpack.packb(packet, use_bin_type=True))
                if (
                    self.timeline
                    and not p.get("episode_done")
                    and "right_arm" in packet["result"]
                ):
                    self.log(
                        "dispatch",
                        hold=self.stopping,
                        rows=len(
                            packet["result"].get("right_arm", {}).get("values", [])
                        ),
                    )
        except ConnectionClosed:
            pass
        except Exception as exc:  # noqa: BLE001 - log callback failures before closing the simulator socket
            self.error = str(exc)
            self.log("error", message=self.error[:300])
            traceback.print_exc()
            try:
                sock.send(
                    msgpack.packb(
                        {"error": "Controller stopped; no action was sent."},
                        use_bin_type=True,
                    )
                )
            except ConnectionClosed:
                pass
        finally:
            self.lock.release()
