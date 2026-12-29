"""Websocket policy for B1K. The input whitelist excludes all ground-truth scene/depth data."""

import hashlib
import json
import threading
import time
import traceback

import cv2
import msgpack
import numpy as np

from priora.robocoliseum.controller import Controller

from .r1 import R1, T7, actions
from .wire import decode, reply, ws

cv2.setNumThreads(1)
CAMS = {
    "head": ("zed_link", 2, 40.0),
    "hand_left": ("left_realsense_link", 0, 20.995),
    "hand_right": ("right_realsense_link", 1, 20.995),
}


def camera(d, name, step):
    sensor, i, ap = CAMS[name]
    raw = d[f"robot_r1::robot_r1:{sensor}:Camera:0::rgb"]
    a = raw.reshape(raw.shape[-3:])[..., :3]
    h, w = a.shape[:2]
    f = w * 17.0 / ap
    T = T7(d["robot_r1::cam_rel_poses"].reshape(3, 7)[i]) @ np.diag(
        [1.0, -1.0, -1.0, 1.0]
    )
    ident = f"{step}-{name}"
    return dict(
        encoding="JPEG",
        observation_id=f"step-{step}",
        snapshot_id=ident,
        width=w,
        height=h,
        image_data=cv2.imencode(".jpg", a[..., ::-1], [1, 93])[1].tobytes(),
        calibration=dict(
            available=True,
            snapshot_id=ident,
            model="pinhole",
            frame="base_link",
            units="m",
            width=w,
            height=h,
            fx=f,
            fy=f,
            cx=w / 2,
            cy=h / 2,
            optical_to_frame=T.tolist(),
        ),
    )


def inputs(d, task, step, history):
    q = d["robot_r1::proprio"].astype(float).reshape(61)
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite proprio")

    def pose(i):
        return dict(
            position=q[i : i + 3].tolist(), orientation=q[i + 3 : i + 7].tolist()
        )

    fingers = np.r_[q[24:26], q[49:51]]
    states = dict(
        chassis_states=q[:3].tolist(),
        arm_joint_states=np.r_[q[3:10], q[28:35]].tolist(),
        waist_joint_states=q[53:57].tolist(),
        gripper_states=np.clip(
            fingers.reshape(2, 2).mean(axis=1) / 0.05, 0.0, 1.0
        ).tolist(),
        finger_qpos=fingers.tolist(),
        end_pose={"base_link": {"left_arm": pose(17), "right_arm": pose(42)}},
    )
    return dict(
        states=states,
        robot_type="r1pro",
        ee_type="parallel_gripper",
        prompt=task["instruction"],
        action_contract={"control_hz": 30},
        images={k: camera(d, k, step) for k in CAMS},
        control_seconds=round(step / 30, 3),
        history={"images": history},
    )


def write(p, obj):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, default=str))
    t.replace(p)


class Episode:
    def __init__(self, folder, task):
        self.folder = folder
        self.task = task
        self.n = self.step = 0
        self.todo = np.empty((0, 23))
        self.ctrl = self.hands = None
        self.history = []
        self.lock = threading.Lock()
        self.sent = None
        self.last_conn = None
        self.failed = False

    def log(self, event, **data):
        item = dict(at=time.time(), event=event, n=self.n, step=self.step)
        item.update(data)
        with open(self.folder / "events.jsonl", "a") as f:
            print(json.dumps(item, default=str), file=f)
        if event in ("decision", "dispatched", "sent", "read", "rejected"):
            write(
                self.folder / "progress.json",
                {
                    k: item[k]
                    for k in ("at", "event", "n", "step", "tool", "count")
                    if k in item
                },
            )

    def infer(self, d):
        if not len(self.todo):
            p = inputs(d, self.task, self.step, self.history)
            self.history = []
            self.n += 1
            m = R1(p, self.hands)
            for v, im in p["images"].items():
                f = self.folder / (v + ".tmp")
                f.write_bytes(im["image_data"])
                f.replace(f.with_suffix(".jpg"))
            self.log("decision", state=m.state(), history=len(p["history"]["images"]))
            if self.ctrl is None:
                self.ctrl = Controller(self.folder, m, self.log)
            name, args, packet = self.ctrl.act(m, p, self.n, None)
            if name == "finish":
                raise RuntimeError("Unexpected finish in native BEHAVIOR mode")
            self.todo = actions(packet)
            np.save(self.folder / f"action-{self.n:04}.npy", self.todo)
            timing = (
                {"base_timing": packet["base_timing"]}
                if "base_timing" in packet
                else {}
            )
            self.log("dispatched", tool=name, args=args, count=len(self.todo), **timing)
        elif self.step % 30 == 0:
            self.history.append(
                {"seconds": self.step // 30, "head": camera(d, "head", self.step)}
            )
        if int(d.get("__action_chunk_size__", 1)) < 1:
            raise ValueError("Empty action budget")
        take = min(
            len(self.todo), int(d.get("__action_chunk_size__", 1)), 30 - self.step % 30
        )
        a = self.todo[:take]
        self.todo = self.todo[take:]
        self.hands = {
            k: [float((a[-1, i] + 1) / 2)]
            for k, i in [("left_hand", 14), ("right_hand", 22)]
        }
        result = reply(a, d)
        self.step += take
        self.log("sent", count=take)
        return result

    def connection(self, c):
        c.send(msgpack.packb({}))
        for raw in c:
            with self.lock:
                try:
                    d = decode(raw)
                    if d.get("reset"):
                        if self.step:
                            raise ValueError(
                                "Unexpected second episode on isolated evaluator"
                            )
                        self.log("reset")
                        continue
                    if self.failed:
                        raise RuntimeError("Aborted attempt")
                    key = hashlib.sha256(raw).digest()
                    if c is not self.last_conn and self.sent and self.sent[0] == key:
                        out = self.sent[1]
                        self.log("reconnected")
                    else:
                        out = self.infer(d)
                        self.sent = (key, out)
                    self.last_conn = c
                except Exception as ex:
                    self.failed = True
                    traceback.print_exc()
                    write(
                        self.folder / "error.json",
                        {"reason": str(ex)[:350], "type": type(ex).__name__},
                    )
                    c.send("Policy error. See private log.")
                    return
            c.send(out)


def listen(folder, port, task):
    ep = Episode(folder, task)
    import signal

    def on_stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_stop)
    try:
        with ws(ep.connection, port) as server:
            (folder / "ready").touch()
            server.serve_forever()
    finally:
        if ep.ctrl is not None:
            ep.ctrl.close()
