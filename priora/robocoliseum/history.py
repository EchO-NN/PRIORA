"""One new main RGB per second. The session never resends earlier history."""

import math


def stride(start, length, backend):
    """The public history interval resets every chunk. Match the episode clock.

    Use exact ticks where possible, otherwise nearest within one control step to
    avoid forcing a render at every physics step for a misaligned long chunk.
    """
    hz = 60 if backend == "newton" else 30
    shift = int(backend == "newton")  # collects after the zero-based index
    ticks = range(hz - start % hz, length, hz)
    if not ticks:
        return 0
    for tolerance in (0, 1):
        for d in range(hz, 2, -1):
            if all(
                min((k - shift) % d, d - (k - shift) % d, k, length - k) <= tolerance
                for k in ticks
            ):
                return d
    return 1


def head(p):
    h = p.get("images", {}).get("head")
    return h if h and h.get("encoding") == "JPEG" and h.get("image_data") else None


class History:
    def __init__(self, backend):
        self.backend = backend
        self.hz = 60 if backend == "newton" else 30
        self.key = None
        self.pending = None
        self.start = self.end = 0
        self.samples = []
        self.tick = 1
        self.now = 0.0

    def receive(self, p):
        """Return a pending MuJoCo continuation, or expose new history for a decision."""
        key = p.get("episode_idx"), p["prompt"]
        if self.key != key or p.get("episode_done"):
            self.__init__(self.backend)
            self.key = None if p.get("episode_done") else key
            p.pop("history", None)
            if self.backend == "mujoco":
                self.epoch = float(p.get("simulation_time", 0))
            self.now = 0.0
            p["control_seconds"] = 0.0
            return None
        if self.backend == "mujoco":
            self.now = float(p["simulation_time"]) - self.epoch
            if self.pending:
                if self.now >= self.tick - 0.001:
                    if image := head(p):
                        self.samples.append(
                            {"head": image, "seconds": round(self.now, 3)}
                        )
                    self.tick = math.floor(self.now + 0.001) + 1
                return self.split(self.pending, p)
            self.tick = max(self.tick, math.floor(self.now + 0.001) + 1)
        else:
            self.now = self.end / self.hz
            history = p.get("history") or {}
            frames = history.get("images", [])
            d = history.get("interval") or 0
            shift = int(self.backend == "newton")
            candidates = [
                (self.start + i * d + shift, head({"images": row}))
                for i, row in enumerate(frames, 1)
            ]
            candidates = [
                (k, im) for k, im in candidates if im and self.start < k < self.end
            ]
            for k in range(
                self.start + self.hz - self.start % self.hz, self.end, self.hz
            ):
                # No duplicate images at boundaries, which GPT already sees live.
                t, img = min(
                    [(self.start, None), (self.end, None), *candidates],
                    key=lambda pair: abs(pair[0] - k),
                )
                if img and abs(t - k) <= 1:
                    self.samples.append({"head": img, "seconds": round(t / self.hz, 3)})
        p["control_seconds"] = round(self.now, 3)
        p["history"] = {"images": self.samples, "rate_hz": 1}
        self.samples = []
        return None

    def dispatch(self, packet, p):
        r = packet["result"]
        if r.get("episode_done"):
            return packet
        if self.backend == "mujoco":
            return self.split(packet, p)
        n = len(r["right_arm"]["values"])
        self.start = self.end
        self.end += n
        interval = stride(self.start, n, self.backend)
        if interval:
            if self.backend == "isaac":
                r["history"] = {
                    "interval": interval,
                    "resolution": {"hand_left": [16, 12], "hand_right": [16, 12]},
                }
            else:
                r["hist_frame_interval"] = interval
        return packet

    def split(self, packet, p):
        # MuJoCo rejects hist_frame_interval. Pause for RGB only, stream the
        # remaining already-approved joint rows unchanged, without calling GPT.
        contract = p["action_contract"]
        rate = contract["control_hz"] / contract["action_time_scale"]
        count = max(1, math.ceil((self.tick - self.now) * rate - 1e-6))
        r = packet["result"]
        if count >= len(r["right_arm"]["values"]):
            self.pending = None
            return packet
        first, rest = {}, {}
        for k, v in r.items():
            if k in ("left_arm", "right_arm"):
                first[k] = {**v, "values": v["values"][:count]}
                rest[k] = {**v, "values": v["values"][count:]}
            elif k in ("left_effector", "right_effector"):
                first[k], rest[k] = v[:count], v[count:]
            else:
                raise ValueError("Unexpected MuJoCo action channel")
        self.pending = {"result": rest}
        return {"result": first}
