"""One new main RGB per second. The session never resends earlier history."""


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
        self.start = self.end = 0
        self.samples = []
        self.now = 0.0

    def receive(self, p):
        """Expose separately recorded frames only at a normal decision boundary."""
        key = p.get("episode_idx"), p["prompt"]
        if self.key != key or p.get("episode_done"):
            self.__init__(self.backend)
            self.key = None if p.get("episode_done") else key
            p.pop("history", None)
            if self.backend == "mujoco":
                self.epoch = float(p.get("simulation_time", 0))
            self.now = 0.0
            p["control_seconds"] = 0.0
            return
        if self.backend == "mujoco":
            previous = self.now
            self.now = float(p["simulation_time"]) - self.epoch
            for row in (p.get("history") or {}).get("images", []):
                t = float(row["seconds"])
                if previous < t < self.now - 0.0005 and (
                    image := head({"images": row})
                ):
                    self.samples.append({"head": image, "seconds": round(t, 3)})
                    previous = t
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
        return

    def dispatch(self, packet, p):
        r = packet["result"]
        if r.get("episode_done"):
            return packet
        n = len(r["right_arm"]["values"])
        self.start = self.end
        self.end += n
        if self.backend == "mujoco":
            # Count dispatched rows, but keep sampling against simulation_time.
            return packet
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
