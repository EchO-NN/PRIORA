"""Read-only episode replay. The HTTP layer never serves session files or arbitrary paths."""

import base64
import json
import os
import re
import struct
import subprocess
import threading
import time
from collections import defaultdict
from functools import lru_cache


def configure(root, tasks):
    global RUN, CACHE, TASKS
    RUN = root
    CACHE = root / ".replay"
    CACHE.mkdir(mode=0o700, exist_ok=True)
    TASKS = {r["uid"]: r for r in tasks}


LOCKS = defaultdict(threading.Lock)
CONVERT = threading.BoundedSemaphore(2)
JOBS = {}
VIEWS = ("head", "hand_left", "hand_right")


def read_state(uid):
    t = TASKS[uid]
    s = json.loads((RUN / uid / "status.json").read_text())
    key = s["attempt"]
    if not re.fullmatch(re.escape(uid) + r"-[a-f0-9]{10}", key):
        raise ValueError("bad id")
    d = RUN / uid / key
    if not d.is_dir() or d.is_symlink():
        raise FileNotFoundError()
    return t, s, d


def observations(line):
    obj = json.loads(line)
    items = (
        (obj.get("params") or {}).get("input")
        if obj.get("method") == "turn/start"
        else (obj.get("result") or {}).get("contentItems")
    )
    if not isinstance(items, list):
        return
    current = earlier = view = None
    for it in items:
        if not isinstance(it, dict):
            continue
        text = it.get("text", "")
        if text:
            m = re.match(r"CURRENT cameras at t=([0-9.]+) s", text)
            h = re.match(r"Earlier head RGB at t=(\d+) s", text)
            v = re.fullmatch(r"(head|hand_left|hand_right) \d+x\d+", text)
            if m:
                current = round(float(m[1]) * 30)
            earlier = int(h[1]) * 30 if h else None
            view = v[1] if v else None
        elif it.get("type") in ("image", "inputImage"):
            url = it.get("imageUrl") or it.get("url") or ""
            if url.startswith("data:image/jpeg;base64,"):
                if earlier is not None:
                    yield earlier, "head", url
                elif view and current is not None:
                    yield current, view, url
            earlier = view = None


@lru_cache(maxsize=18)
def index(d):
    return {"offset": 0, "frames": {}, "events": 0, "actions": []}


def refresh(d):
    ix = index(d)
    for filename, key in [("rpc_in.jsonl", "offset"), ("events.jsonl", "events")]:
        p = d / filename
        if not p.exists():
            continue
        with p.open("rb") as f:
            f.seek(ix[key])
            while True:
                start = f.tell()
                line = f.readline()
                if not line.endswith(b"\n"):
                    break
                ix[key] = f.tell()
                try:
                    if key == "offset":
                        if b"CURRENT cameras at t=" not in line:
                            continue
                        for step, view, url in observations(line):
                            ix["frames"].setdefault(step, {})[view] = start
                    else:
                        ev = json.loads(line)
                        if ev["event"] == "dispatched":
                            ix["actions"].append(
                                [ev["step"], ev["n"], ev["tool"], ev.get("count", 0)]
                            )
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
    return ix


def image(d, step, view):
    with LOCKS[d]:
        ix = refresh(d)
        offset = ix["frames"][step][view]
    with (d / "rpc_in.jsonl").open("rb") as f:
        f.seek(offset)
        for k, v, url in observations(f.readline()):
            if k == step and v == view:
                b = base64.b64decode(url.split(",", 1)[1], validate=True)
                if b.startswith(b"\xff\xd8"):
                    return b
    raise FileNotFoundError()


def acquire(t, d):
    name = f"{t['task']}_{t['instance']}_0.mp4"
    if not re.fullmatch("[a-zA-Z0-9_-]+[.]mp4", name):
        raise ValueError("non-standard recording name")
    return d / "eval/videos" / name


@lru_cache(maxsize=1)
def headers():
    # SPS/PPS from a finalized recording made by this exact 672x448 30Hz encoder.
    for ref in RUN.glob("*/**/eval/videos/*.mp4"):
        with ref.open("rb") as f:
            f.seek(max(0, ref.stat().st_size - 2500000))
            buf = f.read()
        i = buf.rfind(b"avcC")
        if i < 0:
            continue
        off = i + 10
        parts = []
        for _ in range(2):
            length = int.from_bytes(buf[off : off + 2], "big")
            parts.append(buf[off + 2 : off + 2 + length])
            off += length + 3
        if all(parts) and [b[0] & 31 for b in parts] == [7, 8]:
            return parts
    raise ValueError("no matching video header")


def repack(source, root, size):
    # An unclosed PyAV mp4 has no moov. Decode only complete AVCC NALs, in memory.
    out = root / "next.mp4"
    with source.open("rb") as f:
        buf = f.read(size)
    k = buf.find(b"mdat", 0, 256)
    if k < 4:
        raise ValueError("recording not started")
    total = int.from_bytes(buf[k - 4 : k], "big")
    if total and b"moov" in buf[k - 4 + total : k + total + 8]:
        out.write_bytes(buf)
    else:
        pos = k + 4
        stream = bytearray()
        for h in headers():
            stream += b"\x00\x00\x00\x01" + h
        last_frame = 0
        while pos + 4 <= len(buf):
            n = struct.unpack_from(">I", buf, pos)[0]
            pos += 4
            if not n or pos + n > len(buf):
                break
            stream += b"\x00\x00\x00\x01"
            if n >= 2 and (buf[pos] & 31) in (1, 5) and buf[pos + 1] & 128:
                last_frame = len(stream) - 4  # first_mb_in_slice=0
            stream += memoryview(buf)[pos : pos + n]
            pos += n
        if not last_frame:
            raise ValueError("Waiting for first frame")
        del stream[last_frame:]  # final access unit may still be missing slices
        subprocess.run(
            [
                "nice",
                "-n",
                "12",
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-xerror",
                "-y",
                "-threads",
                "2",
                "-f",
                "h264",
                "-r",
                "30",
                "-i",
                "pipe:0",
                "-an",
                "-threads",
                "2",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                "-g",
                "30",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ],
            input=stream,
            timeout=120,
            stderr=subprocess.PIPE,
            check=True,
        )
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate",
                "-of",
                "json",
                str(out),
            ],
            timeout=10,
        )
    )["streams"][0]
    frames = int(info["nb_frames"])
    if (info["width"], info["height"], info["avg_frame_rate"]) != (
        672,
        448,
        "30/1",
    ) or frames < 1:
        raise ValueError("video format")
    return out, frames


def sync_movie(t, s, d, root, job):
    try:
        with CONVERT:
            root.mkdir(mode=0o700, exist_ok=True)
            src = acquire(t, d)
            size = src.stat().st_size
            if size < 1024:
                return
            done = s["state"] == "done"
            if job.get("size") == size and not done:
                return
            f, frames = repack(src, root, size)
            dest = root / (str(size) + ".mp4")
            f.replace(dest)
            job.update(size=size, frames=frames, done=done, error=False)
            if done:
                (root / "complete").touch()
            for old in sorted(
                root.glob("[0-9]*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True
            )[3:]:
                old.unlink(missing_ok=True)
            # Bound the private cache. Source recordings and episode logs are never touched.
            cached = sorted(
                (p.stat().st_mtime, p.stat().st_size, p)
                for p in CACHE.glob("*/*")
                if p.is_file()
            )
            used = sum(b for _, b, _ in cached)
            for stamp, b, p in cached:
                if used < 4 * 2**30:
                    break
                if time.time() - stamp < 300 or JOBS.get(p.parent.name, {}).get("busy"):
                    continue
                if re.fullmatch(r"\d+\.mp4", p.name):
                    p.unlink(missing_ok=True)
                    used -= b
                    JOBS.pop(p.parent.name, None)
                    (p.parent / "complete").unlink(missing_ok=True)
    except (
        OSError,
        ValueError,
        subprocess.SubprocessError,
        KeyError,
        IndexError,
    ) as exc:
        job["error"] = True
        if not isinstance(exc, FileNotFoundError):
            print("Replay", d.name, type(exc).__name__, flush=True)
    finally:
        job.update(busy=False, checked=time.monotonic())


def info(t, s, d):
    with LOCKS[d]:
        ix = refresh(d)
        frames = [[n, len(v) == 3] for n, v in sorted(ix["frames"].items())]
        job = JOBS.setdefault(d.name, {})
        if (
            not job.get("busy")
            and not job.get("done")
            and time.monotonic() - job.get("checked", 0) > 9
            and s.get("step", 0) > 0
        ):
            job["busy"] = True
            threading.Thread(
                target=sync_movie, args=(t, s, d, CACHE / d.name, job), daemon=True
            ).start()
        return {
            "id": d.name,
            "frames": frames,
            "actions": ix["actions"][:],
            "video": job.get("size"),
            "length": job.get("frames", 0),
            "final": job.get("done", False),
            "error": job.get("error", False),
        }


def stream(h, path):
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        rng = h.headers.get("Range")
        a, b = 0, size - 1
        if rng:
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", rng)
            if not match:
                return h.send_error(416)
            a = int(match[1])
            b = min(int(match[2] or b), b)
            if a > b:
                return h.send_error(416)
        h.send_response(206 if rng else 200)
        h.send_header("Accept-Ranges", "bytes")
        if rng:
            h.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        h.send_header("Content-Length", str(b - a + 1))
        h.send_header("Content-Type", "video/mp4")
        h.send_header("Cache-Control", "private, max-age=300")
        h.end_headers()
        f.seek(a)
        while a <= b:
            data = f.read(min(256 * 1024, b - a + 1))
            if not data:
                break
            h.wfile.write(data)
            a += len(data)


def handle(h, url):
    try:
        m = re.fullmatch(
            r"/player/(\d{3}-\d{1,2})/(info|frame/(\d+)/(head|hand_left|hand_right)|video/(\d+)\.mp4)",
            url,
        )
        if not m:
            return h.send_error(404)
        t, s, d = read_state(m[1])
        if m[5]:
            return stream(h, CACHE / d.name / (m[5] + ".mp4"))
        if m[3]:
            data = image(d, int(m[3]), m[4])
            mime = "image/jpeg"
        else:
            data = json.dumps(info(t, s, d)).encode()
            mime = "application/json"
        h.send_response(200)
        h.send_header("Content-Type", mime)
        h.send_header("Content-Length", str(len(data)))
        h.send_header(
            "Cache-Control",
            "no-store" if mime == "application/json" else "private, max-age=120",
        )
        h.end_headers()
        h.wfile.write(data)
    except (BrokenPipeError, ConnectionResetError):
        pass
    except (KeyError, OSError, ValueError):
        h.send_error(404)
