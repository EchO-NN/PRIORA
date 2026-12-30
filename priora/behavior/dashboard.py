import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import replay

PACKAGE = Path(__file__).parent


def read(p):
    try:
        return json.loads(p.read_text())
    except (ValueError, OSError):
        return {}


def summary(root, t):
    d = root / t["uid"]
    s = read(d / "status.json")
    if not s or s.get("state") == "queued":
        return dict(t, state="queued")
    folder = d / s["attempt"]
    u = read(folder / "usage.json")
    if s["state"] in ("thinking", "running", "launching"):
        p = read(folder / "progress.json")
        if p:
            s.update(p)
            s["state"] = {
                "decision": "thinking",
                "read": "thinking",
                "rejected": "thinking",
                "holding": "holding",
            }.get(p["event"], "running")
    r = read(d / "result.json")
    if r:
        s.update(
            q=r["q_score"]["final"],
            q_source="native",
            success=r["success"],
            step=r["steps"],
        )
    return dict(
        t,
        **{
            k: s.get(k)
            for k in (
                "lane",
                "tier",
                "gpu",
                "n",
                "step",
                "state",
                "event",
                "attempt",
                "at",
                "success",
                "q",
                "q_source",
                "tool",
                "start",
                "updated",
            )
        },
        tokens=u.get("totalTokens"),
        img=(folder / "head.jpg").exists(),
        native=bool(r),
        adjudication=s.get("adjudication") if not r else None,
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlsplit(self.path).path
        root, tasks = self.server.root, self.server.tasks
        if u.startswith("/player/"):
            return replay.handle(self, u)
        if u in ("/replay", "/replay/"):
            data = (PACKAGE / "replay.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif u == "/":
            data = (PACKAGE / "board.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif u == "/data":
            data = json.dumps(
                dict(now=time.time(), rows=[summary(root, t) for t in tasks])
            ).encode()
            mime = "application/json"
        elif m := re.fullmatch(
            r"/view/([0-9]{3}-[0-9]{1,2})/(head|hand_left|hand_right)", u
        ):
            d = root / m[1]
            s = read(d / "status.json")
            f = d / s.get("attempt", "") / (m[2] + ".jpg")
            if not f.is_file():
                return self.send_error(404)
            data = f.read_bytes()
            mime = "image/jpeg"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass


def serve(root, port):
    tasks = read(root / "manifest.json")
    replay.configure(root, tasks)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.tasks = tasks
        server.root = root
        print(f"http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()
