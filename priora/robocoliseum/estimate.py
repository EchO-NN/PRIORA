"""Episode-local depth worker. The first pixel request loads the weights."""

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .catalog import ROOT
from .robot_depth import correct, render
from .vision import camera

WEIGHTS = Path(os.getenv("RUA_DEPTH_ROOT", ROOT / "weights")).expanduser().resolve()
PYTHON = os.getenv("RUA_DEPTH_PYTHON", sys.executable)


class Estimator:
    def __init__(self, folder, *, links=None):
        self.links = links
        self.folder = folder
        self.proc = None
        self.current = None
        self.cache = {}

    def start(self):
        if not (WEIGHTS / "DepthPro2-H/model.safetensors").is_file():
            raise FileNotFoundError("Depth Pro 2-H unavailable")
        env = {
            **{
                k: os.environ[k]
                for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
                if k in os.environ
            },
            "PATH": os.environ["PATH"],
            "HOME": str(Path.home()),
            "PYTHONPATH": str(WEIGHTS / "dep") + ":" + str(WEIGHTS / "apple/src"),
            "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "3",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "2",
        }
        with (self.folder / "depth_worker.log").open("ab") as err:
            self.proc = subprocess.Popen(
                [str(PYTHON), str(Path(__file__).with_name("depth_worker.py"))],
                env=env,
                cwd=WEIGHTS,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                bufsize=0,
            )

    def predict(self, jpeg, fx, shape):
        if path := os.environ.get("RUA_DEPTH_SOCKET"):
            from .shared_depth import predict

            return predict(path, jpeg, fx, shape)
        if self.proc is None:
            self.start()
        msg = json.dumps({"fx": float(fx), "length": len(jpeg)}).encode() + b"\n" + jpeg
        remaining = memoryview(msg)
        while remaining:
            remaining = remaining[os.write(self.proc.stdin.fileno(), remaining) :]
        fd = self.proc.stdout.fileno()
        size = 4 * int(np.prod(shape))
        buf = bytearray()
        deadline = time.monotonic() + 60
        while len(buf) < size:
            if not select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
                self.close()
                raise TimeoutError("Depth Pro 2 timed out")
            chunk = os.read(fd, size - len(buf))
            if not chunk:
                self.close()
                raise ValueError("Depth Pro 2 unavailable. Use RGB only.")
            buf.extend(chunk)
        return np.frombuffer(buf, dtype="<f4").reshape(shape)

    def get(self, robot, p, name):
        K, T, d = camera(p, name)
        if self.current is not p:
            self.cache.clear()
            self.current = p
        if name not in self.cache:
            im = p["images"][name]
            t = time.monotonic()
            pred = self.predict(im["image_data"], K[0, 0], (im["height"], im["width"]))
            ref = render(robot, p["states"], K, T, d, pred.shape, links=self.links)
            values, info = correct(pred, ref)
            info.update(
                seconds=round(time.monotonic() - t, 3),
                view=name,
                snapshot=im["snapshot_id"],
            )
            with (self.folder / "depth.jsonl").open("a") as f:
                print(json.dumps(info), file=f)
            self.cache[name] = (values, info)
        return self.cache[name]

    def close(self):
        if self.proc is not None:
            worker = self.proc
            self.proc = None
            worker.stdin.close()
            try:
                worker.wait(timeout=4)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
            worker.stdout.close()
        self.current = None
        self.cache.clear()
