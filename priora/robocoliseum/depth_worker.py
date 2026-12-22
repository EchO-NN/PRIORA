"""Lazy local Depth Pro 2-H process. Accept only RGB JPEG and measured focal length."""

import contextlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def infer():
    import torch
    from depth_pro_2.model import DepthPro2, to_normalized_tensor
    from safetensors.torch import load_file

    weights = Path("DepthPro2-H")
    dev = torch.device("cuda:0")
    with torch.device(dev):
        model = DepthPro2(
            **json.loads((weights / "config.json").read_text()),
            precision=torch.bfloat16,
        )
    model.load_state_dict(
        load_file(str(weights / "model.safetensors"), device="cpu"), strict=True
    )
    model.eval()
    with torch.inference_mode():
        while line := sys.stdin.buffer.readline():
            req = json.loads(line)
            jpeg = sys.stdin.buffer.read(req["length"])
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            z = (
                model.infer(to_normalized_tensor(rgb, dev), f_px=float(req["fx"]))[
                    "depth"
                ]
                .float()
                .cpu()
                .numpy()
            )
            if z.shape != img.shape[:2]:
                raise RuntimeError("Depth shape mismatch")
            sys.__stdout__.buffer.write(z.astype("<f4").tobytes())
            sys.__stdout__.buffer.flush()
            del z, rgb, img
            torch.cuda.empty_cache()


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        infer()
