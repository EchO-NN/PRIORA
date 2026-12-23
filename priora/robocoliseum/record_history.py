"""Passive RGB sampler for MuJoCo's recorder, which lacks a history request field.

Run the installed runner as-is. Tap the main camera at the recording boundary,
never request another observation or call the policy between action rows.
"""

import sys
from io import BytesIO
from pathlib import Path

from PIL import Image


class MainSamples:
    def __init__(self):
        self.tick = 1
        self.frames = []

    def capture(self, images, step):
        # Native MuJoCo recorder receives one capture per action row and uses
        # the verified 1 ms physics clock, including motor time stretching.
        if step < self.tick * 1000 or images.get("head") is None:
            return
        self.tick = step // 1000 + 1
        frame = images["head"]
        buf = BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=95)
        self.frames.append(
            {
                "seconds": step / 1000,
                "head": {
                    "encoding": "JPEG",
                    "width": frame.shape[1],
                    "height": frame.shape[0],
                    "image_data": buf.getvalue(),
                },
            }
        )

    def take(self, params):
        if params.get("episode_start"):
            self.__init__()
            return
        if self.frames:
            # Omit the current observation if it coincides with the sample.
            now = params["simulation_time"]
            history = [f for f in self.frames if f["seconds"] < now - 0.0005]
            if history:
                params["history"] = {"images": history, "rate_hz": 1}
            self.frames = []


def main(argv):
    import geniesim_benchmark as g
    from geniesim_benchmark.backends.mujoco.rubik import runner
    from geniesim_benchmark.plugins.output_system.observations import (
        ObservationRecording,
    )

    samples = MainSamples()
    original_capture = ObservationRecording.capture
    original_infer = runner.WebsocketPolicy.infer

    def capture(recorder, frames, step, *args, **kw):
        samples.capture(frames, step)
        return original_capture(recorder, frames, step, *args, **kw)

    def infer(policy, payload):
        samples.take(payload["params"])
        return original_infer(policy, payload)

    conf = Path(g.__file__).resolve().parent / "config" / (argv[0] + ".yaml")
    ObservationRecording.capture = capture
    runner.WebsocketPolicy.infer = infer
    try:
        return runner.main(["--config", str(conf), *argv[1:]])
    finally:
        ObservationRecording.capture = original_capture
        runner.WebsocketPolicy.infer = original_infer


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
