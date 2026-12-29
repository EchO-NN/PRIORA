"""Offline reference adapter. The demo never connects to a robot or model."""

import argparse
import json
from dataclasses import asdict

import cv2
import numpy as np

from .agent import Adapter, Agent, Channel, Observation
from .vision import View


def scene(sequence, tip):
    views = {}
    for name, x, u in (("front", 0, 160), ("side", 0.1, 120)):
        rgb = np.zeros((240, 320, 3), np.uint8)
        cv2.circle(rgb, (u, 120), 6, (255, 255, 255), -1)
        transform = np.eye(4)
        transform[0, 3] = x
        K = np.array([[200.0, 0, 160], [0, 200, 120], [0, 0, 1]])
        views[name] = View(rgb, f"capture-{sequence}", K, transform)
    return Observation(sequence, {"tip": tip}, views)


def sample_adapter():
    def preflight(obs, plan):
        return all(
            np.linalg.norm(p["tip"]) <= 1 and p["tip"][2] > 0 for p in plan.points
        )

    def tracks(obs, plan):
        return {"tip": [obs.state["tip"]] + [p["tip"] for p in plan.points]}

    return Adapter(
        "Offline Cartesian example. The reference frame is the front camera.",
        {"tip": Channel(3, "Absolute XYZ in metres.")},
        max_steps=32,
        preflight=preflight,
        tracks=tracks,
    )


class ExamplePlanner:
    """Scripted calls for an interface check. No benchmark policy."""

    def start(self, instructions, tools):
        self.index = 0

    def call(self, items, success):
        if not success:
            raise RuntimeError(items[0]["text"])
        self.index += 1
        if self.index == 1:
            return "triangulate", {
                "observation": 0,
                "matches": [
                    {"view": "front", "a": [160, 120]},
                    {"view": "side", "a": [120, 120]},
                ],
            }
        if self.index == 2:
            self.estimate = json.loads(items[0]["text"])
            self.points = [{"steps": 10, "tip": self.estimate["a"]["xyz_m"]}]
            return "preview", {"observation": 0, "view": "front", "points": self.points}
        if self.index == 3:
            self.preview = items[0]["imageUrl"].startswith("data:image/jpeg;base64,")
            return "submit", {"observation": 0, "points": self.points}
        return "finish", {"observation": 1}

    def close(self):
        pass


def main(argv=None):
    argparse.ArgumentParser(prog="priora generic", description=__doc__).parse_args(argv)
    planner = ExamplePlanner()
    with Agent(
        sample_adapter(), planner, "Align the virtual tip with the dot."
    ) as agent:
        plan = agent.decide(scene(0, [-0.15, 0.1, 0.5]))
        # Only the host can supply the next observation. Here it is synthetic.
        end = agent.decide(scene(1, plan.points[-1]["tip"]))
    print(
        json.dumps(
            {
                "mode": "offline",
                "estimate": planner.estimate,
                "preview": planner.preview,
                "plan": asdict(plan),
                "finish": end.finish,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
