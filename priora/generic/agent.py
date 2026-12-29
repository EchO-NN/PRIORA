"""Observation -> read-only checks -> proposed waypoints. Adapters own all I/O."""

import json
import math
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol

from .vision import View, image_item, locate, overlay


@dataclass(frozen=True)
class Observation:
    sequence: int
    state: dict
    views: dict[str, View]
    history: tuple[tuple[float, View], ...] = ()


@dataclass(frozen=True)
class Channel:
    size: int
    description: str


@dataclass(frozen=True)
class Plan:
    observation: int
    points: list[dict]
    finish: bool = False


@dataclass(frozen=True)
class ReadTool:
    name: str
    description: str
    properties: dict
    read: Callable[[Observation, dict], dict]


@dataclass(frozen=True)
class Adapter:
    instruction: str
    channels: dict[str, Channel]
    max_steps: int
    preflight: Callable[[Observation, Plan], bool]
    tracks: Callable[[Observation, Plan], dict] | None = None
    reads: tuple[ReadTool, ...] = ()
    allow_finish: bool = True


class Planner(Protocol):
    def start(self, instructions: str, tools: list[dict]) -> None: ...
    def call(self, items: list[dict], success: bool) -> tuple[str, dict]: ...
    def close(self) -> None: ...


def _obj(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def _compact(data):
    if isinstance(data, float):
        return round(data, 3) or 0.0
    if isinstance(data, (list, tuple)):
        return [_compact(item) for item in data]
    if isinstance(data, dict):
        return {k: _compact(item) for k, item in data.items()}
    return data


def _text(data):
    return {
        "type": "inputText",
        "text": json.dumps(_compact(data), allow_nan=False, separators=(",", ":")),
    }


def _tools(adapter):
    step = {"type": "integer", "minimum": 1, "maximum": adapter.max_steps}
    fields = {"steps": step}
    for name, channel in adapter.channels.items():
        if (
            not name
            or name == "steps"
            or type(channel.size) is not int
            or channel.size < 1
        ):
            raise ValueError("Invalid channel")
        fields[name] = {
            "type": "array",
            "items": {"type": "number"},
            "minItems": channel.size,
            "maxItems": channel.size,
            "description": channel.description,
        }
    points = {
        "type": "array",
        "items": _obj(fields, ["steps"]),
        "minItems": 1,
        "maxItems": adapter.max_steps,
    }
    view = {"type": "string"}
    uv = {
        "type": "array",
        "items": {"type": "integer", "minimum": 0},
        "minItems": 2,
        "maxItems": 2,
    }
    tools = []

    def add(name, description, **props):
        if any(t["name"] == name for t in tools) or "observation" in props:
            raise ValueError("Conflicting tool definition")
        schema = _obj({"observation": {"type": "integer", "minimum": 0}, **props})
        tools.append({"name": name, "description": description, "inputSchema": schema})

    add(
        "submit",
        "Propose one sequence of waypoints. Include steps and at least one channel at each point.",
        points=points,
    )
    if adapter.allow_finish:
        add("finish", "Report completion to the host without a motion command.")
    add(
        "triangulate",
        "Match a and optionally b in synchronized calibrated views. Each label identifies one physical point. b_minus_a_mm is the offset from a to b. Judge the estimate in metres using ray angle, ray gap in mm, pixel residual and one-pixel sensitivity (null if unstable).",
        matches={
            "type": "array",
            "minItems": 2,
            "items": _obj({"view": view, "a": uv, "b": uv}, ["view"]),
        },
    )
    if adapter.tracks is not None:
        add(
            "preview",
            "Project a candidate path onto a current view without executing it.",
            view=view,
            points=points,
        )
    for tool in adapter.reads:
        if tool.name in {"preview", "finish", "submit", "triangulate"}:
            raise ValueError("Reserved tool name")
        add(tool.name, tool.description, **tool.properties)
    return tools


class Agent(AbstractContextManager):
    """One planner session per episode. The host alone may dispatch a plan."""

    def __init__(self, adapter: Adapter, planner: Planner, task: str, *, max_calls=16):
        if (
            not adapter.channels
            or type(adapter.max_steps) is not int
            or adapter.max_steps < 1
            or type(max_calls) is not int
            or max_calls < 1
        ):
            raise ValueError("Expected motion channels and positive budgets")
        self.adapter, self.planner, self.task = adapter, planner, task
        self.max_calls, self.last, self.closed = max_calls, -1, False
        self.tools = _tools(adapter)
        self.by_name = {tool["name"]: tool["inputSchema"] for tool in self.tools}
        self.reads = {t.name: t.read for t in adapter.reads}

    def _plan(self, obs, points):
        if not isinstance(points, list) or not points:
            raise ValueError("Empty plan")
        total = 0
        for point in points:
            if (
                not isinstance(point, dict)
                or type(point.get("steps")) is not int
                or point["steps"] <= 0
            ):
                raise ValueError("Expected positive integer steps")
            total += point["steps"]
            if total > self.adapter.max_steps or len(point) < 2:
                raise ValueError("Empty waypoint or per-dispatch budget exceeded")
            for key in point.keys() - {"steps"}:
                channel = self.adapter.channels.get(key)
                values = point[key]
                if (
                    not channel
                    or not isinstance(values, list)
                    or len(values) != channel.size
                    or not all(
                        type(x) in (int, float) and math.isfinite(x) for x in values
                    )
                ):
                    raise ValueError(f"Invalid channel or target for {key}")
        plan = Plan(obs.sequence, points)
        if self.adapter.preflight(obs, plan) is not True:
            raise ValueError("The adapter did not approve this plan")
        return plan

    def _handle(self, obs, name, args):
        if (
            name not in self.by_name
            or not isinstance(args, dict)
            or set(args) != set(self.by_name[name]["properties"])
        ):
            raise ValueError("Unavailable tool or invalid fields")
        if type(args["observation"]) is not int or args["observation"] != obs.sequence:
            raise ValueError("Stale observation")
        if name == "finish":
            return Plan(obs.sequence, [], finish=True)
        if name == "submit":
            return self._plan(obs, args["points"])
        if name == "triangulate":
            return [_text(locate(obs.views, args["matches"]))]
        if name == "preview":
            plan = self._plan(obs, args["points"])
            return [overlay(obs.views[args["view"]], self.adapter.tracks(obs, plan))]
        return [
            _text(
                self.reads[name](
                    obs, {k: v for k, v in args.items() if k != "observation"}
                )
            )
        ]

    def decide(self, obs: Observation) -> Plan:
        if self.closed or type(obs.sequence) is not int or obs.sequence <= self.last:
            raise ValueError("Expected a fresh observation in an open episode")
        items = [_text({"observation": obs.sequence, "state": obs.state})]
        for when, past in obs.history:
            items.extend([_text({"history_seconds": when}), image_item(past.rgb)])
        for name, view in obs.views.items():
            items.extend(
                [
                    _text(
                        {
                            "view": name,
                            "width": view.rgb.shape[1],
                            "height": view.rgb.shape[0],
                            "capture_id": view.capture_id,
                            "calibrated": view.K is not None
                            and view.optical_to_reference is not None,
                        }
                    ),
                    image_item(view.rgb),
                ]
            )
        try:
            if self.last < 0:
                instructions = (
                    "Plan robot motion from current observations. Use only the listed tools. "
                    "Check alignment and revise a candidate when uncertain. Compare actual effects "
                    "with the goal after motion. A proposal does not prove execution. "
                    f"Each dispatch permits {self.adapter.max_steps} steps in total across its waypoints. "
                    "History is context only. Use current original image pixels [u,v]. Preview and triangulation never move the robot.\n"
                    + self.adapter.instruction
                )
                self.planner.start(instructions, self.tools)
                items.insert(0, _text({"task": self.task}))
            self.last = obs.sequence
            success = True
            for _ in range(self.max_calls):
                name, args = self.planner.call(items, success)
                try:
                    result = self._handle(obs, name, args)
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    items, success = [_text({"no_motion": str(exc)[:250]})], False
                    continue
                if isinstance(result, Plan):
                    if result.finish:
                        self.close()
                    return result
                items, success = result, True
            raise RuntimeError("No valid decision within the tool-call budget")
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self.closed:
            self.closed = True
            self.planner.close()

    def __exit__(self, *exc):
        self.close()
