"""Local ChatGPT-account policy. Only simulator observations enter this episode."""

import json
import os
import time
from pathlib import Path

from . import vision
from .actions import FINISH_HOLD_STEPS
from .estimate import Estimator

MODEL = os.getenv("PRIORA_MODEL", "gpt-6.3-astra")
EFFORT = os.getenv("PRIORA_EFFORT", "xhigh")
HAND_GUIDE = """
For Wuji only, EEF is the palm surface center and orientation in the observation.
Use preview_hand to shape one or both hands. This is an isolated kinematic URDF view, not contact evidence or a simulation. Inspect the palm and thumb-side views, pad positions and scene. Revise individual fingers with from_pose until suitable. Each preview returns a new ID, e.g. H1-1. Only after review, use that ID as left_hand or right_hand in a motion waypoint for the same side. You can use different IDs at successive waypoints. Only named hands change. Omit hand fields to hold prior commands. IDs expire on movement. Keep the distinction between measured and commanded joints. Hand previews may be repeated independently of the single trajectory preview."""
GUIDE = """You control a simulated robot. Follow only the current instruction. Use one motion tool at a time and check the returned fresh observation. Finish when done. Do not use the shell, network, files, or outside information. Use no learned action policy.
The base layer only moves and turns the chassis. Use it only if drive_base is offered. Keep necessary grasps across moves. Base motion changes the reference frame; reacquire all spatial targets from the new view. write_upper holds the chassis still. For coordinated motion, use move_together with one base delta and simultaneous upper waypoints. Each EEF target is relative to the moving base at its step. Its path in the initial frame is the base translation plus the yaw-rotated arm position. Never add the base delta to the arm input. A combined preview is approximate because the base servo may lag. Never queue an upper action on an old snapshot. A command does not guarantee the target was reached.
All XYZ are metres in the current base_link, x forward, y left, z up. RPY is extrinsic xyz degrees. Use EEF waypoints for Cartesian targets or joint mode for direct joint control. If eef_frame is given, EEF positions, orientations and previews use that named frame. Otherwise EEF refers to the reported tool frame, which may differ from the fingertips. Pixel locations use the stated original image dimensions. Depth is estimated on demand from RGB by Depth Pro 2-H and corrected using visible robot geometry from URDF. No simulator depth. Estimates can be inaccurate, especially near edges, occlusions or far from the robot. Prefer visual trajectory checks for alignment. Missing calibration or insufficient robot anchors means no XYZ. Use measured state and images. Do not infer success from a gripper command. Keep motion smooth and avoid collisions. Use sparse waypoints. Use the view calibration and current EEF to plan efficiently. Batch all needed pixels and matches in ONE spatial_query per observation. Passive triangulation is optional at any stage, especially for fine alignment. Each matched feature must be clear in at least two current views. Skip it if the result would not change your next action. A separate query costs another model response. Never move an arm, camera or base, wait or request another observation for triangulation. If unavailable, continue from existing evidence. One optional preview per observation. Then commit a useful motion. Do not repeatedly probe the scene. You can combine multiple related waypoints into one action. Never assume a tool can see through occlusions. No extra text is needed."""


def obj(props, required=None):
    return {
        "type": "object",
        "properties": props,
        "required": list(props) if required is None else required,
        "additionalProperties": False,
    }


def specs(m, p):
    num = {"type": "number"}
    steps = {"type": "integer", "minimum": 1, "maximum": m.cap}
    obs = {"type": "integer", "minimum": 1}

    def tool(name, desc, **params):
        return {
            "name": name,
            "description": desc,
            "inputSchema": obj(dict(observation=obs, **params)),
        }

    fields = {"steps": steps}
    for k, v in m.q.items():
        if m.h == 20 and k.endswith("_hand"):
            fields[k] = {
                "type": "string",
                "description": "Reviewed preview_hand ID for this hand and observation. Omit to hold.",
            }
            continue
        lengths = [len(v)]
        if m.pose and k.endswith("_arm"):
            lengths += [3, 6]
        fields[k] = {
            "type": "array",
            "items": num,
            "minItems": min(lengths),
            "maxItems": max(lengths),
        }
    points = {
        "type": "array",
        "items": obj(fields, ["steps"]),
        "minItems": 1,
        "maxItems": m.cap,
    }
    modes = ["eef", "joint"] if m.pose else ["joint"]
    arm_help = "joint: absolute joint angles in radians."
    if m.pose:
        origin = (
            "palm surface center"
            if m.h == 20
            else "each gripper center"
            if m.chains
            else "tool"
        )
        arm_help = (
            f"eef: {origin} [x,y,z] metres (keep orientation) or [x,y,z,roll,pitch,yaw] "
            "with angles in degrees. " + arm_help
        )
    views = vision.views(p)
    wrists = [
        f"hand_{side} moves with {side}_arm"
        for side in ("left", "right")
        if f"hand_{side}" in views and f"{side}_arm" in fields
    ]
    if wrists:
        arm_help += (
            " " + ". ".join(wrists) + ". "
            "Keep manipulation on the specified arm. If visibility is poor and the "
            "instruction permits, an idle wrist may inspect an occlusion for the task only, never for triangulation. "
            "Avoid contact, blocking other views or crossing the working arm's path. "
            "Check the returned image and stop repositioning once clear."
        )
    tools = [
        tool(
            "write_upper",
            arm_help
            + (
                " Finger changes require a preview_hand ID."
                if m.h == 20
                else " Hand vectors as stated in observation."
            )
            + (
                " Head and waist use joint radians."
                if "head" in fields or "waist" in fields
                else ""
            )
            + " Omit unchanged channels. Total steps <= max_steps. Returns fresh observation.",
            mode={"type": "string", "enum": modes},
            points=points,
        ),
        tool(
            "finish",
            f"Finish when complete or unable to proceed. The controller holds the current pose and gripper commands for {FINISH_HOLD_STEPS} control steps before ending, unless the environment ends earlier.",
            reason={"type": "string"},
        ),
    ]
    if m.h == 20:
        from .wuji import FINGERS

        finger = {"type": "array", "minItems": 4, "maxItems": 4, "items": num}
        patch = obj(
            {"from_pose": {"type": "string"}, **{f: finger for f in FINGERS}}, []
        )
        preview = tool(
            "preview_hand",
            "No motion. Render one or both isolated hands. Supply any named fingers as 4 absolute joint radians each, e.g. right_hand={index:[0.5,0,0.6,0.3]}. Other fingers keep the held command or the same-side from_pose ID. Inspect, repeat to refine, then use the ID on the corresponding waypoint. Cross marks projected palm center.",
            left_hand=patch,
            right_hand=patch,
        )
        preview["inputSchema"]["required"] = ["observation"]
        tools.append(preview)
    if m.mobile:
        tools.append(
            tool(
                "drive_base",
                "Relative planar move in current base frame. dx forward metres, dy left metres, yaw_deg counterclockwise. Upper joints and grasp commands held. One goal over steps.",
                dx=num,
                dy=num,
                yaw_deg=num,
                steps=steps,
            )
        )
        delta = obj({"dx": num, "dy": num, "yaw_deg": num})
        tools.append(
            tool(
                "move_together",
                "Simultaneous base and upper motion. One planar base target dx,dy (metres), yaw_deg (degrees) from start, lasting the SUM of steps in points. EEF XYZ/RPY are in the moving base frame. Use a single shared timeline.",
                base=delta,
                mode={"type": "string", "enum": modes},
                points=points,
            )
        )
    if not m.native and vision.supported(p, vision.camera):
        pixels = {
            "type": "array",
            "minItems": 1,
            "maxItems": 64,
            "items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "integer"},
            },
        }
        sample = obj(
            {
                "view": {"type": "string"},
                "pixels": pixels,
                "a": pixels["items"],
                "b": pixels["items"],
            },
            ["view"],
        )
        tools.append(
            tool(
                "spatial_query",
                "One read per observation. Bundle current views, original [u,v]. "
                "pixels: 1-64 independent Depth Pro 2-H + URDF surface queries. "
                "Optional a (moving feature), b (target feature): give each visible "
                "point once per view, same physical point per label. Omit hidden points. "
                "Two or more simultaneous views per label allow passive triangulation. "
                "b_minus_a_mm is a base_link offset, not a motion. Never move for a match.",
                samples={
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 3,
                    "items": sample,
                },
            )
        )
    if m.pose and not m.native and vision.supported(p, vision.camera):
        tools.append(
            tool(
                "preview_upper",
                "Preview EEF origins in current calibrated view. Left cyan, right orange. Cross marks final origin. No execution or IK. Assumes current camera pose.",
                view={"type": "string"},
                points=points,
            )
        )
        if m.mobile:
            schema = tools[-1]["inputSchema"]
            schema["properties"]["base"] = delta
            tools[-1]["description"] += (
                " Optional base for move_together shows composed arm and base motion in the starting view."
            )
    return tools


def hand_image(hands, label):
    from .hand_render import render

    return {"type": "inputImage", "imageUrl": vision.data_uri(render(hands, label))}


def observation(m, p, n, remaining):
    state = m.state()
    if "control_seconds" in p:
        state["control_seconds"] = p["control_seconds"]
    state.update(
        observation=n,
        remaining_chunks=remaining,
        estimated_depth_views=vision.supported(p, vision.camera)
        if not m.native
        else [],
        calibrated_views=vision.supported(p, vision.camera),
        held_hand_commands={
            k: v.tolist() for k, v in m.holds.items() if v is not m.q[k]
        },
    )
    state["cameras"] = {}
    for name in state["calibrated_views"]:
        K, T, _d = vision.camera(p, name)
        state["cameras"][name] = {
            "fx_fy_cx_cy": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
            "optical_to_base": T[:3],
            "optical_axes": "right down forward",
        }
    if m.contract.get("bounds") is not None:
        state["bounds_in_native_order"] = m.contract["bounds"]
    from .actions import clean

    items = [
        {"type": "inputText", "text": json.dumps(clean(state), separators=(",", ":"))}
    ]
    for frame in (p.get("history") or {}).get("images", []):
        if "seconds" not in frame or "head" not in frame:
            continue
        items.extend(
            [
                {
                    "type": "inputText",
                    "text": f"Earlier head RGB at t={frame['seconds']} s (history only)",
                },
                {
                    "type": "inputImage",
                    "imageUrl": vision.data_uri(frame["head"]["image_data"]),
                },
            ]
        )
    if "control_seconds" in p:
        items.append(
            {
                "type": "inputText",
                "text": f"CURRENT cameras at t={p['control_seconds']} s. Use these for action and pixel queries.",
            }
        )
    for k, img in vision.views(p).items():
        items.extend(
            [
                {"type": "inputText", "text": f"{k} {img['width']}x{img['height']}"},
                {"type": "inputImage", "imageUrl": vision.data_uri(img["image_data"])},
            ]
        )
    if m.h == 20 and n == 1:
        items.append(
            hand_image({k: m.q[k] for k in ("left_hand", "right_hand")}, "MEASURED")
        )
    return items


def decide(m, p, n, name, args, estimator=None):
    args = dict(args)
    rev = args.pop("observation", None)
    if type(rev) is not int or n != rev:
        raise ValueError(f"Stale observation. Use observation {n}.")
    if m.h == 20 and name in (
        "preview_hand",
        "preview_upper",
        "write_upper",
        "move_together",
    ):
        from .actions import clean
        from .wuji import Drafts, pads

        if m.drafts is None or m.drafts.n != n:
            m.drafts = Drafts(m, n)
        if name == "preview_hand":
            token, hands = m.drafts.prepare(args)
            result = {
                "pose": token,
                "observation": n,
                "pads_in_palm_m": {k: pads(k, q) for k, q in hands.items()},
            }
            image = hand_image(hands, "PREVIEW   /   " + token)
            m.drafts.targets[token] = hands
            return None, [
                {
                    "type": "inputText",
                    "text": json.dumps(clean(result), separators=(",", ":")),
                },
                image,
            ]
        args["points"] = m.drafts.resolve(args["points"])
    if name == "drive_base":
        return m.drive(**args), None
    if name == "move_together":
        return m.together(**args), None
    if name == "write_upper":
        return m.upper(**args), None
    if name == "finish":
        return m.hold(FINISH_HOLD_STEPS), None
    if name == "spatial_query":
        samples = args["samples"]
        if not isinstance(samples, list) or not 1 <= len(samples) <= 3:
            raise ValueError("Use one set per camera")
        if m.native:
            raise ValueError("No calibrated spatial query available")
        if not all(
            isinstance(sample, dict)
            and isinstance(sample.get("view"), str)
            and ("pixels" in sample or "a" in sample or "b" in sample)
            for sample in samples
        ):
            raise ValueError("Expected a current view with pixels, a or b")
        data = []
        if any("a" in sample or "b" in sample for sample in samples):
            from .triangulation import alignment

            if len({sample["view"] for sample in samples}) != len(samples):
                raise ValueError("Use one entry per current view for matched points")
            data.append(alignment(p, samples))
        for sample in samples:
            if "pixels" not in sample:
                continue
            if estimator is None:
                raise ValueError("No calibrated depth estimator available")
            view = sample["view"]
            pixels = sample["pixels"]
            if not isinstance(pixels, list) or not 1 <= len(pixels) <= 64:
                raise ValueError("Use 1-64 pixels")
            vision.camera(p, view)
            record = {"view": view, "xyz_m": [None] * len(pixels)}
            try:
                values, meta = estimator.get(m.route["robot"], p, view)
            except (OSError, RuntimeError, KeyError, ValueError) as exc:
                record.update(status="depth_unavailable", error=type(exc).__name__)
            else:
                record.update(source=meta["source"], calibrated=meta["calibrated"])
                if meta["calibrated"]:
                    pts = vision.query(p, view, pixels, values=values)
                    record["xyz_m"] = [row["xyz_m"] for row in pts]
                else:
                    record["status"] = "insufficient_robot_anchors"
            data.append(record)
        return None, [
            {"type": "inputText", "text": json.dumps(data, separators=(",", ":"))}
        ]
    if name == "preview_upper":
        return None, [{"type": "inputImage", "imageUrl": vision.preview(m, p, **args)}]
    raise ValueError("Tool unavailable")


def toml_value(value):
    if isinstance(value, dict):
        return (
            "{ "
            + ", ".join(json.dumps(k) + " = " + toml_value(v) for k, v in value.items())
            + " }"
        )
    return json.dumps(value)


def transport(folder):
    agent = folder / "work"
    agent.mkdir(parents=True)
    from ..robodojo.skill.transport import StdioAppServer

    if os.getenv("PRIORA_BASE_URL"):
        raise ValueError(
            "This controller uses Codex account login. Unset PRIORA_BASE_URL."
        )
    cfg = {
        "model": MODEL,
        "model_provider": "openai",
        "model_reasoning_effort": EFFORT,
        "forced_login_method": "chatgpt",
        "sqlite_home": str(folder / "runtime_db"),
        "log_dir": str(folder / "runtime_logs"),
        "default_permissions": "rollout_agent",
        "permissions.rollout_agent.extends": ":workspace",
        "permissions.rollout_agent.filesystem": {str(agent): "write"},
        "features.shell_tool": False,
        "features.view_image": False,
        "features.memories": False,
        "memories.generate_memories": False,
        "memories.use_memories": False,
        "web_search": "disabled",
    }
    if url := os.getenv("PRIORA_CODEX_OVERLOAD_FIX_URL"):
        cfg["openai_base_url"] = url
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "PATH",
            "HOME",
            "USER",
            "LOGNAME",
            "LANG",
            "TZ",
            "CODEX_HOME",
            "SSL_CERT_FILE",
            "NODE_EXTRA_CA_CERTS",
        )
        or k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
    }
    env.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    argv = ["codex", "app-server", "--stdio", "--strict-config"]
    for k, v in cfg.items():
        argv += ["-c", k + "=" + toml_value(v)]
    import tempfile

    root = Path("/run/user") / str(os.getuid())
    temp = tempfile.TemporaryDirectory(
        prefix="rua-session-", dir=root if root.is_dir() else None
    )
    home = Path(temp.name)
    try:
        auth = (
            Path(os.getenv("CODEX_HOME", Path.home() / ".codex")).expanduser()
            / "auth.json"
        )
        if not auth.is_file():
            raise RuntimeError("Sign in with Codex CLI before running --policy gpt.")
        (home / "auth.json").symlink_to(auth.resolve())
        env["CODEX_HOME"] = str(home)
        transport = StdioAppServer(argv, folder, env=env)
    except BaseException:
        temp.cleanup()
        raise
    transport.temp = temp
    return transport


class Controller:
    def __init__(self, folder, m, log):
        self.folder, self.log = folder, log
        self.pending = None
        self.estimator = Estimator(folder)
        self.t = transport(folder)
        try:
            self.t.request(
                "initialize",
                {
                    "clientInfo": {"name": "priora-robocoliseum", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
                30,
            )
            self.t.notify("initialized", {})
        except BaseException:
            self.close()
            raise

    def start(self, m, p, items):
        agent = str(self.folder / "work")
        common = {
            "cwd": agent,
            "model": MODEL,
            "approvalPolicy": "never",
            "approvalsReviewer": "auto_review",
            "permissions": "rollout_agent",
            "runtimeWorkspaceRoots": [agent],
        }
        tools = specs(m, p)
        self.allowed = {s["name"] for s in tools}
        (self.folder / "tools.json").write_text(json.dumps(tools, indent=2))
        info = self.t.request(
            "thread/start",
            dict(
                **common,
                modelProvider="openai",
                config={"model_reasoning_effort": EFFORT},
                developerInstructions=GUIDE
                + "\nEarlier head RGB samples are incremental at 1 Hz on the nominal control timeline. Check what changed since the prior observation. Only CURRENT views are actionable."
                + (HAND_GUIDE if m.h == 20 else ""),
                dynamicTools=tools,
                ephemeral=True,
                allowProviderModelFallback=False,
            ),
            45,
        )
        if info.get("model") != MODEL or info.get("modelProvider") != "openai":
            raise RuntimeError("Unexpected model or provider")
        self.thread = info["thread"]["id"]
        user = [{"type": "text", "text": "Simulation task: " + str(p["prompt"])}]
        for item in items:
            user.append(
                {"type": "text", "text": item["text"]}
                if "text" in item
                else {"type": "image", "url": item["imageUrl"]}
            )
        self.turn = self.t.request(
            "turn/start",
            dict(**common, effort=EFFORT, threadId=self.thread, input=user),
            45,
        )["turn"]["id"]
        self.log("controller", model=MODEL, effort=EFFORT, tools=sorted(self.allowed))

    def act(self, m, p, n, remaining):
        items = observation(m, p, n, remaining)
        if "control_seconds" in p:
            self.log(
                "history",
                seconds=p["control_seconds"],
                sample_times=[
                    r["seconds"] for r in (p.get("history") or {}).get("images", [])
                ],
            )
        if self.pending is None:
            self.start(m, p, items)
        else:
            self.t.reply(self.pending, {"success": True, "contentItems": items})
            self.pending = None
        # Hand previews, geometry queries and corrections can span several
        # model responses. Their total must fit inside the simulator timeout.
        deadline = time.monotonic() + 420
        tries = 0
        used = set()
        while time.monotonic() < deadline:
            e = self.t.next_message(max(0.1, deadline - time.monotonic()))
            method = e.get("method")
            q = e.get("params") or {}
            if method == "thread/tokenUsage/updated":
                usage = q["tokenUsage"]["total"]
                (self.folder / "usage.json").write_text(json.dumps(usage))
            elif method == "item/tool/call":
                if q.get("threadId") != self.thread or q.get("turnId") != self.turn:
                    raise RuntimeError("Wrong session")
                name, args = q["tool"], q["arguments"]
                tries += 1
                if tries > 12:
                    raise RuntimeError("Too many calls without movement")
                try:
                    if name not in self.allowed:
                        raise ValueError("Unavailable tool")
                    if name in used:
                        raise ValueError(
                            "Already returned this information. Use current evidence to write motion or finish."
                        )
                    motion, info = decide(m, p, n, name, args, self.estimator)
                    if name in ("write_upper", "move_together"):
                        from .preflight import check

                        motion = check(m, p, motion)
                except (ValueError, KeyError, TypeError) as exc:
                    self.log("rejected", tool=name, message=str(exc)[:240])
                    self.t.reply(
                        e["id"],
                        {
                            "success": False,
                            "contentItems": [
                                {"type": "inputText", "text": f"No movement. {exc}"}
                            ],
                        },
                    )
                    continue
                if motion is not None:
                    self.pending = e["id"]
                    return name, args, motion
                if name == "preview_hand":
                    token = next(reversed(m.drafts.targets))
                    self.log(
                        "read",
                        tool=name,
                        args=args,
                        pose=token,
                        hand_targets={
                            k: q.tolist() for k, q in m.drafts.targets[token].items()
                        },
                    )
                else:
                    used.add(name)
                    self.log("read", tool=name, args=args)
                self.t.reply(e["id"], {"success": True, "contentItems": info})
            elif method == "turn/completed":
                raise RuntimeError(
                    "Turn ended without motion: "
                    + str(q.get("turn", {}).get("error"))[:210]
                )
            elif method == "error":
                self.log(
                    "model_error",
                    message=str(q.get("error", {}).get("message", ""))[:170],
                )
            elif "id" in e:
                raise RuntimeError("Unexpected RPC: " + str(method))
        raise TimeoutError("Decision timeout")

    def close(self):
        try:
            self.t.close()
        finally:
            self.estimator.close()
            self.t.temp.cleanup()
