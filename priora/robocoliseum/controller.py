"""Local ChatGPT-account policy. Only simulator observations enter this episode."""

import json
import os
import time
from pathlib import Path

from . import jev, motion_program, path_python, vision
from .actions import FINISH_HOLD_STEPS
from .estimate import Estimator

MODEL = os.getenv("PRIORA_MODEL", "gpt-6.3-astra")
EFFORT = os.getenv("PRIORA_EFFORT", "xhigh")
HAND_GUIDE = """
For Wuji only, EEF is the palm surface center and orientation in the observation.
Use preview_hand to shape one or both hands. This is an isolated kinematic URDF view, not contact evidence or a simulation. Inspect the palm and thumb-side views, pad positions and scene. Revise individual fingers with from_pose until suitable. Each preview returns a new ID, e.g. H1-1. Only after review, use that ID as left_hand or right_hand in a motion waypoint for the same side. You can use different IDs at successive waypoints. Only named hands change. Omit hand fields to hold prior commands. IDs expire on movement. Keep the distinction between measured and commanded joints. Hand previews may be repeated independently of the single trajectory preview."""
_GUIDE = """You control a simulated robot. Follow only the current instruction. Use one motion tool at a time and check the returned fresh observation. {termination} Do not use the shell, network, files, or outside information. {action_policy}
{platform}
{coords} {previews} Then commit a useful motion. Do not repeatedly probe the scene. You can combine multiple related waypoints into one action. Never assume a tool can see through occlusions. No extra text is needed."""

_CHASSIS = """The base layer only moves and turns the chassis. Use it only if drive_base is offered. Keep necessary grasps across moves. Base motion changes the reference frame; reacquire all spatial targets from the new view. write_upper holds the chassis still. For coordinated motion, use move_together with one base delta and simultaneous upper waypoints. Each EEF target is relative to the moving base at its step. Its path in the initial frame is the base translation plus the yaw-rotated arm position. Never add the base delta to the arm input. A combined preview is approximate because the base servo may lag. Never queue an upper action on an old snapshot. A command does not guarantee the target was reached."""
_COMMON_COORDS = """All XYZ are metres in the current base_link, x forward, y left, z up. RPY is extrinsic xyz degrees. Use EEF waypoints for Cartesian targets or joint mode for direct joint control. If eef_frame is given, EEF positions, orientations and previews use that named frame. Otherwise EEF refers to the reported tool frame, which may differ from the fingertips. Pixel locations use the stated original image dimensions. Depth is estimated on demand from RGB by Depth Pro 2-H and corrected using visible robot geometry from URDF. No simulator depth. Estimates can be inaccurate, especially near edges, occlusions or far from the robot. Prefer visual trajectory checks for alignment. Missing calibration or insufficient robot anchors means no XYZ. Use measured state and images. Do not infer success from a gripper command. Keep motion smooth and avoid collisions. Use sparse waypoints. Use the view calibration and current EEF to plan efficiently. Batch all needed pixels and matches in ONE spatial_query per observation. Passive triangulation is optional at any stage, especially for fine alignment. Each matched feature must be clear in at least two current views. Skip it if the result would not change your next action. A separate query costs another model response. Never move an arm, camera or base, wait or request another observation for triangulation. If unavailable, continue from existing evidence."""


GUIDE = _GUIDE.format(
    action_policy="Use no learned action policy.",
    platform=_CHASSIS,
    coords=_COMMON_COORDS,
    termination="Finish when done.",
    previews="One optional preview per observation.",
)


def automatic_guide(platform=_CHASSIS, proposal=None):
    return _GUIDE.format(
        action_policy=proposal.hint
        if proposal is not None
        else "Use no learned action policy.",
        platform=platform,
        coords=_COMMON_COORDS,
        termination="The environment stops automatically when the task succeeds or the episode ends.",
        previews="Each preview tool is optional and available once per observation.",
    )


AUTO_GUIDE = automatic_guide()


def task_text(p, *, native):
    """Only use the public instruction and stage descriptions on this request."""
    prompt = str(p["prompt"])
    message = "Simulation task: " + prompt
    if p.get("official_detail"):
        message += (
            "\n\nOfficial detailed instruction and scoring\n" + p["official_detail"]
        )
    segments = p.get("segments")
    stages = []
    if isinstance(segments, (list, tuple)):
        for item in segments:
            if isinstance(item, dict):
                item = next(
                    (
                        item.get(key)
                        for key in (
                            "text",
                            "segment",
                            "description",
                            "instruction",
                            "name",
                        )
                        if isinstance(item.get(key), str) and item[key].strip()
                    ),
                    "",
                )
            if isinstance(item, str) and item.strip():
                stages.append(" ".join(item.split()))
    if stages and stages != [" ".join(prompt.split())]:
        heading = (
            "Official task stages. Respect any sequence stated in the stages."
            if native
            else "Official stages in order. Complete each stage before starting the next."
        )
        message += (
            "\n\n"
            + heading
            + " If the task instruction conflicts with these stages, follow the stages. Use the instruction for details the stages leave open."
        )
        message += "".join(f"\n{i}. {stage}" for i, stage in enumerate(stages, 1))
    return message


def obj(props, required=None):
    return {
        "type": "object",
        "properties": props,
        "required": list(props) if required is None else required,
        "additionalProperties": False,
    }


def dispatch_limit_guide(cap, *, automatic_end=False):
    return (
        f"max_steps={cap} limits only ONE motion dispatch. Sum the steps of all "
        "waypoints in that dispatch. Each new dispatch starts with the same limit. "
        "This is not the episode's total or remaining step budget. Never subtract "
        "earlier motion from max_steps"
        + (
            "."
            if automatic_end
            else " or call finish because cumulative steps reach it."
        )
    )


def specs(m, p):
    num = {"type": "number"}
    steps = {"type": "integer", "minimum": 1, "maximum": m.cap}
    obs = {"type": "integer", "minimum": 1}

    def tool(name, desc, **params):
        if name in ("write_upper", "move_together", "drive_base"):
            desc += (
                f" At most {m.cap} steps per dispatch, independent of prior dispatches."
            )
        elif name == "finish":
            desc += " Do not finish just because cumulative motion reaches max_steps."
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
        "items": obj(fields, [] if path_python.enabled() and m.pose else ["steps"]),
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
            + " Omit unchanged channels. Returns fresh observation.",
            mode={"type": "string", "enum": modes},
            points=points,
        ),
        tool(
            "finish",
            (
                "Finish when complete or unable to proceed. One final dispatch stops the base and holds the final joint and gripper targets while the simulator checks completion. There are no further decisions."
                if not m.native
                else f"Finish when complete or unable to proceed. The controller holds the current pose and gripper commands for {FINISH_HOLD_STEPS} control steps before ending, unless the environment ends earlier."
            ),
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
                "Judge xyz_m using angle_deg, ray_gap_mm, max_reprojection_px and "
                "one_pixel_shift_mm (sensitivity to a 1 px change, null if unstable). "
                "ok means solved, not verified. "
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
    if path_python.enabled():
        for spec in tools:
            props = spec["inputSchema"]["properties"]
            if "points" in props:
                props["points"] = {
                    "description": "Waypoints or current Python plan ID. EEF steps optional. Joint steps required.",
                    "anyOf": [
                        props["points"],
                        {"type": "string", "pattern": "^P[0-9]+-[0-9]+$"},
                    ],
                }
                if m.pose:
                    props["program"] = motion_program.schema(m.cap)
                    if (
                        spec["name"] == "write_upper"
                        and jev.cameras(p)
                        and jev.available()
                    ):
                        props["jev_checks"] = jev.schema(p)
                if spec["name"] != "preview_upper":
                    props["goal_confirmed"] = {
                        "type": "boolean",
                        "description": "Required true only for programs or plan IDs after checking goal and path.",
                    }
        tools.append(
            tool(
                "python", path_python.HELP, code={"type": "string", "maxLength": 12000}
            )
        )
    if m.automatic_end:
        tools = [spec for spec in tools if spec["name"] != "finish"]
        calibrated = vision.supported(p, vision.camera)
        if m.mobile and calibrated:
            preview = tool(
                "preview_base",
                "Optional, no motion. Project a drive_base or move_together base target "
                "onto current RGB (view defaults to head) with a top view. "
                "dx forward m, dy left m, yaw_deg CCW. Cyan chassis, yellow goal and "
                "heading. Assumes flat ground. Sweep excludes arms, no collision test.",
                dx=num,
                dy=num,
                yaw_deg=num,
                view={"type": "string", "enum": calibrated},
            )
            preview["inputSchema"]["required"] = ["observation", "dx", "dy", "yaw_deg"]
            tools.append(preview)
    if getattr(m, "proposal", None) is not None:
        tools.extend(m.proposal.specs(tool))
    return tools


def hand_image(hands, label):
    from .hand_render import render

    return {"type": "inputImage", "imageUrl": vision.data_uri(render(hands, label))}


def observation(m, p, n, remaining):
    state = m.state()
    state["max_steps_scope"] = (
        "One motion dispatch only. This is not the episode limit."
    )
    for key in ("jev_interrupt", "jev_result"):
        if key in p:
            state[key] = p[key]
    if "control_seconds" in p:
        state["control_seconds"] = p["control_seconds"]
    state.update(
        observation=n,
        motion_chunks_sent=n - 1,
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


def decide(m, p, n, name, args, estimator=None, *, from_plan=False, audit=None):
    args = dict(args)
    rev = args.pop("observation", None)
    if type(rev) is not int or n != rev:
        raise ValueError(f"Stale observation. Use observation {n}.")
    if getattr(m, "proposal", None) is not None and name in m.proposal.tools:
        return m.proposal.call(m, p, n, name, args)
    if name in motion_program.UPPER_TOOLS:
        if "continuous" in args:
            raise ValueError("Use a trace program for continuous motion.")
        if path_python.enabled():
            info = motion_program.prepare(m, name, args, from_plan=from_plan)
            if info["continuous"]:
                args["continuous"] = True
            if audit is not None:
                audit.update(info, points=args["points"])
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
    if name == "preview_base" and m.automatic_end and m.mobile:
        return None, m.preview_base(p, **args)
    if name == "drive_base":
        return m.drive(**args), None
    if name == "move_together":
        return m.together(**args), None
    if name == "write_upper":
        return m.upper(**args), None
    if name == "finish":
        if m.automatic_end:
            raise ValueError("This evaluator ends the episode automatically")
        # Session owns Isaac's deferred termination and last commanded targets.
        return m.hold(FINISH_HOLD_STEPS if m.native else 1), None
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
        if os.getenv("PRIORA_RC_FAST") == "1":
            (home / "config.toml").write_text('service_tier = "priority"\n')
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
        self.estimator = Estimator(folder, links=getattr(m, "depth_links", None))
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
        if m.automatic_end and os.getenv("PRIORA_RC_FAST") == "1":
            common["serviceTier"] = "priority"
        tools = specs(m, p)
        self.has_checks = any(
            "jev_checks" in t["inputSchema"]["properties"] for t in tools
        )
        self.allowed = {s["name"] for s in tools}
        (self.folder / "tools.json").write_text(json.dumps(tools, indent=2))
        info = self.t.request(
            "thread/start",
            dict(
                **common,
                modelProvider="openai",
                config={"model_reasoning_effort": EFFORT},
                developerInstructions=(
                    automatic_guide(
                        getattr(m, "platform_hint", _CHASSIS),
                        getattr(m, "proposal", None),
                    )
                    if m.automatic_end
                    else GUIDE
                )
                + "\n"
                + dispatch_limit_guide(m.cap, automatic_end=m.automatic_end)
                + "\n"
                + getattr(
                    m,
                    "rules_hint",
                    "Official stages, when provided, take precedence over the general task instruction. Follow the specified order and arm assignments.",
                )
                + "\nEarlier main-camera RGB is sampled separately at 1 Hz during motion. Only CURRENT views are actionable."
                + "\n"
                + m.drive_hint
                + " Group waypoints when the path and outcome are predictable. Split when contact, clearance, alignment or a stage transition needs confirmation. Keep the required stage order even within a single motion."
                + ("\n" + motion_program.GUIDE if "python" in self.allowed else "")
                + ("\n" + jev.GUIDE if self.has_checks else "")
                + (
                    "\nFor sustained contact, precise path following or accumulating drift, prioritize accuracy over fewer dispatches. Check the actual contact point and visible effect after initial contact and when uncertainty changes. Correct local deviations before continuing. Avoid repeating a whole motion if it could compound an error. Verify final alignment and coverage in the current views before finishing."
                    if "python" in self.allowed
                    else "\nFor sustained contact, precise path following or accumulating drift, prioritize accuracy over fewer dispatches. Use short, meaningful segments. Check the actual contact point and visible effect against the intended path after contact and at critical changes of direction. Correct local deviations before continuing. Avoid repeating a whole motion if it could compound an error. Verify the final alignment and coverage in the current views before finishing."
                )
                + "\nBefore declaring success, compare observations before and after the action to verify that the intended physical change actually occurred. Pre-existing scene features, a trajectory aligned with the target, or an arm reaching its commanded pose are insufficient evidence on their own."
                + (
                    " When needed, include a Jev check at a relevant waypoint to verify the actual effect."
                    if self.has_checks
                    else ""
                )
                + "\nNever dispatch for a history sample or to poll for success. "
                + (
                    "If given another observation, inspect the unmet goal and continue with purposeful actions. Do not wait out the step budget."
                    if m.automatic_end
                    else "Call finish once when done."
                )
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
        message = task_text(p, native=m.native)
        (self.folder / "task.txt").write_text(message)
        self.turn_params = common
        self.start_turn(message, items)
        self.log("controller", model=MODEL, effort=EFFORT, tools=sorted(self.allowed))

    def start_turn(self, message, items):
        user = [{"type": "text", "text": message}]
        for item in items:
            user.append(
                {"type": "text", "text": item["text"]}
                if "text" in item
                else {"type": "image", "url": item["imageUrl"]}
            )
        self.turn = self.t.request(
            "turn/start",
            dict(**self.turn_params, effort=EFFORT, threadId=self.thread, input=user),
            45,
        )["turn"]["id"]

    def act(self, m, p, n, remaining):
        if getattr(self, "sequence", None) is not None:
            action, p = self.sequence.advance(m, p, n, self.log)
            if action is not None:
                return action
            self.sequence = None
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
        # Hand previews, queries and corrections share one elapsed-time budget
        # for this observation, regardless of how many calls they take.
        deadline = time.monotonic() + (565 if m.automatic_end else 420)
        asked_for_motion = False
        used = set()
        plans = path_python.Plans(n) if "python" in self.allowed else None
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
                plan = None
                audit = {}
                checks = []
                sequence = None
                try:
                    if name not in self.allowed:
                        raise ValueError("Unavailable tool")
                    if name in used:
                        raise ValueError(
                            "Already returned this information. Use current evidence to write motion"
                            + ("." if m.automatic_end else " or finish.")
                        )
                    if "jev_checks" in args:
                        if (
                            not getattr(self, "has_checks", False)
                            or name != "write_upper"
                        ):
                            raise ValueError("No Jev checks on this tool")
                        args = dict(args)
                        checks = args.pop("jev_checks")
                    if plans is not None:
                        if name == "python":
                            result = plans.run(m, p, json.loads(items[0]["text"]), args)
                            self.log("read", tool=name, args=args, result=result)
                            self.t.reply(
                                e["id"],
                                {
                                    "success": True,
                                    "contentItems": [
                                        {
                                            "type": "inputText",
                                            "text": json.dumps(
                                                result, separators=(",", ":")
                                            ),
                                        }
                                    ],
                                },
                            )
                            continue
                        if name in ("write_upper", "move_together", "preview_upper"):
                            args, plan = plans.resolve(args)
                    motion, info = decide(
                        m,
                        p,
                        n,
                        name,
                        args,
                        self.estimator,
                        from_plan=plan is not None,
                        audit=audit,
                    )
                    if plans is not None and name == "spatial_query":
                        plans.spatial = json.loads(info[0]["text"])
                    if name in ("write_upper", "move_together"):
                        from .preflight import check

                        if checks != []:
                            jev.validate(
                                p,
                                name,
                                dict(args, points=audit["points"]),
                                checks,
                                remaining,
                            )
                            sequence = jev.Sequence(
                                m, audit["points"], checks, audit["continuous"]
                            )
                        motion = check(m, p, motion)
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    self.log(
                        "rejected",
                        tool=name,
                        message=str(exc)[:240],
                        **(
                            {"args": args}
                            if name == "python"
                            else {"plan": plan}
                            if plan
                            else {}
                        ),
                    )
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
                if audit:
                    # The session records exactly the expanded nodes. Keep hand IDs
                    # rather than resolved finger vectors. No second expansion.
                    args = dict(args, points=audit.pop("points"))
                    if audit["kind"] != "direct" or audit["auto_steps"]:
                        self.log(
                            "motion_schedule",
                            tool=name,
                            **audit,
                            count=len(args["points"]),
                            steps=sum(p["steps"] for p in args["points"]),
                        )
                    args.pop("program", None)
                    args.pop("goal_confirmed", None)
                if plan:
                    self.log(
                        "plan_used", tool=name, plan=plan, count=len(args["points"])
                    )
                if motion is not None:
                    self.pending = e["id"]
                    if sequence is not None:
                        self.log("jev_plan", checks=checks, count=len(sequence.points))
                        self.sequence = sequence
                        return sequence.part(motion, n)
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
                end = q.get("turn") or {}
                if m.automatic_end and (
                    q.get("threadId", self.thread) != self.thread
                    or end.get("id") != self.turn
                ):
                    continue
                # BEHAVIOR may still be awaiting an action after a text-only
                # reply. Keep the current observation, validation and deadline.
                if (
                    m.automatic_end
                    and end.get("status") == "completed"
                    and end.get("error") is None
                ):
                    if not asked_for_motion and deadline - time.monotonic() > 45:
                        asked_for_motion = True
                        self.log("no_motion_retry", observation=n)
                        self.start_turn(
                            "The evaluator is still waiting at observation "
                            + str(n)
                            + ". No movement occurred since this observation. "
                            "A text reply does not end the simulation. If a feasible action "
                            "remains, call a motion tool using the current observation. "
                            "Do not repeat a failed action or wait out the budget. "
                            "If no feasible action remains, state that and stop.",
                            [],
                        )
                        continue
                    self.log("no_motion_stop", observation=n, retried=asked_for_motion)
                    raise RuntimeError(
                        "Policy ended without a motion command at observation "
                        + str(n)
                        + (" after one follow-up" if asked_for_motion else "")
                    )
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
