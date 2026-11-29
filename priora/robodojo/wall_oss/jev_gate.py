"""Official TypeSafe Jev gate. Only a new WALL candidate is eligible for review."""

import base64
import hashlib
import io
import json
import math
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import groupby
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from ..io import InputError, write_json
from ..skill.image_preview import encode_jpeg

MODEL = "jev-1.14.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_KEY_FILE = Path.home() / ".config/priora/jev.key"


def key_file():
    return Path(os.environ.get("PRIORA_JEV_KEY_FILE", DEFAULT_KEY_FILE)).expanduser()


EVENTS = {
    "candidate_direction": "misaligned",
    "past_actual_status": "failure",
    "stage_completion": "done",
}
QUESTIONS = {
    "candidate_direction": dict(
        type="choice",
        instructions="从真实历史和当前图判断现在轮到操作什么，再看候选轨迹会让夹爪接近、夹持或释放哪个物体。用工具时，分清手里应拿的工具和工具要作用的物体。检查是否违反给定的必要先后关系。它可能只在做一个中间动作，例如接近、调整或纠偏；可行的其他走法也算相容。",
        criteria=dict(
            aligned="能看出候选在合理推进或纠正。",
            misaligned="明确操作错误对象、在错误目的地释放或执行相反动作。仅路过、尚未抵达或尚未完成均不足以认定。",
            unknown="所需身份、接触、遮挡区域或先前事件无法辨清。",
        ),
    ),
    "past_actual_status": dict(
        type="choice",
        instructions="从当前子任务开始，按时间顺序看完所有历史主视角图片，再看当前实际观测。逐段跟踪与目标有关的物体和夹爪怎么变化，结合整个过程判断已执行的动作是否失败。若曾有失误，再看后续画面是否显示正在纠正。证据不足时选不确定。",
        criteria=dict(
            normal_or_no_attempt="正常推进、正在纠偏、尚未尝试或没有发生失败。",
            failure="可见时序证明抓取、运输或放置等执行失败或正在造成偏离，最新变化未显示恢复。",
            unknown="历史、采样或可见范围不足。",
        ),
    ),
    "stage_completion": dict(
        type="choice",
        instructions="根据真实画面判断当前子任务的全部完成条件。",
        criteria=dict(
            done="所有条件均有真实观测支持。",
            not_done="至少一项明确未完成，包括正常中间阶段。",
            unknown="完成所必需的证据不可见或不足。",
        ),
    ),
}
LEGEND = (
    "CURRENT 为尚未执行的两指尖轨迹。左臂实线、右臂虚线；蓝色闭合、橙色张开，橙色圆点是闭合转张开。"
    "箭头表示轨迹运动方向。夹爪闭合不能证明抓牢。"
)


class JevUnavailable(RuntimeError):
    pass


def decide(body, keys, *, questions=QUESTIONS, events=EVENTS):
    answers = body.get("answers") if isinstance(body, dict) else None
    if (
        not isinstance(answers, dict)
        or body.get("model") != MODEL
        or set(answers) != set(keys)
    ):
        raise JevUnavailable(
            "Official Jev returned an unexpected model or question set"
        )
    result = {}
    for k in keys:
        answer = answers[k]
        row = answer.get("probabilities") if isinstance(answer, dict) else None
        if (
            not isinstance(row, dict)
            or set(row) != set(questions[k]["criteria"])
            or any(
                type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1
                for v in row.values()
            )
            or abs(sum(row.values()) - 1) > 0.030001
        ):
            raise JevUnavailable("Invalid Jev probabilities for " + k)
        best, second = sorted(row, key=row.get, reverse=True)[:2]
        if (
            answers[k].get("choice") not in row
            or row[best] - row[answers[k]["choice"]] > 0.010001
        ):
            raise JevUnavailable("Jev choice and probabilities disagree")
        gap = Decimal(str(row[best])) - Decimal(str(row[second]))
        result[k] = dict(
            top=best,
            margin=float(gap),
            probabilities=row,
            review=best == events[k] and gap >= Decimal(".10"),
        )
    return result


def encoded(path):
    data = Path(path).read_bytes()
    if data.startswith(b"\xff\xd8"):
        return data
    with Image.open(io.BytesIO(data)) as picture:
        return encode_jpeg(picture)


def _movement_phrase(points):
    # Positions are centimeters in the RoboDojo environment frame.
    if np.linalg.norm(points - points[0], axis=1).max() < 0.05:
        return "几乎不动"
    delta = points[-1] - points[0]
    names = (("左", "右"), ("后", "前"), ("下", "上"))
    parts = []
    for axis in sorted(range(3), key=lambda i: abs(delta[i]), reverse=True):
        distance = round(abs(float(delta[axis])), 1)
        if distance:
            direction = names[axis][int(delta[axis] > 0)]
            parts.append(f"向{direction}{distance:.1f}厘米")
    return "、".join(parts) or "起止接近重合"


def _arm_motion(packet, nodes, arm):
    pose = packet.get("current_eef", {}).get(arm, {})
    start = pose.get("tip_center_m")
    commands = [
        "闭合" if closed else "张开"
        for closed, _ in groupby(node[arm]["gripper_closed"] for node in nodes)
    ]
    unknown = "，".join(filter(None, ["→".join(commands), "指尖位移未知"]))
    if not nodes or start is None or pose.get("frame") != "environment_origin":
        return unknown
    centers = [start]
    for node in nodes:
        tips = node[arm].get("fingertips_m") or {}
        if tips.get("link7") is None or tips.get("link8") is None:
            return unknown
        centers.append(np.mean([tips["link7"], tips["link8"]], axis=0))
    points = np.asarray(centers, dtype=float) * 100
    if points.shape != (len(nodes) + 1, 3) or not np.isfinite(points).all():
        return unknown
    phrases = []
    for closed, steps in groupby(
        range(len(nodes)), key=lambda i: nodes[i][arm]["gripper_closed"]
    ):
        indices = list(steps)
        segment = points[indices[0] : indices[-1] + 2]
        cuts = {0, len(segment) - 1}
        # A return to the starting height/side can hide a lift or detour in the net displacement.
        for axis in segment.T:
            if axis.max() - max(axis[0], axis[-1]) >= 1:
                cuts.add(int(axis.argmax()))
            if min(axis[0], axis[-1]) - axis.min() >= 1:
                cuts.add(int(axis.argmin()))
        cuts = sorted(cuts)
        motions = [_movement_phrase(segment[a : b + 1]) for a, b in zip(cuts, cuts[1:])]
        phrases.append(("闭合" if closed else "张开") + "，" + "，再".join(motions))
    return "；随后".join(phrases)


def build_channel(history, current, packet, *, actual, progress, questions):
    keys = (
        ("past_actual_status", "stage_completion")
        if actual
        else ("candidate_direction", "operation", "precondition")
    )
    lines = [
        "只判断当前 progress。",
        "对象：" + progress["object"],
        "动作：" + progress["action"],
        "可见完成条件：" + progress["done_when"],
        "HISTORY 是本项起点以来约 4 Hz 的真实主视角，按仿真时间排序。"
        if history
        else "当前是本项起点，只有当前观测。",
    ]
    wrist_names = {"cam_left_wrist": "左腕", "cam_right_wrist": "右腕"}
    wrists = [wrist_names[v["camera"]] for v in current if v["camera"] in wrist_names]
    if wrists:
        lines.append(
            "以主视角判断空间关系。主视角受遮挡或需要看局部接触时，可参考本轮提供的"
            + "、".join(wrists)
            + "图。"
            + ("" if actual else "腕部轨迹可能超出画面。")
        )
    else:
        lines.append("本轮只提供主视角，请根据画面可见的信息判断。")
    assets, refs = {}, []

    def attach(row, role):
        data = encoded(row["path"])
        sha = hashlib.sha256(data).hexdigest()
        asset = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                role + "/" + str(row["step_id"]) + "/" + row["camera"] + "/" + sha,
            )
        )
        assets[asset] = dict(
            type="image",
            format="jpeg",
            data_base64=base64.b64encode(data).decode("ascii"),
        )
        lines.append(
            f"{role} t={row['simulation_time_s']:.2f}s step={row['step_id']} {row['camera']} {asset}"
        )
        refs.append(
            dict(
                role=role,
                camera=row["camera"],
                step=row["step_id"],
                time_s=row["simulation_time_s"],
                asset_id=asset,
                jpeg_sha256=sha,
                path=str(row["path"]),
            )
        )

    for row in history:
        attach(row, "HISTORY")
    if not actual:
        lines.append(LEGEND)
        lines.append(
            "候选指尖位移以机器人面向桌面为准，前是远离底座的一侧，上是远离地面。"
            "以下描述夹爪指令和两指中点的预计运动，物体是否随动需看实际观测。"
        )
        nodes = packet["student_eef_trajectory"][
            : packet["candidate_trajectory"]["prefix_steps"]
        ]
        for arm, label in [("left", "左爪"), ("right", "右爪")]:
            lines.append(label + "：" + _arm_motion(packet, nodes, arm) + "。")
    for row in current:
        attach(row, "ACTUAL" if actual else "CURRENT")
    request = dict(
        model=MODEL,
        state="\n".join(lines),
        questions={k: questions[k] for k in keys},
        assets=assets,
    )
    return request, refs


class OfficialJev:
    questions = QUESTIONS
    events = EVENTS

    model = MODEL
    provider = "typesafe"
    endpoint = ENDPOINT

    def __init__(self, directory, *, post=None, key_path=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.post = post
        self.key_path = Path(key_path) if key_path is not None else key_file()
        self.sessions = {name: requests.Session() for name in ("direction", "actual")}
        proxy = os.environ.get("PRIORA_JEV_HTTPS_PROXY")
        for session in self.sessions.values():
            session.trust_env = False
            if proxy:
                session.proxies["https"] = proxy
        self.goal_start = None
        self.stage = None

    def evidence(self, rollout, packet):
        info = packet["candidate_trajectory"]
        if (
            info.get("status") != "UNEXECUTED"
            or info["episode_id"] != rollout.episode
            or packet["request_id"] != rollout.request["request_id"]
            or info["request_id"] != packet["request_id"]
            or info["step_id"] != rollout.tick
            or packet["policy_instruction"] != self.stage["goal"]
            or info["prefix_steps"]
            != min(
                rollout.student_max_steps,
                len(rollout.actions),
                int(rollout.obs["remaining_steps"]),
            )
        ):
            raise RuntimeError(
                "Jev evidence disagrees with pending candidate, goal, or executable prefix"
            )
        history = self.history_for(rollout)
        views = packet["candidate_trajectory_images"]
        if (
            not views
            or [x["camera"] for x in views] != info["selected_cameras"]
            or views[0]["camera"] != "cam_high"
        ):
            raise RuntimeError("Missing or mismatched candidate camera evidence")
        clean = {
            x["camera"]: x for x in packet["images"] if not x.get("teacher_history")
        }
        channels = {}
        for actual, name in ((False, "direction"), (True, "actual")):
            current = []
            for v in views:
                row = clean[v["camera"]] if actual else v
                if (
                    not actual
                    and hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()
                    != row["file_sha256"]
                ):
                    raise RuntimeError("Candidate overlay checksum mismatch")
                current.append(
                    dict(
                        path=row["path"],
                        camera=v["camera"],
                        step_id=rollout.tick,
                        simulation_time_s=info["simulation_time_s"],
                    )
                )
            channels[name] = build_channel(
                history,
                current,
                packet,
                actual=actual,
                progress=self.active_progress(),
                questions=self.questions,
            )
        return channels

    def evidence_directory(self, request_id):
        return self.directory / request_id

    def assess(self, rollout, packet):
        folder = self.evidence_directory(packet["request_id"])
        folder.mkdir(parents=True, exist_ok=True)
        channels = self.evidence(rollout, packet)
        result = {}
        fingerprints = {}
        for name, (body, refs) in channels.items():
            summary = {k: v for k, v in body.items() if k != "assets"}
            summary.update(images=refs)
            write_json(folder / (name + "_input.json"), summary)
            fingerprints[name] = hashlib.sha256(
                json.dumps(summary, sort_keys=True).encode()
            ).hexdigest()
        # A channel saves its own receipt even if its sibling fails before the join.
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(
                    self._assess_channel, name, body, fingerprints[name], folder
                )
                for name, (body, _) in channels.items()
            ]
            for future in futures:
                result.update(future.result())
        return result

    def _assess_channel(self, name, body, fingerprint, folder):
        cache = folder / (name + "_answer.json")
        if cache.is_file():
            saved = json.loads(cache.read_text())
            if saved["input_sha256"] == fingerprint:
                return decide(
                    saved["reply"],
                    body["questions"],
                    questions=self.questions,
                    events=self.events,
                )

        start = time.perf_counter()
        if self.post:
            reply = self.post(body)
        else:
            try:
                key = self.key_path.read_text().strip()
            except OSError as exc:
                raise JevUnavailable(
                    f"{self.provider} Jev credential unavailable"
                ) from exc
            try:
                response = self.sessions[name].post(
                    self.endpoint,
                    json=body,
                    timeout=(8, 105),
                    allow_redirects=False,
                    headers={
                        "Authorization": "Bearer " + key,
                        "TypeSafe-Danger-Zone-Images": "true",
                        "TypeSafe-Danger-Zone-Long-Context": "true",
                    },
                )
            except requests.RequestException as exc:
                raise JevUnavailable(
                    f"{self.provider} Jev transport failure: " + type(exc).__name__
                ) from exc
            if response.status_code != 200:
                raise JevUnavailable(
                    f"{self.provider} Jev HTTP {response.status_code}: {response.reason}"
                )
            try:
                reply = response.json()
            except ValueError as exc:
                raise JevUnavailable(
                    f"{self.provider} Jev returned invalid JSON"
                ) from exc
        elapsed = time.perf_counter() - start
        scores = decide(
            reply, body["questions"], questions=self.questions, events=self.events
        )
        write_json(
            cache,
            dict(
                input_sha256=fingerprint,
                provider=self.provider,
                endpoint=self.endpoint,
                request_seconds=elapsed,
                usage=reply.get("usage"),
                reply={"model": reply["model"], "answers": reply["answers"]},
            ),
        )
        return scores
