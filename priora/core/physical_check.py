"""One selected post-ACK RGB per optional physical checkpoint. No task or candidate history."""

import base64
import hashlib
import math
import os
import time
import uuid
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image

MODEL = "jev-1.16.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
KEY_FILE = Path(
    os.environ.get("RUA_JEV_KEY_FILE", "~/.config/priora/jev_physical.key")
).expanduser()
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
TEXT = {"type": "string", "minLength": 1, "maxLength": 180}
SCHEMA = {
    "type": "array",
    "description": (
        "Optional EEF physical checks. Use sparingly. after is a 1-based waypoint number "
        "after program expansion. Each checks one current RGB. Only a clear pass continues."
    ),
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["after", "camera", "question", "pass_if", "fail_if"],
        "properties": {
            "after": {"type": "integer", "minimum": 1},
            "camera": {"type": "string", "enum": list(CAMERAS)},
            "question": TEXT,
            "pass_if": TEXT,
            "fail_if": TEXT,
        },
    },
}


def validate_checks(response):
    checks = response.get("jev_checks", [])
    if not isinstance(checks, list) or (checks and response.get("mode") != "eef"):
        raise ValueError("jev_checks is an optional array for EEF actions only")
    n = len(response.get("waypoints", [])) or 1
    previous = 0
    for check in checks:
        if not isinstance(check, dict) or set(check) != set(
            SCHEMA["items"]["required"]
        ):
            raise ValueError(
                "Each Jev check requires after, camera, question, pass_if and fail_if"
            )
        index = check["after"]
        if type(index) is not int or not previous < index <= n:
            raise ValueError(f"Use increasing unique 1-based Jev checkpoints in 1..{n}")
        previous = index
        if check["camera"] not in CAMERAS:
            raise ValueError("Choose one current RGB camera for Jev")
        for k in ("question", "pass_if", "fail_if"):
            s = check[k]
            if not isinstance(s, str) or not s.strip() or len(s) > TEXT["maxLength"]:
                raise ValueError(f"Give a short visible {k} for Jev")
        if check["pass_if"].strip().casefold() == check["fail_if"].strip().casefold():
            raise ValueError(
                "Jev must be able to distinguish the positive and negative evidence"
            )


def _request(rgb, check):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or not rgb.size
    ):
        raise ValueError("Missing RGB")
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    jpg = buf.getvalue()
    asset = str(uuid.uuid4())
    criteria = {
        "pass_state": check["pass_if"],
        "fail_state": check["fail_if"],
        "unclear": "Occluded, ambiguous or insufficient visible evidence.",
    }
    prompt = (
        "Use only visible physical evidence in this one real frame. "
        "Do not infer intent or task success. If unsure choose unclear. "
        + check["question"]
    )
    body = {
        "model": MODEL,
        "state": f"Current {check['camera']} RGB: {asset}",
        "questions": {
            "physical": {"type": "choice", "instructions": prompt, "criteria": criteria}
        },
        "assets": {
            asset: {
                "type": "image",
                "format": "jpeg",
                "data_base64": base64.b64encode(jpg).decode("ascii"),
            }
        },
    }
    return body, hashlib.sha256(jpg).hexdigest()


def _decision(
    reply, *, question="physical", choices=("pass_state", "fail_state", "unclear")
):
    if reply["model"] != MODEL:
        raise ValueError("Unexpected model")
    answer = reply["answers"][question]
    scores = answer["probabilities"]
    if (
        not isinstance(scores, dict)
        or set(scores) != set(choices)
        or not all(
            type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1
            for x in scores.values()
        )
        or abs(sum(scores.values()) - 1) > 0.03
    ):
        raise ValueError("Invalid Jev answer")
    first, second, _ = sorted(scores, key=scores.get, reverse=True)
    gap = scores[first] - scores[second]
    verdict = first if first == answer["choice"] and gap >= 0.1 - 1e-9 else "unclear"
    usage = reply.get("usage") or {}
    return {
        "verdict": verdict,
        "probabilities": scores,
        "usage": {
            k: usage[k]
            for k in ("input_tokens", "output_tokens")
            if type(usage.get(k)) is int
        },
    }


def query(body, record, **decision_options):
    """Shared transport. A failed or ambiguous check never authorizes motion."""
    token = KEY_FILE.read_text().strip()
    if not token:
        raise ValueError("Missing credential")
    with requests.Session() as session:
        response = session.post(
            ENDPOINT,
            json=body,
            timeout=(4, 12),
            allow_redirects=False,
            headers={
                "Authorization": "Bearer " + token,
                "TypeSafe-Danger-Zone-Images": "true",
            },
        )
        record["http_status"] = response.status_code
        if response.status_code != 200:
            raise ValueError("Jev unavailable")
        record.update(_decision(response.json(), **decision_options))


def inspect_frame(check, step, get_rgb):
    """After physical motion, never raise a retryable tool error or log a raw provider reply."""
    started = time.monotonic()
    record = dict(step_id=step, model=MODEL, **check)
    try:
        body, record["image_sha256"] = _request(get_rgb(check["camera"]), check)
        query(body, record)
    except Exception as exc:  # noqa: BLE001 - fail closed after a prefix has already executed
        record.update(verdict="unavailable", error=type(exc).__name__)
    record["seconds"] = round(time.monotonic() - started, 3)
    return record
