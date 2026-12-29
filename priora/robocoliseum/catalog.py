"""Public Season II task identifiers and robot capabilities."""

import json
from pathlib import Path


def inventory():
    return json.loads(
        Path(__file__).with_name("routes.json").read_text(encoding="utf-8")
    )
