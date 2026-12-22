"""Public Season II task identifiers and robot capabilities."""

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("RUA_ROOT", Path.cwd())).expanduser().resolve()
REF = Path(os.environ.get("RUA_REF", ROOT / "ref")).expanduser().resolve()


def inventory():
    return json.loads(
        Path(__file__).with_name("routes.json").read_text(encoding="utf-8")
    )
