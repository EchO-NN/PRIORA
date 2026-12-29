"""Local workspace and reference assets for motion and depth helpers."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("RUA_ROOT", Path.cwd())).expanduser().resolve()
REF = Path(os.environ.get("RUA_REF", ROOT / "ref")).expanduser().resolve()
