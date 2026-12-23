"""Restore the gallery from a pinned public release, independently of Git history."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "website/media-lock.json").read_text(encoding="utf8"))
RELEASE = "https://github.com/EchO-NN/PRIORA/releases/download/replays-20261223/"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def acquire(filename, sha, scratch, source=None):
    if source is not None:
        if digest(source) != sha:
            raise ValueError(f"Checksum mismatch for {source}")
        return source
    target = scratch / filename
    for attempt in range(4):
        try:
            with urlopen(RELEASE + quote(filename), timeout=120) as response:
                with target.open("wb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
            if digest(target) != sha:
                raise ValueError(f"Checksum mismatch for {filename}")
            return target
        except (OSError, ValueError) as exc:
            if attempt == 3:
                raise
            print(f"Retrying {filename} ({type(exc).__name__})", flush=True)
            time.sleep(2 ** attempt)


def restore(source):
    required = {}
    for name, sha in LOCK["files"].items():
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise ValueError(f"Unsafe destination {name}")
        if path.exists():
            if digest(path) != sha:
                raise ValueError(f"Local changes in {name}. Move it aside before restoring.")
            continue
        required[name] = sha
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        scratch = Path(work)
        pages = [n for n in required if n.startswith("website/")]
        if pages:
            filename = LOCK["archive"]
            bundle = acquire(filename, LOCK["sha256"], scratch, source / filename if source else None)
            with ZipFile(bundle) as archive:
                for name in pages:
                    dest = ROOT / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = scratch / "current-file"
                    with archive.open(name) as inp, tmp.open("wb") as out:
                        shutil.copyfileobj(inp, out, 1024 * 1024)
                    if digest(tmp) != required[name]:
                        raise ValueError(f"Unexpected contents in {name}")
                    tmp.replace(dest)

        def restore_clip(name):
            path = ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = acquire(path.name, required[name], scratch, source / name if source else None)
            if source is not None:
                tmp = Path(shutil.copyfile(tmp, scratch / path.name))
            tmp.replace(path)

        recordings = [n for n in required if n.startswith("recordings/robocoliseum/")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(restore_clip, recordings))
        if len(pages) + len(recordings) != len(required):
            raise ValueError("Unrecognized media paths")
    print(f"Verified {len(LOCK['files'])} assets, restored {len(required)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Offline directory with the archive and recordings tree")
    restore(parser.parse_args().source)
