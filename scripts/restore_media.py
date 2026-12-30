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
DOWNLOAD = "https://github.com/EchO-NN/PRIORA/releases/download/"
RELEASE = DOWNLOAD + "replays-20261223/"
COLISEUM = LOCK["coliseum"]
BEHAVIOR = LOCK["behavior"]
STREAMS = {"robocoliseum": COLISEUM, "behavior": BEHAVIOR}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def acquire(filename, sha, scratch, source=None, base=RELEASE):
    if source is not None:
        if digest(source) != sha:
            raise ValueError(f"Checksum mismatch for {source}")
        return source
    target = scratch / filename
    for attempt in range(4):
        try:
            with urlopen(base + quote(filename), timeout=120) as response:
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


def restore(source, pages_only=False):
    required = {}
    for name, sha in LOCK["files"].items():
        if pages_only and name.startswith("recordings/"):
            continue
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
        restored = 0
        for metadata in (LOCK, *STREAMS.values()):
            base = RELEASE if metadata is LOCK else DOWNLOAD + metadata["release"] + "/"
            pages = [n for n in required if n.startswith("website/")
                     and STREAMS.get(Path(n).parts[1], LOCK) is metadata]
            if not pages:
                continue
            restored += len(pages)
            filename = metadata["archive"]
            bundle = acquire(filename, metadata["sha256"], scratch, source / filename if source else None, base)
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
            base = DOWNLOAD + STREAMS[Path(name).parts[1]]["release"] + "/"
            tmp = acquire(path.name, required[name], scratch, source / name if source else None, base)
            if source is not None:
                tmp = Path(shutil.copyfile(tmp, scratch / path.name))
            tmp.replace(path)

        recordings = [n for n in required if n.startswith("recordings/")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(restore_clip, recordings))
        if restored + len(recordings) != len(required):
            raise ValueError("Unrecognized media paths")
    print(f"Media verified. Restored {len(required)} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Offline directory with the archive and recordings tree")
    parser.add_argument("--pages-only", action="store_true", help="Skip MP4s streamed from Releases")
    args = parser.parse_args()
    restore(args.source, args.pages_only)
