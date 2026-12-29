"""Record a reviewed, unrecovered robot fall. Never create or overwrite native scores."""

import contextlib
import fcntl
import re
import time

from .worker import read, write


def record(root, attempts):
    manifest = {row["uid"]: row for row in read(root / "manifest.json")}
    cases = {}
    with contextlib.ExitStack() as locks:
        for attempt in attempts:
            if not re.fullmatch(r"[0-9]{3}-[0-9]{1,2}-[0-9a-f]{10}", attempt):
                raise ValueError("Expected an exact attempt ID")
            uid = attempt.rsplit("-", 1)[0]
            d = root / uid
            if uid in cases or uid not in manifest:
                raise ValueError(uid)
            lease = locks.enter_context((d / "lease").open("a"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            old = read(d / attempt / "state.json")
            current = read(d / "status.json")
            if (
                old.get("attempt") != attempt
                or old.get("state") != "check"
                or old.get("task") != manifest[uid]["task"]
                or old.get("instance") != manifest[uid]["instance"]
                or not old.get("step")
                or not (d / attempt / "error.json").exists()
                or (d / "result.json").exists()
                or (d / "adjudication.json").exists()
                or any(d.glob(uid + "-*/native.json"))
            ):
                raise RuntimeError(
                    f"{uid}: only unscored interrupted attempts are eligible"
                )
            if not (
                current.get("state") == "check"
                or (
                    current.get("state") == "queued"
                    and current.get("retry_of") == attempt
                )
            ):
                raise RuntimeError(
                    f"{uid}: check that any replacement run has already stopped"
                )
            cases[uid] = (d, old, current)
        for uid, (d, old, current) in cases.items():
            stamp = time.time()
            record = dict(
                attempt=old["attempt"],
                task=old["task"],
                instance=old["instance"],
                step=old["step"],
                success=False,
                q=None,
                reviewed_at=stamp,
                source="local_review",
                reason="unrecovered_robot_fall",
                superseded_attempt=current.get("attempt")
                if current.get("attempt") != old["attempt"]
                else None,
            )
            write(d / "adjudication.json", record)
            status = dict(
                old,
                state="done",
                success=False,
                q=None,
                updated=stamp,
                adjudication=record["reason"],
                reason=record["reason"],
            )
            write(d / "status.json", status)
            print(uid, old["attempt"], old["step"], "failed (reviewed fall)")
