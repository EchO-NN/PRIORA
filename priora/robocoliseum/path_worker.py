"""Single calculation, invoked only in an empty bubblewrap namespace."""

import base64
import contextlib
import ctypes as C
import errno
import io
import json
import math
import resource
import sys


def restrict():
    for kind, limit in [
        (resource.RLIMIT_CPU, 4),
        (resource.RLIMIT_AS, 1024**3),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_FSIZE, 256 * 1024),
        (resource.RLIMIT_NOFILE, 64),
    ]:
        resource.setrlimit(kind, (limit, limit))
    # Default deny. No networking, subprocesses, namespace changes or device access.
    lib = C.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = C.c_void_p
    ctx = C.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("No syscall filter")
    allowed = """
    read write readv writev close lseek pread64 fstat newfstatat statx stat lstat
    openat getdents64 access faccessat faccessat2 readlink readlinkat getcwd fcntl
    mmap mprotect munmap mremap madvise brk futex sched_yield sched_getaffinity
    rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack getpid gettid getuid
    geteuid getgid getegid getppid uname sysinfo getrandom getrusage gettimeofday
    clock_gettime clock_nanosleep nanosleep times exit exit_group
    """
    for name in allowed.split():
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0 and lib.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0):
            raise RuntimeError("Cannot prepare syscall filter")
    if lib.seccomp_load(ctx):
        raise RuntimeError("Cannot apply syscall filter")
    lib.seccomp_release(ctx)


def main():
    sys.path.insert(0, "/packages")
    import cv2
    import numpy as np
    import scipy

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    request = json.load(sys.stdin)
    frames = {}
    for view, img in request["rgb"].items():
        buf = np.frombuffer(base64.b64decode(img), dtype=np.uint8)
        frames[view] = cv2.cvtColor(
            cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
        )
    scope = {
        "np": np,
        "scipy": scipy,
        "cv2": cv2,
        "math": math,
        "rgb": frames,
        "state": request["state"],
        "spatial": request["spatial"],
        "__name__": "__main__",
    }
    restrict()
    stream = io.StringIO()
    try:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            exec(compile(request["code"], "<python>", "exec"), scope)  # noqa: S102 - isolated calculator with seccomp applied
        output = stream.getvalue()
        result = {
            "output": output[:2500] + (" [truncated]" if len(output) > 2500 else ""),
            "points": scope.get("points"),
        }
        print(json.dumps(result, allow_nan=False, default=lambda value: value.tolist()))
    except BaseException as exc:  # noqa: BLE001 - report calculator failures, including SystemExit, as invalid plans
        print(json.dumps({"error": type(exc).__name__ + ": " + str(exc)[:300]}))


if __name__ == "__main__":
    main()
