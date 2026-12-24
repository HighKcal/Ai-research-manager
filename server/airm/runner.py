"""A tiny trusted PID 1 inside bwrap. Only this process sees the supervisor channel.

The payload inherits /dev/null as stdin. A terminal body result is sent before PID 1
waits for other descendants, so it is never confused with the unit's exit status.
"""

import ctypes
import json
import os
import resource
import select
import signal
import sys
import time
from pathlib import Path


def report(**message):
    try:
        os.write(0, (json.dumps(message) + "\n").encode())
    except BrokenPipeError:
        pass


def wait_training(
    pid: int, limit: float | None = 60.0, *, heartbeat: float | None = None
) -> tuple[int, str | None]:
    # The PID namespace's init owns the child; its unreaped PID cannot be reused.
    end = time.monotonic() + limit if limit is not None else float("inf")
    last = time.monotonic()
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return status, None
        remaining = end - time.monotonic()
        if remaining <= 0:
            reason = "time_limit"
        elif heartbeat is not None and time.monotonic() - last >= heartbeat:
            reason = "monitor_lost"
        elif select.select([0], [], [], min(remaining, 0.05))[0]:
            command = os.read(0, 1)
            if heartbeat is not None and command == b"H":
                last = time.monotonic()
                continue
            reason = {
                b"M": "vram_limit",
                b"P": "monitor_lost",
                b"E": "external_compute",
                b"R": "memory_limit",
            }.get(command, "supervisor_lost")
        else:
            continue
        os.kill(pid, signal.SIGKILL)
        status = os.waitpid(pid, 0)[1]
        # A child can exit between WNOHANG and kill. Its own exit takes precedence.
        return status, reason if os.waitstatus_to_exitcode(status) == -signal.SIGKILL else None


def main():
    if os.getpid() != 1 or ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        sys.exit(120)
    # Keep the payload behind a gate until its host identity has been recorded.
    research = os.environ.get("AIRM_RESEARCH") == "1"
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(w)
        os.dup2(os.open("/dev/null", os.O_RDONLY), 0)
        if os.read(r, 1) != b"1":
            os._exit(121)
        os.close(r)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if not research:
            resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024**2, 128 * 1024**2))
        elif sys.argv[1].startswith("/runtime/bin/"):
            # Only the payload, never PID 1, loads libraries from the selected runtime.
            os.environ["LD_LIBRARY_PATH"] = "/runtime/lib"
        os.execv(sys.argv[1], sys.argv[1:])
    os.close(r)
    info = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    report(ns_pid=pid, ticks=int(info[19]))
    if os.read(0, 1) != b"1":
        sys.exit(122)
    os.write(w, b"1")
    os.close(w)
    guard = None
    gpu = "CUDA_VISIBLE_DEVICES" in os.environ
    if research:
        timeout = os.environ["AIRM_TIMEOUT_S"]
        status, guard = wait_training(
            pid,
            float(timeout) if timeout else None,
            heartbeat=2.0 if os.environ["AIRM_MONITOR_REQUIRED"] else None,
        )
    elif "AIRM_BACKEND" in os.environ or gpu:
        status, guard = wait_training(pid, heartbeat=2.0 if gpu else None)
    else:
        _, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status)
    report(code=code, guard=guard, ended_at=time.time_ns() // 1000000, ended_ns=time.monotonic_ns())
    if guard and research:
        # Exiting PID 1 tears down only this PID namespace, including dataloader
        # children. Waiting for a surviving child would defeat resource limits.
        sys.exit(0)
    while True:
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            break
    sys.exit(0)


if __name__ == "__main__":
    main()
