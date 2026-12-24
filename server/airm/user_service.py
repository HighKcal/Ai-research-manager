"""Pair an interactive, fully confined Codex actor with a transient user queue service.

The full-duplex socket is private and inherited as stdin. No listener, shell,
transfer of descriptors, credentials, user text or general launch RPC. The
service owns global scheduling, the client owns the DB worker lock. Losing
either side stops this pairing; per-run supervisors retain their own leases.
"""

import os
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .common import PLATFORM, Problem, require, uid
from .db import Store
from .live import load_permit


def receive(channel: socket.socket) -> bytes:
    try:
        data = channel.recv(257)
        require(0 < len(data) <= 256, "worker_service", 503)
        if data == b"busy":
            raise Problem(409, "already_running")
        return data
    except OSError:
        raise Problem(503, "worker_service") from None


@dataclass
class Service:
    channel: socket.socket
    process: subprocess.Popen

    def start(self, permit: str | None):
        self.channel.sendall(b"start:" + (permit or "").encode("ascii"))
        require(receive(self.channel) == b"running", "worker_service", 503)

    def is_alive(self) -> bool:
        return self.process.poll() is None and not select.select([self.channel], [], [], 0)[0]


@contextmanager
def paired(
    store: Store, lock: int, *, check: bool = False, cuda_batch: str | None = None
) -> Iterator[Service]:
    role = "check" if check else "worker"
    name = "airm-" + role + "-" + uid() + ".service"
    require(cuda_batch is None or re.fullmatch("[a-f0-9]{32}", cuda_batch), "training_pair")
    command = [
        "/usr/bin/systemd-run",
        "--user",
        "--unit=" + name,
        "--quiet",
        "--wait",
        "--collect",
        "--pipe",
        "--service-type=exec",
        "--property=Restart=no",
        "--property=UMask=0077",
        "--property=LimitCORE=0",
        "--working-directory=" + str(PLATFORM / "server"),
        "--setenv=AIRM_HOME=" + str(store.root),
        sys.executable,
        "-BEs",
        "-m",
        "airm.user_service",
        role,
        str(lock),
        name,
        *([cuda_batch] if cuda_batch else []),
    ]
    local, remote = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with local, remote:
        local.settimeout(15)
        process = subprocess.Popen(
            command,
            stdin=remote.fileno(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        remote.close()
        try:
            require(receive(local) == b"ready", "worker_service", 503)
            yield Service(local, process)
        finally:
            # EOF is the stop request. Never stop a unit by a guessed PID or name.
            local.close()
            try:
                result = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                raise Problem(503, "worker_service_stop") from None
            if sys.exc_info()[0] is None:
                require(result == 0, "worker_service", 503)


def check_service(store: Store):
    from .codex_isolation import check_isolation

    with store.lock("codex-probe") as lock, paired(store, lock, check=True) as service:
        check_isolation(store)
        service.channel.sendall(b"checked")
        require(receive(service.channel) == b"confirmed", "worker_service", 503)


def verify_owner(store: Store, channel: socket.socket, role: str, fd: str, name: str):
    require(
        role in ("check", "worker")
        and fd.isdecimal()
        and re.fullmatch(r"airm-" + role + r"-[a-f0-9]{32}\.service", name)
        and os.environ.get("INVOCATION_ID")
        and channel.family == socket.AF_UNIX
        and channel.type == socket.SOCK_SEQPACKET,
        "worker_service",
        503,
    )
    group = Path("/proc/self/cgroup").read_text().strip()
    require(group.startswith("0::/") and Path(group).name == name, "worker_service", 503)
    pid, user, _ = struct.unpack(
        "3i", channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    )
    lease = "codex-probe.lock" if role == "check" else "worker.lock"
    require(
        user == os.getuid()
        and pid > 0
        and os.path.samefile(f"/proc/{pid}/fd/{fd}", store.root / lease)
        and any(
            line.startswith("lock:")
            and line.split()[2:6] == ["FLOCK", "ADVISORY", "WRITE", str(pid)]
            for line in Path(f"/proc/{pid}/fdinfo/{fd}").read_text().splitlines()
        ),
        "worker_service",
        503,
    )


def serve(channel: socket.socket):
    from .worker import dispatch, exclusive_worker

    os.umask(0o077)
    store = Store.configured()
    role, fd, name, *more = sys.argv[1:]
    channel.settimeout(90)
    verify_owner(store, channel, role, fd, name)
    with store.lock("maintenance", shared=True):
        if role == "check":
            channel.sendall(b"ready")
            require(receive(channel) == b"checked", "worker_service", 503)
            channel.sendall(b"confirmed")
            return
        with exclusive_worker():
            channel.sendall(b"ready")
            token = receive(channel)
            if token != b"start:":
                permit = load_permit(store)
                require(
                    token == b"start:" + permit.key.encode("ascii"), "codex_consent_changed", 403
                )
                with store.tx() as db:
                    permit.check(db)
            cuda_batch = more[0] if more else None
            stopped = threading.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: stopped.set())
            queue = threading.Thread(
                target=dispatch, args=(store, stopped, cuda_batch), name="queue"
            )
            queue.start()
            try:
                channel.sendall(b"running")
                while not stopped.is_set() and not select.select([channel], [], [], 0.2)[0]:
                    require(queue.is_alive(), "queue_stopped", 503)
            finally:
                stopped.set()
                queue.join()


if __name__ == "__main__":
    with socket.socket(fileno=0) as channel:
        try:
            serve(channel)
        except Problem as error:
            if error.code == "already_running":
                channel.sendall(b"busy")
            sys.exit(2)
