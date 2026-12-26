"""One host worker. Experiment probes and systemd do not block the stdio actor."""

import os
import signal
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress

from . import gpu_exchange
from .actor import Actor
from .codex_isolation import authorize
from .common import Problem
from .db import Store
from .editions import observe_originals
from .files import beneath, read_fd, root_handle
from .scheduler import Scheduler, boot_check
from .training import grant_pair
from .user_service import paired


def presence(store: Store) -> str:
    return worker_status(store)[0]


def worker_status(store: Store) -> tuple[str, str | None]:
    """Display-only. Do not take a lock, signal a process or infer anything about the slot."""
    try:
        with root_handle(store.root) as root:
            try:
                with beneath(root, "worker.lock") as file:
                    record = read_fd(file, 192)
                    if not record:
                        return "stopped", None
                    parts = record.split()
                    pid, fd = map(int, parts[:2])
                    actual = os.stat(f"/proc/{pid}/fd/{fd}")
                    if os.path.samestat(actual, os.fstat(file)):
                        return "present", parts[2].decode() if len(parts) == 3 else None
                    return "stopped", None
            except FileNotFoundError:
                return "stopped", None
    except OSError, ValueError, Problem:
        return "unknown", None


def dispatch(store: Store, stopped: threading.Event, cuda_batch: str | None = None):
    scheduler = Scheduler(store, cuda_batch=cuda_batch, stopping=stopped.is_set)
    next_check = 0
    while not stopped.is_set():
        try:
            scheduler.tick()
            if not stopped.is_set() and time.monotonic() >= next_check:
                next_check = time.monotonic() + 5
                observe_originals(store)
        except Problem, OSError:
            stopped.wait(0.8)
        stopped.wait(0.3)
    # A shutdown may land in the gap between releasing a slot and collecting
    # the exited service. Do not tick again or start another queued job.
    # Unconfirmed cleanup remains pending for the next worker.
    with suppress(Problem, OSError):
        scheduler.clear_services()


@contextmanager
def exclusive_worker() -> Iterator[None]:
    """One worker per OS user, including isolated trials with a different DB."""
    with socket.socket(socket.AF_UNIX) as token:
        try:
            token.bind("\0airm-worker-" + str(os.getuid()))
        except OSError as exc:
            raise Problem(409, "already_running") from exc
        yield


def run(
    store: Store, *, codex: bool = False, cuda_batch: str | None = None, user_service: bool = False
):
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    with (
        store.lock("maintenance", shared=True),
        store.lock("worker") as lock,
        (
            paired(store, lock, cuda_batch=cuda_batch) if user_service else exclusive_worker()
        ) as service,
    ):
        boot_check(store)
        active = authorize(store) if codex else None
        if cuda_batch:
            grant_pair(store, cuda_batch)
        actor = Actor(store, live=active)
        actor.recover()
        gpu_exchange.recover(store)
        advice = None
        # A stale record after SIGKILL is insufficient. The referenced descriptor
        # must still be open on this very inode. No persistent heartbeat required.
        jobs = None
        try:
            if stopped.is_set():
                return
            if service:
                service.start(active.permit.key if active else None)
            else:
                jobs = threading.Thread(
                    target=dispatch, args=(store, stopped, cuda_batch), name="queue"
                )
                jobs.start()
            os.ftruncate(lock, 0)
            mode = " " + active.permit.key if active else ""
            os.write(lock, f"{os.getpid()} {lock}{mode}\n".encode())
            if active and not active.permit.trial:
                advice = threading.Thread(
                    target=gpu_exchange.process, args=(active, stopped), name="gpu-advice"
                )
                advice.start()
            while not stopped.is_set():
                if (jobs and not jobs.is_alive()) or (service and not service.is_alive()):
                    raise Problem(503, "queue_stopped")
                try:
                    actor.tick()
                except Problem:
                    actor.detach()
                    stopped.wait(1)
                stopped.wait(0.06 if actor.peer else 0.25)
        finally:
            stopped.set()
            if jobs and jobs.ident is not None:
                jobs.join()
            if advice and advice.ident is not None:
                advice.join()
            if actor.peer:
                actor.block("worker_stopped")
