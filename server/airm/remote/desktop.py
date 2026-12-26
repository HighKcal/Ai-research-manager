"""PC-only launcher. The admin API is loopback-only and independent of the outgoing link."""

import argparse
import errno
import fcntl
import os
import socket
import threading
import time
import webbrowser
from contextlib import suppress
from typing import Literal

import uvicorn
from pydantic import Field

from ..access import Boundary
from ..api import build
from ..catalog import Input
from ..common import Problem, Record, decode, now, require, uid
from ..db import Store
from ..files import atomic, beneath, read_fd, root_handle
from ..worker import presence
from . import provision
from .pc import overview
from .service import serve


class Running(Input):
    pid: int = Field(gt=0)
    fd: int = Field(ge=0)
    port: int = Field(ge=1024, le=65535)
    instance: str = Field(pattern="^[0-9a-f]{32}$")

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def running(store: Store) -> Running | None:
    # A stale record and a reused PID do not establish ownership of a running PC service.
    with root_handle(store.root) as folder:
        try:
            with beneath(folder, "desktop.lock") as fd:
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    return None
                except BlockingIOError:
                    pass
                raw = read_fd(fd, 512)
                if raw:
                    record = Running.model_validate(decode(raw))
                    active = os.stat(f"/proc/{record.pid}/fd/{record.fd}")
                    if os.path.samestat(active, os.fstat(fd)):
                        return record
        except FileNotFoundError, ProcessLookupError, ValueError:
            pass
    return None


type Command = Literal["stop", "retry", "pause"]


def signal_pc(store: Store, command: Command) -> bool:
    record = running(store)
    if not record:
        return False
    atomic(store.root / ("desktop." + command), record.instance.encode())
    return True


def stop_pc(store: Store):
    if signal_pc(store, "stop"):
        end = time.monotonic() + 25
        while running(store):
            require(time.monotonic() < end, "desktop_still_running", 409)
            time.sleep(0.1)


def status(store: Store) -> Record:
    launch = running(store)
    with store.tx() as db:
        info = overview(db)
    state = info["state"]
    if state != "disabled" and (store.root / "secrets" / provision.PENDING).exists():
        state = "installation_pending"
    return {
        "pc": launch.url if launch else None,
        "relay": state,
        "phone_paired": bool(info["installation"]),
        "worker": presence(store),
    }


class Desktop(uvicorn.Server):
    def __init__(
        self, store: Store, record: Running, *, rehearsal: bool, browse: bool, until: int | None
    ):
        self.store = store
        self.record = record
        self.rehearsal = rehearsal
        self.browse = browse
        self.until = until
        self.link: threading.Thread | None = None
        self.cancel = threading.Event()
        self.wake = threading.Event()
        self.retry = False
        self.announced = False
        super().__init__(
            uvicorn.Config(
                build(Boundary(store, record.url)),
                host="127.0.0.1",
                port=record.port,
                proxy_headers=False,
                access_log=False,
                server_header=False,
                log_level="warning",
                timeout_graceful_shutdown=10,
            )
        )

    def consume(self, command: Command):
        name = "desktop." + command
        path = self.store.root / name
        if not path.exists():
            return False
        with root_handle(self.store.root) as folder, beneath(folder, name) as fd:
            exact = read_fd(fd, 32) == self.record.instance.encode()
        if exact:
            path.unlink(missing_ok=True)
        return exact

    def connect(self, requested: bool):
        if self.link and self.link.is_alive():
            return
        self.cancel = threading.Event()
        self.wake.clear()

        def outbound():
            try:
                cfg = provision.active(self.store)
                if not cfg or cfg.rehearsal != self.rehearsal:
                    return
                with self.store.tx() as db:
                    row = db.execute("SELECT * FROM remote_control WHERE enabled=1").fetchone()
                    if (
                        not row
                        or row["release"] != cfg.app.release
                        or (not requested and row["state"] in ("blocked", "quota"))
                    ):
                        return
                serve(self.store, self.rehearsal, shutdown=self.cancel, wake=self.wake)
            except Problem, OSError, ValueError:
                # The PC API and independently started worker stay up on a refused launch.
                return

        self.link = threading.Thread(target=outbound, name="phone-link")
        self.link.start()

    async def on_tick(self, counter: int) -> bool:
        if await super().on_tick(counter):
            return True
        if not self.announced:
            self.announced = True
            os.ftruncate(self.record.fd, 0)
            os.pwrite(self.record.fd, self.record.model_dump_json().encode(), 0)
            self.connect(False)
            print("AIRM PC", self.record.url, flush=True)
            if self.browse:
                threading.Thread(
                    target=webbrowser.open, args=(self.record.url,), daemon=True
                ).start()
        if counter % 5 == 0:
            if self.consume("stop"):
                return True
            if self.until is not None and (
                now() >= self.until or status(self.store)["relay"] == "disabled"
            ):
                return True
            if self.consume("pause"):
                self.cancel.set()
                self.retry = False
            active = self.link and self.link.is_alive()
            if self.consume("retry"):
                self.retry = not active or self.cancel.is_set()
                if not self.retry:
                    self.wake.set()
            if self.retry and not active:
                self.retry = False
                self.connect(True)
        return False


def start(store: Store, *, rehearsal=False, browse=True, until: int | None = None, port=8741):
    with store.lock("maintenance", shared=True):
        existing = running(store)
        if existing:
            require(until is None, "already_running", 409)
            if browse:
                webbrowser.open(existing.url)
            return
        with store.lock("desktop") as fd, store.lock("api"), socket.socket() as sock:
            with store.tx():
                pass
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                sock.bind(("127.0.0.1", 0))
            record = Running(pid=os.getpid(), fd=fd, port=sock.getsockname()[1], instance=uid())
            server = Desktop(store, record, rehearsal=rehearsal, browse=browse, until=until)
            try:
                server.run(sockets=[sock])
            finally:
                server.cancel.set()
                if server.link:
                    server.link.join()
                os.ftruncate(fd, 0)
                for command in ("retry", "pause", "stop"):
                    with suppress(Problem, OSError):
                        server.consume(command)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="airm-pc")
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("start")
    launch.add_argument("--background", action="store_true")
    launch.add_argument("--rehearsal", action="store_true")
    for action in ("stop", "pause", "retry", "status", "block", "remove-link"):
        commands.add_parser(action)
    args = parser.parse_args()
    store = Store.configured()
    try:
        match args.action:
            case "start":
                start(store, rehearsal=args.rehearsal, browse=not args.background)
            case "stop":
                stop_pc(store)
            case "pause" | "retry":
                require(signal_pc(store, args.action), "desktop_not_running", 409)
            case "block":
                provision.block(store)
            case "remove-link":
                provision.remove(store)
            case "status":
                info = status(store)
                print(
                    "PC",
                    info["pc"] or "꺼짐",
                    "· 중계",
                    info["relay"],
                    "· iPhone",
                    "등록됨" if info["phone_paired"] else "미등록",
                    "· 작업자",
                    info["worker"],
                )
    except Problem as exc:
        parser.error(exc.code)
    except OSError, ValueError:
        parser.error("PC 설치와 개인 자료 경로를 확인하세요.")


if __name__ == "__main__":
    main()
