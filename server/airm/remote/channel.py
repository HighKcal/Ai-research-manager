"""One outgoing PC socket, one serial Noise stream, no replay queue."""

import asyncio
import http.client
import logging
import re
import secrets
import socket
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlsplit

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from ..common import Problem, Record, decode, encode, now, require, uid
from ._noise import Responder
from .config import Config

FRAME = 32768 - 16
MAX_MESSAGE = 1024 * 1024
ID = re.compile(r"[0-9a-f]{32}")


@dataclass
class Peer:
    alias: str
    channel: str = field(default_factory=uid)
    closed: threading.Event = field(default_factory=threading.Event)
    device: str | None = None
    policy: str = ""
    cursor: int | None = None
    last_seq: int = 0
    missing: str | None = None

    def check(self):
        require(not self.closed.is_set(), "channel_closed", 401)


class Application(Protocol):
    def route(self) -> tuple[str, int]: ...
    def status(self, state: str) -> None: ...
    def hello(self, peer: Peer) -> Record: ...
    def handle(self, peer: Peer, request: Record) -> Record: ...
    def changed(self, peer: Peer) -> Record | None: ...


def obj(raw: bytes | str) -> Record:
    result = decode(raw)
    if not isinstance(result, dict):
        raise TypeError
    return result


class Channel:
    """The relay channel id routes frames. The PC's unrelated peer id binds authentication."""

    def __init__(self, config: Config, generation: str, channel: str, alias: str):
        self.peer = Peer(alias)
        self.tag = bytes.fromhex(channel)
        self.release = config.app.release
        context = f"airm/2\n{config.app.origin}\n{self.release}\n{generation}\n{channel}\n{alias}"
        self.noise = Responder(config.secret, context.encode())
        self.phase = "noise"
        self.deadline = time.monotonic() + 10
        self.pending: Future[Record] | None = None

    async def send(self, ws: ClientConnection, value: Record):
        self.peer.check()
        body = encode(value).encode()
        if len(body) > MAX_MESSAGE:
            body = encode(
                {
                    "protocol_version": 2,
                    "request_ref": value.get("request_ref"),
                    "error": {"code": "message_too_large", "status": 413},
                }
            ).encode()
        sealed = self.noise.seal(body)
        for pos in range(0, len(sealed), FRAME):
            await ws.send(self.tag + sealed[pos : pos + FRAME])

    async def incoming(
        self, ws: ClientConnection, data: bytes, app: Application, pool: ThreadPoolExecutor
    ):
        if not data.startswith(self.tag):
            return
        frame = data[16:]
        if self.phase == "noise":
            await ws.send(self.tag + self.noise.handshake(frame))
            self.phase = "hello"
            return
        if self.pending:
            raise ValueError
        clear = self.noise.open(frame)
        if not clear:
            if not self.deadline:
                self.deadline = time.monotonic() + 15
            return
        self.deadline = 0
        data_in = obj(clear)
        if self.phase == "hello":
            if data_in != {"type": "hello", "release": self.release, "protocol_version": 2}:
                raise ValueError
            self.phase = "ready"
            await self.send(ws, {"type": "hello", "protocol_version": 2, **app.hello(self.peer)})
        else:
            self.pending = pool.submit(app.handle, self.peer, data_in)


async def receive(ws: ClientConnection, timeout: float):
    # Cancellation of recv (not recv_streaming) leaves the next complete message available.
    async with asyncio.timeout(timeout):
        return await ws.recv()


async def serve_socket(
    cfg: Config,
    ws: ClientConnection,
    app: Application,
    pool: ThreadPoolExecutor,
    stop: threading.Event,
):
    greeting = await receive(ws, 10)
    require(isinstance(greeting, str), "invalid_room")
    ready = obj(greeting)
    generation = ready["generation"]
    require(ready["type"] == "ready" and ID.fullmatch(generation), "invalid_room")
    route: tuple[str, int] | None = None
    current: Channel | None = None
    poll = 0.0
    release_check = time.monotonic() + 600
    active = False

    async def close(notify: bool = True):
        nonlocal current
        if current:
            old, current = current, None
            old.peer.closed.set()
            if old.pending:
                old.pending.cancel()
            if notify:
                await ws.send(encode({"type": "close", "channel": old.tag.hex()}))

    try:
        while not stop.is_set():
            stamp = time.monotonic()
            if stamp >= release_check:
                await asyncio.to_thread(cfg.check_release)
                if stop.is_set():
                    return
                stamp = time.monotonic()
                release_check = stamp + 600
            if stamp >= poll:
                require(cfg.current(), "remote_disabled", 403)
                fresh = app.route()
                if route != fresh:
                    if current and current.peer.alias != fresh[0]:
                        await close()
                    route = fresh
                    active = False
                    await ws.send(encode({"type": "join", "alias": route[0], "until": route[1]}))
                if active:
                    app.status("joined" if current and current.phase == "ready" else "online")
                poll = stamp + 0.5
                if current and current.phase == "ready" and not current.pending:
                    try:
                        if update := app.changed(current.peer):
                            await current.send(ws, update)
                    except Problem:
                        await close()
            if current and current.deadline and stamp >= current.deadline:
                await close()
            if current and current.pending and current.pending.done():
                result = current.pending.result()
                current.pending = None
                await current.send(ws, result)
            try:
                raw = await receive(ws, 0.015 if current and current.pending else 0.25)
            except TimeoutError:
                continue
            if isinstance(raw, str):
                packet = obj(raw)
                kind = packet["type"]
                if kind == "join":
                    active = route is not None and packet["alias"] == route[0]
                elif kind == "close":
                    if current and packet["channel"] == current.tag.hex():
                        await close(False)
                elif kind == "ready":
                    ch = packet["channel"]
                    require(ID.fullmatch(ch) and packet["generation"] == generation, "invalid_room")
                    await close(False)
                    if (
                        active
                        and route
                        and route[0]
                        and packet["alias"] == route[0]
                        and route[1] > now()
                    ):
                        current = Channel(cfg, generation, ch, route[0])
                    else:
                        await ws.send(encode({"type": "close", "channel": ch}))
                elif kind != "health":
                    raise ValueError
            elif current:
                try:
                    await current.incoming(ws, raw, app, pool)
                except ValueError, TypeError, Problem, RecursionError, OverflowError:
                    await close()
    finally:
        await close(False)


@asynccontextmanager
async def outgoing(cfg: Config):
    target = urlsplit(cfg.app.relay)
    require(target.hostname, "remote_origin")
    quiet = logging.getLogger("airm.remote.socket")
    quiet.disabled = True
    # Pin a single TCP destination and forbid redirects. The owner event loop
    # performs every TLS read, write, keepalive and close on the same thread.
    with socket.create_connection((target.hostname or "", target.port or 443), timeout=6) as sock:
        sock.setblocking(False)
        async with connect(
            f"{cfg.app.relay}/v2/{cfg.app.release}",
            sock=sock,
            proxy=None,
            ssl=cfg.tls(),
            additional_headers={"Authorization": "Bearer " + cfg.credential},
            user_agent_header=None,
            compression=None,
            max_size=32768,
            max_queue=64,
            open_timeout=8,
            close_timeout=2,
            ping_interval=30,
            ping_timeout=15,
            logger=quiet,
        ) as ws:
            yield ws


async def _session(cfg: Config, app: Application, pool: ThreadPoolExecutor, stop: threading.Event):
    async with outgoing(cfg) as ws:
        # A desktop pause during the upgrade must not wait for the room greeting.
        if not stop.is_set():
            await serve_socket(cfg, ws, app, pool, stop)


def _wait_for_link(
    cfg: Config, app: Application, stop: threading.Event, delay: float, wake: threading.Event | None
) -> bool:
    # A sleeping PC must notice a desktop block before it contacts either service again.
    if not cfg.options.binding and wake is None:
        return not stop.wait(delay)
    while delay > 0:
        part = min(delay, 1)
        if stop.wait(part) or not cfg.current():
            return False
        try:
            app.route()
        except Problem as error:
            if error.status != 503:
                return False
        if wake is not None and wake.is_set():
            return True
        delay -= part
    return True


def run(
    cfg: Config, app: Application, stop: threading.Event, *, wake: threading.Event | None = None
):
    failures = 0
    delays = (1, 2, 4, 8, 16, 30)
    if cfg.options.binding:
        delays += (120, 300, 900)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="remote-rpc") as pool:
        while not stop.is_set():
            if not cfg.current():
                app.status("blocked")
                break
            started = time.monotonic()
            try:
                app.route()
                cfg.check_release()
                if stop.is_set():
                    return
                require(cfg.current(), "remote_disabled", 403)
                app.route()
                asyncio.run(_session(cfg, app, pool, stop))
            except InvalidStatus as exc:
                if exc.response.status_code in (401, 403, 404, 410, 429):
                    app.status("quota" if exc.response.status_code == 429 else "blocked")
                    return
            except ConnectionClosed as exc:
                if exc.rcvd and exc.rcvd.code == 4029:
                    app.status("quota")
                    return
                # A new PC took the only slot. Do not evict it in a reconnect loop.
                if exc.rcvd and exc.rcvd.code == 4001:
                    app.status("blocked")
                    return
            except Problem as exc:
                if exc.status != 503:
                    app.status("quota" if exc.status == 429 else "blocked")
                    return
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RecursionError,
                WebSocketException,
                http.client.HTTPException,
            ):
                pass
            if time.monotonic() - started > 60:
                failures = 0
            # Only a manual retry during this outage can shorten the current wait.
            # It never tears down a healthy session or resets the retry limit.
            if wake is not None:
                wake.clear()
            app.status("offline")
            if failures >= len(delays):
                return
            delay = delays[failures] + secrets.randbelow(501) / 1000
            if not _wait_for_link(cfg, app, stop, delay, wake):
                return
            failures += 1
