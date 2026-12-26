"""Outgoing mobile service. A new process discards unfinished enrollment and proof state."""

import signal
import threading
import time
from contextlib import suppress
from typing import Literal

from pydantic import Field, ValidationError

from ..access import Boundary, Id
from ..catalog import Input
from ..common import Problem, Record, digest, now, require, uid
from ..db import Store, control, seq
from ..private import delivery, push_credentials
from ..push import Prepare
from ..secrets import local_file
from .auth import Identity
from .channel import Peer, run
from .config import Config, configured
from .gateway import Relay
from .registry import current, discard_pair, start
from .views import Changes, changes


class Envelope(Input):
    protocol_version: Literal[2]
    request_ref: Id
    action: str = Field(pattern=r"^[a-z]+\.[a-z_]+$", max_length=48)
    input: Record
    confirmation: str | None = Field(default=None, max_length=128)


def delivery_policy(cfg: Config, send_push: bool) -> tuple[Boundary, Prepare | None]:
    public, transport = None, None
    hashes: dict[str, str] = {}
    if send_push:
        require(not cfg.options.rehearsal and cfg.options.allow_apple_push, "push_disabled", 403)
        public, transport, hashes = push_credentials(cfg.store, cfg.options.vapid_contact or "")

    def permitted():
        try:
            return cfg.current() and all(
                digest(local_file(cfg.store, name)) == sha for name, sha in hashes.items()
            )
        except OSError, Problem, ValueError:
            return False

    return Boundary(
        cfg.store, cfg.app.origin, mode="relay", push_key=public, permitted=permitted
    ), transport


class Mobile(Identity):
    def __init__(self, cfg: Config, send_push: bool = False):
        super().__init__(cfg, uid())
        self.boundary, self.transport = delivery_policy(cfg, send_push)
        self.alias = ""
        self.last: tuple[str, str] = ("", "")
        self.next_heartbeat = 0.0
        with self.store.tx(True) as db:
            start(db, cfg, self.instance, send_push)

    def route(self) -> tuple[str, int]:
        with self.store.tx() as db:
            current(db, self.instance, online=False)
            row = db.execute(
                "SELECT alias,expires_at FROM remote_pairs WHERE instance=?", (self.instance,)
            ).fetchone()
            if not row:
                row = db.execute(
                    "SELECT i.alias,i.expires_at FROM remote_installations i JOIN devices d USING(device_id) "
                    "WHERE d.revoked_at IS NULL AND i.origin=? AND i.pin=? AND i.expires_at>?",
                    (self.cfg.app.origin, self.cfg.options.pin, now()),
                ).fetchone()
                if not row:
                    self.alias = ""
                    return "", 0
        if row["expires_at"] <= now():
            with self.store.tx(True) as db:
                if db.execute(
                    "SELECT 1 FROM remote_pairs WHERE expires_at<=?", (now(),)
                ).fetchone():
                    discard_pair(db)
            self.alias = ""
            return "", 0
        self.alias = row["alias"]
        return self.alias, row["expires_at"]

    def status(self, state: str):
        key = (state, self.alias)
        if key == self.last and time.monotonic() < self.next_heartbeat:
            return
        with self.store.tx(True) as db:
            updated = db.execute(
                "UPDATE remote_control SET state=?,route_hash=?,heartbeat=? "
                "WHERE instance=? AND enabled=1 AND heartbeat<=?",
                (
                    state,
                    digest(self.alias.encode())
                    if self.alias and state in ("joined", "online")
                    else "",
                    now(),
                    self.instance,
                    now(),
                ),
            )
            if updated.rowcount != 1 and state in ("joined", "online"):
                raise Problem(403, "remote_disabled")
        self.last = key
        self.next_heartbeat = time.monotonic() + 3

    def changed(self, peer: Peer) -> Record | None:
        if peer.device:
            with self.store.tx() as db:
                if peer.cursor is None:
                    self.device(db, peer)
                else:
                    actor = self.user(db, peer)
                    if seq(db) != peer.cursor:
                        generation = control(db)["generation"]
                        feed = changes(
                            db,
                            actor["device_id"],
                            Changes(after=peer.cursor, generation=generation),
                        )
                        peer.cursor = feed["next"]
                        if feed["changes"] or feed["reset"]:
                            return {
                                "protocol_version": 2,
                                "type": "changed",
                                "generation": generation,
                                "as_of_seq": seq(db),
                                "server_time": now(),
                            }
        return None

    def handle(self, peer: Peer, request: Record) -> Record:
        ref = request.get("request_ref")
        response: Record = {
            "protocol_version": 2,
            "request_ref": ref if isinstance(ref, str) and len(ref) == 32 else None,
        }
        try:
            packet = Envelope.model_validate(request)
            if packet.action.startswith(("pair.", "install.", "login.")):
                require(packet.confirmation is None, "action_denied", 403)
                response["result"] = self.authenticate(peer, packet.action, packet.input)
            else:
                gateway = Relay(self, peer, packet.action, self.boundary)
                response["result"] = gateway.dispatch(packet.input, packet.confirmation)
                response.update(gateway.snapshot)
                peer.last_seq = gateway.snapshot["as_of_seq"]
        except ValidationError, ValueError, TypeError, RecursionError, OverflowError:
            response["error"] = {"status": 422, "code": "invalid_input"}
        except Problem as exc:
            response["error"] = {"status": exc.status, "code": exc.code}
        with self.store.tx() as db:
            peer.check()
            return {
                "generation": control(db)["generation"],
                "server_time": now(),
                "as_of_seq": peer.last_seq,
                **response,
            }


def serve(
    store: Store,
    rehearsal: bool,
    send_push: bool = False,
    *,
    shutdown: threading.Event | None = None,
    wake: threading.Event | None = None,
):
    with store.lock("maintenance", shared=True), store.lock("private"):
        cfg = configured(store, rehearsal)
        stop = shutdown if shutdown is not None else threading.Event()
        app = Mobile(cfg, send_push)
        previous = (
            {}
            if shutdown is not None
            else {
                sig: signal.signal(sig, lambda *_: stop.set())
                for sig in (signal.SIGINT, signal.SIGTERM)
            }
        )
        try:
            with delivery(app.boundary, app.transport):
                run(cfg, app, stop, wake=wake)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            with suppress(Problem):
                if app.last[0] not in ("blocked", "quota"):
                    app.status("offline")
                with store.tx(True) as db:
                    discard_pair(db)
                    db.execute("DELETE FROM remote_challenges")
