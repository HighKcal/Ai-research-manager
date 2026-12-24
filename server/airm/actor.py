"""At most one private stdio connection. A committed attempt is never reissued."""

import fcntl
import os
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from . import codex_account, codex_isolation
from .access import check_session
from .catalog import project
from .common import Problem, Record, boot_id, encode, fingerprint, now, uid
from .conversations import (
    change,
    conversation,
    expired,
    interrupt,
    invalidate,
    task,
    task_change,
)
from .db import DB, Store, all_rows, one
from .events import observe, verify_interrupted_copy
from .files import atomic, hash_tree, materialize, read, root_handle
from .isolate import simulator_command
from .live import Active
from .model_relay import Relay, Routing
from .protocol import ProtocolError, Scope, Stdio, check
from .review import approval


def ticks(pid: int) -> int:
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def lease_file(store: Store, cid: str) -> Path:
    return store.root / "work" / (cid + ".lease")


def gone(store: Store, c: Record) -> bool:
    if c["child_boot"] and c["child_boot"] != boot_id():
        return True
    try:
        if c["child_pid"] is not None:
            try:
                if ticks(c["child_pid"]) == c["child_ticks"]:
                    return False
            except FileNotFoundError:
                pass
        lease = lease_file(store, c["conversation_id"])
        if lease.exists():
            with lease.open("rb+") as lock:
                fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return not c["child_pid"] or lease.exists()
    except OSError, ValueError, IndexError:
        return False


def freeze(db: DB, cid: str, reason: str, exit_code: int | None = None):
    """Close the entire old epoch, including responses whose final update failed."""
    c = conversation(db, cid)
    if c["state"] == "closed":
        return
    for intent in all_rows(
        db, "SELECT * FROM intents WHERE conversation_id=? AND state IN ('queued','attempted')", cid
    ):
        change(
            db,
            "intent",
            intent,
            state="unknown" if intent["attempted_at"] else "suppressed",
            reason=reason,
        )
    for row in all_rows(db, "SELECT * FROM requests WHERE epoch=?", c["epoch"]):
        if row["delivery"] == "attempted" or (
            row["delivery"] == "written" and not row["closed_at"]
        ):
            change(db, "request", row, delivery="unknown", reason=reason)
        else:
            invalidate(db, row, reason)
    for t in all_rows(db, "SELECT * FROM tasks WHERE conversation_id=? AND ended_at IS NULL", cid):
        task_change(
            db,
            t,
            "interrupted" if t["state"] == "queued" else "unknown",
            reason=reason,
            ended_at=now(),
        )
    updates: Record = {"state": "blocked", "reason": reason}
    if exit_code is not None:
        updates.update(exit_code=exit_code, exited_at=now())
    change(db, "conversation", conversation(db, cid), **updates)


def restart(store: Store):
    with store.tx(True) as db:
        for c in all_rows(
            db, "SELECT * FROM conversations WHERE state NOT IN ('closed','blocked')"
        ):
            if c["epoch"] or c["state"] != "opening":
                freeze(db, c["conversation_id"], "worker_restarted")


def valid_session(db: DB, row: Record) -> bool:
    if not row["session_id"]:
        return row.get("action") == "interrupt" and not row.get("device_id")
    try:
        user = check_session(db, row["session_id"], True)
        return user["device_id"] == row.get("decision_by", row.get("device_id"))
    except Problem:
        return False


def lock_work(path: Path) -> Record:
    files = hash_tree(path)
    for name in files:
        os.chmod(path / name, 0o400, follow_symlinks=False)
    for folder, _, _ in os.walk(path, topdown=False):
        os.chmod(folder, 0o500, follow_symlinks=False)
    check(files == hash_tree(path), "copy_changed")
    return files


class Actor:
    def __init__(
        self, store: Store, hook: Callable[[str], None] | None = None, *, live: Active | None = None
    ):
        self.live = live
        self.resources = ExitStack()
        self.store = store
        self.cid = ""
        self.peer: Stdio | None = None
        self.relay: Relay | None = None
        self.next_review_check = 0.0
        self.hook = hook or (lambda _: None)

    @property
    def work(self) -> Path:
        return self.store.root / "work" / self.cid

    def detach(self) -> int | None:
        try:
            return self.peer.close() if self.peer else None
        finally:
            self.peer = None
            self.relay = None
            self.resources.close()

    def block(self, reason: str):
        code = self.detach()
        if self.cid:
            with self.store.tx(True) as db:
                freeze(db, self.cid, reason, code)

    def recover(self):
        restart(self.store)

    def launch(self, opening: Record):
        with self.store.tx() as db:
            p = project(db, opening["project_id"])
            version = one(
                db,
                "SELECT * FROM revisions WHERE project_id=? AND revision_id=?",
                p["project_id"],
                opening["revision_id"],
            )
            if opening["account"] != "simulation":
                if not self.live:
                    raise ProtocolError("codex_worker_required")
                self.live.validate(db, opening)
            else:
                check(p["spec"]["simulation"], "scope_changed")
        check(p["scope_hash"] == opening["scope_hash"], "scope_changed")
        root = self.store.root / "snapshots" / version["revision_id"]
        source = {}
        with root_handle(root) as folder:
            for name in version["manifest"]["files"]:
                if name.startswith("code/"):
                    source[name[5:]] = read(folder, name)
        materialize(self.work, source)
        files = hash_tree(self.work)
        check(
            {"code/" + n: h for n, h in files.items()}
            == {n: h for n, h in version["manifest"]["files"].items() if n.startswith("code/")},
            "snapshot_changed",
        )
        epoch = uid()
        lease = lease_file(self.store, self.cid)
        lease.touch(mode=0o600, exist_ok=False)
        with self.store.tx(True) as db:
            c = conversation(db, self.cid)
            check(c["state"] == "opening" and not c["epoch"])
            project(db, c["project_id"])
            row = one(
                db,
                "SELECT * FROM intents WHERE conversation_id=? AND action='open' "
                "AND state='queued'",
                self.cid,
            )
            check(valid_session(db, row), "session_gone")
            change(db, "intent", row, state="attempted", epoch=epoch, attempted_at=now())
            change(
                db,
                "conversation",
                conversation(db, self.cid),
                epoch=epoch,
                child_boot=boot_id(),
                last_files_json=encode(files),
            )
        instructions = tuple(
            sorted(
                "/work/" + name
                for name in p["proof"]["instructions"]
                if Path(c["cwd"]).is_relative_to(Path("/work", name).parent)
            )
        )
        if c["account"] == "simulation":
            scope = Scope("offline", "simulation", "simulation", c["cwd"], instructions)
            command = simulator_command(self.work, c["cwd"], lease)
        else:
            active = self.live
            if not active:
                raise ProtocolError("codex_worker_required")
            grant = active.permit
            scope = Scope(
                grant.user_id,
                grant.workspace,
                grant.model,
                c["cwd"],
                instructions,
                "airm",
                grant.workspace_id,
            )
            folder = Path(
                self.resources.enter_context(
                    tempfile.TemporaryDirectory(dir=self.store.root / "secrets")
                )
            )
            path = folder / "model.sock"
            cid = self.cid
            self.relay = self.resources.enter_context(
                Relay(
                    path,
                    grant.model_dump(),
                    lambda sha: active.reserve(cid, epoch, sha),
                    routing=Routing(
                        lambda header: codex_account.credential(
                            self.store, grant, authorization=header
                        ),
                        lambda: active.route(cid, epoch),
                    ),
                )
            )
            atomic(folder / "relay-ca.pem", self.relay.ca)
            command = codex_isolation.command(active, self.work, scope, folder, path, lease)
            with self.store.tx() as db:
                active.validate(db, c)
                check(valid_session(db, row), "session_gone")
        peer = self.peer = Stdio(command, epoch)
        with self.store.tx(True) as db:
            change(
                db,
                "conversation",
                conversation(db, self.cid),
                child_pid=peer.child.pid,
                child_ticks=ticks(peer.child.pid),
            )
        peer.initialize(scope)
        thread = peer.start()
        with self.store.tx(True) as db:
            started = one(db, "SELECT * FROM intents WHERE intent_id=?", row["intent_id"])
            change(db, "intent", started, state="written", written_at=now())
            change(db, "conversation", conversation(db, self.cid), state="idle", thread_id=thread)

    def seal(self, c: Record):
        with self.store.tx(True) as db:
            row = one(
                db,
                "SELECT * FROM intents WHERE conversation_id=? AND action='close' "
                "AND state='queued'",
                self.cid,
            )
            check(valid_session(db, row), "session_gone")
            row = change(db, "intent", row, state="attempted", attempted_at=now())
        result = self.detach()
        check(gone(self.store, c), "child_unconfirmed")
        # An unsuccessful opening may not have created a copy. Once recorded,
        # losing that directory must not count as sealing an empty tree.
        if c["last_files"] is None and not self.work.exists():
            files = {}
        else:
            files = lock_work(self.work)
        with self.store.tx(True) as db:
            check(
                not db.execute(
                    "SELECT 1 FROM requests WHERE epoch=? AND (state='pending' OR "
                    "(decided_at IS NOT NULL AND delivery='none') OR delivery='attempted')",
                    (c["epoch"],),
                ).fetchone(),
                "unsealed_callback",
            )
            verify_interrupted_copy(db, c, files)
            check(
                not db.execute(
                    "SELECT 1 FROM intents WHERE conversation_id=? AND intent_id!=? "
                    "AND state IN ('queued','attempted')",
                    (self.cid, row["intent_id"]),
                ).fetchone()
            )
            change(db, "intent", row, state="written", written_at=now())
            change(
                db,
                "conversation",
                conversation(db, self.cid),
                state="closed",
                sealed_at=now(),
                sealed_files_json=encode(files),
                exited_at=c["exited_at"] or now(),
                exit_code=result if result is not None else c["exit_code"],
            )

    def drain(self, peer: Stdio) -> bool:
        consumed = False
        for _ in range(256):
            frame = peer.event()
            if frame is None:
                return consumed
            consumed = True
            if frame["method"] == "remoteControl/status/changed":
                check(
                    "id" not in frame and frame["params"].get("status") == "disabled",
                    "effective_policy",
                )
                continue
            if frame["method"] == "account/updated":
                if peer.scope:
                    peer.account(peer.scope)
                raise ProtocolError("account_changed")
            if "id" not in frame and frame["method"] in (
                "account/rateLimits/updated",
                "app/list/updated",
                "skills/changed",
            ):
                continue
            if frame["method"] in (
                "model/rerouted",
                "thread/settings/updated",
                "configWarning",
                "modelProvider/authRecoveryStarted",
                "account/login/completed",
            ):
                raise ProtocolError("effective_policy")
            observe(
                self.store,
                self.cid,
                peer.epoch,
                frame,
                provider_failure=self.relay.failure if self.relay else None,
            )
            self.hook(frame["method"])
        return True

    def validate_live(self, db: DB, c: Record):
        if c["account"] != "simulation":
            if not self.live:
                raise ProtocolError("codex_worker_required")
            self.live.validate(db, c)

    def check_terminal(self, peer: Stdio, c: Record, ended: Record):
        # A terminal turn without a final item or resolution must not strand
        # the only conversation slot. Check the same generation's history once,
        # then stop it and require an explicit PC seal. Never replay a response.
        if not peer.scope:
            raise ProtocolError("account_missing")

        def still_incomplete() -> bool:
            # An account or history read may itself produce notifications.
            # A late completion can release the turn while that RPC is in flight.
            self.drain(peer)
            with self.store.tx() as db:
                current = conversation(db, self.cid)
                return (
                    current["state"] == "active"
                    and current["epoch"] == peer.epoch
                    and current["version"] == c["version"]
                )

        peer.account(peer.scope)
        if not still_incomplete():
            return
        found = False
        for record in peer.history(c["thread_id"]):
            remote = record["entry"]
            if remote.get("id") == ended["turn_id"]:
                check(remote.get("status") == ended["state"], "conflicting_terminal")
                found = True
                break
        if still_incomplete():
            self.block("incomplete_terminal" if found else "unconfirmed_terminal")

    def transmit_intent(self, peer: Stdio, key: str):
        files = hash_tree(self.work)
        with self.store.tx(True) as db:
            row = one(db, "SELECT * FROM intents WHERE intent_id=?", key)
            if row["state"] != "queued":
                return
            action = row["action"]
            c = conversation(db, self.cid)
            self.validate_live(db, c)
            check(
                c["epoch"] == row["epoch"] == peer.epoch
                and row["conversation_id"] == self.cid
                and c["state"] == "active",
                "stale_connection",
            )
            project(db, c["project_id"])
            t = task(db, row["task_id"])
            check(t["conversation_id"] == self.cid)
            if action == "begin":
                check(t["state"] == "queued" and files == c["last_files"], "copy_changed")
            else:
                check(
                    (not row["turn_id"] or row["turn_id"] == t["turn_id"]) and t["turn_id"],
                    "turn_changed",
                )
            if action == "steer" and (
                t["state"] != "running"
                or db.execute(
                    "SELECT 1 FROM requests WHERE task_id=? AND closed_at IS NULL", (t["task_id"],)
                ).fetchone()
            ):
                change(db, "intent", row, state="suppressed", reason="late_instruction")
                return
            if action == "interrupt":
                check(t["state"] == "interrupting", "interrupt_conflict")
            check(valid_session(db, row), "session_gone")
            if action == "begin":
                task_change(db, t, "starting", before_json=encode(files))
            change(db, "intent", row, state="attempted", attempted_at=now())
        turn = None
        if action == "begin":
            turn = peer.begin(row["text"])
        elif action == "steer":
            peer.steer(t["turn_id"], row["text"])
        elif action == "interrupt":
            peer.interrupt(t["turn_id"])
        else:
            raise ProtocolError("unknown_intent")
        with self.store.tx(True) as db:
            current = one(db, "SELECT * FROM intents WHERE intent_id=?", key)
            change(db, "intent", current, state="written", written_at=now())
            if turn:
                current_task = task(db, t["task_id"])
                if current_task["state"] == "interrupting":
                    change(db, "task", current_task, turn_id=turn)
                else:
                    task_change(db, current_task, "running", turn_id=turn)

    def deliver(self, peer: Stdio, key: str):
        files = hash_tree(self.work)
        with self.store.tx(True) as db:
            row = one(db, "SELECT * FROM requests WHERE request_id=?", key)
            c = conversation(db, self.cid)
            t = task(db, row["task_id"])
            item = one(db, "SELECT * FROM items WHERE item_id=?", row["item_id"])
            if (
                row["delivery"] != "none"
                or row["closed_at"]
                or row["state"] not in ("accepted", "declined", "answered")
            ):
                return
            project(db, c["project_id"])
            check(
                row["epoch"] == c["epoch"] == peer.epoch
                and c["state"] == "active"
                and t["state"] == "running"
                and t["conversation_id"] == self.cid,
                "stale_connection",
            )
            self.validate_live(db, c)
            kind, allowed, target = approval(
                self.work, c, t, item, row["method"], row["target"]["params"]
            )
            target["rpc_id"] = row["rpc_key"]
            reason = None
            if expired(row):
                reason = "expired"
            elif not valid_session(db, row):
                reason = "session_gone"
            elif (
                fingerprint(target) != row["target_hash"]
                or kind != row["kind"]
                or row["state"] == "accepted"
                and (not allowed or files != t["before"])
            ):
                reason = "target_changed"
            if reason:
                invalidate(db, row, reason)
                interrupt(db, t, reason)
                return
            attempted = change(db, "request", row, delivery="attempted", attempted_at=now())
        self.hook("attempted")
        peer.reply(attempted["rpc_key"], attempted["response"])
        self.hook("after_write")
        with self.store.tx(True) as db:
            change(db, "request", attempted, delivery="written", written_at=now())
        # Explicit PC-only trial. Never consume a receipt after this write, even if queued.
        if c["account"].startswith("trial-") and attempted["reason"] == "trial_disconnect":
            raise ProtocolError("trial_disconnect")

    def step(self) -> None:
        with self.store.tx() as db:
            c = db.execute("SELECT * FROM conversations WHERE state!='closed'").fetchone()
        if not c:
            check(self.peer is None, "orphan_connection")
            self.cid = ""
            return
        self.cid = c["conversation_id"]
        if c["state"] == "blocked":
            if self.peer:
                self.block(c["reason"] or "blocked")
            return
        if c["state"] == "opening":
            check(self.peer is None)
            self.launch(c)
            return
        if c["state"] == "closing":
            self.seal(c)
            return
        peer = self.peer
        if not peer or peer.epoch != c["epoch"]:
            raise ProtocolError("connection_lost")
        if c["account"] != "simulation":
            with self.store.tx() as db:
                self.validate_live(db, c)
        if self.drain(peer):
            return
        if c["state"] == "idle":
            return
        with self.store.tx() as db:
            latest = db.execute(
                "SELECT turn_id, state, ended_at FROM tasks WHERE conversation_id=? "
                "ORDER BY rowid DESC LIMIT 1",
                (self.cid,),
            ).fetchone()
            pending = all_rows(
                db,
                "SELECT * FROM requests WHERE epoch=? AND delivery='none' AND "
                "closed_at IS NULL AND state IN ('accepted','declined','answered','pending') "
                "ORDER BY rowid",
                peer.epoch,
            )
            next_intent = db.execute(
                "SELECT * FROM intents WHERE conversation_id=? AND state='queued' "
                "ORDER BY rowid LIMIT 1",
                (self.cid,),
            ).fetchone()
        if latest and latest["ended_at"]:
            if now() - latest["ended_at"] >= 2000:
                self.check_terminal(peer, c, latest)
            return
        for r in pending:
            if r["state"] == "pending" and expired(r):
                with self.store.tx(True) as db:
                    latest = one(db, "SELECT * FROM requests WHERE request_id=?", r["request_id"])
                    if latest["state"] == "pending":
                        invalidate(db, latest, "expired", "expired")
                        interrupt(db, task(db, latest["task_id"]), "expired")
                return
        decided = next((r for r in pending if r["state"] != "pending"), None)
        review = next((r for r in pending if r["state"] == "pending" and r["can_accept"]), None)
        if review and time.monotonic() >= self.next_review_check:
            self.next_review_check = time.monotonic() + 1
            if hash_tree(self.work) != c["last_files"]:
                with self.store.tx(True) as db:
                    row = one(db, "SELECT * FROM requests WHERE request_id=?", review["request_id"])
                    if row["state"] == "pending":
                        invalidate(db, row, "target_changed")
                        interrupt(db, task(db, row["task_id"]), "target_changed")
                return
        if decided or next_intent:
            if peer.scope is None:
                raise ProtocolError("account_missing")
            peer.account(peer.scope)
            if self.drain(peer):
                return
            if decided:
                self.deliver(peer, decided["request_id"])
            elif next_intent:
                self.transmit_intent(peer, next_intent["intent_id"])

    def tick(self):
        try:
            self.step()
        except (
            Problem,
            ProtocolError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
        ) as exc:
            reason = (
                exc.code
                if isinstance(exc, Problem)
                else (str(exc) if isinstance(exc, ProtocolError) else "connection_error")
            )
            if (
                self.relay
                and self.relay.failure
                and reason in ("rpc_error", "response_timeout", "disconnected")
            ):
                reason = self.relay.failure
            self.block(reason)
