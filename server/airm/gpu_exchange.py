"""One explicitly requested GPU comparison on a running authorized non-trial worker."""

import sqlite3
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from . import codex_account, codex_isolation, gpu_advice, gpu_profiles, gpu_reply, live
from . import gpu_consult as consult
from . import gpu_metrics as metrics
from .common import Problem, Record, encode, fingerprint, now, require
from .db import DB, Store, event
from .files import atomic
from .model_relay import Projection, Relay, Routing
from .protocol import ProtocolError, Scope, Stdio

# General Codex trials do not verify this separate, tool-free comparison payload.
# Pin the tested pair explicitly so a CLI update never inherits this check.
# Eligibility alone does not grant a project permit or consent to either contact.
VERIFIED_TARGETS: frozenset[tuple[str, str]] = frozenset({("0.180.0-alpha.5.1", "gpt-6.2-sol")})
REJECTED = "gpu_metrics_target"
ERRORS = (
    OSError,
    Problem,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    IndexError,
    RuntimeError,
    ArithmeticError,
    sqlite3.Error,
    ProtocolError,
    subprocess.SubprocessError,
)


def target(
    db: DB, store: Store, pid: str, rid: str, *, reserved: bool = False
) -> tuple[live.Permit, codex_account.Account]:
    from .worker import worker_status

    grant = live.load_permit(store)
    require(
        not grant.trial
        and grant.project_id == pid
        and grant.revision_id == rid
        and grant.transmit
        and grant.existing_plan_only,
        REJECTED,
        403,
    )
    grant.check(db)
    require((grant.cli_version, grant.model) in VERIFIED_TARGETS, "gpu_metrics_unverified", 403)
    require(worker_status(store) == ("present", grant.key), "codex_worker_required", 403)
    status = grant.status(db)
    require(
        status["remaining"] >= int(not reserved)
        and status["requests_left"] >= (0 if reserved else 2),
        "codex_limit",
        409,
    )
    login = codex_account.inspect(store)
    require(
        (login.user, login.workspace_id) == (grant.user_id, grant.workspace_id)
        and login.plan in codex_account.PLANS - {"unknown", "free"},
        REJECTED,
        403,
    )
    require(
        not db.execute("SELECT 1 FROM conversations WHERE state!='closed'").fetchone(),
        "active_work",
        409,
    )
    return grant, login


def proposal(db: DB, store: Store, plan: Record, data: Record) -> Record:
    grant, login = target(db, store, plan["project_id"], plan["revision_id"])
    return metrics.bind(
        data, login.tag, grant.model, fingerprint(grant.key), grant.expires_at, login.plan
    )


def authorized(db: DB, store: Store, row: Record, *, reserved: bool = False) -> live.Permit:
    summary = row["summary"]
    grant, login = target(db, store, row["project_id"], row["revision_id"], reserved=reserved)
    require(
        grant.model == summary["model"]
        and fingerprint(grant.key) == summary["permit_hash"]
        and grant.expires_at == summary["permit_expires_at"]
        and login.tag == summary["account_tag"]
        and login.plan == summary["plan_type"],
        REJECTED,
        403,
    )
    return grant


PENDING = "SELECT * FROM gpu_advice WHERE state='requested' AND json_extract(summary_json,'$.mode')='gpu_metrics'"


def recover(store: Store):
    """Never restart a task authorized for a previous worker, including pre-dispatch tasks."""
    with store.tx(True) as db:
        for row in list(db.execute(PENDING)):
            consult.finish(db, row, "unknown")


def check(db: DB, active: live.Active, ticket: Record, stopped: threading.Event) -> Record:
    row = consult.get(db, ticket["conversation_id"])
    require(
        metrics.external(row)
        and consult.bound(row) == ticket
        and row["state"] == "requested"
        and not stopped.is_set(),
        REJECTED,
        409,
    )
    consult.check_record(db, row)
    require(
        authorized(db, active.store, row, reserved=True) == active.permit
        and consult.status(db, row) == "requested"
        and now() >= metrics.last_contact(db, row),
        REJECTED,
        409,
    )
    return row


def reserve(active: live.Active, ticket: Record, stopped: threading.Event, sha: str | None):
    """Commit the precise contact before the upstream call. No network inside the lock."""
    index = int(sha is not None)
    with active.store.tx(True) as db:
        row = check(db, active, ticket, stopped)
        require(
            row["attempted_at"] is not None
            and metrics.stages(db, row) == index
            and (not index or sha == row["summary"]["wire_hash"]),
            REJECTED,
            403,
        )
        event(db, metrics.STAGES[index], row["conversation_id"], 1, row["project_id"])
        metrics.stages(db, row)


def exchange(
    active: live.Active,
    row: Record,
    stopped: threading.Event,
    received: Callable[[bool, int], None],
) -> Record:
    """Run a fresh isolated peer with a disposable empty workspace and no actionable channel."""
    grant = active.permit
    store = active.store
    summary = row["summary"]
    ticket = consult.bound(row)
    scope = Scope(
        grant.user_id,
        grant.workspace,
        grant.model,
        "/work",
        (),
        "airm",
        grant.workspace_id,
        summary["plan_type"],
    )
    remote: Record = {}
    armed = threading.Event()

    def project(raw: bytes) -> bytes:
        require(armed.wait(1) and not stopped.is_set(), gpu_reply.INVALID, 403)
        return metrics.project_request(summary, raw)

    def validate(raw: bytes):
        try:
            remote.update(gpu_reply.stream(summary, raw))
        except (Problem, ValueError, KeyError, AttributeError, TypeError, RecursionError) as error:
            raise Problem(422, gpu_reply.INVALID) from error

    def before_contact(post: bool):
        # Recheck the session and the turn after the reservation transaction.
        # A policy notice can invalidate the peer while the ledger is busy.
        with store.tx() as db:
            current = check(db, active, ticket, stopped)
            require(metrics.stages(db, current) == (2 if post else 1), REJECTED, 409)
        require(
            not stopped.is_set()
            and consult.valid_time(row, now())
            and (not post or armed.is_set()),
            gpu_reply.INVALID,
            403,
        )

    routing = Routing(
        lambda auth: codex_account.credential(store, grant, authorization=auth),
        lambda: reserve(active, ticket, stopped, None),
        projection=Projection(project, validate, before_contact, received),
    )
    with tempfile.TemporaryDirectory(dir=store.root / "secrets") as name:
        folder = Path(name)
        path = folder / "model.sock"
        lease = folder / "lease"
        lease.touch(mode=0o600)
        work = folder / "work"
        work.mkdir(mode=0o700)
        with Relay(
            path,
            grant.model_dump(),
            lambda sha: reserve(active, ticket, stopped, sha),
            routing=routing,
        ) as relay:

            def running() -> bool:
                return (
                    not relay.failure
                    and not stopped.is_set()
                    and now() < grant.expires_at
                    and consult.valid_time(row, now())
                )

            atomic(folder / "relay-ca.pem", relay.ca)
            command = codex_isolation.command(active, work, scope, folder, path, lease)
            with store.tx() as db:
                check(db, active, ticket, stopped)
            peer = Stdio(command, row["epoch"])
            try:
                peer.initialize(scope)
                thread = peer.start()
                require(running() and routing.cached is not None, REJECTED, 409)
                gpu_reply.before_turn(peer, thread)
                require(running(), REJECTED, 409)
                turn = peer.begin(encode(summary["candidates"]))
                result = gpu_reply.read(peer, ticket, summary, thread, turn, running, armed.set)
                require(
                    running()
                    and remote
                    and remote == {k: v for k, v in result.items() if k != "peer_hash"}
                    and not any(work.iterdir()),
                    gpu_reply.INVALID,
                    409,
                )
                return result
            finally:
                armed.clear()
                relay.stopping.set()
                peer.close()
                if relay.failure and relay.failure != "relay_closed":
                    raise Problem(429 if relay.failure.endswith("_429") else 502, relay.failure)


def once(active: live.Active, stopped: threading.Event):
    store = active.store
    with store.tx() as db:
        pending = db.execute(
            PENDING + " AND attempted_at IS NULL ORDER BY rowid LIMIT 1"
        ).fetchone()
        if not pending:
            return
        ticket = consult.bound(pending)
    state = "stale"
    claimed = False
    refusal: str | None = None

    def received(post: bool, status: int):
        # Observe the upstream before sending anything to the local peer. Its
        # disconnect may replace the relay error but cannot erase this response.
        nonlocal refusal
        kind = f"gpu_http_{'model' if post else 'account'}_{status}"
        if refusal is None and kind in metrics.REFUSALS:
            refusal = kind

    try:
        with store.tx() as db:
            row = check(db, active, ticket, stopped)
            p = consult.current(db, row)
            rev = gpu_profiles.revision(db, p, row["revision_id"])
        gpu_profiles.verify(store, p, rev)
        with store.tx(True) as db:
            row = check(db, active, ticket, stopped)
            if row["attempted_at"] is not None:
                return
            action, stamp = consult.decision(db, row)
            require(action == "requested", REJECTED, 409)
            db.execute(
                "UPDATE gpu_advice SET attempted_at=? WHERE conversation_id=?",
                (stamp, row["conversation_id"]),
            )
            event(db, "gpu_advice_dispatch", row["conversation_id"], 1, row["project_id"])
            row = consult.get(db, row["conversation_id"])
        claimed = True
        state = "unknown"
        raw = exchange(active, row, stopped, received)
        state = "stale"
        gpu_profiles.verify(store, p, rev)
        with store.tx(True) as db:
            row = check(db, active, ticket, stopped)
            require(metrics.stages(db, row) == 2, REJECTED, 409)
            state = "invalid"
            answer = metrics.checked_result(row["summary"], raw)
            consult.finish(db, row, "verified", answer)
        return
    except ERRORS as error:
        # Retain only the fixed route/status, never a diagnostic, account field or body.
        if refusal:
            state = "limited" if metrics.REFUSALS[refusal][1] == 429 else "unknown"
        elif isinstance(error, Problem):
            if error.status == 429:
                state = "limited"
            elif error.code in (gpu_reply.INVALID, metrics.INVALID, gpu_advice.ERR):
                state = "invalid"
            elif error.status in (401, 403, 409):
                state = "stale"
    with store.tx(True) as db:
        row = consult.get(db, ticket["conversation_id"])
        if (
            consult.bound(row) == ticket
            and row["state"] == "requested"
            and (claimed or row["attempted_at"] is None)
        ):
            consult.finish(db, row, state)
            if refusal:
                saved = consult.get(db, row["conversation_id"])
                if saved["state"] == state and saved["ended_at"] <= now():
                    event(
                        db, refusal, saved["conversation_id"], saved["version"], saved["project_id"]
                    )
                    metrics.contacts(db, saved)


def process(active: live.Active, stopped: threading.Event):
    while not stopped.wait(0.5):
        try:
            once(active, stopped)
        except ERRORS:
            # A failed final write leaves an attempted row. Neither this loop nor
            # service recovery can turn it back into an unsent task.
            stopped.wait(1)
