"""Single-use, non-executable GPU advice through conversations and tasks.

Simulation stays local. Only a separate admin task may request the closed
comparison via the authorized worker. A lost result is read back, never retried.
"""

import time
from typing import Literal

from pydantic import Field
from starlette.background import BackgroundTask

from . import gpu_advice as advice
from . import gpu_metrics as metrics
from . import gpu_profile, gpu_profiles, jobs
from .access import Api, Id, Write, check_session
from .catalog import Input, project
from .common import Problem, Record, boot_id, encode, fingerprint, now, require, uid
from .db import DB, Store, control, event, expect, one
from .gpu_advice import Hash
from .gpu_planner import Policy

LIMITS = {
    "account": "simulation",
    "model": "airm-gpu-mock-v1",
    "max_tasks": 1,
    "max_requests": 1,
    "valid_for_s": 300,
}
STALE = "gpu_advice_stale"
CHANNEL = ("conversation_id", "epoch", "thread_id", "task_id", "turn_id", "item_id", "input_hash")
INTEGRITY = "gpu_advice_integrity"


class Limits(Input):
    account: Literal["simulation"]
    model: Literal["airm-gpu-mock-v1"]
    max_tasks: int = Field(ge=1, le=1)
    max_requests: int = Field(ge=1, le=1)
    valid_for_s: int = Field(ge=300, le=300)


class Open(Write):
    mode: Literal["gpu_simulation"]
    scope_hash: Hash
    condition: jobs.Condition
    profile_id: Id | None = None
    policy: Policy
    preview_hash: Hash
    input_hash: Hash
    source_run_id: Id | None = Field(default=None, exclude_if=lambda v: v is None)
    limits: Limits


class BaseTask(Write):
    project_id: Id
    epoch: Id
    input_hash: Hash
    consent_hash: Hash


class Task(BaseTask):
    mode: Literal["gpu_simulation"]


class MetricsTask(BaseTask):
    mode: Literal["gpu_metrics"]
    agree_account_check: bool
    agree_model: bool
    agree_existing_plan: bool


def bound(row: Record) -> Record:
    return {k: row[k] for k in CHANNEL}


def consent(row: Record) -> str:
    return fingerprint(
        [
            metrics.LIMITS if metrics.external(row) else LIMITS,
            {
                k: row[k]
                for k in (
                    "project_id",
                    "revision_id",
                    "project_version",
                    "scope_hash",
                    "profile_id",
                    "conversation_id",
                    "epoch",
                    "thread_id",
                    "open_op",
                    "session_id",
                    "device_id",
                    "boot",
                    "created_at",
                    "created_ns",
                    "expires_at",
                    "input_hash",
                    "source_run_id",
                )
            },
        ]
    )


def get(db: DB, key: str) -> Record:
    return one(db, "SELECT * FROM gpu_advice WHERE conversation_id=?", key)


def last_event(r: Record) -> int:
    return r["attempted_at"] or r["requested_at"] or r["created_at"]


def valid_time(r: Record, stamp: int) -> bool:
    deadline = r["expires_at"]
    if metrics.external(r):
        deadline = min(deadline, r["summary"]["permit_expires_at"])
    return (
        r["boot"] == boot_id()
        and last_event(r) <= stamp < deadline
        and 0 <= time.monotonic_ns() - r["created_ns"] < (deadline - r["created_at"]) * 10**6
    )


def current(db: DB, r: Record) -> Record:
    p = project(db, r["project_id"], inspect=False)
    require(
        (metrics.external(r) or p["spec"]["simulation"])
        and p["version"] == r["project_version"]
        and p["scope_hash"] == r["scope_hash"],
        STALE,
        409,
    )
    if r["profile_id"]:
        gpu_profiles.active(db, p, r["revision_id"], r["profile_id"])
    return p


def decision(db: DB, r: Record) -> tuple[str, int]:
    """Use the authorized instant as the mutation timestamp, even at a deadline."""
    state = r["state"]
    if state in ("ready", "requested", "verified"):
        try:
            current(db, r)
            if state != "verified":
                if metrics.external(r):
                    # Old receipts are readable, but never authorize even an account check.
                    metrics.wire(r["summary"])
                require(
                    latest(db, r["project_id"], r["revision_id"]) == r["source_run_id"], STALE, 409
                )
        except Problem:
            return ("expired" if state == "ready" else "stale"), now()
    if state in ("ready", "requested"):
        try:
            actor = check_session(db, r["session_id"], True)
            require(
                r["device_id"] == actor["device_id"]
                and control(db)["boot"] == r["boot"]
                and (not metrics.external(r) or actor["role"] == "admin"),
                STALE,
                409,
            )
            stamp = now()
            require(valid_time(r, stamp), STALE, 409)
            return state, stamp
        except Problem:
            return ("expired" if state == "ready" else "unknown"), now()
    return state, now()


def status(db: DB, r: Record) -> str:
    return decision(db, r)[0]


def check_input(r: Record) -> bytes:
    data = r["summary"]
    require(
        fingerprint(data) == r["input_hash"] and consent(r) == r["consent_hash"], INTEGRITY, 409
    )
    if metrics.external(r):
        return metrics.wire(data, archive=True)
    wire = encode(data).encode()
    data = advice.checked_input(wire)
    require(data["revision_id"] == r["revision_id"], INTEGRITY, 409)
    return wire


def verified(r: Record) -> Record:
    check_input(r)
    if metrics.external(r):
        result = metrics.checked_result(r["summary"], r["result"], archive=True)
    else:
        result = advice.validate(r["summary"], encode(r["result"]).encode())
    require(
        r["state"] == "verified" and r["result_hash"] == fingerprint([bound(r), result]),
        INTEGRITY,
        409,
    )
    return result


def snapshot(r: Record, state: str, version: int) -> Record:
    return (
        bound(r)
        | {k: r[k] for k in ("project_id", "created_at", "expires_at", "consent_hash")}
        | {
            "kind": "gpu_advice",
            **({"gpu_metrics": metrics.binding(r)} if metrics.external(r) else {}),
            "version": version,
            "state": state,
            "requests_left": int(state == "ready"),
        }
    )


def receipt(db: DB, r: Record, a: Record) -> Record:
    info = snapshot(r, status(db, r), r["version"])
    if info["state"] == "ready" and r["session_id"] != a["session_id"]:
        info["requests_left"] = 0
        info.pop("consent_hash")
    return info


def check_record(db: DB, r: Record, *, archive: bool = False) -> Record | None:
    """Verify the two original operation receipts without assuming a live session."""
    try:
        check_input(r)
        pid = r["project_id"]
        p = project(db, pid, history=True, inspect=False)
        require(
            (metrics.external(r) or p["spec"]["simulation"])
            and p["scope_hash"] == r["scope_hash"]
            and r["project_version"] <= p["version"]
            and db.execute(
                "SELECT 1 FROM sessions WHERE device_id=? AND session_id=?",
                (r["device_id"], r["session_id"]),
            ).fetchone(),
            INTEGRITY,
            409,
        )
        if r["profile_id"]:
            one(
                db,
                "SELECT 1 FROM gpu_profiles WHERE profile_id=? AND project_id=? AND revision_id=? AND scope_hash=?",
                r["profile_id"],
                pid,
                r["revision_id"],
                r["scope_hash"],
            )
        key = r["source_run_id"]
        if key:
            one(
                db,
                "SELECT 1 FROM runs r WHERE r.run_id=? AND r.project_id=? AND r.revision_id=? "
                "AND r.device='gpu' AND r.actual_revision_id=r.revision_id AND r.started_at IS NOT NULL "
                "AND r.released_at IS NOT NULL AND NOT EXISTS (SELECT 1 FROM gpu_attempts WHERE run_id=r.run_id AND purpose='probe')",
                key,
                pid,
                r["revision_id"],
            )
        if metrics.external(r):
            metrics.check_source(db, r)
        else:
            require(
                advice.previous(source_observation(db, key)) == r["summary"]["observation"],
                INTEGRITY,
                409,
            )
        state = r["state"]
        require(
            (control(db)["host"] != "archive" or state not in ("ready", "requested"))
            and r["version"]
            == (1 if state == "ready" else 2 if state in ("requested", "expired") else 3),
            INTEGRITY,
            409,
        )
        times = [r[k] for k in ("created_at", "requested_at", "attempted_at") if r[k] is not None]
        require(
            times == sorted(times)
            and times[-1] < r["expires_at"]
            and (r["ended_at"] is None or r["ended_at"] >= times[-1])
            and (state != "verified" or r["ended_at"] < r["expires_at"]),
            INTEGRITY,
            409,
        )
        # The change stream is independent evidence of task consumption. Do not
        # resend if a stale row from before transmission was restored in isolation.
        expected = [("gpu_advice.changed", v) for v in range(1, r["version"] + 1)]
        if r["attempted_at"] is not None:
            expected.insert(2, ("gpu_advice_dispatch.changed", 1))
        require(
            [
                (e["kind"], e["version"])
                for e in db.execute(
                    "SELECT kind,version FROM changes WHERE project_id=? AND entity_id=? "
                    "AND kind IN ('gpu_advice.changed','gpu_advice_dispatch.changed') ORDER BY seq",
                    (pid, r["conversation_id"]),
                )
            ]
            == expected,
            INTEGRITY,
            409,
        )
        if not archive:
            check_links(db, scope=(pid, r["input_hash"]))
        for op_key, step in ((r["open_op"], 1), (r["task_op"], 2)):
            if not op_key:
                continue
            op = one(
                db,
                "SELECT result_json FROM operations WHERE device_id=? AND project_id=? AND op_id=? "
                "AND state='recorded'",
                r["device_id"],
                pid,
                op_key,
            )["result"]
            original = snapshot(r, "ready" if step == 1 else "requested", step)
            if step == 1:
                original.update(task_id=None, turn_id=None, item_id=None)
            require(encode(op) == encode(original), INTEGRITY, 409)
        if state == "verified":
            return verified(r)
    except (
        Problem,
        AttributeError,
        TypeError,
        ValueError,
        KeyError,
        ArithmeticError,
        RecursionError,
    ):
        raise Problem(409, INTEGRITY) from None
    return None


def check_records(db: DB):
    for r in db.execute("SELECT * FROM gpu_advice"):
        check_record(db, r, archive=True)
    check_links(db)
    for op in db.execute(
        "SELECT op_id,project_id,result_json FROM operations WHERE json_type(result_json,'$.gpu_advice') IS NOT NULL"
    ):
        check_batch(db, op["op_id"], op["project_id"], op["result"])


def check_batch(db: DB, op_id: str, pid: str, receipt: Record):
    """The original batch receipt pins which runs had an opt-in attachment."""
    links = {}
    for r in db.execute(
        "SELECT c.run_id,c.profile_id,c.project_id,c.basis_json,r.batch_id,r.revision_id "
        "FROM gpu_choices c JOIN runs r USING(project_id,run_id) "
        "WHERE r.project_id=? AND r.batch_id=?",
        (pid, receipt.get("batch_id")),
    ):
        basis = r["basis"]
        if "advice" in basis:
            require(
                basis.get("advice_op_id") == op_id and isinstance(basis["advice"], dict),
                INTEGRITY,
                409,
            )
            check_reference(db, r, basis, receipt=receipt)
            links[r["run_id"]] = basis["advice"].get("result_hash")
    require(
        links
        and receipt.get("kind") == "batch"
        and receipt.get("project_id") == pid
        and receipt.get("gpu_advice") == links
        and set(links).issubset(receipt["run_ids"]),
        INTEGRITY,
        409,
    )


def check_links(db: DB, *, scope: tuple[str, str] | None = None, op_id: str | None = None):
    """Check the exact original and reuse receipts, even after a ledger rollback."""
    where = " AND o.project_id=? AND json_extract(o.result_json,'$.input_hash')=?" if scope else ""
    if op_id:
        where = " AND o.op_id=?"
    rows = db.execute(
        "SELECT a.conversation_id,a.epoch,a.thread_id,a.task_id,a.turn_id,a.item_id,a.input_hash,"
        "a.created_at,a.expires_at,a.project_id,a.consent_hash,a.device_id,a.state,a.summary_json,"
        "o.project_id AS pid,o.device_id AS owner_device,o.result_json AS receipt_json,o.state AS recorded "
        "FROM operations o LEFT JOIN gpu_advice a ON a.conversation_id=json_extract(o.result_json,'$.conversation_id') "
        "WHERE json_extract(o.result_json,'$.kind')='gpu_advice'" + where,
        (op_id,) if op_id else scope or (),
    )
    for row in rows:
        op = row["receipt"]
        state, version = op.get("state"), op.get("version")
        require(
            row["conversation_id"]
            and row["pid"] == row["project_id"]
            and row["recorded"] == "recorded",
            INTEGRITY,
            409,
        )
        expected = snapshot(row, state, version)
        if version == 1:
            # Ready copies may have been issued before a subsequent task or expiry.
            require(state == "ready" and row["owner_device"] == row["device_id"], INTEGRITY, 409)
            expected.update(task_id=None, turn_id=None, item_id=None)
        else:
            require(
                row["task_id"]
                and (
                    version == 2
                    and state in ("requested", "unknown", "stale")
                    or version == 3
                    and row["state"] not in ("requested", "ready", "expired")
                    and (state == row["state"] or state == "stale" and row["state"] == "verified")
                ),
                INTEGRITY,
                409,
            )
        require(type(version) is int and encode(op) == encode(expected), INTEGRITY, 409)


def replay(db: DB, key: str, a: Record, op_id: str) -> Record:
    try:
        check_links(db, op_id=op_id)
        r = get(db, key)
        check_record(db, r)
    except Problem:
        return {
            "kind": "gpu_advice",
            "state": "invalid",
            "requests_left": 0,
        }
    return receipt(db, r, a)


def source_observation(db: DB, key: str | None) -> Record | None:
    if not key:
        return None
    return gpu_profile.stored(db, key) or (gpu_profile.empty("unavailable") | {"source": "unknown"})


def public(db: DB, r: Record, a: Record) -> Record:
    result = check_record(db, r)
    info = receipt(db, r, a)
    original = check_input(r)
    if info["state"] == "verified":
        info.update(result=result, result_hash=r["result_hash"])
    if metrics.external(r):
        count, refusal = metrics.contacts(db, r)
        info.update(wire=original.decode(), contacts=count, refusal=refusal)
    return info | {
        "summary": r["summary"],
        "limits": metrics.LIMITS if metrics.external(r) else LIMITS,
        "source_run_id": r["source_run_id"],
        "bytes": len(original),
        "requested_at": r["requested_at"],
    }


def detail(api: Api, key: str, pid: str | None, *, external: bool = False):
    def read(db: DB, a: Record):
        row = get(db, key)
        require(pid == row["project_id"] and external == metrics.external(row), "not_found", 404)
        project(db, row["project_id"])
        return public(db, row, a)

    return api.read(read, admin=external)


def latest(db: DB, pid: str, rid: str) -> str | None:
    # Just one non-probe from this revision. It is context, never a throughput estimate.
    recent = db.execute(
        "SELECT r.run_id FROM runs r LEFT JOIN gpu_attempts a USING(run_id,project_id) "
        "WHERE r.project_id=? AND r.revision_id=? AND r.actual_revision_id=r.revision_id "
        "AND r.device='gpu' AND r.started_at IS NOT NULL AND r.released_at IS NOT NULL "
        "AND coalesce(a.purpose,'train')!='probe' ORDER BY r.released_at DESC,r.rowid DESC LIMIT 1",
        (pid, rid),
    ).fetchone()
    return recent["run_id"] if recent else None


def previous(db: DB, pid: str, rid: str) -> tuple[str | None, Record | None]:
    key = latest(db, pid, rid)
    return key, source_observation(db, key)


def find(db: DB, pid: str, signature: str, a: Record) -> Record | None:
    check_links(db, scope=(pid, signature))
    r = db.execute(
        "SELECT * FROM gpu_advice WHERE project_id=? AND input_hash=? "
        "AND (task_id IS NOT NULL OR (state='ready' AND session_id=?)) "
        "ORDER BY task_id IS NOT NULL DESC,rowid DESC LIMIT 1",
        (pid, signature, a["session_id"]),
    ).fetchone()
    if r and (r["task_id"] or status(db, r) == "ready"):
        return r
    return None


def preview(db: DB, a: Record, ctx: gpu_profiles.Context, view: Record) -> Record:
    if ctx.policy.advice == "off":
        return {}
    if not ctx.project["spec"]["simulation"]:
        return {"advisory": {"state": "disabled"}}
    try:
        pid = ctx.project["project_id"]
        source, obs = previous(db, pid, ctx.rev["revision_id"])
        data = advice.summary(view, obs)
        sig = fingerprint(data)
        if r := find(db, pid, sig, a):
            return {"advisory": public(db, r, a)}
        return {
            "advisory": {
                "state": "available",
                "summary": data,
                "input_hash": sig,
                "bytes": len(encode(data).encode()),
                "limits": LIMITS,
                "source_run_id": source,
            }
        }
    except Problem, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError:
        return {"advisory": {"state": "unavailable"}}


def reference(db: DB, view: Record, profile_id: str, result_hash: str) -> Record:
    """Rebuild the approved projection at commit, without waking any transport.

    A manual choice already advanced the project version inside add_batch. The
    verified preview carries the pre-insert version checked by that transaction.
    """
    pid = view["project_id"]
    # Equal numeric summaries can recur across runs of one batch. Reuse the
    # verified result, still attributed to its original, explicitly approved run.
    _, obs = previous(db, pid, view["requested"]["revision_id"])
    data = advice.summary(view, obs)
    r = one(
        db,
        "SELECT * FROM gpu_advice WHERE project_id=? AND input_hash=? AND result_hash=? AND state='verified'",
        pid,
        fingerprint(data),
        result_hash,
        code=STALE,
        status=409,
    )
    require(view["policy"]["advice"] == "agent", STALE, 409)
    return evidence(db, r, view, profile_id)


def evidence(db: DB, r: Record, basis: Record, profile_id: str) -> Record:
    require(not metrics.external(r), STALE, 409)
    result = check_record(db, r)
    require(
        result
        and r["profile_id"] == profile_id
        and r["project_version"] == basis["project_version"]
        and r["summary"]["preview_hash"] == basis["preview_hash"],
        STALE,
        409,
    )
    assert result
    return {
        "conversation_id": r["conversation_id"],
        "task_id": r["task_id"],
        "input_hash": r["input_hash"],
        "result_hash": r["result_hash"],
        "source_run_id": r["source_run_id"],
        "candidate_ids": result["candidate_ids"],
        "evidence_ids": [x["evidence_id"] for x in result["findings"]],
    }


def check_reference(db: DB, record: Record, basis: Record, *, receipt: Record | None = None):
    """Reconcile a historic attachment, even if later runs changed the preview."""
    ref = basis["advice"]
    require(isinstance(ref, dict) and isinstance(ref.get("conversation_id"), str), INTEGRITY, 409)
    if "run_id" in record:
        op_id = basis.get("advice_op_id")
        require(isinstance(op_id, str), INTEGRITY, 409)
        op = (
            receipt
            or one(
                db,
                "SELECT result_json FROM operations WHERE op_id=? AND project_id=? AND state='recorded'",
                op_id,
                record["project_id"],
                code=INTEGRITY,
                status=409,
            )["result"]
        )
        require(
            op.get("kind") == "batch"
            and op.get("project_id") == record["project_id"]
            and op.get("batch_id") == record["batch_id"]
            and isinstance(op.get("run_ids"), list)
            and record["run_id"] in op["run_ids"]
            and isinstance(op.get("gpu_advice"), dict)
            and op["gpu_advice"].get(record["run_id"]) == ref.get("result_hash"),
            INTEGRITY,
            409,
        )
    r = one(
        db,
        "SELECT * FROM gpu_advice WHERE project_id=? AND conversation_id=?",
        record["project_id"],
        ref["conversation_id"],
        code=INTEGRITY,
        status=409,
    )
    require(
        r["revision_id"] == record["revision_id"]
        and (record.get("policy") or basis.get("policy") or {}).get("advice") == "agent"
        and encode(ref) == encode(evidence(db, r, basis, record["profile_id"])),
        INTEGRITY,
        409,
    )


def metrics_preview(key: str, api: Api):
    from . import gpu_exchange, gpu_plans

    def view(db: DB, a: Record):
        plan = gpu_plans.get(db, key)
        pid, rid = plan["project_id"], plan["revision_id"]
        p = project(db, pid)
        data = metrics.source(db, plan)
        info: Record = {
            "gpu_plan_id": key,
            "project_id": pid,
            "revision_id": rid,
            "limits": metrics.LIMITS,
            "candidates": data["candidates"],
            "scope_hash": p["scope_hash"],
            "project_version": p["version"],
        }
        if spent := metrics.prior(db, pid, key):
            return info | {"advice": public(db, spent, a), "reason": "gpu_advice_spent"}
        try:
            require(latest(db, pid, rid) == metrics.final_run(db, plan), STALE, 409)
            gpu_profiles.active(db, p, rid, plan["profile_id"])
            summary = gpu_exchange.proposal(db, api.store, plan, data)
        except Problem as exc:
            return info | {"reason": exc.code}
        sig = fingerprint(summary)
        existing = find(db, pid, sig, a)
        return info | {
            "input_hash": sig,
            "summary": summary,
            "wire": metrics.wire(summary).decode(),
            "advice": public(db, existing, a) if existing else None,
            "reason": None,
        }

    return api.read(view, admin=True)


def open_metrics(key: str, body: metrics.Open, api: Api):
    from . import gpu_exchange, gpu_plans

    def commit(db: DB, a: Record):
        p = project(db, key)
        expect(p, body.version)
        plan = gpu_plans.get(db, body.gpu_plan_id)
        require(
            plan["project_id"] == key and body.scope_hash == p["scope_hash"] == plan["scope_hash"],
            STALE,
            409,
        )
        rid = plan["revision_id"]
        profile = plan["profile_id"]
        gpu_profiles.active(db, p, rid, profile)
        summary = gpu_exchange.proposal(db, api.store, plan, metrics.source(db, plan))
        source_id = metrics.final_run(db, plan)
        require(
            source_id == latest(db, key, rid) and fingerprint(summary) == body.input_hash,
            STALE,
            409,
        )
        require(not metrics.prior(db, key, body.gpu_plan_id), "gpu_advice_spent", 409)
        if existing := find(db, key, body.input_hash, a):
            check_record(db, existing)
            require(
                existing["state"] == "ready" and existing["project_version"] == body.version,
                STALE,
                409,
            )
            return receipt(db, existing, a)
        return register(db, key, body, a, rid, profile, source_id, summary)

    return api.write(body, commit, status=201, admin=True)


def register(
    db: DB,
    key: str,
    body: Open | metrics.Open,
    a: Record,
    rid: str,
    profile_id: str | None,
    source: str | None,
    summary: Record,
):
    stamp = now()
    r = {
        "conversation_id": uid(),
        "project_id": key,
        "project_version": body.version,
        "revision_id": rid,
        "profile_id": profile_id,
        "scope_hash": body.scope_hash,
        "device_id": a["device_id"],
        "session_id": a["session_id"],
        "epoch": uid(),
        "thread_id": uid(),
        "open_op": body.op_id,
        "boot": boot_id(),
        "created_at": stamp,
        "created_ns": time.monotonic_ns(),
        "expires_at": stamp + LIMITS["valid_for_s"] * 1000,
        "input_hash": body.input_hash,
        "source_run_id": source,
        "summary_json": encode(summary),
        "state": "ready",
    }
    r["consent_hash"] = consent(r | {"summary": summary})
    row = one(
        db,
        "INSERT INTO gpu_advice("
        + ",".join(r)
        + ") VALUES("
        + ",".join("?" for _ in r)
        + ") RETURNING *",
        *r.values(),
    )
    event(db, "gpu_advice", row["conversation_id"], 1, key)
    return snapshot(row, "ready", 1)


def create(key: str, body: Open, api: Api):
    view: Record = {}

    def context(db: DB):
        p = project(db, key)
        expect(p, body.version)
        require(
            p["spec"]["simulation"]
            and body.policy.advice == "agent"
            and body.policy.mode in ("recommend", "auto")
            and body.limits.model_dump() == LIMITS,
            "simulation_disabled",
            403,
        )
        require(body.scope_hash == p["scope_hash"], "scope_changed", 409)
        return gpu_profiles.context(db, p, body.condition, body.profile_id, body.policy)

    def prepare(db: DB, a: Record):
        ctx = context(db)

        def outside():
            view.update(gpu_profiles.inspect_context(api.store, ctx))
            require(view["preview_hash"] == body.preview_hash, STALE, 409)

        return outside

    def commit(db: DB, a: Record):
        ctx = context(db)
        rid = ctx.rev["revision_id"]
        source, obs = previous(db, key, rid)
        summary = advice.summary(view, obs)
        require(fingerprint(summary) == body.input_hash, STALE, 409)
        if existing := find(db, key, body.input_hash, a):
            check_record(db, existing)
            require(existing["source_run_id"] == body.source_run_id, STALE, 409)
            info = receipt(db, existing, a)
            require(existing["task_id"] or info["state"] == "ready", STALE, 409)
            return info
        require(source == body.source_run_id, STALE, 409)
        return register(db, key, body, a, rid, body.profile_id, source, summary)

    return api.write(body, commit, status=201, prepare=prepare)


def provision(db: DB, r: Record):
    p = current(db, r)
    check_record(db, r)
    return p, gpu_profiles.revision(db, p, r["revision_id"])


def submit(key: str, body: Task | MetricsTask, api: Api):
    ticket: Record = {}
    external = isinstance(body, MetricsTask)
    if isinstance(body, MetricsTask):
        require(
            body.agree_account_check and body.agree_model and body.agree_existing_plan,
            "gpu_metrics_consent",
            403,
        )

    def check(db: DB, a: Record):
        r = get(db, key)
        require(
            r["project_id"] == body.project_id
            and metrics.external(r) == external
            and r["session_id"] == a["session_id"]
            and r["device_id"] == a["device_id"],
            "not_found",
            404,
        )
        expect(r, body.version)
        require(
            r["epoch"] == body.epoch
            and r["input_hash"] == body.input_hash
            and r["consent_hash"] == body.consent_hash
            and status(db, r) == "ready",
            STALE,
            409,
        )
        return r

    def prepare(db: DB, a: Record):
        p, rev = provision(db, check(db, a))

        def outside():
            gpu_profiles.verify(api.store, p, rev)

        return outside

    def commit(db: DB, a: Record):
        r = check(db, a)
        check_record(db, r)
        if external:
            from . import gpu_exchange

            require(
                not metrics.prior(db, body.project_id, r["summary"]["gpu_plan_id"]),
                "gpu_advice_spent",
                409,
            )
            gpu_exchange.authorized(db, api.store, r)
        require(
            not db.execute(
                "SELECT 1 FROM gpu_advice WHERE project_id=? AND input_hash=? AND task_id IS NOT NULL",
                (body.project_id, body.input_hash),
            ).fetchone(),
            "gpu_advice_spent",
            409,
        )
        state, stamp = decision(db, r)
        require(state == "ready", STALE, 409)
        row = one(
            db,
            "UPDATE gpu_advice SET version=version+1,state='requested',task_op=?,task_id=?,"
            "turn_id=?,item_id=?,requested_at=? WHERE conversation_id=? AND state='ready' "
            "AND version=? RETURNING *",
            body.op_id,
            uid(),
            uid(),
            uid(),
            stamp,
            key,
            body.version,
            code=STALE,
            status=409,
        )
        ticket.update(bound(row))
        for closed in db.execute(
            "UPDATE gpu_advice SET state='expired',ended_at=max(?,created_at),version=version+1 WHERE project_id=? "
            "AND input_hash=? AND state='ready' RETURNING conversation_id,version",
            (stamp, body.project_id, body.input_hash),
        ):
            event(db, "gpu_advice", closed["conversation_id"], closed["version"], body.project_id)
        event(db, "gpu_advice", key, row["version"], body.project_id)
        return snapshot(row, "requested", 2)

    result = api.write(body, commit, status=202, prepare=prepare, admin=external)
    # Only the winning commit sets ticket. Neither polling nor receipt replay enqueues work.
    if ticket and not external:
        result.background = BackgroundTask(deliver, api.store, ticket)
    return result


def finish(db: DB, row: Record, state: str, answer: Record | None = None):
    out = seal = None
    if answer is not None:
        out = encode(answer)
        seal = fingerprint([bound(row), answer])
    action, stamp = decision(db, row)
    if action != "requested":
        state = action
        out = seal = None
    require(state in ("verified", "invalid", "limited", "unknown", "stale"), STALE, 409)
    if metrics.external(row):
        last = metrics.last_contact(db, row)
        if last > stamp:
            state, out, seal, stamp = "unknown", None, None, last
    saved = one(
        db,
        "UPDATE gpu_advice SET version=version+1,state=?,result_json=?,result_hash=?,"
        "ended_at=? WHERE conversation_id=? AND state='requested' AND version=? RETURNING version",
        state,
        out,
        seal,
        max(stamp, last_event(row)),
        row["conversation_id"],
        row["version"],
        code=STALE,
        status=409,
    )
    event(db, "gpu_advice", row["conversation_id"], saved["version"], row["project_id"])


def settle(store: Store, ticket: Record, raw: bytes | None, state: str = "unknown"):
    """Match the conversation, epoch and all remote IDs before committing one reply."""
    with store.tx(True) as db:
        row = get(db, ticket["conversation_id"])
        if (
            metrics.external(row)
            or bound(row) != ticket
            or row["state"] != "requested"
            or row["attempted_at"] is None
        ):
            return
        answer = None
        if raw is not None:
            try:
                check_record(db, row)
                answer = advice.validate(row["summary"], raw)
                state = "verified"
            except Problem, TypeError, ValueError, KeyError, OverflowError, RecursionError:
                state = "invalid"
        finish(db, row, state, answer)


def pending(row: Record, ticket: Record) -> bool:
    return (
        not metrics.external(row)
        and bound(row) == ticket
        and row["state"] == "requested"
        and row["attempted_at"] is None
    )


def request_summary(wire: bytes) -> bytes:
    try:
        return advice.simulate(wire)
    except Exception as error:
        # A transport diagnostic may contain input bytes. Only retain a known limit.
        limited = isinstance(error, Problem) and error.status == 429
        raise Problem(429 if limited else 502, "gpu_advice_unavailable") from error


def deliver(store: Store, ticket: Record):
    """No worker, GPU slot or open transaction while the local mock is thinking."""
    key = ticket["conversation_id"]
    try:
        with store.tx() as db:
            r = get(db, key)
            if not pending(r, ticket):
                return
            p, rev = provision(db, r)
        gpu_profiles.verify(store, p, rev)
    except (Problem, OSError, ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, Problem) and exc.code == INTEGRITY:
            return
        with store.tx(True) as db:
            row = get(db, key)
            if pending(row, ticket):
                finish(db, row, "stale")
        return
    with store.tx(True) as db:
        row = get(db, key)
        if not pending(row, ticket):
            return
        check_record(db, row)
        if r["consent_hash"] != row["consent_hash"]:
            finish(db, row, "stale")
            return
        wire = encode(row["summary"]).encode()
        action, stamp = decision(db, row)
        if action != "requested":
            finish(db, row, action)
            return
        db.execute(
            "UPDATE gpu_advice SET attempted_at=? WHERE conversation_id=?",
            (stamp, key),
        )
        event(db, "gpu_advice_dispatch", key, 1, row["project_id"])
    try:
        raw = request_summary(wire)
    except Problem as exc:
        settle(store, ticket, None, "limited" if exc.status == 429 else "unknown")
        return
    try:
        gpu_profiles.verify(store, p, rev)
    except Problem, OSError, ValueError, KeyError, TypeError:
        settle(store, ticket, None, "stale")
        return
    settle(store, ticket, raw)
