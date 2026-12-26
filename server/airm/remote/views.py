"""Read only selected objects and fields. Never serialize a full PC snapshot."""

import os
import re
import time
from typing import Literal

from pydantic import Field

from .. import conversations, experiments, jobs, live, results, worker
from ..access import Id, operation
from ..catalog import Input
from ..common import Problem, Record, encode, fingerprint, now, require
from ..db import DB, Store, all_rows, control, one, seq
from ..files import beneath, root_handle
from . import plans
from .registry import FEATURES
from .scope import RUN, THREAD, grant, owned, permitted, recipient, target

MAX_DETAIL = 768 * 1024
JS_MAX = 2**53 - 1


class Page(Input):
    offset: int = Field(default=0, ge=0, le=JS_MAX)
    limit: int = Field(default=12, ge=1, le=32)


class Inbox(Page):
    history: bool = False
    all_states: bool = False
    project_id: Id | None = None


class Project(Input):
    project_id: Id
    history: bool = False


class Snapshot(Project, Page):
    section: Literal["summary", "tasks", "runs", "citations", "revisions", "conversations"] = (
        "summary"
    )


class Review(Project):
    request_id: Id


class Task(Project, Page):
    task_id: Id


class Run(Project):
    run_id: Id


class Log(Run):
    stream: Literal["stdout", "stderr"] = "stdout"
    offset: int | None = Field(default=None, ge=0, le=JS_MAX)
    limit: int = Field(default=8192, ge=256, le=16384)


class Compare(Project):
    baseline_id: Id
    target_id: Id
    metric: str = Field(min_length=1, max_length=128)


class Citation(Project, Page):
    citation_id: Id


class Code(Project, Page):
    revision_id: Id
    path: str | None = Field(default=None, max_length=2048)


class Changes(Input):
    after: int = Field(ge=0, le=JS_MAX)
    generation: Id
    limit: int = Field(default=100, ge=1, le=300)


class Operation(Input):
    op_id: Id


class Notice(Input):
    ref: Id


def pick(row: Record, fields: str) -> Record:
    return {k: row[k] for k in fields.split() if k in row}


def page(db: DB, query: str, params: tuple, body: Page) -> Record:
    rows = all_rows(db, query + " LIMIT ? OFFSET ?", *params, body.limit + 1, body.offset)
    return {
        "rows": rows[: body.limit],
        "next": body.offset + body.limit if len(rows) > body.limit else None,
    }


def capabilities(p: Record, rights: Record) -> Record:
    return {
        **pick(p, "project_id name state version"),
        "permissions": {k: bool(rights[k]) and p["state"] == "active" for k in FEATURES},
    }


def inbox(db: DB, device: str, body: Inbox) -> Record:
    allowed = permitted(db, device, history=body.history)
    if body.project_id:
        require(body.project_id in allowed, "not_found", 404)
        allowed = {body.project_id: allowed[body.project_id]}
    entries = [capabilities(p, g) for p, g in allowed.values()]
    if not allowed:
        return {"projects": [], "rows": [], "next": None}
    marks = ",".join("?" for _ in allowed)
    listing = page(
        db,
        "SELECT r.request_id,r.project_id,r.task_id,r.kind,r.state,r.delivery,r.version,r.expires_at,"
        "r.created_at,t.conversation_id,substr(t.instruction,1,256) AS instruction FROM requests r "
        "JOIN tasks t USING(project_id,task_id) JOIN conversations c USING(project_id,conversation_id) "
        "JOIN projects p USING(project_id) "
        f"WHERE r.project_id IN ({marks}) AND (r.state='pending' OR ?) "
        "AND (p.state='active' OR r.state!='pending') AND "
        + THREAD
        + " ORDER BY r.created_at DESC,r.rowid DESC",
        (*allowed, body.all_states),
        body,
    )
    return {"projects": entries, **listing}


def project_info(db: DB, store: Store, p: Record, rights: Record) -> Record:
    runtime, permit = worker.worker_status(store)
    spec = p["spec"]
    can_work = runtime == "present" and p["state"] == "active"
    account = live.status(store, db, p["project_id"], True, permit) if rights["codex"] else {}
    codex = (
        pick(account, "model revision_id remaining requests_left expires_at")
        if account.get("reason") is None
        else {}
    )
    experiment = bool(
        p["state"] == "active"
        and rights["experiments"]
        and spec["entry"]
        and spec.get("training") != "cuda"
    )
    form = None
    if experiment:
        research = spec.get("research") or {}
        form = {
            **pick(spec, "entry parameters evaluation dataset split min_vram_mib training"),
            "defaults": research.get("defaults", {}),
            "research": bool(research),
            "seed": research.get("seed", 17),
            "resources": pick(
                research, "timeout_s memory_limit_mib min_vram_mib vram_limit_mib exclusive"
            ),
            "gpu": bool(spec.get("gpu_uuid")),
        }
    return {
        **capabilities(p, rights),
        "branch": p["proof"].get("branch"),
        "scope_hash": p["scope_hash"],
        "worker": runtime,
        "codex": codex if can_work else {},
        "simulation": bool(can_work and rights["codex"] and spec["simulation"]),
        "can_open": bool(
            can_work
            and rights["codex"]
            and (spec["simulation"] or codex)
            and not db.execute("SELECT 1 FROM conversations WHERE state!='closed'").fetchone()
        ),
        "form": form,
        "can_submit": bool(can_work and experiment and plans.available(db, p)),
    }


def run_summary(db: DB, r: Record) -> Record:
    result = results.summary(r)
    if "research" in result:
        result["research"] = pick(
            result["research"],
            "timeout_s memory_limit_mib vram_limit_mib min_vram_mib exclusive sharing",
        )
    for name in ("baseline_id", "dependency_id", "retry_of"):
        if result[name] and not owned(db, "run", result[name], r["project_id"]):
            result[name] = None
    return result


def snapshot(db: DB, store: Store, device: str, body: Snapshot) -> Record:
    pid = body.project_id
    p, rights = grant(db, device, pid, history=body.history)
    queries = {
        "tasks": "SELECT t.task_id,t.project_id,t.conversation_id,t.state,t.version,t.control_version,"
        "substr(t.instruction,1,400) AS instruction,t.created_at,t.ended_at FROM tasks t "
        "JOIN conversations c USING(project_id,conversation_id) WHERE t.project_id=? AND "
        + THREAD
        + " ORDER BY t.rowid DESC",
        "conversations": "SELECT c.conversation_id,c.revision_id,c.title,c.state,c.version,c.created_at,c.account,"
        "CASE WHEN c.account='simulation' THEN 'simulation' ELSE 'codex' END AS mode "
        "FROM conversations c WHERE c.project_id=? AND " + THREAD + " ORDER BY c.rowid DESC",
        "runs": "SELECT r.* FROM runs r WHERE r.project_id=? AND " + RUN + " ORDER BY r.rowid DESC",
        "citations": "SELECT c.citation_id,c.version,c.state,c.location_json,e.edition_id,e.label,"
        "p.paper_id,p.title,p.identifier FROM citations c JOIN editions e USING(edition_id) "
        "JOIN papers p USING(paper_id) WHERE c.project_id=? AND c.detached_at IS NULL "
        "ORDER BY c.rowid DESC",
        "revisions": "SELECT revision_id,created_at,content_hash, json_extract(manifest_json,'$.commit') "
        "AS commit_id FROM revisions WHERE project_id=? ORDER BY rowid DESC",
    }
    info = project_info(db, store, p, rights)

    def section(name: str, query: str, window: Page) -> Record:
        listing = page(db, query, (pid,), window)
        if name == "runs":
            listing["rows"] = [run_summary(db, r) for r in listing["rows"]]
        elif name == "conversations":
            worker_key = worker.worker_status(store)[1]
            for item in listing["rows"]:
                account = item.pop("account")
                idle = bool(info["permissions"]["codex"] and item["state"] == "idle")
                item["can_close"] = idle
                item["can_start"] = bool(
                    idle
                    and (
                        info["simulation"]
                        if account == "simulation"
                        else info["codex"]
                        and worker_key == account
                        and info["codex"]["revision_id"] == item["revision_id"]
                    )
                )
        return listing

    if body.section == "summary":
        return {
            "project": info,
            **{k: section(k, q, Page(limit=min(6, body.limit))) for k, q in queries.items()},
        }
    return {"project": info, body.section: section(body.section, queries[body.section], body)}


def reviewable(row: Record) -> bool:
    return (
        fingerprint(row["target"]) == row["target_hash"]
        and len(encode(row["target"]).encode()) <= MAX_DETAIL
    )


def review(db: DB, store: Store, device: str, body: Review) -> Record:
    pid = body.project_id
    p, rights = grant(db, device, pid, history=body.history)
    target(db, "request", body.request_id, pid)
    r = conversations.latest_request(db, body.request_id, history=body.history)
    allowed = reviewable(r)
    pending = bool(
        p["state"] == "active"
        and rights["codex"]
        and r["state"] == "pending"
        and r["expires_at"] > now()
        and r["deadline_ns"] > time.monotonic_ns()
        and not r["closed_at"]
        and r["conversation_state"] == "active"
        and r["task_state"] == "running"
    )
    runtime, permit = worker.worker_status(store)
    ready = runtime == "present" and (
        r["target"]["account"] == "simulation"
        or (
            permit is not None
            and permit == r["target"]["account"]
            and live.status(store, db, pid, True, permit).get("permit") == permit
        )
    )
    detail = (
        {
            **r["target"],
            "account": "simulation" if r["target"]["account"] == "simulation" else "codex",
        }
        if allowed
        else None
    )
    return {
        **pick(
            r,
            "request_id task_id project_id conversation_id kind instruction state delivery "
            "version epoch target_hash control_version created_at expires_at decided_at closed_at "
            "effect item_state exit_code item_id attempted_at written_at reason",
        ),
        "target": detail,
        "complete": allowed,
        "can_accept": bool(
            pending and ready and allowed and r["can_accept"] and r["kind"] == "file"
        ),
        "can_decline": pending and r["kind"] != "question",
        "can_answer": pending and ready and allowed and r["kind"] == "question",
    }


def task_detail(db: DB, store: Store, device: str, body: Task) -> Record:
    p, rights = grant(db, device, body.project_id, history=body.history)
    target(db, "task", body.task_id, body.project_id)
    row = one(
        db,
        "SELECT task_id,conversation_id,project_id,instruction,turn_id,state,version,"
        "control_version,created_at,ended_at,diff,result,reason FROM tasks WHERE task_id=?",
        body.task_id,
    )
    thread = conversations.conversation(db, row["conversation_id"])
    runtime, permit = worker.worker_status(store)
    active = bool(rights["codex"] and p["state"] == "active" and thread["state"] == "active")
    row["can_stop"] = active and row["state"] in ("running", "starting", "queued")
    row["can_steer"] = bool(
        active
        and row["state"] == "running"
        and runtime == "present"
        and (
            thread["account"] == "simulation"
            or (
                thread["account"] == permit
                and live.status(store, db, body.project_id, True, permit).get("permit") == permit
            )
        )
        and not db.execute(
            "SELECT 1 FROM requests WHERE task_id=? AND closed_at IS NULL", (body.task_id,)
        ).fetchone()
    )
    row["requests"] = page(
        db,
        "SELECT request_id,kind,state,version,delivery,effect,item_state,exit_code "
        "FROM requests WHERE task_id=? ORDER BY rowid DESC",
        (body.task_id,),
        body,
    )
    row["intents"] = page(
        db,
        "SELECT intent_id,action,text,state,version,created_at,attempted_at,"
        "written_at,reason FROM intents WHERE task_id=? ORDER BY rowid DESC",
        (body.task_id,),
        body,
    )
    row["items"] = page(
        db,
        "SELECT item_id,item_type,state,version,created_at,completed_at,"
        "CASE WHEN item_type='agentMessage' THEN substr(json_extract(body_json,'$.text'),1,8000) END AS text "
        "FROM items WHERE task_id=? ORDER BY rowid DESC",
        (body.task_id,),
        body,
    )
    return row


def compare(db: DB, device: str, body: Compare) -> Record:
    pid = body.project_id
    grant(db, device, pid, history=body.history)
    target(db, "run", body.baseline_id, pid)
    target(db, "run", body.target_id, pid)
    base = jobs.run_row(db, body.baseline_id)
    run = jobs.run_row(db, body.target_id)
    require(body.metric == base["plan"]["evaluation"]["metric"], "wrong_metric")
    result = results.compare(base, run)
    # Keep the fact of a difference without publishing private PC paths or raw overrides.
    private = {"research.arguments", "research.desktop_apps"}
    result["private_changes"] = sorted(private.intersection(result["changed"]))
    for key in result["private_changes"]:
        del result["changed"][key]
    result["base"] = run_summary(db, base)
    result["target"] = run_summary(db, run)
    return result


def run_detail(db: DB, store: Store, device: str, body: Run) -> Record:
    p, rights = grant(db, device, body.project_id, history=body.history)
    target(db, "run", body.run_id, body.project_id)
    r = jobs.run_row(db, body.run_id)
    enabled = p["state"] == "active" and rights["experiments"]
    plan = None
    if enabled:
        try:
            plans.check_form(db, p, r)
            plan = pick(r["plan"], "argv cwd required_outputs min_vram_mib")
        except Problem as exc:
            if exc.status >= 500:
                raise
    evidence = all_rows(
        db,
        "SELECT c.citation_id,a.application_id,a.path,a.symbol,ar.observation,ar.limitations "
        "FROM application_runs ar JOIN applications a USING(project_id,application_id,revision_id) "
        "JOIN citations c USING(project_id,citation_id) "
        "WHERE ar.project_id=? AND ar.run_id=? AND c.detached_at IS NULL ORDER BY ar.rowid LIMIT 20",
        body.project_id,
        body.run_id,
    )
    return {
        **run_summary(db, r),
        "plan_hash": r["plan_hash"],
        "project_version": p["version"],
        "can_cancel": bool(enabled and r["state"] in ("held", "queued") and not r["token"]),
        "can_retry": bool(
            plan
            and r["state"] in jobs.TERMINAL
            and r["state"] != "cancelled"
            and plans.available(db, p)
            and worker.worker_status(store)[0] == "present"
        ),
        "evidence": evidence,
        "plan": plan,
    }


# Treat arbitrary output as private. Send only complete numeric progress lines,
# including units, never a token-shaped tail of a path, command or environment.
_PROGRESS = re.compile(
    r"(?:epoch|step|batch|iteration|loss|val_loss|eval_loss|accuracy|acc|lr|time|elapsed|samples)"
    r"(?:[ \t]*[:=][ \t]*|[ \t]+)[+-]?\d{1,10}(?:\.\d{1,12})?(?:[Ee][+-]?\d{1,3})?(?:%|ms|s)?"
    r"(?=$|[ \t,])",
    re.IGNORECASE | re.ASCII,
)


def safe_progress(line: str) -> bool:
    if not 0 < len(line) <= 400:
        return False
    pos = 0
    for token in _PROGRESS.finditer(line):
        if line[pos : token.start()].strip(" \t,"):
            return False
        pos = token.end()
    return pos > 0 and not line[pos:].strip(" \t,")


def log(db: DB, store: Store, device: str, body: Log) -> Record:
    grant(db, device, body.project_id, "logs")
    target(db, "run", body.run_id, body.project_id)
    result: Record = {
        "stream": body.stream,
        "run_id": body.run_id,
        "missing": True,
        "next": 0,
        "text": "",
    }
    folder = store.root / "runs" / body.run_id
    if not folder.exists():
        return result
    with root_handle(folder) as root:
        try:
            with beneath(root, body.stream) as fd:
                size = os.fstat(fd).st_size
                offset = (
                    max(0, size - body.limit) if body.offset is None else min(size, body.offset)
                )
                start, data = experiments.log_slice(fd, size, offset, body.limit)
                end = start + len(data)
                lines = data.decode("utf-8", errors="replace").split("\n")
                if start and os.pread(fd, 1, start - 1) != b"\n":
                    lines[0] = ""
                if end < size:
                    lines[-1] = ""
                safe = [line if safe_progress(line) else "[가림]" for line in lines if line]
                return {
                    **result,
                    "missing": False,
                    "offset": start,
                    "next": end,
                    "size": size,
                    "truncated": bool(start or end < size),
                    "text": "\n".join(safe),
                }
        except FileNotFoundError:
            return result


def citation(db: DB, device: str, body: Citation) -> Record:
    grant(db, device, body.project_id, history=body.history)
    key = body.citation_id
    target(db, "citation", key, body.project_id)
    row = one(
        db,
        "SELECT c.citation_id,c.project_id,c.version,c.state,c.location_json,c.content,"
        "c.reason,c.verified_version,e.edition_id,e.label,e.stage,e.state AS edition_state,"
        "p.paper_id,p.title,p.authors,p.identifier FROM citations c JOIN editions e USING(edition_id) "
        "JOIN papers p USING(paper_id) WHERE c.citation_id=? AND c.project_id=?",
        key,
        body.project_id,
    )
    row["notes"] = page(
        db,
        "SELECT note_id,kind,body,created_at FROM notes WHERE citation_id=? ORDER BY rowid DESC",
        (key,),
        body,
    )
    row["code"] = page(
        db,
        "SELECT a.application_id,a.path,a.symbol,a.revision_id,"
        "json_extract(v.manifest_json,'$.commit') AS commit_id,ar.run_id,ar.observation,ar.limitations "
        "FROM applications a JOIN revisions v USING(project_id,revision_id) LEFT JOIN application_runs ar "
        "ON ar.project_id=a.project_id AND ar.application_id=a.application_id AND ar.revision_id=a.revision_id "
        "AND EXISTS (SELECT 1 FROM runs r WHERE r.run_id=ar.run_id AND "
        + RUN
        + ") WHERE a.project_id=? AND a.citation_id=? ORDER BY a.rowid DESC,ar.rowid DESC",
        (body.project_id, key),
        body,
    )
    return row


def code(db: DB, device: str, body: Code) -> Record:
    grant(db, device, body.project_id, history=body.history)
    target(db, "revision", body.revision_id, body.project_id)
    return page(
        db,
        "SELECT a.application_id,a.path,a.symbol,a.citation_id,p.title,c.location_json "
        "FROM applications a JOIN citations c USING(project_id,citation_id) "
        "JOIN editions e USING(edition_id) JOIN papers p USING(paper_id) "
        "WHERE a.project_id=? AND a.revision_id=? AND c.detached_at IS NULL "
        "AND (? IS NULL OR a.path=?) ORDER BY a.rowid DESC",
        (body.project_id, body.revision_id, body.path, body.path),
        body,
    )


def changes(db: DB, device: str, body: Changes) -> Record:
    top = seq(db)
    if body.generation != control(db)["generation"] or body.after > top:
        return {"reset": True, "changes": [], "next": top, "more": False}
    rows = all_rows(
        db,
        "SELECT * FROM changes WHERE seq>? AND seq<=? ORDER BY seq LIMIT ?",
        body.after,
        top,
        body.limit + 1,
    )
    more = len(rows) > body.limit
    visible = []
    allowed = permitted(db, device, history=True)
    for row in rows[: body.limit]:
        pid = row["project_id"]
        kind = row["kind"].removesuffix(".changed")
        if (
            pid in allowed
            and owned(db, "citation" if kind == "evidence" else kind, row["entity_id"], pid)
            or kind == "device"
            and row["entity_id"] == device
        ):
            visible.append(row)
    return {
        "changes": visible,
        "reset": False,
        "next": rows[body.limit - 1]["seq"] if more else top,
        "more": more,
    }


def receipt(db: DB, store: Store, actor: Record, key: str) -> Record:
    device = actor["device_id"]
    row = one(
        db,
        "SELECT o.project_id,o.state,rr.scope FROM operations o LEFT JOIN remote_receipts rr "
        "USING(op_id) WHERE o.op_id=? AND o.device_id=?",
        key,
        device,
        code="not_recorded",
    )
    restricted = {"kind": "restricted", "state": "blocked", "operation": row["state"], "op_id": key}
    if row["project_id"]:
        try:
            _, rights = grant(db, device, row["project_id"], history=True)
        except Problem as exc:
            if exc.status != 404:
                raise
            return restricted
        if row["scope"] not in FEATURES or not rights[row["scope"]]:
            return restricted
    value = operation(store, db, key, actor)
    if value and row["project_id"]:
        kind = value.get("kind", "")
        if not owned(db, kind, value.get(kind + "_id", ""), row["project_id"]):
            return restricted
    require(value, "not_recorded", 404)
    assert value is not None
    return value


def notice(db: DB, device: str, body: Notice) -> Record:
    row = one(
        db,
        "SELECT r.project_id,r.request_id,r.state,r.version,s.origin FROM notices n "
        "JOIN requests r USING(request_id) JOIN subscriptions s USING(subscription_id,device_id) "
        "JOIN remote_installations i USING(device_id) WHERE n.notice_id=? AND n.device_id=? "
        "AND s.origin=i.origin AND s.state='active' AND n.state IN ('attempted','accepted','failed')",
        body.ref,
        device,
    )
    require(
        recipient(db, device, row.pop("origin"), row["request_id"], history=True), "not_found", 404
    )
    return row


def read(db: DB, store: Store, actor: Record, action: str, values: Record) -> Record:
    device = actor["device_id"]
    match action:
        case "inbox.read":
            return inbox(db, device, Inbox.model_validate(values))
        case "project.snapshot":
            return snapshot(db, store, device, Snapshot.model_validate(values))
        case "review.read":
            return review(db, store, device, Review.model_validate(values))
        case "task.read":
            return task_detail(db, store, device, Task.model_validate(values))
        case "run.read":
            return run_detail(db, store, device, Run.model_validate(values))
        case "run.compare":
            return compare(db, device, Compare.model_validate(values))
        case "log.read":
            return log(db, store, device, Log.model_validate(values))
        case "citation.read":
            return citation(db, device, Citation.model_validate(values))
        case "code.read":
            return code(db, device, Code.model_validate(values))
        case "changes.read":
            return changes(db, device, Changes.model_validate(values))
        case "operation.read":
            return receipt(db, store, actor, Operation.model_validate(values).op_id)
        case "notice.read":
            return notice(db, device, Notice.model_validate(values))
        case _:
            raise Problem(403, "action_denied")
