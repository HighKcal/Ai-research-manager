"""Structured submissions only. All effects after acceptance belong to the worker."""

import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from pydantic import Field
from starlette.background import BackgroundTask

from .access import Api, Id, Withdrawal, Write
from .access import Business as SharedApi
from .catalog import project
from .common import Record, boot_id, decode, now, require, uid
from .db import DB, all_rows, available, control, event, expect, one
from .evidence import for_run
from .files import beneath, read_fd, root_handle, stream_hash
from .jobs import TERMINAL, Batch, add_batch, batch_summary, run_row, runtime, slot, submit, update
from .results import compare

router = APIRouter()


class Resume(Write):
    boot_id: str


class Retry(Write):
    plan_hash: str
    project_version: int


class Cancel(Withdrawal):
    project_id: Id | None = Field(default=None, exclude_if=lambda v: v is None)


def queue(db: DB) -> Record:
    rows = all_rows(
        db,
        "SELECT run_id,project_id,name,state,device,reason,version,unit,invocation,"
        "blocked_reason,reserved_at,consumed_at,started_at,ended_at FROM runs WHERE "
        "state IN ('queued','held','starting','running','finalizing','unknown') ORDER BY rowid",
    )
    return {"queue": rows, "slot": slot(db)["run_id"]}


def lists(db: DB, pid: str | None) -> Record:
    batches = all_rows(
        db,
        "SELECT b.* FROM batches b JOIN projects p USING(project_id) "
        "WHERE (? IS NULL AND p.state='active') OR b.project_id=? ORDER BY b.rowid DESC",
        pid,
        pid,
    )
    return {"batches": [batch_summary(db, b) for b in batches]}


def run_view(db: DB, key: str, history: bool = False, project_id: str | None = None) -> Record:
    r = run_row(db, key)
    require(project_id is None or project_id == r["project_id"], "not_found", 404)
    project(db, r["project_id"], history=history)
    return r


@router.post("/projects/{key}/batches")
def batch(key: str, body: Batch, api: SharedApi):
    env: Record = {}

    def prepare(db: DB, actor: Record):
        p = project(db, key)
        expect(p, body.version)

        def collect():
            available(api.store.root)
            host = runtime(p["spec"].get("training"))
            if p["spec"].get("research"):
                from .research import runtime as selected_runtime

                # The registered inventory is part of every plan. Both the worker and
                # the supervisor independently rehash it before the run can start.
                host = selected_runtime(host, p["spec"]["research_environment"])
            env.update(host)

        return collect

    return api.write(body, lambda db, a: submit(db, key, a, body, env), status=201, prepare=prepare)


@router.get("/batches/{key}")
def batch_detail(key: str, api: Api, project_id: str | None = None, history: bool = False):
    def view(db: DB, a: Record):
        b = one(db, "SELECT * FROM batches WHERE batch_id=?", key)
        require(not project_id or b["project_id"] == project_id, "not_found", 404)
        project(db, b["project_id"], history=history)
        return batch_summary(db, b)

    return api.read(view)


def updated(r: Record) -> Record:
    return {
        "kind": "run",
        "run_id": r["run_id"],
        "project_id": r["project_id"],
        "version": r["version"],
        "state": r["state"],
    }


@router.post("/runs/{key}/cancel")
def cancel(key: str, body: Cancel, api: SharedApi):
    def commit(db: DB, a: Record):
        row = run_row(db, key)
        if body.project_id is not None or body.registration_version is not None:
            require(row["project_id"] == body.project_id, "not_found", 404)
        body.check_registration(db, row["project_id"])
        expect(row, body.version)
        require(row["state"] in ("held", "queued") and not row["token"], "already_reserved", 409)
        return updated(update(db, row, "cancelled", reason="user_cancelled"))

    return api.write(body, commit)


@router.post("/runs/{key}/retry")
def retry(key: str, body: Retry, api: SharedApi):
    def commit(db: DB, a: Record):
        r = run_view(db, key)
        expect(r, body.version)
        p = project(db, r["project_id"])
        expect(p, body.project_version)
        require(r["state"] in TERMINAL and r["plan_hash"] == body.plan_hash, "not_final", 409)
        require(r["plan"].get("training") != "cuda", "new_pair_required", 409)
        if r["state"] == "cancelled":
            require(a["role"] == "admin", "admin_only", 403)
        return add_batch(
            db,
            p,
            a,
            r["name"] + " · 재실행",
            [
                {
                    "run_id": uid(),
                    "plan": r["plan"],
                    "retry_of": key,
                    "baseline_id": r["baseline_id"] or key,
                    "dependency_id": r["dependency_id"],
                }
            ],
        )

    return api.write(body, commit, status=201)


@router.post("/runs/{key}/reconcile")
def reconcile(key: str, body: Write, api: Api):
    def commit(db: DB, a: Record):
        row = run_view(db, key)
        expect(row, body.version)
        require(row["state"] in ("held", "unknown"), "not_held", 409)
        return updated(update(db, row, row["state"], reconcile_at=now()))

    return api.write(body, commit, admin=True, status=202)


@router.post("/queue/resume")
def resume(body: Resume, api: Api):
    def commit(db: DB, a: Record):
        row = control(db)
        expect(row, body.version, "queue_version")
        require(
            row["paused"]
            and row["boot"] == body.boot_id == boot_id()
            and slot(db)["run_id"] is None,
            "resume_blocked",
            409,
        )
        db.execute("UPDATE control SET paused=0,queue_version=queue_version+1")
        event(db, "queue", "resume", body.version + 1)
        return {"state": "active", "version": body.version + 1}

    return api.write(body, commit, admin=True)


def recent_samples(folder: int, key: str) -> list[Record]:
    # A long experiment may have millions of readings. Ignore only an incomplete
    # final line and never read the entire trace for a dashboard refresh.
    try:
        with beneath(folder, "resources.jsonl") as fd:
            end = os.fstat(fd).st_size
            chunks = []
            lines = 0
            while end and lines < 501:
                start = max(0, end - 65536)
                block = os.pread(fd, end - start, start)
                require(len(block) == end - start, "resource_mismatch", 409)
                lines += block.count(b"\n")
                chunks.append(block)
                end = start
            result = []
            for line in b"".join(reversed(chunks)).split(b"\n")[:-1][-500:]:
                value = decode(line)
                require(value["run_id"] == key, "resource_mismatch", 409)
                result.append(value)
            return result
    except FileNotFoundError:
        return []


def detail_row(db: DB, root: Path, key: str, history: bool, project_id: str | None) -> Record:
    r = run_view(db, key, history, project_id)
    r.pop("token")
    resources = []
    folder = root / "runs" / key
    if folder.exists():
        with root_handle(folder) as fd:
            resources = recent_samples(fd, key)
    return {
        **r,
        "resources": resources,
        "citations": for_run(db, root, key),
        "resource_window": 500,
        "history": all_rows(db, "SELECT * FROM run_history WHERE run_id=? ORDER BY version", key),
        "artifacts": all_rows(db, "SELECT * FROM artifacts WHERE run_id=? ORDER BY name", key),
    }


@router.get("/runs/{key}")
def detail(key: str, api: Api, history: bool = False, project_id: str | None = None):
    return api.read(lambda db, a: detail_row(db, api.store.root, key, history, project_id))


def utf8_edge(data: bytes, position: int, *, forward: bool) -> int:
    """Move a cut inside a valid character. Count malformed bytes individually."""
    start = max(0, position - 3)
    for char in data[start : position + 3].decode("utf-8", "surrogateescape"):
        end = start + len(char.encode("utf-8", "surrogateescape"))
        if start < position < end:
            return end if forward else start
        start = end
    return position


def log_slice(fd: int, size: int, start: int, limit: int) -> tuple[int, bytes]:
    # A UTF-8 character spans at most four bytes. Read both boundaries from
    # the same descriptor, capped at the size observed before a possible append.
    stop = min(size, start + limit)
    left, right = max(0, start - 3), min(size, stop + 3)
    data = read_fd(fd, right - left, left, True)
    require(len(data) == right - left, "file_changed", 409)
    first = utf8_edge(data, start - left, forward=True)
    last = utf8_edge(data, stop - left, forward=False)
    if first >= last:  # Tiny byte budgets must still make progress.
        return start, data[start - left : stop - left]
    return left + first, data[first:last]


@router.get("/runs/{key}/log")
def logs(
    key: str,
    api: Api,
    stream: Literal["stdout", "stderr"] = "stdout",
    offset: int | None = Query(None, ge=0, le=2**53 - 1),
    limit: int = Query(16384, ge=1, le=65536),
    history: bool = False,
    project_id: str | None = None,
):
    def view(db: DB, a: Record):
        run_view(db, key, history, project_id)
        folder = api.store.root / "runs" / key
        result = {
            "run_id": key,
            "stream": stream,
            "missing": True,
            "offset": 0,
            "next": 0,
            "size": 0,
            "truncated": False,
            "text": "",
        }
        if not folder.exists():
            return result
        with root_handle(folder) as root:
            try:
                with beneath(root, stream) as fd:
                    size = os.fstat(fd).st_size
                    start = max(size - limit, 0) if offset is None else min(size, offset)
                    start, value = log_slice(fd, size, start, limit)
                    return {
                        **result,
                        "missing": False,
                        "offset": start,
                        "size": size,
                        "next": start + len(value),
                        "truncated": start > 0
                        or start + len(value) < size
                        or (offset is not None and offset > size),
                        "text": value.decode("utf-8", errors="replace"),
                    }
            except FileNotFoundError:
                return result

    return api.read(view)


@router.get("/runs/{key}/artifacts/{artifact_id}")
def download(
    key: str, artifact_id: str, api: Api, history: bool = False, project_id: str | None = None
):
    def view(db: DB, a: Record):
        r = run_view(db, key, history, project_id)
        require(r["state"] in TERMINAL, "not_final", 409)
        artifact = one(
            db, "SELECT * FROM artifacts WHERE artifact_id=? AND run_id=?", artifact_id, key
        )
        return {"artifact": artifact}

    result = api.read(view)
    artifact = result["artifact"]
    # Hash and serve the same private copy. Neither an open DB transaction nor a
    # checkpoint-sized Python object is required while a client downloads it.
    available(api.store.root, artifact["size"])
    with ExitStack() as pending:
        copy = pending.enter_context(tempfile.TemporaryFile(dir=api.store.root))
        with (
            root_handle(api.store.root / "runs" / key / "out") as root,
            beneath(root, artifact["name"]) as fd,
        ):
            sha = stream_hash(fd, copy)
        require(
            copy.tell() == artifact["size"] and sha == artifact["sha256"],
            "artifact_changed",
            409,
        )
        copy.seek(0)
        current = api.read(view)
        require(current["artifact"] == artifact, "artifact_changed", 409)
        release = pending.pop_all()

    def chunks():
        with copy:
            while part := copy.read(1024**2):
                yield part

    return StreamingResponse(
        chunks(),
        background=BackgroundTask(release.close),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{artifact_id}.bin"',
            "X-Airm-Seq": str(current["as_of_seq"]),
            "Content-Length": str(artifact["size"]),
        },
    )


@router.get("/compare")
def comparison(
    api: Api,
    baseline_id: str,
    target_id: str,
    metric: str,
    history: bool = False,
    project_id: str | None = None,
):
    def view(db: DB, a: Record):
        base = run_view(db, baseline_id, history, project_id)
        target = run_view(db, target_id, history, base["project_id"])
        require(metric == base["plan"]["evaluation"]["metric"], "wrong_metric")
        return compare(base, target)

    return api.read(view)
