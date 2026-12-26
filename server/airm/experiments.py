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

from . import gpu_comparison, gpu_profile, gpu_profiles
from .access import Api, Id, Withdrawal, Write
from .access import Business as SharedApi
from .catalog import project
from .common import Problem, Record, boot_id, decode, now, require, uid
from .db import DB, all_rows, available, control, event, expect, one
from .evidence import for_run
from .files import beneath, read_fd, root_handle, stream_hash
from .jobs import (
    TERMINAL,
    Batch,
    add_batch,
    batch_summary,
    check_training_purpose,
    run_row,
    runtime,
    slot,
    submit,
    update,
)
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
    choices: dict[int, Record] = {}

    def prepare(db: DB, actor: Record):
        p = project(db, key)
        expect(p, body.version)
        contexts = gpu_profiles.choices_for(db, p, body)

        def collect():
            available(api.store.root)
            host = runtime(p["spec"].get("training"))
            if p["spec"].get("research"):
                from .research import runtime as selected_runtime

                # The registered inventory is part of every plan. Both the worker and
                # the supervisor independently rehash it before the run can start.
                host = selected_runtime(host, p["spec"]["research_environment"])
            env.update(host)
            cache: dict[str, Record] = {}
            for pos, ctx in contexts.items():
                choices[pos] = gpu_profiles.inspect_context(api.store, ctx, env, cache=cache)

        return collect

    return api.write(
        body, lambda db, a: submit(db, key, a, body, env, choices), status=201, prepare=prepare
    )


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
        from . import gpu_plans, gpu_queue

        attempt = gpu_queue.attempt(db, row)
        if attempt:
            gpu_plans.stop(db, gpu_plans.get(db, attempt["gpu_plan_id"]), "user_cancelled")
            return updated(run_row(db, key))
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
        require(
            "gpu" not in r["plan"]
            and not db.execute("SELECT 1 FROM gpu_attempts WHERE run_id=?", (key,)).fetchone(),
            "gpu_new_plan",
            409,
        )
        if r["state"] == "cancelled":
            require(a["role"] == "admin", "admin_only", 403)
        check_training_purpose(db, p, gpu_profiles.revision(db, p, r["revision_id"]), r["plan"])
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


def recent_samples(folder: int, key: str, row: Record | None = None) -> list[Record]:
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
                require(len(chunks) < 2 + lines, "resource_mismatch", 409)
                lines += block.count(b"\n")
                chunks.append(block)
                end = start
            result = []
            previous = 0
            for line in b"".join(reversed(chunks)).split(b"\n")[:-1][-500:]:
                require(len(line) < gpu_profile.MAX_LINE, "resource_mismatch", 409)
                value = decode(line)
                require(value["run_id"] == key, "resource_mismatch", 409)
                if row is not None:
                    previous = gpu_profile.check_sample(value, row, previous)
                result.append(value)
            return result
    except FileNotFoundError:
        return []


def detail_row(db: DB, root: Path, key: str, history: bool, project_id: str | None) -> Record:
    r = run_view(db, key, history, project_id)
    r.pop("token")
    summary = None
    if gpu_profile.eligible(r):
        observation = gpu_profile.stored(db, key)
        if observation is not None:
            summary = gpu_profile.public(observation)
        elif r["state"] in TERMINAL:
            reason = (
                "not_started"
                if not r["started_at"]
                else "interval_missing"
                if not r["ended_at"]
                else "legacy"
            )
            summary = gpu_profile.public(gpu_profile.empty(reason) | {"source": "unknown"})
    return {
        **r,
        "gpu_summary": summary,
        "gpu_headroom_mib": gpu_profile.margin(db, r) if gpu_profile.eligible(r) else None,
        "gpu_choice": gpu_profiles.choice_for(db, key),
        "probe_status": ((summary or {}).get("details") or {}).get("probe_status"),
        "resource_source": gpu_profile.origin(r) if gpu_profile.eligible(r) else None,
        "citations": for_run(db, root, key),
        "resource_window": 500,
        "history": all_rows(db, "SELECT * FROM run_history WHERE run_id=? ORDER BY version", key),
        "artifacts": all_rows(db, "SELECT * FROM artifacts WHERE run_id=? ORDER BY name", key),
    }


@router.get("/runs/{key}")
def detail(key: str, api: Api, history: bool = False, project_id: str | None = None):
    def view(db: DB, actor: Record):
        return detail_row(db, api.store.root, key, history, project_id)

    result = api.read(view)
    folder = api.store.root / "runs" / key
    resources = []
    issue = None
    if folder.exists():
        try:
            with root_handle(folder) as fd:
                resources = recent_samples(
                    fd, key, result if gpu_profile.eligible(result) else None
                )
        except OSError as exc:
            if not gpu_profile.eligible(result):
                raise Problem(503, "storage_error") from exc
            issue = "storage_error"
        except Problem, ValueError, TypeError, KeyError, RecursionError:
            if not gpu_profile.eligible(result):
                raise
            issue = "resource_mismatch"
    if (result["gpu_summary"] or {}).get("details", {}).get("reason") == "legacy":
        # Reconstruct only for an explicit detail request. Never persist as measured history.
        reconstructed = gpu_profile.observe(api.store.root / "runs" / key, result)
        result["gpu_summary"] = gpu_profile.public(reconstructed) | {"legacy": True}
    # The trace may outlive the session or the current version. Recheck after slow I/O.
    current = api.read(lambda db, a: run_view(db, key, history, project_id))
    require(current["generation"] == result["generation"], "stale", 409)
    if current["version"] != result["version"]:
        # A normal transition during polling should not lock the UI.
        result = api.read(view)
        resources = []
    pressure = None
    headroom = result.pop("gpu_headroom_mib", None)
    if headroom is not None and resources and result["state"] == "running":
        try:
            pressure = gpu_profile.recent_pressure(resources, headroom)
        except Problem, KeyError, TypeError, ValueError:
            issue = "resource_mismatch"
    return result | {"resources": resources, "resource_error": issue, "recent_pressure": pressure}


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
        for row in (base, target):
            row["gpu_comparison"] = gpu_comparison.context(db, row)
        return compare(base, target)

    return api.read(view)
