"""Local JSON API. Starting the API never starts a model, command, worker or run."""

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.exceptions import HTTPException

from . import conversations, editions, evidence, experiments, gpu_plans, gpu_profiles, jobs, notices
from .access import IDLE, Api, Boundary, OpId, Write, csrf, login, operation, revoke_session
from .access import Business as SharedApi
from .catalog import Input, describe, install_project, prepare_revision, project
from .codex_isolation import check_report
from .common import PLATFORM, Problem, Record, boot_id, encode, fingerprint, now, require
from .db import DB, all_rows, control, event, expect, one, seq
from .live import status as codex_status
from .remote import pc as remote_pc
from .remote import registry
from .worker import worker_status

router = APIRouter()
router.include_router(conversations.router)
router.include_router(experiments.router)
router.include_router(gpu_profiles.router)
router.include_router(gpu_plans.router)
router.include_router(evidence.router)
router.include_router(notices.router)
router.include_router(remote_pc.router)


class Login(Input):
    standalone: bool = False
    secret: str = Field(min_length=1, max_length=256)


class Register(Write):
    root_id: str
    scope_hash: str


@router.post("/sessions")
def sessions(body: Login, api: Api):
    require(
        body.standalone == (api.request.headers.getlist("x-airm-display") == ["standalone"]),
        "display_mode",
        403,
    )
    return login(api.boundary, body.secret, api.token, body.standalone)


@router.get("/me")
def me(api: Api):
    def read(db: DB, actor: Record):
        worker, grant = worker_status(api.store)
        return {
            key: actor[key]
            for key in ("device_id", "name", "role", "session_id", "version", "expires_at")
        } | {
            "csrf": csrf(api.token),
            "idle_until": actor["last_active"] + IDLE,
            "private": api.boundary.private,
            "push_key": api.boundary.push_key,
            "worker": worker,
            "codex_worker": grant is not None,
            "codex_failure": check_report(api.store)
            if actor["role"] == "admin" and not grant
            else None,
            **notices.status(db, actor, api.boundary),
        }

    return api.read(read)


@router.post("/logout")
def logout(body: Write, api: Api):
    def commit(db: DB, actor: Record):
        expect(actor, body.version)
        revoke_session(db, actor["session_id"])
        return {"state": "revoked", "version": body.version + 1}

    response = api.write(body, commit)
    response.delete_cookie(
        api.boundary.cookie, path="/", secure=api.boundary.private, httponly=True, samesite="strict"
    )
    return response


def revoke_device(db: DB, row: Record) -> Record:
    key = row["device_id"]
    require(row["role"] == "mobile", "mobile_only", 403)
    require(row["revoked_at"] is None, "revoked", 410)
    stamp = now()
    db.execute(
        "UPDATE devices SET secret_hash=NULL,revoked_at=?,version=version+1 WHERE device_id=?",
        (stamp, key),
    )
    db.execute(
        "UPDATE sessions SET token_hash=NULL,revoked_at=?,version=version+1 "
        "WHERE device_id=? AND revoked_at IS NULL",
        (stamp, key),
    )
    db.execute("UPDATE control SET devices_version=devices_version+1")
    registry.forget(db, key)
    notices.disable(db, key, "device_revoked")
    conversations.revoke_unattempted(db, key)
    gpu_plans.stop_all(db, "device_revoked", device=key)
    jobs.revoke(db, key)
    event(db, "device", key, row["version"] + 1)
    return {"device_id": key, "version": row["version"] + 1, "state": "revoked"}


@router.post("/devices/{key}/revoke")
def revoke(key: str, body: Write, api: Api):
    def commit(db: DB, actor: Record):
        row = one(db, "SELECT * FROM devices WHERE device_id=?", key)
        expect(row, body.version)
        return revoke_device(db, row)

    return api.write(body, commit, admin=True)


@router.post("/devices/revoke-mobile")
def revoke_mobile(body: Write, api: Api):
    def commit(db: DB, actor: Record):
        expect(control(db), body.version, "devices_version")
        rows = all_rows(db, "SELECT * FROM devices WHERE role='mobile' AND revoked_at IS NULL")
        require(
            rows or db.execute("SELECT 1 FROM remote_pairs").fetchone(), "no_mobile_devices", 409
        )
        registry.discard_pair(db)
        for row in rows:
            revoke_device(db, row)
        return {
            "state": "revoked",
            "version": control(db)["devices_version"],
            "device_ids": [row["device_id"] for row in rows],
        }

    return api.write(body, commit, admin=True)


def disable_remote(db: DB):
    registry.discard_pair(db)
    for row in all_rows(db, "SELECT d.* FROM devices d JOIN remote_installations USING(device_id)"):
        revoke_device(db, row)
    db.execute("DELETE FROM remote_challenges")
    db.execute(
        "INSERT OR REPLACE INTO remote_control(singleton,enabled,instance,boot,origin,pin,"
        "release,state,heartbeat) VALUES(1,0,'',?,'','','','disabled',?)",
        (boot_id(), now()),
    )
    return {"state": "disabled", "version": registry.bump(db, "remote")}


@router.post("/remote/disable")
def block_remote(body: Write, api: Api):
    def commit(db: DB, actor: Record):
        expect(control(db), body.version, "devices_version")
        return disable_remote(db)

    return api.write(body, commit, admin=True)


@router.get("/operations/{key}")
def lookup(key: OpId, api: Api):
    def read(db: DB, actor: Record):
        result = operation(api.store, db, key, actor)
        if not result:
            raise Problem(404, "not_recorded")
        return result

    return api.read(read)


@router.post("/operations/{key}/close")
def close_operation(key: OpId, body: Write, api: SharedApi):
    def commit(db: DB, actor: Record):
        require(key != body.op_id and body.version == 0, "invalid_close")
        existing = operation(api.store, db, key, actor)
        if not existing:
            db.execute(
                "INSERT INTO operations(op_id,device_id,result_json,state,created_at) "
                "VALUES(?,?,?,'closed',?)",
                (key, actor["device_id"], encode({"state": "closed", "version": 1}), now()),
            )
        return {
            "original_op_id": key,
            "state": "recorded" if existing and existing["operation"] == "recorded" else "closed",
            "version": 1,
        }

    return api.write(body, commit)


def projects(db: DB, admin: bool, history: bool) -> Record:
    entries = []
    for item in all_rows(
        db,
        "SELECT project_id FROM projects WHERE state='active' OR ? "
        "ORDER BY created_at DESC,project_id",
        history,
    ):
        try:
            entries.append(describe(project(db, item["project_id"], history=history), admin))
        except Problem as exc:
            if exc.status != 409:
                raise
            entries.append(
                {**item, "name": "등록 확인 필요", "state": "blocked", "reason": exc.code}
            )
    return {"projects": entries, "projects_version": control(db)["projects_version"]}


@router.get("/projects")
def list_projects(api: Api, history: bool = False):
    return api.read(lambda db, a: projects(db, a["role"] == "admin", history))


@router.post("/projects")
def register(body: Register, api: Api):
    def commit(db: DB, actor: Record):
        expect(control(db), body.version, "projects_version")
        return {"kind": "project", **install_project(db, body.root_id, body.scope_hash)}

    return api.write(body, commit, admin=True, status=201)


@router.post("/projects/{key}/archive")
def archive(key: str, body: Write, api: Api):
    def commit(db: DB, actor: Record):
        row = project(db, key, inspect=False)
        expect(row, body.version)
        require(
            not db.execute(
                "SELECT 1 FROM gpu_plans WHERE project_id=? AND " + gpu_plans.OPEN, (key,)
            ).fetchone(),
            "active_work",
            409,
        )
        require(
            not db.execute(
                "SELECT 1 FROM conversations WHERE project_id=? AND state!='closed'", (key,)
            ).fetchone(),
            "active_work",
            409,
        )
        require(
            not db.execute(
                "SELECT 1 FROM runs WHERE project_id=? AND state IN ('queued','held','starting','running','finalizing','unknown')",
                (key,),
            ).fetchone(),
            "active_work",
            409,
        )
        db.execute(
            "UPDATE projects SET state='archived',version=version+1,archived_at=? "
            "WHERE project_id=?",
            (now(), key),
        )
        db.execute("UPDATE control SET projects_version=projects_version+1")
        event(db, "project", key, body.version + 1, key)
        return {
            "kind": "project",
            "project_id": key,
            "state": "archived",
            "version": body.version + 1,
        }

    return api.write(body, commit, admin=True)


@router.post("/projects/{key}/revisions")
def new_revision(key: str, body: Write, api: Api):
    saved: Record = {}

    def prepare(db: DB, actor: Record):
        row = project(db, key)
        expect(row, body.version)
        return lambda: saved.update(prepare_revision(api.store, row))

    def commit(db: DB, actor: Record):
        row = project(db, key)
        expect(row, body.version)
        previous = db.execute(
            "SELECT revision_id FROM revisions WHERE project_id=? AND content_hash=?",
            (key, saved["content_hash"]),
        ).fetchone()
        if previous:
            return {**previous, "project_id": key, "state": "existing", "version": 1}
        rid = saved["revision_id"]
        db.execute(
            "INSERT INTO revisions(revision_id,project_id,manifest_json,content_hash,created_at) "
            "VALUES(?,?,?,?,?)",
            (rid, key, encode(saved["manifest"]), saved["content_hash"], now()),
        )
        db.execute("UPDATE projects SET version=version+1 WHERE project_id=?", (key,))
        event(db, "project", key, body.version + 1, key)
        event(db, "evidence", rid, 1, key)
        return {"revision_id": rid, "project_id": key, "state": "registered", "version": 1}

    return api.write(body, commit, admin=True, status=201, prepare=prepare)


def recovery(db: DB, blocked: Record) -> Record:
    pid = blocked["project_id"]
    p = project(db, pid, inspect=False)
    c = db.execute(
        "SELECT conversation_id,version,state FROM conversations WHERE project_id=? AND state!='closed'",
        (pid,),
    ).fetchone()
    task = None
    if c and c["state"] == "active":
        task = db.execute(
            "SELECT task_id,control_version,state FROM tasks WHERE project_id=? "
            "AND conversation_id=? AND ended_at IS NULL",
            (pid, c["conversation_id"]),
        ).fetchone()
    # Only installations with the plan ledger can hold an open draft without
    # a run. Expose just the fields needed by its existing stop action.
    plans = []
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='gpu_plans'").fetchone():
        plans = all_rows(
            db,
            "SELECT p.gpu_plan_id,p.version,p.state,p.consent_hash,"
            "json_extract(p.requested_json,'$.name') AS name,a.run_id FROM gpu_plans p "
            "LEFT JOIN gpu_attempts a ON a.project_id=p.project_id AND "
            "a.gpu_plan_id=p.gpu_plan_id AND a.processed_at IS NULL "
            "WHERE p.project_id=? AND p.state IN ('draft','pending','waiting','active') "
            "ORDER BY p.created_at,p.gpu_plan_id",
            pid,
        )
    return {
        **blocked,
        "name": p["name"],
        "version": p["version"],
        "registered_root": p["spec"]["root"],
        "conversation": c,
        "task": task,
        "plans": plans,
    }


def admin_view(db: DB) -> Record:
    state = control(db)
    roots = all_rows(
        db,
        "SELECT * FROM roots WHERE NOT EXISTS (SELECT 1 FROM projects "
        "WHERE projects.root_id=roots.root_id) ORDER BY created_at DESC",
    )
    devices = all_rows(
        db,
        "SELECT device_id,name,role,version,created_at,revoked_at,"
        "(SELECT max(expires_at) FROM sessions WHERE sessions.device_id=devices.device_id "
        "AND revoked_at IS NULL) AS expires_at FROM devices ORDER BY created_at",
    )
    return {
        "roots": [{**r, "scope_hash": fingerprint(r)} for r in roots],
        "devices": devices,
        "devices_version": state["devices_version"],
        "boot_id": boot_id(),
        "queue_version": state["queue_version"],
        "paused": bool(state["paused"]),
    }


@router.get("/snapshot")
def snapshot(
    api: Api,
    view: Literal["home", "admin", "project", "code"] = "home",
    project_id: str | None = None,
    history: bool = False,
    path: str | None = None,
    commit: str | None = None,
    listing: str = "revisions",
    cursor: str | None = None,
    limit: int = Query(50, ge=1, le=200),
):
    def read(db: DB, actor: Record):
        admin = actor["role"] == "admin"
        scope = fingerprint(
            [actor["device_id"], view, project_id, history, path, commit, listing, seq(db), limit]
        )
        start = 0
        if cursor:
            try:
                token, position = cursor.split(".")
                start = int(position)
            except ValueError:
                raise Problem(409, "reset") from None
            require(token == scope and 0 <= start < 2**53, "reset", 409)
        result: Record = {**projects(db, admin, history), "view": view, "next_cursor": None}
        if view == "admin":
            result.update(admin_view(db))
            result.update(experiments.queue(db))
            result["recovery"] = [
                recovery(db, p) for p in result["projects"] if p["state"] == "blocked"
            ]
        if view in ("project", "code"):
            require(project_id, "project_required")
            assert project_id is not None
            result["project"] = describe(project(db, project_id, history=history), admin)
            result["project"]["gpu_profiles"] = gpu_profiles.profiles(db, project_id)
            result["project"]["gpu_control"] = gpu_plans.setting(db)
            result["project"]["gpu_plans"] = gpu_plans.listing(db, project_id)
            result["project"]["codex"] = codex_status(
                api.store, db, project_id, api.boundary.mobile, worker_status(api.store)[1]
            )
            rows = all_rows(
                db,
                "SELECT * FROM revisions WHERE project_id=? ORDER BY created_at DESC,revision_id",
                project_id,
            )
            result["revisions"] = [
                r
                for r in rows
                if (not commit or r["manifest"]["commit"] == commit)
                and (not path or "code/" + path in r["manifest"]["files"])
            ]
            result["citations"] = evidence.for_project(db, api.store.root, project_id, history)
        elif project_id:
            project(db, project_id, history=history)
        result.update(editions.library(db, api.store.root, admin))
        result.update(conversations.conversation_lists(db, project_id))
        result.update(experiments.lists(db, project_id))
        allowed = {p["project_id"] for p in result["projects"] if p["state"] != "blocked"}
        for key in ("conversations", "tasks", "requests", "batches"):
            result[key] = [r for r in result[key] if r["project_id"] in allowed]
        if listing in result and isinstance(result[listing], list):
            rows = result[listing]
            result[listing] = rows[start : start + limit]
            if start + limit < len(rows):
                result["next_cursor"] = f"{scope}.{start + limit}"
        return result

    return api.read(read, admin=view == "admin")


@router.get("/changes")
def changes(
    api: Api,
    after: int = Query(ge=0, le=2**53 - 1),
    generation: str | None = None,
    project_id: str | None = None,
    limit: int = Query(100, ge=1, le=500),
):
    def read(db: DB, actor: Record):
        top = seq(db)
        if after > top or (generation and generation != control(db)["generation"]):
            return {"reset": True, "changes": [], "next": top, "more": False}
        if project_id:
            project(db, project_id)
        rows = all_rows(
            db,
            # HTTP refusals belong only to the admin's comparison detail.
            "SELECT * FROM changes WHERE seq>? AND seq<=? AND kind NOT GLOB 'gpu_http_*' AND "
            "(? IS NULL OR project_id=? OR project_id IS NULL) AND (kind!='device.changed' "
            "OR ? OR entity_id=?) ORDER BY seq LIMIT ?",
            after,
            top,
            project_id,
            project_id,
            actor["role"] == "admin",
            actor["device_id"],
            limit + 1,
        )
        more = len(rows) > limit
        return {
            "reset": False,
            "changes": rows[:limit],
            "next": rows[limit - 1]["seq"] if more else top,
            "more": more,
        }

    return api.read(read)


def failure(problem: Problem) -> JSONResponse:
    return JSONResponse(problem.payload, problem.status, headers={"Cache-Control": "no-store"})


def build(boundary: Boundary, web: Path | None = None) -> FastAPI:
    require(boundary.mode != "relay", "http_only", 403)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.state.boundary = boundary

    @app.exception_handler(Problem)
    async def handle_problem(request: Request, exc: Problem):
        return failure(exc)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        return failure(Problem(422, "invalid_input"))

    @app.exception_handler(HTTPException)
    async def missing(request: Request, exc: HTTPException):
        return failure(Problem(exc.status_code, "not_found"))

    @app.middleware("http")
    async def guard(request: Request, call_next):
        headers = request.headers
        if not boundary.enabled():
            return failure(Problem(403, "private_disabled"))
        if headers.getlist("host") != [urlsplit(boundary.origin).netloc] or (
            "origin" in headers and headers.getlist("origin") != [boundary.origin]
        ):
            return failure(Problem(403, "origin"))
        if request.method not in {"GET", "HEAD", "POST"}:
            return failure(Problem(403, "method"))
        if request.method == "POST":
            if (
                headers.getlist("origin") != [boundary.origin]
                or headers.get("content-type", "").split(";")[0] != "application/json"
            ):
                return failure(Problem(403, "origin_or_type"))
            length = headers.get("content-length", "")
            if not length.isdecimal() or len(length) > 8 or int(length) > 1024 * 1024:
                return failure(Problem(422, "request_size"))
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'self'; connect-src 'self'; img-src 'self'; "
                "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            }
        )
        return response

    app.include_router(router, prefix="/api/v1")
    dist = web or PLATFORM / "web/dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
