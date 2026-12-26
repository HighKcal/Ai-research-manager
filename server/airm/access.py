"""Session and operation checks run inside the same transaction as the affected row."""

import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import Depends, Request
from fastapi.responses import JSONResponse
from pydantic import Field

from .catalog import Input, project
from .common import Problem, Record, boot_id, digest, encode, fingerprint, now, require, uid
from .db import DB, Store, control, event, expect, one, seq

IDLE = 30 * 60 * 1000
LIFETIME = 12 * 60 * 60 * 1000
type Handler = Callable[[DB, Record], Record]
type Id = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]
type OpId = Annotated[str, Field(pattern="^[a-f0-9]{32}$")]


class Write(Input):
    op_id: OpId
    version: int = Field(ge=0, le=2**53 - 1)


class Withdrawal(Write):
    """Only for relinquishing existing work, never for authorizing a new effect."""

    registration_version: int | None = Field(
        default=None, ge=1, le=2**53 - 1, exclude_if=lambda v: v is None
    )

    def check_registration(self, db: DB, pid: str):
        if self.registration_version is None:
            project(db, pid)
        else:
            # Endpoint.write requires a local administrator in this mode. The
            # registration itself must still be active, owned and unchanged.
            expect(project(db, pid, inspect=False), self.registration_version)


@dataclass(frozen=True)
class Boundary:
    store: Store
    origin: str
    private: bool = False
    push_key: str | None = None
    permitted: Callable[[], bool] | None = None

    def enabled(self) -> bool:
        return self.permitted is None or self.permitted()

    def __post_init__(self):
        try:
            parsed = urlsplit(self.origin)
            port = parsed.port
        except ValueError:
            raise Problem(422, "invalid_origin") from None
        require(
            not (
                parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password
            )
            and self.origin == parsed.scheme + "://" + parsed.netloc,
            "invalid_origin",
        )
        if self.private:
            require(
                parsed.scheme == "https"
                and parsed.hostname
                and len(parsed.hostname) <= 253
                and (port is None or 1024 <= port <= 65535)
                and parsed.netloc
                == (parsed.hostname if port is None else f"{parsed.hostname}:{port}")
                and re.fullmatch(
                    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", parsed.hostname
                ),
                "https_required",
            )
        else:
            require(
                parsed.scheme == "http"
                and parsed.hostname == "127.0.0.1"
                and port
                and not self.push_key,
                "loopback_required",
            )

    @property
    def cookie(self) -> str:
        return "__Host-airm" if self.private else "airm_loopback"


def create_device(db: DB, role: Literal["mobile", "admin"], name: str) -> tuple[str, str]:
    key, secret = uid(), secrets.token_urlsafe(32)
    db.execute(
        "INSERT INTO devices(device_id,name,role,secret_hash,created_at) VALUES(?,?,?,?,?)",
        (key, name, role, digest(secret.encode()), now()),
    )
    db.execute("UPDATE control SET devices_version=devices_version+1")
    event(db, "device", key, 1)
    return key, secret


def csrf(token: str) -> str:
    return digest(("airm/csrf/" + token).encode())


def revoke_session(db: DB, sid: str):
    db.execute(
        "UPDATE sessions SET revoked_at=?,token_hash=NULL,version=version+1 "
        "WHERE session_id=? AND revoked_at IS NULL",
        (now(), sid),
    )


def session_valid(row: Record) -> bool:
    stamp = now()
    return (
        row["revoked_at"] is None
        and row["device_revoked"] is None
        and row["boot"] == boot_id()
        and row["created_at"] <= row["last_active"] <= stamp
        and row["last_active"] + IDLE > stamp
        and row["expires_at"] > stamp
    )


def check_session(db: DB, key: str, by_id: bool = False) -> Record:
    field = "session_id" if by_id else "token_hash"
    row = one(
        db,
        "SELECT s.*,d.name,d.role,d.revoked_at AS device_revoked FROM sessions s JOIN devices d "
        f"USING(device_id) WHERE {field}=? AND d.owner='local'",
        key,
        code="sign_in",
        status=401,
    )
    require(session_valid(row), "sign_in", 401)
    return row


def login(boundary: Boundary, secret: str, previous: str, standalone: bool = False) -> JSONResponse:
    stamp = now()
    with boundary.store.tx(True) as db:
        limit = db.execute(
            "SELECT * FROM login_limits WHERE audience=?", (boundary.origin,)
        ).fetchone()
        if limit and stamp - limit["first_at"] < 60000:
            require(limit["failures"] < 8, "rate_limit", 429)
        else:
            db.execute(
                "INSERT OR REPLACE INTO login_limits VALUES(?,?,0)", (boundary.origin, stamp)
            )
        device = db.execute(
            "SELECT * FROM devices WHERE secret_hash=? AND revoked_at IS NULL",
            (digest(secret.encode()),),
        ).fetchone()
        permitted = device and (not boundary.private or device["role"] == "mobile")
        if not permitted:
            db.execute(
                "UPDATE login_limits SET failures=failures+1 WHERE audience=?", (boundary.origin,)
            )
        else:
            db.execute("DELETE FROM login_limits WHERE audience=?", (boundary.origin,))
            if previous:
                db.execute(
                    "UPDATE sessions SET token_hash=NULL,revoked_at=?,version=version+1 "
                    "WHERE token_hash=? AND audience=?",
                    (stamp, digest(previous.encode()), boundary.origin),
                )
            sid, token = uid(), secrets.token_urlsafe(32)
            db.execute(
                "INSERT INTO sessions(session_id,device_id,token_hash,audience,boot,"
                "created_at,last_active,expires_at,standalone) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    sid,
                    device["device_id"],
                    digest(token.encode()),
                    boundary.origin,
                    boot_id(),
                    stamp,
                    stamp,
                    stamp + LIFETIME,
                    standalone,
                ),
            )
            result = JSONResponse(
                {
                    "session_id": sid,
                    "role": device["role"],
                    "device_id": device["device_id"],
                    "csrf": csrf(token),
                    "expires_at": stamp + LIFETIME,
                    "version": 1,
                    "seq": seq(db),
                },
                201,
            )
            result.set_cookie(
                boundary.cookie,
                token,
                httponly=True,
                secure=boundary.private,
                samesite="strict",
                path="/",
                max_age=LIFETIME // 1000,
            )
            return result
    raise Problem(401, "invalid_login")


# A stored receipt contains only IDs. Replays read current state instead of an old success body.
RESOURCES = {
    "project": ("projects", "project_id"),
    "conversation": ("conversations", "conversation_id"),
    "task": ("tasks", "task_id"),
    "request": ("requests", "request_id"),
    "intent": ("intents", "intent_id"),
    "run": ("runs", "run_id"),
    "citation": ("citations", "citation_id"),
    "subscription": ("subscriptions", "subscription_id"),
}


def operation(
    store: Store, db: DB, key: str, actor: Record, expected: str | None = None
) -> Record | None:
    op = db.execute("SELECT * FROM operations WHERE op_id=?", (key,)).fetchone()
    if not op:
        return None
    require(op["device_id"] == actor["device_id"], "not_found", 404)
    if expected is not None:
        require(op["state"] != "closed", "operation_closed", 410)
        require(op["digest"] == expected, "key_reused", 409)
    result = dict(op["result"])
    if op["project_id"]:
        try:
            project(db, op["project_id"], history=True, inspect=not result.get("withdrawal"))
        except Problem as exc:
            if expected is not None or exc.status != 409:
                raise
            # A lost HTTP response must not lock every other project. Confirm
            # only that this device's key was recorded. Withhold project data.
            return {
                "op_id": key,
                "operation": op["state"],
                "kind": "restricted",
                "state": "blocked",
            }
    kind = result.get("kind")
    if kind in RESOURCES:
        table, column = RESOURCES[kind]
        result.update(
            one(db, f"SELECT version,state FROM {table} WHERE {column}=?", result[column])
        )
    if kind in ("gpu_plan", "gpu_control"):
        from . import gpu_plans

        result.update(
            gpu_plans.setting(db)
            if kind == "gpu_control"
            else gpu_plans.receipt(db, gpu_plans.get(db, result["gpu_plan_id"]))
        )
    if kind == "gpu_advice":
        from . import gpu_consult

        result = gpu_consult.replay(db, result.get("conversation_id", ""), actor, key)
    if kind == "gpu_profile":
        result.update(
            one(
                db,
                "SELECT version,CASE WHEN retired_at IS NULL THEN 'active' ELSE 'retired' END AS state FROM gpu_profiles WHERE profile_id=?",
                result["profile_id"],
            )
        )
    if kind == "request":
        result.update(
            one(
                db,
                "SELECT delivery,effect,closed_at,item_state FROM requests WHERE request_id=?",
                result["request_id"],
            )
        )
    if kind == "edition":
        from .editions import current, edition

        e = current(store.root, edition(db, result["edition_id"]))
        result.update(state=e["state"], version=e["version"])
        result.pop("reason", None)
    if (
        kind == "citation"
        and one(db, "SELECT detached_at FROM citations WHERE citation_id=?", result["citation_id"])[
            "detached_at"
        ]
    ):
        result["state"] = "detached"
    if kind == "application":
        result.update(
            one(
                db,
                "SELECT version FROM applications WHERE application_id=?",
                result["application_id"],
            )
        )
        if result["version"] > 1:
            result["state"] = "linked"
    if kind == "paper":
        result.update(one(db, "SELECT version FROM papers WHERE paper_id=?", result["paper_id"]))
    if kind == "batch":
        from .jobs import batch_status

        if "gpu_advice" in result:
            from . import gpu_consult

            try:
                gpu_consult.check_batch(db, key, op["project_id"], result)
            except Problem, TypeError, KeyError, ValueError, AttributeError:
                result.pop("gpu_advice", None)

        result["runs"] = db.execute(
            "SELECT run_id,state,version FROM runs WHERE batch_id=? ORDER BY position",
            (result["batch_id"],),
        ).fetchall()
        result.update(batch_status(result["runs"]))
    return {**result, "op_id": key, "operation": op["state"]}


class Endpoint:
    def __init__(self, request: Request):
        self.request = request
        self.boundary: Boundary = request.app.state.boundary
        self.store = self.boundary.store
        self.token = request.cookies.get(self.boundary.cookie, "")

    def auth(self, db: DB, admin: bool = False) -> Record:
        user = check_session(db, digest(self.token.encode()))
        require(user["audience"] == self.boundary.origin, "sign_in", 401)
        if self.request.headers.get("x-airm-display") == "standalone":
            require(user["standalone"], "standalone_login", 401)
        require(
            not admin or user["role"] == "admin" and not self.boundary.private, "admin_only", 403
        )
        if self.request.method == "POST":
            supplied = self.request.headers.get("x-csrf-token", "")
            require(
                secrets.compare_digest(supplied.encode(), csrf(self.token).encode()), "csrf", 403
            )
        return user

    def read(self, fn: Handler, admin: bool = False) -> Record:
        with self.store.tx() as db:
            actor = self.auth(db, admin)
            result = fn(db, actor)
            return {
                **result,
                "as_of_seq": seq(db),
                "generation": control(db)["generation"],
                "server_time": now(),
            }

    def write(
        self,
        body: Write,
        fn: Handler,
        *,
        admin: bool = False,
        status: int = 200,
        prepare: Callable[[DB, Record], Callable[[], None]] | None = None,
    ) -> JSONResponse:
        key = body.op_id
        withdrawal = isinstance(body, Withdrawal) and body.registration_version is not None
        admin = admin or withdrawal
        signature = fingerprint([self.request.url.path, body.model_dump(exclude={"op_id"})])
        failed: Problem | OSError | None = None
        if prepare:
            with self.store.tx() as db:
                actor = self.auth(db, admin)
                if prior := operation(self.store, db, key, actor, signature):
                    return JSONResponse({**prior, "seq": seq(db)})
                outside = prepare(db, actor)
            try:
                outside()  # hashing and slow reads must not own a SQLite write lock
            except (Problem, OSError) as exc:
                # A duplicate may already have committed and changed the copy. Check
                # the session and receipt again, without retrying or acquiring a writer.
                failed = exc
        with self.store.tx(write=failed is None) as db:
            actor = self.auth(db, admin)
            if prior := operation(self.store, db, key, actor, signature):
                return JSONResponse({**prior, "seq": seq(db)})
            if failed is not None:
                raise failed
            result = fn(db, actor)
            if withdrawal:
                result["withdrawal"] = True
            stamp = now()
            db.execute(
                "UPDATE sessions SET last_active=? WHERE session_id=? AND revoked_at IS NULL",
                (stamp, actor["session_id"]),
            )
            db.execute(
                "INSERT INTO operations(op_id,device_id,project_id,digest,result_json,state,"
                "created_at) VALUES(?,?,?,?,?,'recorded',?)",
                (
                    key,
                    actor["device_id"],
                    result.get("project_id"),
                    signature,
                    encode(result),
                    stamp,
                ),
            )
            return JSONResponse(
                {**result, "op_id": key, "seq": seq(db), "operation": "recorded"}, status
            )


Api = Annotated[Endpoint, Depends(Endpoint)]
