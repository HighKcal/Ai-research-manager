"""Delivery is an optional, independently revocable hint. Notice references authorize nothing."""

import time
from http.client import HTTPException

from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter
from http_ece import ECEException
from py_vapid import VapidException
from pydantic import Field
from pywebpush import WebPushException

from .access import Api, Boundary, Business, Write
from .catalog import Input, project
from .common import Problem, Record, decode, digest, encode, now, require, uid
from .db import DB, Store, all_rows, event, expect, one
from .push import Prepare, validate
from .remote.scope import recipient
from .secrets import local_file

router = APIRouter()


class Keys(Input):
    auth: str = Field(max_length=40)
    p256dh: str = Field(max_length=100)


class Subscribe(Write):
    endpoint: str = Field(max_length=3400)
    keys: Keys
    consent: bool
    application_key: str = Field(max_length=100)


def vault(store: Store) -> Fernet:
    try:
        return Fernet(local_file(store, "subscriptions.key", 256))
    except OSError, ValueError, Problem:
        raise Problem(503, "push_disabled") from None


def status(db: DB, a: Record, boundary: Boundary) -> Record:
    row = db.execute(
        "SELECT subscription_id,state,version,created_at,origin FROM subscriptions WHERE device_id=? AND state='active'",
        (a["device_id"],),
    ).fetchone()
    if row:
        row["other_origin"] = row.pop("origin") != boundary.origin
    version = one(
        db, "SELECT subscriptions_version FROM devices WHERE device_id=?", a["device_id"]
    )["subscriptions_version"]
    last = db.execute(
        "SELECT state,created_at,attempted_at,finished_at FROM notices WHERE device_id=? ORDER BY rowid DESC LIMIT 1",
        (a["device_id"],),
    ).fetchone()
    latest = db.execute(
        "SELECT reason FROM subscriptions WHERE device_id=? ORDER BY rowid DESC LIMIT 1",
        (a["device_id"],),
    ).fetchone()
    return {
        "subscription": row,
        "subscriptions_version": version,
        "last_notice": last,
        "subscription_gone": bool(latest and latest["reason"] == "gone"),
    }


def changed(db: DB, device: str):
    db.execute(
        "UPDATE devices SET subscriptions_version=subscriptions_version+1 WHERE device_id=?",
        (device,),
    )
    version = one(db, "SELECT subscriptions_version FROM devices WHERE device_id=?", device)[
        "subscriptions_version"
    ]
    event(db, "device", device, version)


def disable(db: DB, device: str, reason: str, key: str | None = None):
    stamp = now()
    updated = db.execute(
        "UPDATE subscriptions SET secret=NULL,endpoint_hash=NULL,version=version+1,state='revoked',revoked_at=?,reason=? "
        "WHERE device_id=? AND state='active' AND (? IS NULL OR subscription_id=?)",
        (stamp, reason, device, key, key),
    )
    if updated.rowcount:
        db.execute(
            "UPDATE notices SET state='discarded',finished_at=? WHERE device_id=? AND state='reserved' AND (? IS NULL OR subscription_id=?)",
            (stamp, device, key, key),
        )
        changed(db, device)


@router.post("/subscriptions")
def subscribe(body: Subscribe, api: Business):
    def commit(db: DB, a: Record):
        policy = api.boundary
        require(
            policy.mobile
            and (policy.mode == "vpn" or recipient(db, a["device_id"], policy.origin))
            and policy.push_key
            and policy.push_key == body.application_key
            and a["role"] == "mobile"
            and a["standalone"]
            and api.standalone
            and policy.enabled()
            and body.consent,
            "push_disabled",
            403,
        )
        expect(
            one(db, "SELECT subscriptions_version FROM devices WHERE device_id=?", a["device_id"]),
            body.version,
            "subscriptions_version",
        )
        data = body.model_dump(include={"endpoint", "keys"})
        validate(data)
        hashed = digest(body.endpoint.encode())
        require(
            not db.execute(
                "SELECT 1 FROM subscriptions WHERE state='active' AND (endpoint_hash=? OR device_id=?)",
                (hashed, a["device_id"]),
            ).fetchone(),
            "subscription_exists",
            409,
        )
        encrypted = vault(api.store).encrypt(encode(data).encode())
        key = uid()
        db.execute(
            "INSERT INTO subscriptions(subscription_id,device_id,origin,key_hash,endpoint_hash,secret,created_at) VALUES(?,?,?,?,?,?,?)",
            (
                key,
                a["device_id"],
                policy.origin,
                digest(body.application_key.encode()),
                hashed,
                encrypted,
                now(),
            ),
        )
        changed(db, a["device_id"])
        return {"kind": "subscription", "subscription_id": key, "version": 1, "state": "active"}

    return api.write(body, commit, status=201)


@router.post("/subscriptions/{key}/revoke")
def revoke(key: str, body: Write, api: Business):
    def commit(db: DB, a: Record):
        row = one(
            db,
            "SELECT * FROM subscriptions WHERE device_id=? AND subscription_id=?",
            a["device_id"],
            key,
        )
        require(
            api.boundary.mode != "relay" or api.boundary.origin == row["origin"], "not_found", 404
        )
        expect(row, body.version)
        require(row["state"] == "active", "revoked", 410)
        disable(db, a["device_id"], "user", key)
        return {
            "kind": "subscription",
            "subscription_id": key,
            "version": body.version + 1,
            "state": "revoked",
        }

    return api.write(body, commit)


def reserve(db: DB, request_id: str):
    for sub in all_rows(
        db,
        "SELECT s.subscription_id,s.device_id,s.origin,i.device_id AS remote FROM subscriptions s "
        "JOIN devices d USING(device_id) LEFT JOIN remote_installations i USING(device_id) "
        "WHERE s.state='active' AND d.revoked_at IS NULL",
    ):
        if sub["remote"] and not recipient(db, sub["device_id"], sub["origin"], request_id):
            continue
        db.execute(
            "INSERT INTO notices(notice_id,request_id,device_id,subscription_id,created_at) VALUES(?,?,?,?,?)",
            (uid(), request_id, sub["device_id"], sub["subscription_id"], now()),
        )


@router.get("/notices/{key}")
def notice(key: str, api: Api):
    def read_only(db: DB, a: Record):
        r = one(
            db,
            "SELECT r.request_id,r.state,r.version,r.project_id,s.state sub_state,n.state delivery "
            "FROM notices n JOIN requests r USING(request_id) JOIN subscriptions s USING(subscription_id,device_id) "
            "WHERE n.notice_id=? AND n.device_id=?",
            key,
            a["device_id"],
        )
        require(
            r.pop("sub_state") == "active"
            and r.pop("delivery") in ("attempted", "accepted", "failed"),
            "notice_expired",
            410,
        )
        r["archived"] = project(db, r["project_id"], history=True)["state"] == "archived"
        return r

    return api.read(read_only)


def candidate(db: DB, key: str | None = None, *, relay: bool = False) -> Record | None:
    return db.execute(
        "SELECT n.notice_id,n.request_id,n.device_id,n.subscription_id,s.secret,s.key_hash,s.origin,"
        "EXISTS(SELECT 1 FROM remote_installations i WHERE i.device_id=n.device_id) AS remote,"
        "s.state AS subscription,d.revoked_at,r.project_id,r.state,r.expires_at,r.created_at,r.deadline_ns,"
        "r.closed_at,c.state AS conversation,t.state AS task,c.child_boot "
        "FROM notices n JOIN subscriptions s USING(device_id,subscription_id) JOIN devices d USING(device_id) "
        "JOIN requests r USING(request_id) JOIN tasks t USING(task_id,project_id) JOIN conversations c USING(conversation_id,project_id) "
        "WHERE n.state='reserved' AND (? IS NULL OR n.notice_id=?) "
        "AND EXISTS(SELECT 1 FROM remote_installations m WHERE m.device_id=n.device_id)=? "
        "ORDER BY n.rowid LIMIT 1",
        (key, key, relay),
    ).fetchone()


def lifetime(db: DB, b: Boundary, row: Record) -> int:
    from .common import boot_id

    stamp = now()
    if (
        not b.mobile
        or (b.mode == "relay") != bool(row["remote"])
        or (b.mode == "relay" and not recipient(db, row["device_id"], b.origin, row["request_id"]))
        or not b.push_key
        or not b.enabled()
        or b.origin != row["origin"]
        or digest(b.push_key.encode()) != row["key_hash"]
        or row["subscription"] != "active"
        or row["revoked_at"]
        or row["state"] != "pending"
        or row["closed_at"]
        or row["conversation"] != "active"
        or row["task"] != "running"
        or row["child_boot"] != boot_id()
        or row["created_at"] > stamp
    ):
        return 0
    try:
        project(db, row["project_id"])
    except Problem:
        return 0
    return max(
        0,
        min(
            (row["expires_at"] - stamp) // 1000,
            (row["deadline_ns"] - time.monotonic_ns()) // 1_000_000_000,
        ),
    )


def dispatch(boundary: Boundary, prepare: Prepare) -> bool:
    """Prepare first, then make an irrevocable single claim. Crashed claims are never replayed."""
    store = boundary.store
    with store.tx() as db:
        row = candidate(db, relay=boundary.mode == "relay")
        if row is None:
            return False
        key = row["notice_id"]
        allowed = lifetime(db, boundary, row) > 0
    send = None
    if allowed:
        try:
            data = decode(vault(store).decrypt(row["secret"]))
            send = prepare(data, key)
        except (
            Problem,
            KeyError,
            ValueError,
            OSError,
            HTTPException,
            WebPushException,
            VapidException,
            ECEException,
            InvalidToken,
        ):
            # Transport exceptions can contain endpoints and keys. Do not serialize them.
            send = None
    with store.tx(True) as db:
        current = candidate(db, key, relay=boundary.mode == "relay")
        if not current:
            return True
        ttl = lifetime(db, boundary, current)
        if not ttl or not allowed or send is None:
            db.execute(
                "UPDATE notices SET state=?,finished_at=? WHERE notice_id=?",
                ("failed" if ttl and allowed else "discarded", now(), key),
            )
            return True
        db.execute(
            "UPDATE notices SET state='attempted',attempted_at=? WHERE notice_id=?", (now(), key)
        )
    try:
        code = send(ttl)
    except (
        Problem,
        KeyError,
        ValueError,
        OSError,
        HTTPException,
        WebPushException,
        VapidException,
        ECEException,
        InvalidToken,
    ):
        code = 0
    with store.tx(True) as db:
        db.execute(
            "UPDATE notices SET state=?,finished_at=? WHERE notice_id=?",
            ("accepted" if 200 <= code < 300 else "failed", now(), key),
        )
        if code == 410:
            disable(db, row["device_id"], "gone", row["subscription_id"])
    return True
