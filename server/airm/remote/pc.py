"""Loopback-only management. No QR or pairing digits in a receipt or snapshot."""

import http.client
import secrets

from fastapi import APIRouter

from ..access import Api, Id, Write
from ..common import Problem, Record, digest, encode, now, require, uid
from ..db import DB, all_rows, control, expect, one
from .config import Trial, configured
from .registry import (
    INSTALL_MS,
    PAIR_MS,
    Confirm,
    Policy,
    bump,
    choices,
    current,
    discard_pair,
    install_grants,
    pairing,
    set_policy,
    trial_scope,
)

router = APIRouter(prefix="/remote")


def overview(db: DB) -> Record:
    svc = db.execute("SELECT * FROM remote_control").fetchone()
    active = db.execute(
        "SELECT device_id,expires_at,last_login FROM remote_installations"
    ).fetchone()
    pair = db.execute("SELECT pair_id FROM remote_pairs WHERE expires_at>?", (now(),)).fetchone()
    state = "missing"
    if svc:
        state = svc["state"]
        if state in ("online", "joined", "starting"):
            try:
                current(db)
            except Problem:
                state = "offline"
    return {
        "state": state,
        "pair_id": pair["pair_id"] if pair and state in ("online", "joined") else None,
        "installation": active,
        "send_push": bool(svc and svc["send_push"] and state in ("online", "joined")),
        "grants": all_rows(db, "SELECT project_id,notes,codex,experiments,logs FROM remote_grants"),
    }


def session_trial(api: Api, row: Record) -> Trial | None:
    cfg = configured(api.store, local=row["origin"].startswith("https://localhost:"))
    require(
        row["pin"] == cfg.options.pin
        and row["release"] == cfg.app.release
        and row["origin"] == cfg.app.origin,
        "release_changed",
        409,
    )
    return cfg.options.trial


@router.get("/status")
def status(api: Api):
    def read(db: DB, actor: Record):
        data = overview(db)
        trial = None
        if data["state"] in ("online", "joined"):
            try:
                trial = session_trial(api, current(db))
            except OSError, Problem, ValueError:
                data.update(state="blocked", pair_id=None, send_push=False)
        return {
            **data,
            "trial": trial.model_dump() if trial else None,
            "version": control(db)["devices_version"],
        }

    return api.read(read, admin=True)


@router.post("/pairs")
def invite(body: Policy, api: Api):
    release: list[str] = []

    def prepare(db: DB, actor: Record):
        row = current(db)
        expect(control(db), body.version, "devices_version")

        def check():
            try:
                cfg = configured(api.store, local=row["origin"].startswith("https://localhost:"))
                require(
                    cfg.app.origin == row["origin"]
                    and cfg.app.release == row["release"]
                    and cfg.options.pin == row["pin"],
                    "release_changed",
                    409,
                )
                cfg.check_release()
                release.append(row["instance"])
            except OSError, ValueError, http.client.HTTPException:
                raise Problem(503, "remote_unavailable") from None

        return check

    def commit(db: DB, actor: Record):
        expect(control(db), body.version, "devices_version")
        ctl = current(db, release[0])
        require(
            not db.execute("SELECT 1 FROM remote_installations").fetchone(), "already_paired", 409
        )
        grants = choices(db, body)
        trial_scope(session_trial(api, ctl), grants)
        discard_pair(db)
        key, alias, stamp = uid(), uid(), now()
        db.execute(
            "INSERT INTO remote_pairs(pair_id,singleton,issuer,instance,boot,alias,alias_hash,"
            "created_at,expires_at,state,grants_json) VALUES(?,1,?,?,?,?,?,?,?,'open',?)",
            (
                key,
                actor["device_id"],
                ctl["instance"],
                ctl["boot"],
                alias,
                digest(alias.encode()),
                stamp,
                stamp + PAIR_MS,
                encode(grants),
            ),
        )
        return {"pair_id": key, "version": bump(db, key), "state": "open"}

    return api.write(body, commit, admin=True, status=201, prepare=prepare)


@router.get("/pairs/{key}")
def inspect(key: Id, api: Api):
    def read(db: DB, actor: Record):
        ctl = current(db)
        row = pairing(db, ctl["instance"], key=key)
        ready = secrets.compare_digest(ctl["route_hash"], row["alias_hash"])
        return {
            "pair_id": key,
            "state": row["state"],
            "version": control(db)["devices_version"],
            "qr": ctl["origin"] + "/#pair/2/" + row["alias"] + "/" + ctl["pin"]
            if ready and row["state"] == "open"
            else None,
            "digits": row["digits"],
            "candidate": row["candidate"],
            "expires_at": row["expires_at"],
            "grants": [
                {k: r[k] for k in ("project_id", "notes", "codex", "experiments", "logs")}
                for r in row["grants"]
            ],
        }

    return api.read(read, admin=True)


@router.post("/pairs/{key}/confirm")
def confirm(key: Id, body: Confirm, api: Api):
    def commit(db: DB, actor: Record):
        expect(control(db), body.version, "devices_version")
        ctl = current(db)
        row = pairing(db, ctl["instance"], key=key)
        trial_scope(session_trial(api, ctl), row["grants"])
        device = body.candidate
        require(
            row["state"] == "pending_pc"
            and row["ready_at"]
            and row["candidate"] == device
            and row["alias_hash"] == ctl["route_hash"],
            "pair_not_ready",
            409,
        )
        stamp = now()
        db.execute(
            "INSERT INTO devices(device_id,name,role,created_at) VALUES(?,'iPhone','mobile',?)",
            (device, stamp),
        )
        cred = row["passkey"]
        db.execute(
            "INSERT INTO remote_installations(device_id,singleton,install_json,credential_id,"
            "public_key,sign_count,user_handle,origin,pin,policy,alias,created_at,expires_at)"
            " VALUES(?,1,?,?,?,?,?,?,?,?,?,?,?)",
            (
                device,
                encode(row["install"]),
                cred["id"],
                bytes.fromhex(cred["key"]),
                cred["counter"],
                row["user_handle"],
                ctl["origin"],
                ctl["pin"],
                uid(),
                row["next_alias"],
                stamp,
                stamp + INSTALL_MS,
            ),
        )
        install_grants(db, device, row["grants"])
        require(row["expires_at"] > now(), "pair_expired", 410)
        discard_pair(db)
        return {"device_id": device, "version": bump(db, device), "state": "active"}

    return api.write(body, commit, admin=True)


@router.post("/pairs/{key}/cancel")
def cancel(key: Id, body: Write, api: Api):
    def commit(db: DB, actor: Record):
        expect(control(db), body.version, "devices_version")
        one(db, "SELECT pair_id FROM remote_pairs WHERE pair_id=?", key)
        discard_pair(db)
        return {"pair_id": key, "version": control(db)["devices_version"], "state": "cancelled"}

    return api.write(body, commit, admin=True)


@router.post("/devices/{key}/grants")
def policy(key: Id, body: Policy, api: Api):
    def commit(db: DB, actor: Record):
        row = one(db, "SELECT * FROM remote_control WHERE enabled=1")
        # Allow reducing rights while disconnected; a trial cannot be widened offline.
        trial_scope(session_trial(api, row), [item.model_dump() for item in body.projects])
        return set_policy(db, key, body)

    return api.write(body, commit, admin=True)
