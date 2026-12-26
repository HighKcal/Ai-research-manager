"""PC-owned binding of one installation. The relay never supplies a role or grant."""

from pydantic import Field

from .. import conversations, jobs, notices
from ..access import Id, Write, revoke_session
from ..catalog import Input, project
from ..common import Record, boot_id, digest, now, require, uid
from ..db import DB, all_rows, control, event, expect, one
from .config import Config, Trial

PAIR_MS = 180_000
INSTALL_MS = 90 * 86400_000
FEATURES = ("notes", "codex", "experiments", "logs")


class Selection(Input):
    project_id: Id
    version: int = Field(ge=1)
    notes: bool = False
    codex: bool = False
    experiments: bool = False
    logs: bool = False


class Policy(Write):
    projects: list[Selection] = Field(min_length=1, max_length=32)


class Confirm(Write):
    candidate: Id


def trial_scope(trial: Trial | None, rows: list[Record]):
    if trial:
        trial.check()
        require(
            len(rows) == 1
            and rows[0]["project_id"] == trial.project_id
            and not any(rows[0][flag] for flag in FEATURES),
            "trial_read_only",
            403,
        )


def choices(db: DB, body: Policy) -> list[Record]:
    items = []
    require(len({r.project_id for r in body.projects}) == len(body.projects), "duplicate_project")
    for item in body.projects:
        row = project(db, item.project_id)
        expect(row, item.version)
        root = one(db, "SELECT version FROM roots WHERE root_id=?", row["root_id"])
        items.append(
            {
                **item.model_dump(exclude={"version"}),
                "scope_hash": row["scope_hash"],
                "root_id": row["root_id"],
                "root_version": root["version"],
            }
        )
    return items


def install_grants(db: DB, device: str, items: list[Record]):
    for item in items:
        p = project(db, item["project_id"])
        root = one(db, "SELECT version FROM roots WHERE root_id=?", p["root_id"])
        require(
            p["scope_hash"] == item["scope_hash"]
            and p["root_id"] == item["root_id"]
            and root["version"] == item["root_version"],
            "registration_changed",
            409,
        )
        db.execute(
            "INSERT INTO remote_grants(device_id,project_id,root_id,scope_hash,root_version,"
            "notes,codex,experiments,logs) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                device,
                p["project_id"],
                p["root_id"],
                p["scope_hash"],
                root["version"],
                *(item[k] for k in FEATURES),
            ),
        )


def current(db: DB, instance: str | None = None, *, online=True) -> Record:
    row = one(
        db, "SELECT * FROM remote_control WHERE enabled=1", code="remote_disabled", status=403
    )
    require(
        row["boot"] == boot_id() and (not instance or row["instance"] == instance),
        "remote_restarted",
        403,
    )
    require(row["heartbeat"] <= now(), "clock_changed", 409)
    if online:
        require(
            row["state"] in ("online", "joined") and now() - row["heartbeat"] < 10_000,
            "remote_unavailable",
            503,
        )
    return row


def pairing(db: DB, instance: str, *, key: str | None = None, alias: str | None = None):
    row = one(
        db,
        "SELECT * FROM remote_pairs WHERE instance=? AND boot=? AND expires_at>?",
        instance,
        boot_id(),
        now(),
        code="pair_expired",
        status=410,
    )
    require(
        (key is None or key == row["pair_id"])
        and (
            alias is None or (alias == row["alias"] and digest(alias.encode()) == row["alias_hash"])
        ),
        "pair_expired",
        410,
    )
    return row


def installed(db: DB, ctl: Record, *, alias: str | None = None) -> Record:
    row = one(
        db,
        "SELECT i.* FROM remote_installations i JOIN devices d USING(device_id) "
        "WHERE d.role='mobile' AND d.owner='local' AND d.secret_hash IS NULL AND d.revoked_at IS NULL "
        "AND i.origin=? AND i.pin=? AND i.expires_at>?",
        ctl["origin"],
        ctl["pin"],
        now(),
        code="installation_required",
        status=403,
    )
    require(alias is None or row["alias"] == alias, "installation_required", 403)
    return row


def bump(db: DB, key: str):
    db.execute("UPDATE control SET devices_version=devices_version+1")
    version = control(db)["devices_version"]
    event(db, "device", key, version)
    return version


def discard_pair(db: DB):
    if row := db.execute("SELECT pair_id FROM remote_pairs").fetchone():
        db.execute("DELETE FROM remote_challenges WHERE subject=?", (row["pair_id"],))
        db.execute("DELETE FROM remote_pairs")
        bump(db, row["pair_id"])


def logout(db: DB, device: str):
    for entry in all_rows(db, "SELECT session_id FROM remote_sessions WHERE device_id=?", device):
        revoke_session(db, entry["session_id"])
    db.execute("DELETE FROM remote_sessions WHERE device_id=?", (device,))
    db.execute("DELETE FROM remote_challenges WHERE subject=?", (device,))


def forget(db: DB, device: str):
    logout(db, device)
    db.execute("DELETE FROM remote_installations WHERE device_id=?", (device,))


def set_policy(db: DB, key: str, body: Policy):
    expect(control(db), body.version, "devices_version")
    old = one(
        db, "SELECT * FROM remote_installations WHERE device_id=? AND expires_at>?", key, now()
    )
    items = choices(db, body)
    before = all_rows(db, "SELECT * FROM remote_grants WHERE device_id=?", key)
    revised = {r["project_id"]: r for r in items}
    logout(db, key)
    for r in before:
        fresh = revised.get(r["project_id"])
        if (
            not fresh
            or fresh["scope_hash"] != r["scope_hash"]
            or fresh["root_version"] != r["root_version"]
        ):
            notices.disable(db, key, "scope_changed")
            fresh = {}
        if r["codex"] and not fresh.get("codex"):
            conversations.revoke_unattempted(db, key, project_id=r["project_id"])
        if r["experiments"] and not fresh.get("experiments"):
            jobs.revoke(db, key, project_id=r["project_id"])
    db.execute("DELETE FROM remote_grants WHERE device_id=?", (key,))
    install_grants(db, key, items)
    db.execute(
        "UPDATE remote_installations SET policy=? WHERE device_id=? AND policy=?",
        (uid(), key, old["policy"]),
    )
    db.execute("UPDATE devices SET version=version+1 WHERE device_id=?", (key,))
    return {"device_id": key, "state": "updated", "version": bump(db, key)}


def start(db: DB, cfg: Config, instance: str, send_push: bool = False):
    stamp = now()
    if cfg.options.binding:
        require(
            cfg.options.binding.database == control(db)["generation"], "different_database", 403
        )
    old = db.execute("SELECT * FROM remote_control").fetchone()
    if old:
        require(old["enabled"], "remote_disabled", 403)
        require(old["heartbeat"] <= stamp, "clock_changed", 409)
    if cfg.options.trial:
        cfg.options.trial.check()
        require(not send_push, "push_disabled", 403)
    for entry in all_rows(db, "SELECT device_id,origin,pin FROM remote_installations"):
        trial_scope(
            cfg.options.trial,
            all_rows(db, "SELECT * FROM remote_grants WHERE device_id=?", entry["device_id"]),
        )
        require(
            entry["origin"] == cfg.app.origin and entry["pin"] == cfg.options.pin,
            "remote_key_changed",
            403,
        )
        logout(db, entry["device_id"])
    discard_pair(db)
    db.execute("DELETE FROM remote_challenges")
    db.execute(
        "INSERT OR REPLACE INTO remote_control(singleton,enabled,instance,boot,origin,pin,"
        "release,state,heartbeat,send_push) VALUES(1,1,?,?,?,?,?,'starting',?,?)",
        (instance, boot_id(), cfg.app.origin, cfg.options.pin, cfg.app.release, stamp, send_push),
    )
