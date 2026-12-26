"""An operator trial always uses a brand new database and synthetic project outside AIRM_HOME."""

import secrets
from pathlib import Path

from ..access import create_device
from ..catalog import Specification, install_project, project, register_root
from ..common import digest, fingerprint, now, require
from ..db import Store, all_rows, control, event, one, private_directory
from ..files import materialize
from .config import Trial, configured


def folder(operator: Path, start: int) -> Path:
    return operator.parent / "airm-test-pcs" / str(start)


def prepare(operator: Path, *, until: int | None = None) -> tuple[Store, Trial]:
    stamp = now()
    # Reserve fifteen minutes for withdrawal. A failed staging attempt never buys more time.
    cutoff = stamp + 45 * 60_000
    if until is not None:
        cutoff = min(until, cutoff)
    require(stamp < cutoff, "trial_expired", 410)
    root = folder(operator, stamp)
    require(not root.exists(), "trial_exists", 409)
    private_directory(root, True)
    store = Store(root / "pc")
    example = root / "fixture"
    materialize(example, {"line.txt": b"AIRM remote trial\n"})
    store.initialize()
    with store.lock("maintenance", shared=True):
        key = register_root(
            store,
            Specification(
                name="AIRM 연결 시험", root=str(example), simulation=True, files=["line.txt"]
            ),
        )
        with store.tx(True) as db:
            row = one(db, "SELECT * FROM roots WHERE root_id=?", key)
            project_id = install_project(db, key, fingerprint(row))["project_id"]
    return store, Trial(project_id=project_id, start=stamp, until=cutoff)


def existing(operator: Path, trial: Trial) -> Store:
    root = folder(operator, trial.start)
    private_directory(root)
    store = Store(root / "pc")
    with store.tx() as db:
        item = project(db, trial.project_id, inspect=False, history=True)
        require(
            item["spec"]["root"] == str(root / "fixture")
            and item["spec"]["simulation"]
            and item["spec"]["files"] == ["line.txt"],
            "different_database",
            403,
        )
    return store


def console(operator: Path, trial: Trial) -> str:
    """Only the explicitly resumed synthetic desktop may rotate its local login."""
    store = existing(operator, trial)
    with store.lock("maintenance", shared=True), store.tx(True) as db:
        opts = configured(store).options
        require(
            opts.trial == trial
            and opts.binding
            and opts.binding.database == control(db)["generation"],
            "different_database",
            403,
        )
        one(
            db,
            "SELECT 1 FROM remote_control WHERE enabled=1 AND release=?",
            opts.app.release,
            code="remote_disabled",
            status=403,
        )
        records = all_rows(db, "SELECT * FROM devices WHERE role='admin'")
        if not records:
            return create_device(db, "admin", "PC")[1]
        row = records[0]
        require(
            len(records) == 1
            and row["name"] == "PC"
            and row["secret_hash"]
            and row["revoked_at"] is None,
            "trial_closed",
            403,
        )
        identifier = row["device_id"]
        password = secrets.token_urlsafe(32)
        db.execute(
            "UPDATE sessions SET token_hash=NULL,revoked_at=?,version=version+1 "
            "WHERE device_id=? AND revoked_at IS NULL",
            (now(), identifier),
        )
        db.execute(
            "UPDATE devices SET secret_hash=?,version=version+1 WHERE device_id=?",
            (digest(password.encode()), identifier),
        )
        db.execute("UPDATE control SET devices_version=devices_version+1")
        event(db, "device", identifier, row["version"] + 1)
        return password


def close(operator: Path, trial: Trial):
    # Keep the audit data. Invalidate even a short-lived local trial administrator login.
    store = existing(operator, trial)
    with store.lock("maintenance", shared=True), store.tx(True) as db:
        stamp = now()
        db.execute(
            "UPDATE sessions SET token_hash=NULL,revoked_at=?,version=version+1 WHERE revoked_at IS NULL",
            (stamp,),
        )
        db.execute(
            "UPDATE devices SET secret_hash=NULL,revoked_at=?,version=version+1 WHERE revoked_at IS NULL",
            (stamp,),
        )
