"""Offline SQLite backups, reference validation, and irreversible read-only restore copies."""

import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from . import units
from .common import (
    PLATFORM,
    Problem,
    Record,
    decode,
    digest,
    encode,
    fingerprint,
    now,
    require,
    uid,
)
from .db import (
    DB,
    MIGRATIONS,
    Store,
    all_rows,
    apply,
    available,
    control,
    event,
    machine,
    one,
    overlaps,
    private_directory,
    row_factory,
    version,
)
from .files import (
    MAX_INPUT,
    atomic,
    beneath,
    copy_file,
    read,
    relative,
    root_handle,
    scan,
    sync_dir,
)

ARCHIVE_ID = 0x4149524D
# Delete dependent rows first. Operations keep their access category but no live binding.
REMOTE_CREDENTIALS = (
    "remote_confirmations",
    "remote_challenges",
    "remote_pairs",
    "remote_sessions",
    "remote_grants",
    "remote_installations",
    "remote_control",
)


def integrity(db: DB):
    require(
        one(db, "PRAGMA integrity_check")["integrity_check"] == "ok"
        and not db.execute("PRAGMA foreign_key_check").fetchall(),
        "broken_archive",
        503,
    )


def quiet(db: DB):
    v = version(db)
    require(1 <= v <= len(MIGRATIONS) and control(db)["host"] == machine(), "wrong_database", 409)
    if v >= 2:
        require(
            not db.execute("SELECT 1 FROM conversations WHERE state!='closed'").fetchone(),
            "active_work",
            409,
        )
    if v >= 3:
        require(
            not one(db, "SELECT run_id FROM slot")["run_id"]
            and not db.execute(
                "SELECT 1 FROM runs WHERE state IN ('starting','running','unknown','finalizing')"
            ).fetchone(),
            "active_work",
            409,
        )
        if db.execute("SELECT 1 FROM runs WHERE unit IS NOT NULL").fetchone():
            require(not units.units(), "services_remaining", 409)
    integrity(db)


def run_evidence(root: Path, run: Record, files: dict[str, str | None], loc: str):
    """Use the same process evidence at export and verification as at recovery."""
    from .scheduler import read_evidence

    # There is no recovery or implicit backfill when reading a closed run.
    facts = read_evidence(root / loc, run)
    require(all(run[k] == v for k, v in facts.items()), "evidence_conflict", 409)
    if run["started_at"] is not None:
        require(
            all(loc + name in files for name in ("stdout", "stderr")),
            "archive_stream_missing",
            409,
        )
    plan = loc + "plan.json"
    if run["consumed_at"] is not None:
        require(plan in files and run["actual"], "archive_plan", 409)
    if plan in files:
        files[plan] = fingerprint(
            {"run_id": run["run_id"], "plan": run["plan"], "hash": run["plan_hash"]}
        )


def records(db: DB, root: Path) -> tuple[dict[str, str | None], list[str]]:
    files: dict[str, str | None] = {}
    missing: list[str] = []
    for rev in db.execute("SELECT * FROM revisions"):
        require(
            isinstance(rev["manifest"], dict)
            and fingerprint(rev["manifest"]) == rev["content_hash"],
            "archive_revision",
            409,
        )
        loc = "snapshots/" + rev["revision_id"] + "/"
        for name, sha in rev["manifest"]["files"].items():
            files[loc + relative(name)] = sha
    if version(db) >= 2:
        for c in all_rows(db, "SELECT * FROM conversations"):
            for name, sha in (c["sealed_files"] or {}).items():
                files["work/" + c["conversation_id"] + "/" + relative(name)] = sha
    if version(db) >= 3:
        # Queued and cancelled runs already have a fixed plan but no execution folder.
        # Compare only the saved records. Archiving never needs the live research tree.
        for run in db.execute(
            "SELECT r.*,v.content_hash,p.scope_hash FROM runs r "
            "JOIN revisions v USING(project_id,revision_id) JOIN projects p USING(project_id)"
        ):
            plan = run["plan"]
            require(
                isinstance(plan, dict)
                and fingerprint(plan) == run["plan_hash"]
                and all(
                    plan.get(k) == run[k]
                    for k in ("revision_id", "device", "content_hash", "scope_hash")
                ),
                "archive_plan",
                409,
            )
            if run["token"] is None:
                continue
            loc = "runs/" + relative(run["run_id"]) + "/"
            folder = root / loc
            if folder.exists():
                with root_handle(folder) as fd:
                    for name in scan(fd, max_files=None if run["plan"].get("research") else 2048):
                        files[loc + name] = None
            run_evidence(root, run, files, loc)
            if run["actual"]:
                files[loc + "actual.json"] = digest(encode(run["actual"]).encode())
                if run["plan"].get("gpu", {}).get("purpose") == "resume":
                    source = (run["actual"].get("resume") or {}).get("files", {})
                    require(
                        set(source) == {"manifest.json", "state.json"}, "archive_gpu_report", 409
                    )
                    for name, sha in source.items():
                        files[loc + "resume/" + name] = sha
            for row in all_rows(db, "SELECT * FROM artifacts WHERE run_id=?", run["run_id"]):
                files[loc + "out/" + relative(row["name"])] = row["sha256"]
    if db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='gpu_observations'"
    ).fetchone():
        from . import gpu_boundary

        for obs in db.execute(
            "SELECT run_id,trace_hash,json_extract(details_json,'$.report.control') AS decision_json FROM gpu_observations"
        ):
            loc = "runs/" + relative(obs["run_id"]) + "/"
            if obs["trace_hash"] is not None:
                files[loc + "resources.jsonl"] = obs["trace_hash"]
            decision = obs["decision"]
            if decision is not None:
                name = loc + gpu_boundary.PATH
                expected = decision.get("request_hash")
                require((name in files) == (expected is not None), "archive_gpu_report", 409)
                if expected is not None:
                    files[name] = expected
    if db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='gpu_choices' AND type='table'"
    ).fetchone():
        from .gpu_profiles import check_records

        check_records(db)
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='gpu_plans' AND type='table'").fetchone():
        from . import gpu_plans

        gpu_plans.check_records(db)
    if db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='gpu_advice' AND type='table'"
    ).fetchone():
        from . import gpu_consult

        gpu_consult.check_records(db)
    if version(db) >= 4:
        for e in all_rows(
            db, "SELECT edition_id,original,sha256 FROM editions WHERE original IS NOT NULL"
        ):
            key = "papers/" + relative(e["original"])
            try:
                same = copy_file(root, key) == e["sha256"]
            except Problem, OSError:
                same = False
            if same:
                files[key] = e["sha256"]
            else:
                missing.append(e["edition_id"])
    return files, missing


def sanitize(db: DB):
    db.execute("PRAGMA secure_delete=ON")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA synchronous=EXTRA")
    db.execute("BEGIN IMMEDIATE")
    stamp = now()
    db.execute(f"PRAGMA application_id={ARCHIVE_ID}")
    db.execute("UPDATE control SET paused=1,generation=?,host='archive'", (uid(),))
    db.execute("UPDATE devices SET secret_hash=NULL,revoked_at=coalesce(revoked_at,?)", (stamp,))
    db.execute("UPDATE sessions SET token_hash=NULL,revoked_at=coalesce(revoked_at,?)", (stamp,))
    if version(db) >= 16:
        for name in REMOTE_CREDENTIALS:
            db.execute("DELETE FROM " + name)
    if version(db) >= 2:
        db.execute("UPDATE intents SET state='suppressed',reason='archive' WHERE state='queued'")
        db.execute("UPDATE requests SET state='invalidated' WHERE state='pending'")
        db.execute(
            "UPDATE requests SET delivery='suppressed' WHERE delivery='none' AND decided_at IS NOT NULL"
        )
    if version(db) >= 5:
        db.execute(
            "UPDATE subscriptions SET secret=NULL,endpoint_hash=NULL,state='revoked',revoked_at=?,reason='archive' WHERE state='active'",
            (stamp,),
        )
        db.execute(
            "UPDATE notices SET state='discarded',finished_at=? WHERE state='reserved'", (stamp,)
        )
    if version(db) >= 9:
        db.execute("DELETE FROM training_permits")
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='gpu_plans' AND type='table'").fetchone():
        from .gpu_plans import stop_all

        stop_all(db, "archive")
        db.execute("UPDATE gpu_control SET enabled=0")
    if db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='gpu_advice' AND type='table'"
    ).fetchone():
        for r in db.execute(
            "UPDATE gpu_advice SET state=CASE state WHEN 'ready' THEN 'expired' ELSE 'unknown' END,"
            "version=version+1,ended_at=max(?,coalesce(attempted_at,requested_at,created_at)) "
            "WHERE state IN ('ready','requested') RETURNING conversation_id,version,project_id",
            (stamp,),
        ):
            event(db, "gpu_advice", r["conversation_id"], r["version"], r["project_id"])
    db.commit()
    db.execute("VACUUM")
    integrity(db)


def snapshot(db: DB, store: Store, destination: Path) -> Record:
    require(
        destination.is_absolute()
        and destination.resolve() == destination
        and not overlaps(store.root, destination)
        and not overlaps(PLATFORM, destination),
        "unsafe_archive",
    )
    for r in all_rows(db, "SELECT spec_json FROM roots"):
        spec = r["spec"]
        research = spec.get("research") or {}
        for path in (spec["root"], research.get("venv"), *research.get("inputs", {}).values()):
            require(not path or not overlaps(Path(path), destination), "unsafe_archive")
    require(not destination.exists() and not destination.is_symlink(), "destination_exists", 409)
    destination.mkdir(mode=0o700)
    private_directory(destination)
    atomic(destination / "READ_ONLY", b"Archive. Do not start services from this directory.\n")
    files, missing = records(db, store.root)
    hashes = {}
    for name, expected in files.items():
        sha = copy_file(store.root, name, destination)
        require(expected is None or sha == expected, "archive_content_changed", 409)
        hashes[name] = sha
    target = destination / store.path.name
    available(destination, 2 * store.path.stat().st_size)
    os.close(os.open(target, os.O_EXCL | os.O_WRONLY | os.O_CREAT, 0o600))
    with closing(sqlite3.connect(target)) as dest:
        dest.row_factory = row_factory
        db.backup(dest)
        sanitize(dest)
    hashes[target.name] = copy_file(destination, target.name)
    for folder, _, _ in os.walk(destination, topdown=False):
        sync_dir(Path(folder))
    meta = {
        "schema": version(db),
        "saved_at": now(),
        "files": hashes,
        "unavailable_editions": missing,
    }
    atomic(destination / "inventory.json", encode(meta).encode())
    sync_dir(destination.parent)
    return verify(destination)


@contextmanager
def readonly(root: Path):
    private_directory(root)
    with root_handle(root) as fd, beneath(fd, "airm.sqlite3") as file:
        read(fd, "READ_ONLY", 256)
        with closing(
            sqlite3.connect(f"file:/proc/self/fd/{file}?mode=ro&immutable=1", uri=True)
        ) as db:
            db.row_factory = row_factory
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            require(
                one(db, "PRAGMA application_id")["application_id"] == ARCHIVE_ID
                and control(db)["host"] == "archive"
                and control(db)["paused"],
                "archive_only",
                409,
            )
            yield db


def verify(root: Path) -> Record:
    private_directory(root)
    with root_handle(root) as fd:
        meta = decode(read(fd, "inventory.json", MAX_INPUT))
        files = scan(fd, max_files=1_000_000)
    require(
        set(files) == set(meta["files"]) | {"inventory.json", "READ_ONLY"}, "archive_inventory", 409
    )
    for key, sha in meta["files"].items():
        require(copy_file(root, key) == sha, "archive_content_changed", 409)
    with readonly(root) as db:
        integrity(db)
        v = version(db)
        require(1 <= v <= len(MIGRATIONS) and v == meta["schema"], "archive_schema", 409)
        required, missing = records(db, root)
        require(
            set(required) | {"airm.sqlite3"} == set(meta["files"])
            and set(missing) == set(meta["unavailable_editions"])
            and all(
                sha is None or meta["files"].get(name) == sha for name, sha in required.items()
            ),
            "archive_references",
            409,
        )
        require(
            not db.execute("SELECT 1 FROM devices WHERE secret_hash IS NOT NULL").fetchone()
            and not db.execute("SELECT 1 FROM sessions WHERE token_hash IS NOT NULL").fetchone()
            and (
                v < 5
                or not db.execute("SELECT 1 FROM subscriptions WHERE secret IS NOT NULL").fetchone()
            )
            and (v < 9 or not db.execute("SELECT 1 FROM training_permits").fetchone())
            and (
                v < 16
                or not any(
                    db.execute("SELECT 1 FROM " + name).fetchone() for name in REMOTE_CREDENTIALS
                )
            ),
            "archive_credentials",
            409,
        )
        return {
            "schema": v,
            "files": len(meta["files"]),
            "unavailable_editions": len(missing),
            "read_only": True,
        }


def offline(store: Store, destination: Path | None, *, migrate: bool = False) -> Record:
    """Hold the same exclusive gate from the snapshot through the migration commit."""
    with store.lock("maintenance"), closing(store.connect()) as db:
        db.execute("BEGIN")
        quiet(db)
        current = version(db)
        report: Record = {"schema": current}
        if destination:
            report = snapshot(db, store, destination)
        db.rollback()
        if migrate and current != len(MIGRATIONS):
            require(destination is not None, "provide_backup_destination", 409)
            with store.tx(True, migrate=True) as live:
                require(version(live) == current, "migration_conflict", 409)
                apply(live, MIGRATIONS)
            report = {"schema": len(MIGRATIONS), "backup": report}
        return report
