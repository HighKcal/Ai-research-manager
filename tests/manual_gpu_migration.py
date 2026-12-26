"""Run explicitly in a combined copy against a completed synthetic V1 workbench trial."""

import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode

import pytest
from test_workbench import ENTRY, ROWS

from airm.access import create_device
from airm.api import Boundary, build
from airm.common import PLATFORM, Problem, decode, digest, fingerprint
from airm.db import MIGRATIONS, Store
from tests.support import ORIGIN, Client

TABLES = (
    "roots",
    "projects",
    "revisions",
    "operations",
    "batches",
    "runs",
    "run_history",
    "artifacts",
    "papers",
    "editions",
    "verifications",
    "citations",
    "notes",
    "applications",
    "application_runs",
)


def summary(directory, schema):
    """Read a quiescent fixture. Ignore the intentionally stripped credential tables."""
    path = directory / "airm.sqlite3"
    assert not any(directory.glob("airm.sqlite3-*"))
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (schema,)
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("SELECT run_id FROM slot").fetchone() == (None,)
        assert db.execute("SELECT state,exit_code FROM runs ORDER BY position").fetchall() == [
            ("succeeded", 0),
            ("failed", 7),
            ("skipped", None),
            ("succeeded", 0),
        ]
        assert db.execute("SELECT count(*) FROM application_runs").fetchone() == (1,)
        rows = {
            t: sorted(fingerprint(row) for row in db.execute(f"SELECT * FROM {t}")) for t in TABLES
        }
        assert all(rows.values())
    files = {
        str(p.relative_to(directory)): digest(p.read_bytes())
        for folder in ("snapshots", "runs", "papers")
        for p in (directory / folder).rglob("*")
        if p.is_file()
    }
    return fingerprint(rows), fingerprint(files), len(files)


def command(store, *args, failure=None):
    result = subprocess.run(
        [sys.executable, "-m", "airm", *args],
        cwd=PLATFORM / "server",
        check=False,
        env=dict(os.environ, AIRM_HOME=str(store.root)),
        capture_output=True,
        timeout=30,
    )
    if failure:
        assert result.returncode == 2 and result.stderr.rstrip().endswith(failure.encode())
        return {}
    assert result.returncode == 0, result.stderr.decode()
    return decode(result.stdout)


def test_migrate_v1_workbench(tmp_path):
    """The only write target is a fresh test copy, never the supplied V1 directory."""
    trial = Path(os.environ["AIRM_TEST_WORKBENCH"])
    assert trial.is_absolute() and trial.resolve(strict=True) == trial
    assert trial.name == "test_pc_research_workbench0" and len(MIGRATIONS) > 10
    assert (trial / "study" / ENTRY).read_bytes() == (
        PLATFORM / "tests/fixtures/measure.py"
    ).read_bytes()
    assert (trial / "data/rows.txt").read_bytes() == ROWS
    source = trial / "database"
    assert not source.is_symlink() and not any(p.is_symlink() for p in source.rglob("*"))
    before = summary(source, 10)
    store = Store(tmp_path / "copy")
    store.root.mkdir(mode=0o700)
    shutil.copy2(source / "airm.sqlite3", store.path)
    for folder in ("snapshots", "runs", "papers"):
        shutil.copytree(source / folder, store.root / folder)
    for folder in ("work", "secrets"):
        (store.root / folder).mkdir(mode=0o700)
    assert summary(store.root, 10) == before
    with pytest.raises(Problem, match="migration_required"), store.tx():
        pytest.fail("old data opened without migration")
    command(store, "migrate", failure="provide_backup_destination")
    path = next((store.root / "runs").glob("*/end.json"))
    held = path.rename(tmp_path / "held")
    command(store, "migrate", "--backup-to", tmp_path / "incomplete", failure="evidence_missing")
    held.rename(path)
    assert summary(store.root, 10) == before
    backup = tmp_path / "before"
    migrated = command(store, "migrate", "--backup-to", backup)
    assert migrated["schema"] == len(MIGRATIONS)
    checked = command(store, "verify-backup", backup)
    assert (
        checked
        == migrated["backup"]
        == {
            "schema": 10,
            "read_only": True,
            "files": before[2] + 1,
            "unavailable_editions": 0,
        }
    )
    assert summary(backup, 10) == summary(store.root, len(MIGRATIONS)) == before
    with pytest.raises(Problem, match="archive_read_only"), Store(backup).tx():
        pytest.fail("backup opened as a live copy")
    assert command(store, "migrate") == {"schema": len(MIGRATIONS)}
    with store.tx(True) as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()
        assert not db.execute("SELECT 1 FROM gpu_attempts").fetchone()
        secret = create_device(db, "admin", "fixture")[1]
        first, _, _, last = [
            r["run_id"] for r in db.execute("SELECT run_id FROM runs ORDER BY position")
        ]
    client = Client(build(Boundary(store, ORIGIN)), secret)
    run = client.get("/runs/" + last)
    assert client.get(f"/compare?baseline_id={first}&target_id={last}&metric=mae")["delta"] == -0.05
    revision = run["actual_revision_id"]
    query = urlencode({"path": ENTRY, "project_id": run["project_id"]})
    lookup = client.get(f"/revisions/{revision}/evidence?" + query)
    assert lookup["citations"][0]["citation_id"] == run["citations"][0]["citation_id"]
    result = lookup["citations"][0]["applications"][0]["results"][0]
    assert result["run"]["run_id"] == last and result["run"]["metrics"]["value"] == 0.35
    assert summary(source, 10) == summary(store.root, len(MIGRATIONS)) == before
    print("migration", 10, len(MIGRATIONS), len(TABLES), before[2], before[0][:12], before[1][:12])
