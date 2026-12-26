"""Compare fresh GPU histories from schema 015 with a 015 or 016 copy. Run explicitly."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from importlib import import_module
from pathlib import Path

import pytest


def inventory(root: Path, *, backup: bool = False, schema: int = 15):
    from airm.common import digest, fingerprint

    db = root / "airm.sqlite3"
    wal = root / "airm.sqlite3-wal"
    assert not wal.exists() or wal.stat().st_size == 0
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
        assert con.execute("PRAGMA user_version").fetchone() == (schema,)
        if schema == 16:
            from airm.archive import REMOTE_CREDENTIALS

            names = con.execute("SELECT name FROM sqlite_schema WHERE type='table'")
            remote = {*REMOTE_CREDENTIALS, "remote_receipts"}
            assert {name for (name,) in names if name.startswith("remote_")} == remote
            for name in remote:
                assert not con.execute("SELECT 1 FROM " + name).fetchone()
        assert con.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not con.execute("PRAGMA foreign_key_check").fetchall()
        assert con.execute("SELECT run_id FROM slot").fetchone() == (None,)
        assert con.execute("SELECT state FROM gpu_plans").fetchall() == [("completed",)]
        assert not con.execute("SELECT 1 FROM runs WHERE cleaned_at IS NULL").fetchone()
        tables = (
            "projects",
            "revisions",
            "runs",
            "run_history",
            "batches",
            "artifacts",
            "gpu_advice",
            "gpu_attempts",
            "gpu_choices",
            "gpu_observations",
            "gpu_plan_history",
            "gpu_plans",
            "gpu_profiles",
        )
        rows = {
            name: sorted(fingerprint(t) for t in con.execute(f"SELECT * FROM {name}"))
            for name in tables
        }
        # The archive scrubs execution permission. Check it separately and
        # compare every other control field to the live fixture.
        cursor = con.execute("SELECT * FROM gpu_control")
        (control,) = cursor.fetchall()
        fields = dict(zip((c[0] for c in cursor.description), control, strict=True))
        assert fields.pop("enabled") == (0 if backup else 1)
        assert len(rows["gpu_attempts"]) == len(rows["runs"])
    files = {
        str(p.relative_to(root)): digest(p.read_bytes())
        for name in ("snapshots", "runs")
        for p in (root / name).rglob("*")
        if p.is_file()
    }
    return fingerprint([rows, fields]), fingerprint(files), len(files), len(rows["artifacts"])


def expect_timing(attempt, summary):
    """Predict the new fields from the previous copy's sealed run, never the target."""
    measurement = attempt["measurement"]
    assert {"tokens", "timed_ms", "timed_units"}.isdisjoint(measurement)
    assert measurement["source"] == summary["source"] == "simulated"
    assert measurement["quality"] == summary["quality"] == "complete"
    report = summary["details"]["report"]
    verdict = attempt["verdict"]
    assert verdict in ("passed", "completed", "checkpoint_exit")
    status = "checkpoint_exit" if verdict == "checkpoint_exit" else "verified"
    assert measurement["report_status"] == report["status"] == status
    assert report["timed_ms"] > 0 and 0 < report["timed_units"] <= report["tokens"]
    # A resumed report includes earlier tokens, but this attempt only ran the suffix.
    tokens = report["tokens"]
    if attempt["purpose"] == "resume":
        assert report["timed_units"] < tokens == measurement["combined"]["tokens"]
        tokens = report["timed_units"]
    measurement.update(
        timed_ms=report["timed_ms"], timed_units=report["timed_units"], tokens=tokens
    )


def view(client, key, *, add_timing=False):
    from airm.common import fingerprint, now

    stamp = now()
    plan = client.get("/gpu-plans/" + key)
    assert stamp <= plan.pop("server_time") <= now()
    assert plan["gpu_plan_id"] == key and plan["state"] == "completed"
    if add_timing:
        assert {"includes_simulation", "effective"}.isdisjoint(plan["cost"])
        plan["cost"].update(includes_simulation=True, effective=None)
    runs = {}
    for attempt in plan["attempts"]:
        run_id = attempt["run_id"]
        run = client.get("/runs/" + run_id)
        assert run_id not in runs and run["run_id"] == run_id
        if add_timing:
            expect_timing(attempt, run["gpu_summary"])
        runs[run_id] = [run[k] for k in ("state", "exit_code", "metrics", "gpu_summary")]
    return fingerprint([plan, runs])


@pytest.mark.parametrize("case,count", [("probes", 4), ("resume", 4), ("segments", 3)])
def test_previous_plan(lab, monkeypatch, case, count):
    from manual_gpu_migration import command

    from airm.common import PLATFORM

    target = Path(os.environ["AIRM_TEST_GPU_COPY"])
    timing = os.environ.get("AIRM_TEST_EXPECT_TIMING", "0")
    assert timing in ("0", "1")
    assert target.is_absolute() and target.resolve(strict=True) == target and target != PLATFORM
    for source in (PLATFORM, target):
        assert source.name == "source" and (source.parent / "heads.txt").is_file()
    if case == "probes":
        rig = import_module("tests.test_gpu_queue").Rig(lab, monkeypatch)
    elif case == "resume":
        rig = import_module("tests.test_gpu_resume").prepared(lab, monkeypatch)
    else:
        online = import_module("tests.test_gpu_online")
        rig = online.pressure_plan(lab, monkeypatch, online.SHRINK)
    plan = rig.run()
    key = plan["gpu_plan_id"]
    assert len(plan["attempts"]) == count
    old = view(lab.pc, key)
    assert old == view(lab.phone, key)
    expected = old
    if timing == "1":
        expected = view(lab.pc, key, add_timing=True)
        assert expected != old and expected == view(lab.phone, key, add_timing=True)
    source = lab.store.root
    assert not any(p.is_symlink() for p in source.rglob("*"))
    original = inventory(source)
    archive = lab.path / "prior"
    receipt = command(lab.store, "backup", archive)
    assert command(lab.store, "verify-backup", archive) == receipt
    assert inventory(archive, backup=True) == original
    shutil.copytree(source, lab.path / "copy")
    # Only credentials of this disposable fixture cross the anonymous pipe.
    packet = [str(lab.path), key, lab.admin_secret, lab.mobile_secret, expected, original, receipt]
    subprocess.run(
        [target / "server/.venv/bin/python", "-B", Path(__file__).resolve()],
        cwd=target / "server",
        input=json.dumps(packet).encode(),
        check=True,
    )
    assert inventory(source) == inventory(archive, backup=True) == original
    assert view(lab.pc, key) == old


def compare():
    from manual_gpu_migration import command

    from airm.api import Boundary, build
    from airm.db import MIGRATIONS, Store
    from tests.support import ORIGIN, Client

    path, key, pc, phone, expected, original, receipt = json.load(sys.stdin)
    store = Store(Path(path) / "copy")
    assert inventory(store.root) == tuple(original)
    assert command(store, "verify-backup", Path(path) / "prior") == receipt
    schema = len(MIGRATIONS)
    assert receipt["schema"] == 15 and schema in (15, 16)
    if schema == 16:
        # The previous archive is not permission to upgrade a live home in place.
        command(store, "migrate", failure="provide_backup_destination")
        assert inventory(store.root) == tuple(original)
        prior = Path(path) / "before-016"
        assert command(store, "migrate", "--backup-to", prior) == {
            "schema": schema,
            "backup": receipt,
        }
        assert command(store, "verify-backup", prior) == receipt
        assert inventory(prior, backup=True) == tuple(original)
        assert command(store, "migrate") == {"schema": schema}
        assert inventory(store.root, schema=schema) == tuple(original)
    for secret in (pc, phone):
        assert view(Client(build(Boundary(store, ORIGIN)), secret), key) == expected
    archive = Path(path) / "current"
    current = {**receipt, "schema": schema}
    assert command(store, "backup", archive) == current
    assert command(store, "verify-backup", archive) == current
    assert inventory(store.root, schema=schema) == tuple(original)
    assert inventory(archive, backup=True, schema=schema) == tuple(original)


if __name__ == "__main__":
    sys.path[:0] = [str(Path.cwd()), str(Path.cwd().parent / "tests")]
    compare()
