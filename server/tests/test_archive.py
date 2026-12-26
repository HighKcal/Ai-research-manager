import sqlite3
from contextlib import closing

import pytest

from airm import archive
from airm.access import create_device
from airm.common import Problem, digest, encode, fingerprint, now, uid
from airm.db import MIGRATIONS, Store, one, version
from airm.files import materialize
from tests.test_conversations import Demo
from tests.test_evidence import initial, proof
from tests.test_notices import Phone


def test_read_only_copy_keeps_relations_and_erases_credentials(lab):
    phone = Phone(lab)
    phone.subscribe()
    p = lab.project()
    rev = lab.pc.revision(p)
    info = proof(lab)
    pap = initial(lab, p)
    lab.pc.post("/editions/" + pap["edition_id"] + "/verify", **info)
    (lab.store.root / "papers" / "not-selected.txt").write_text("not referenced")
    dest = lab.path / "copy"
    with (
        lab.store.lock("maintenance", shared=True),
        pytest.raises(Problem, match="already_running"),
    ):
        archive.offline(lab.store, dest)
    with pytest.raises(Problem, match="unsafe_archive"):
        archive.offline(lab.store, lab.path / "P" / "copy")
    result = archive.offline(lab.store, dest)
    assert result == {
        "schema": len(MIGRATIONS),
        "files": 4,
        "read_only": True,
        "unavailable_editions": 0,
    }
    assert not (dest / "papers/not-selected.txt").exists() and not (dest / "secrets").exists()
    assert phone.client.get("/me")["subscription"]
    with archive.readonly(dest) as db:
        assert one(db, "SELECT * FROM revisions WHERE revision_id=?", rev)["project_id"] == p
        assert one(db, "SELECT * FROM citations")["edition_id"] == pap["edition_id"]
        assert one(db, "SELECT * FROM subscriptions")["secret"] is None
        assert not db.execute("SELECT 1 FROM sessions WHERE revoked_at IS NULL").fetchone()
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("UPDATE control SET paused=0")
    with pytest.raises(Problem, match="archive_read_only"), Store(dest).tx():
        pytest.fail("an archive cannot become live")
    with pytest.raises(Problem, match="destination_exists"):
        archive.offline(lab.store, dest)
    (dest / "papers/one.txt").write_text("corrupted")
    with pytest.raises(Problem, match="archive_content_changed"):
        archive.verify(dest)
    assert digest((lab.store.root / "papers/one.txt").read_bytes()) == info["sha256"]
    (dest / "READ_ONLY").unlink()
    with pytest.raises(Problem, match="archive_read_only"), Store(dest).tx():
        pytest.fail("archive marker inside DB lost")


def test_replaced_original_and_quiescence(lab):
    d = Demo(lab)
    try:
        with pytest.raises(Problem, match="active_work"):
            archive.offline(lab.store, lab.path / "running")
        lab.phone.post("/conversations/" + d.cid + "/close", d.c()["version"], project_id=d.p)
        d.actor.tick()
        assert d.c()["state"] == "closed"
        data = initial(lab, d.p)
        lab.pc.post("/editions/" + data["edition_id"] + "/verify", **proof(lab))
        (lab.store.root / "papers/one.txt").write_text("not authorized for this edition")
        dest = lab.path / "copy"
        assert archive.offline(lab.store, dest)["unavailable_editions"] == 1
        assert not (dest / "papers/one.txt").exists()
        assert (dest / "work" / d.cid / "line.txt").read_text() == "first\n"
        extra = dest / "unexpected"
        extra.symlink_to(lab.path / "P/line.txt")
        with pytest.raises(Problem, match="unsafe_path"):
            archive.verify(dest)
    finally:
        d.stop()


def test_future_schema_is_never_opened_migrated_or_archived(tmp_path):
    store = Store(tmp_path / "future")
    store.initialize()
    # A later branch can add tables the current backup inventory cannot verify.
    newer = len(MIGRATIONS) + 1
    with store.tx(True) as db:
        db.execute("CREATE TABLE later_version_only(name TEXT PRIMARY KEY) STRICT")
        db.execute("INSERT INTO later_version_only VALUES('unmodified')")
        db.execute(f"PRAGMA user_version={newer}")
    before = store.path.read_bytes()

    for write in (False, True):
        with pytest.raises(Problem, match="migration_required"), store.tx(write):
            pytest.fail("future data opened by a previous build")
    with pytest.raises(Problem, match="future_schema"):
        store.initialize()
    for migrate in (False, True):
        dest = tmp_path / ("pre-migration" if migrate else "copy")
        with pytest.raises(Problem, match="wrong_database"):
            archive.offline(store, dest, migrate=migrate)
        assert not dest.exists()

    assert store.path.read_bytes() == before
    assert not any(store.root.glob("airm.sqlite3-*"))
    with closing(sqlite3.connect(store.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (newer,)
        assert db.execute("SELECT * FROM later_version_only").fetchall() == [("unmodified",)]
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


@pytest.mark.parametrize("previous", [5, 7, 8, 9, 10, 11, 12, 13, 14])
def test_old_schema_and_transactional_migration_failure(tmp_path, monkeypatch, previous):
    store = Store(tmp_path / "previous")
    store.initialize(MIGRATIONS[:previous])
    project, root, rev, batch, run = [uid() for _ in range(5)]
    op, epoch, chat = uid(), uid(), uid()
    stamp = now()
    data = b"example\n"
    manifest = {"files": {"code/file.py": digest(data)}}
    plan = {
        "revision_id": rev,
        "device": "cpu",
        "content_hash": fingerprint(manifest),
        "scope_hash": "scope",
    }
    materialize(store.root / "snapshots" / rev, {"code/file.py": data})
    with store.tx(True, migrate=True) as db:
        device = create_device(db, "admin", "fixture")[0]
        db.execute(
            "INSERT INTO roots(root_id,name,spec_json,proof_json,created_at) VALUES(?, 'P', ?, '{}',?)",
            (root, encode({"root": str(tmp_path / "sample")}), stamp),
        )
        db.execute(
            "INSERT INTO projects(project_id,root_id,name,scope_hash,created_at) VALUES(?,?,'P','scope',?)",
            (project, root, stamp),
        )
        db.execute(
            "INSERT INTO revisions VALUES(?,?,?,?,?,1)",
            (rev, project, encode(manifest), fingerprint(manifest), stamp),
        )
        db.execute(
            "INSERT INTO batches VALUES(?,?,'previous',?,?,1)", (batch, project, device, stamp)
        )
        db.execute(
            "INSERT INTO runs(run_id,project_id,batch_id,position,device_id,name,device,revision_id,plan_json,plan_hash,created_at)"
            " VALUES(?,?,?,1,?,'saved','cpu',?,?,?,?)",
            (run, project, batch, device, rev, encode(plan), fingerprint(plan), stamp),
        )
        receipt = encode({"kind": "batch", "batch_id": batch, "run_ids": [run]})
        db.execute(
            "INSERT INTO operations(op_id,device_id,project_id,digest,result_json,state,created_at) VALUES(?,?,?,?,?,'recorded',?)",
            (op, device, project, digest(receipt.encode()), receipt, stamp),
        )
        if previous >= 10:
            db.execute(
                "INSERT INTO conversations(conversation_id,project_id,revision_id,title,state,epoch,account,cwd,scope_hash,created_at) VALUES(?,?,?,'synthetic','closed',?,'fixture','test','scope',?)",
                (chat, project, rev, epoch, stamp),
            )
            db.execute("INSERT INTO account_checks VALUES(?,?,?)", (epoch, chat, stamp))
        retained = one(db, "SELECT plan_json,plan_hash FROM runs WHERE run_id=?", run)
    with pytest.raises(Problem, match="provide_backup_destination"):
        archive.offline(store, None, migrate=True)
    failure = tmp_path / f"{previous + 1:03d}_failure.sql"
    failure.write_text("ALTER TABLE sessions ADD COLUMN fake INTEGER;\nBAD SQL;\n")
    copy = tmp_path / "copy"
    with monkeypatch.context() as guard:
        guard.setattr(archive, "MIGRATIONS", [*MIGRATIONS[:previous], failure])
        with pytest.raises(Problem, match="storage_error"):
            archive.offline(store, copy, migrate=True)
    with closing(store.connect()) as db:
        assert (
            version(db) == previous
            and not db.execute(
                "SELECT 1 FROM pragma_table_info('sessions') WHERE name='fake'"
            ).fetchone()
        )
    assert archive.verify(copy)["schema"] == previous
    with archive.readonly(copy) as db:
        saved_plan = one(db, "SELECT plan_json, plan_hash FROM runs")
        assert saved_plan == {"plan": plan, "plan_hash": fingerprint(plan)}
        assert (
            one(db, "SELECT * FROM runs")["revision_id"] == rev
            and one(db, "SELECT paused FROM control")["paused"]
        )
    assert archive.offline(store, tmp_path / "retry", migrate=True)["schema"] == len(MIGRATIONS)
    with store.tx() as db:
        r = one(
            db,
            "SELECT * FROM runs JOIN revisions USING(project_id,revision_id) JOIN batches USING(project_id,batch_id)",
        )
        assert (r["run_id"], r["batch_id"], r["revision_id"], r["project_id"]) == (
            run,
            batch,
            rev,
            project,
        )
        assert r["plan"] == saved_plan["plan"] and r["plan_hash"] == saved_plan["plan_hash"]
        assert r["manifest"] == manifest and r["content_hash"] == fingerprint(manifest)
        assert version(db) == len(MIGRATIONS)
        assert db.execute("SELECT standalone FROM sessions").fetchall() == []
        assert db.execute("SELECT * FROM training_permits").fetchall() == []
        assert db.execute("SELECT * FROM model_requests").fetchall() == []
        assert r["training"] is None
        assert r["plan"] == retained["plan"] and r["plan_hash"] == retained["plan_hash"]
        saved = one(db, "SELECT * FROM operations WHERE op_id=?", op)
        assert saved["digest"] == digest(receipt.encode()) and encode(saved["result"]) == receipt
        if previous >= 10:
            assert one(db, "SELECT * FROM account_checks") == {
                "epoch": epoch,
                "conversation_id": chat,
                "attempted_at": stamp,
            }
