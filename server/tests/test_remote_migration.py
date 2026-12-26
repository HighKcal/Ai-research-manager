"""Coverage from either side of the integration boundary, with device rows preserved."""

import pytest

from airm import archive
from airm.access import create_device
from airm.common import Problem, boot_id, now, uid
from airm.db import MIGRATIONS, Store, one, version

REMOTE_TABLES = (
    "remote_control",
    "remote_pairs",
    "remote_grants",
    "remote_sessions",
    "remote_installations",
    "remote_challenges",
    "remote_confirmations",
)


@pytest.mark.parametrize("previous", [10, 15])
def test_staged_migration(tmp_path, previous):
    store = Store(tmp_path / "live")
    store.initialize(MIGRATIONS[:previous])
    with store.tx(True, migrate=True) as db:
        device, _ = create_device(db, "admin", "fixture")
    with pytest.raises(Problem, match="provide_backup_destination"):
        archive.offline(store, None, migrate=True)
    dest = tmp_path / "before"
    result = archive.offline(store, dest, migrate=True)
    assert result["backup"]["schema"] == previous
    assert result["schema"] == len(MIGRATIONS) and MIGRATIONS[15].name == "016_remote.sql"
    assert archive.verify(dest)["schema"] == previous
    with store.tx() as db:
        assert one(db, "SELECT device_id FROM devices")["device_id"] == device
        assert (
            version(db) == len(MIGRATIONS) and not db.execute("PRAGMA foreign_key_check").fetchall()
        )
        for name in REMOTE_TABLES:
            assert db.execute("SELECT 1 FROM " + name).fetchone() is None
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()


def test_no_pairing_material_in_archive(lab):
    stamp, instance, challenge = now(), uid(), uid()
    with lab.store.tx(True) as db:
        db.execute(
            "INSERT INTO remote_control(singleton,enabled,instance,boot,origin,pin,release,state,heartbeat)"
            " VALUES(1,1,?,?,'https://localhost:8443',?,?,'online',?)",
            (instance, boot_id(), uid(), uid(), stamp),
        )
        db.execute(
            "INSERT INTO remote_pairs(pair_id,singleton,issuer,instance,boot,alias,alias_hash,created_at,"
            "expires_at,state,grants_json) VALUES(?,1,?,?,?,?,?,?,?,'open','[]')",
            (
                uid(),
                lab.pc.auth["device_id"],
                instance,
                boot_id(),
                uid(),
                uid(),
                stamp,
                stamp + 10000,
            ),
        )
        db.execute(
            "INSERT INTO remote_challenges(challenge,purpose,subject,instance,boot,channel,policy,created_at,"
            "expires_at,consumed_at) VALUES(?,'confirm',?,?,?,?,?,?,?,?)",
            (challenge, uid(), instance, boot_id(), uid(), uid(), stamp, stamp + 10000, stamp),
        )
        db.execute(
            "INSERT INTO remote_confirmations(token_hash,challenge,expires_at) VALUES(?,?,?)",
            (uid(), challenge, stamp + 10000),
        )
    dest = lab.path / "after"
    archive.offline(lab.store, dest)
    assert archive.verify(dest)["read_only"]
    with archive.readonly(dest) as db:
        for name in REMOTE_TABLES:
            assert db.execute("SELECT 1 FROM " + name).fetchone() is None
    with lab.store.tx() as db:
        assert one(db, "SELECT challenge FROM remote_confirmations")["challenge"] == challenge
