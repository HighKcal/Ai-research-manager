import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from airm.api import Boundary, build
from airm.catalog import Specification, register_root
from airm.common import Problem, uid
from airm.db import MIGRATIONS, Store, one

from .support import API, ORIGIN, Client, Lab


def test_worker_marker_never_shares_an_inode_with_source(lab):
    source = lab.path / "fixture.txt"
    source.write_text("unchanged")
    source.chmod(0o600)
    os.link(source, lab.store.root / "worker.lock")
    with pytest.raises(Problem, match="unsafe_lock"), lab.store.lock("worker"):
        pass
    assert lab.pc.get("/me")["worker"] == "unknown"
    assert source.read_text() == "unchanged"


def test_no_csrf_or_forwarded_admin(lab: Lab):
    pc = lab.pc.client
    for headers in [
        {"x-csrf-token": "wrong"},
        {"origin": "https://bad.example"},
        {"host": "remote.test"},
        {"content-type": "text/plain"},
    ]:
        assert (
            pc.post(
                API + "/logout", headers=headers, json={"op_id": uid(), "version": 1}
            ).status_code
            == 403
        )
    lab.phone.client.headers["x-forwarded-for"] = "127.0.0.1"
    lab.phone.get("/snapshot?view=admin", 403)
    assert (
        "HttpOnly"
        in lab.pc.client.post(API + "/sessions", json={"secret": lab.admin_secret}).headers[
            "set-cookie"
        ]
    )
    private = build(Boundary(lab.store, "https://test.invalid", True))
    new = Client(private, lab.mobile_secret)
    assert "__Host-airm" in new.client.cookies
    new.get("/snapshot?view=admin", 403)
    assert new.client.post(API + "/sessions", json={"secret": lab.admin_secret}).status_code == 401


def test_revocation_and_web_sessions(lab: Lab):
    other = Client(lab.app, lab.mobile_secret)
    lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
    for client in (lab.phone, other):
        client.get("/me", 401)
        client.post("/logout", code=401)
        assert (
            client.client.post(API + "/sessions", json={"secret": lab.mobile_secret}).status_code
            == 401
        )
    with lab.store.tx() as db:
        assert not one(db, "SELECT secret_hash FROM devices WHERE role='mobile'")["secret_hash"]
        assert not db.execute(
            "SELECT * FROM sessions WHERE revoked_at IS NOT NULL AND token_hash IS NOT NULL"
        ).fetchall()
    lab.pc.post("/logout")
    lab.pc.get("/me", 401)


def test_auth_rate_limits_and_expiry(lab: Lab):
    client = TestClient(lab.app, base_url=ORIGIN, headers={"origin": ORIGIN})
    for _ in range(8):
        assert client.post(API + "/sessions", json={"secret": "bad"}).status_code == 401
    assert client.post(API + "/sessions", json={"secret": "bad"}).status_code == 429
    before = lab.phone.get("/me")["idle_until"]
    lab.phone.get("/snapshot")
    assert lab.phone.get("/me")["idle_until"] == before
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE sessions SET created_at=1,last_active=2 WHERE session_id=?",
            (lab.phone.auth["session_id"],),
        )
        db.execute(
            "UPDATE sessions SET expires_at=1 WHERE session_id=?", (lab.pc.auth["session_id"],)
        )
    lab.phone.get("/me", 401)
    lab.pc.get("/me", 401)


def test_revoke_all_mobile_is_atomic_and_scope_limited(lab):
    from airm.access import create_device
    from tests.test_notices import Phone

    private = Phone(lab)
    private.subscribe()
    before = lab.pc.get("/snapshot?view=admin")
    endpoint = "/devices/revoke-mobile"
    with lab.store.tx(True) as db:
        key, secret = create_device(db, "mobile", "second")
    other = Client(lab.app, secret)
    lab.pc.post(endpoint, before["devices_version"], code=409)
    assert private.client.get("/me")["subscription"]
    current = lab.pc.get("/snapshot?view=admin")
    lab.phone.post(endpoint, current["devices_version"], code=403)
    op = uid()
    revoked = lab.pc.post(endpoint, current["devices_version"], op_id=op)
    assert set(revoked["device_ids"]) == {key, lab.phone.auth["device_id"]}
    for client in (private.client, other, lab.phone):
        client.get("/me", 401)
        client.post("/logout", code=401)
    assert other.client.post(API + "/sessions", json={"secret": secret}).status_code == 401
    assert lab.pc.get("/me")["role"] == "admin"
    with lab.store.tx(True) as db:
        assert one(db, "SELECT secret FROM subscriptions")["secret"] is None
        _, replacement = create_device(db, "mobile", "replacement")
    new = Client(lab.app, replacement)
    assert (
        lab.pc.post(endpoint, current["devices_version"], op_id=op)["device_ids"]
        == revoked["device_ids"]
    )
    assert new.get("/me")["role"] == "mobile"


def test_register_once_snapshot_and_op_close(lab: Lab):
    root = lab.candidate()
    snap = lab.pc.get("/snapshot?view=admin")
    entry = snap["roots"][0]
    body = {
        "op_id": uid(),
        "version": snap["projects_version"],
        "root_id": root,
        "scope_hash": entry["scope_hash"],
    }
    lab.phone.post("/projects", **body, code=403)
    first = lab.pc.post("/projects", **body, code=201)
    second = lab.pc.post("/projects", **body, code=200)
    assert first["project_id"] == second["project_id"]
    assert (
        lab.pc.post("/projects", **{**body, "scope_hash": uid()}, code=409)["code"] == "key_reused"
    )
    assert len(lab.phone.get("/projects")["projects"]) == 1
    assert "root" not in lab.phone.get("/projects")["projects"][0]["spec"]
    lab.pc.post(f"/operations/{body['op_id']}/close", 0)
    assert lab.pc.get("/operations/" + body["op_id"])["project_id"] == first["project_id"]
    lab.phone.get("/operations/" + body["op_id"], 404)
    late = uid()
    lab.pc.post(f"/operations/{late}/close", 0)
    lab.pc.post("/projects", **{**body, "op_id": late}, code=410)
    assert lab.pc.get("/operations/" + late)["operation"] == "closed"
    assert lab.pc.get("/changes?after=0&limit=1")["more"]
    assert lab.pc.get("/changes?after=0&generation=old")["reset"]


def test_same_expected_version_race(lab: Lab):
    lab.candidate()
    snap = lab.pc.get("/snapshot?view=admin")
    root = snap["roots"][0]

    def register(client):
        return client.client.post(
            API + "/projects",
            json={
                "op_id": uid(),
                "version": snap["projects_version"],
                "root_id": root["root_id"],
                "scope_hash": root["scope_hash"],
            },
        ).status_code

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(register, [lab.pc, Client(lab.app, lab.admin_secret)])) == [201, 409]


def test_revision_paging_and_archive(lab: Lab):
    key = lab.project()
    r1 = lab.pc.revision(key)
    assert r1 == lab.pc.revision(key)
    path = lab.path / "P/line.txt"
    path.write_text("next\n")
    r2 = lab.pc.revision(key)
    assert r2 != r1
    assert (lab.store.root / "snapshots" / r1 / "code/line.txt").read_text() == "first\n"
    url = "/snapshot?view=code&path=line.txt&project_id=" + key + "&limit=1"
    page = lab.phone.get(url)
    assert (
        lab.phone.get(url + "&cursor=" + page["next_cursor"])["revisions"][0]["revision_id"] == r1
    )
    lab.pc.post("/projects/" + key + "/archive", 3)
    assert lab.phone.get("/projects")["projects"] == []
    assert lab.pc.get("/projects?history=true")["projects"][0]["state"] == "archived"
    lab.pc.post("/projects/" + key + "/revisions", 4, code=410)
    assert path.read_text() == "next\n"


@pytest.mark.parametrize("attack", ["symlink", "hardlink", "root", "instruction", "directory"])
def test_recheck(lab: Lab, attack):
    key = lab.project()
    folder = lab.path / "P"
    path = folder / "line.txt"
    outside = lab.path / "outside"
    outside.write_text("guard")
    if attack == "root":
        folder.rename(lab.path / "old")
        folder.mkdir()
    elif attack == "instruction":
        (folder / "AGENTS.md").write_text("changed")
    else:
        path.unlink()
        if attack == "hardlink":
            os.link(outside, path)
        elif attack == "symlink":
            path.symlink_to(outside)
        else:
            path.mkdir()
    lab.pc.post("/projects/" + key + "/revisions", code=409)
    lab.phone.get("/snapshot?view=project&project_id=" + key, 409)
    assert lab.pc.get("/projects")["projects"][0]["state"] == "blocked"
    assert outside.read_text() == "guard"


def test_disallowed_paths(lab: Lab):
    for folder in (".git", "other/.codex", "secrets"):
        with pytest.raises(Problem):
            Specification(name="x", root=str(lab.path), cwd=folder, files=["line.txt"])
    for name in ("../escape", "/etc/hosts", "config.toml", ".env", "a/.git/objects"):
        with pytest.raises(Problem):
            Specification(name="x", root=str(lab.path), files=[name])
    with pytest.raises(Problem, match="unsafe_root"):
        register_root(
            lab.store, Specification(name="x", root=str(lab.store.root), files=["line.txt"])
        )


def test_archival_consumes_local_scope_without_reopening_source(lab):
    candidate = lab.candidate()
    scope = lab.pc.get("/snapshot?view=admin")["roots"][0]["scope_hash"]
    p = lab.pc.register(candidate)
    lab.pc.post(f"/projects/{p}/archive")
    (lab.path / "P").rename(lab.path / "moved")
    admin = lab.pc.get("/snapshot?view=admin")
    assert admin["roots"] == []
    failed = lab.pc.post(
        "/projects", admin["projects_version"], root_id=candidate, scope_hash=scope, code=409
    )
    assert failed["code"] == "registration_used"
    assert (
        lab.phone.get(f"/snapshot?view=project&history=true&project_id={p}")["project"]["state"]
        == "archived"
    )


def test_migration_rollback(tmp_path):
    store = Store(tmp_path / "db")
    store.initialize(MIGRATIONS[:1])
    failure = tmp_path / "002_fail.sql"
    failure.write_text("ALTER TABLE devices ADD COLUMN fake TEXT;\nBAD SQL;\n")
    with pytest.raises(Problem):
        store.initialize([MIGRATIONS[0], failure])
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert "fake" not in [r[1] for r in db.execute("PRAGMA table_info(devices)")]
    store.initialize()
    with store.tx() as db:
        assert one(db, "PRAGMA foreign_keys")["foreign_keys"] == 1
        assert one(db, "PRAGMA synchronous")["synchronous"] == 3
        assert one(db, "PRAGMA journal_mode")["journal_mode"] == "delete"


@pytest.mark.parametrize("damage", ["changed", "extra", "link", "missing", "manifest"])
def test_existing_revision_must_still_match_its_snapshot(lab, damage):
    """A new check cannot claim a bad copy is ready. An old receipt is still historical."""
    p = lab.project()
    url = f"/projects/{p}/revisions"
    op = uid()
    rev = lab.pc.post(url, op_id=op, code=201)["revision_id"]
    snapshot = lab.store.root / "snapshots" / rev
    original = lab.path / "P/line.txt"
    line = snapshot / "code/line.txt"
    if damage == "changed":
        line.write_text("different\n")
    elif damage == "extra":
        (snapshot / "code/extra.txt").write_text("keep evidence")
    elif damage == "link":
        line.rename(lab.path / "line-held")
        line.symlink_to(original)
    elif damage == "missing":
        snapshot.rename(lab.path / "unavailable")
    else:
        with lab.store.tx(True) as db:
            db.execute(
                "UPDATE revisions SET manifest_json=json_set(manifest_json,'$.branch','other') WHERE revision_id=?",
                (rev,),
            )
    assert lab.pc.post(url, op_id=op, code=200)["revision_id"] == rev
    retry = uid()
    assert lab.pc.post(url, 2, op_id=retry, code=409)["code"] == "snapshot_changed"
    lab.pc.get("/operations/" + retry, 404)
    assert original.read_bytes() == b"first\n"
    if damage == "changed":
        assert line.read_text() == "different\n"
    elif damage == "extra":
        assert (snapshot / "code/extra.txt").read_text() == "keep evidence"
    elif damage == "link":
        assert line.is_symlink()
    elif damage == "missing":
        assert not snapshot.exists()
        (lab.path / "unavailable").rename(snapshot)
        assert lab.pc.revision(p) == rev
    with lab.store.tx() as db:
        assert [r["revision_id"] for r in db.execute("SELECT revision_id FROM revisions")] == [rev]
        assert one(db, "SELECT version FROM projects WHERE project_id=?", p)["version"] == 2
