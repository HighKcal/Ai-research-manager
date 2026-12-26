"""Lifecycle checks use mocked WebAuthn only where the test explicitly creates a passkey."""

import pytest

from airm import archive
from airm.access import IDLE, LIFETIME
from airm.common import Problem, encode, now, uid
from airm.db import one
from airm.remote.channel import Peer
from airm.remote.registry import INSTALL_MS, logout
from airm.remote.service import Mobile
from tests.remote_support import Phone, claim, prove, signing_key


@pytest.fixture
def phone(lab, remote, monkeypatch):
    return Phone(lab, remote, monkeypatch)


def test_invitation_requires_pc_version_origin_and_current_candidate(lab, phone, monkeypatch):
    project = lab.project()
    lab.phone.get("/remote/status", 403)
    lab.phone.post("/remote/pairs", 1, projects=phone.grants(project), code=403)
    lab.pc.post("/remote/pairs", 0, projects=phone.grants(project), code=409)
    lab.pc.post("/remote/pairs", phone.status()["version"], projects=[], code=422)
    first = phone.invite(project)
    old = phone.path
    assert lab.pc.get(old)["qr"].startswith(phone.app.cfg.app.origin + "/#pair/2/")
    receipt = phone.invite(project)
    assert not {"qr", "digits", "candidate"} & receipt.keys()
    lab.pc.get(old, 410)
    lab.phone.get(phone.path, 403)
    assert receipt["pair_id"] != first["pair_id"]
    claimed = phone.begin()
    assert claimed["digits"] == lab.pc.get(phone.path)["digits"]
    assert len(claimed["digits"]) == 6
    assert claimed["options"]["authenticatorSelection"]["userVerification"] == "required"
    assert phone.call("session.me", code=403)["code"] == "installation_required"
    phone.call("login.options", code=403)
    lab.pc.post(phone.path + "/confirm", phone.version, candidate=phone.device, code=409)
    other = Peer(phone.alias)
    challenge = phone.app.hello(other)
    assert (
        phone.call("pair.begin", claim(signing_key(), challenge), 403, peer=other)["code"]
        == "other_candidate"
    )
    phone.call("pair.status", {"candidate": phone.device}, 403, peer=other)
    same = phone.begin()
    assert same["candidate"] == claimed["candidate"] and same["digits"] == claimed["digits"]
    phone.mock_registration(monkeypatch)
    lab.pc.post(phone.path + "/confirm", phone.version, candidate=phone.device, code=409)
    phone.call("pair.ready", {"candidate": phone.device, "alias": uid()}, 409)
    phone.ready()
    lab.pc.post(phone.path + "/confirm", phone.version, candidate=uid(), code=409)
    phone.call("session.me", code=403)
    with lab.store.tx() as db:
        for op in (receipt, first):
            raw = one(db, "SELECT result_json FROM operations WHERE op_id=?", op["op_id"])["result"]
            assert set(raw) == {"pair_id", "state", "version"}
            assert phone.alias not in encode(raw)
        assert not db.execute("SELECT 1 FROM remote_installations").fetchone()
    phone.confirm()
    phone.call("pair.status", {"candidate": phone.device}, 410)
    lab.pc.post(phone.path + "/confirm", phone.version, candidate=phone.device, code=409)
    lab.pc.post(
        "/remote/pairs", phone.status()["version"], projects=phone.grants(project), code=409
    )
    phone.reconnect()
    assert phone.call("pair.status", {"candidate": phone.device}) == {"state": "active"}
    phone.call("session.me", code=401)
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM remote_pairs").fetchone()
        assert one(db, "SELECT count(*) AS n FROM remote_installations")["n"] == 1
        row = one(db, "SELECT * FROM remote_grants")
        assert all(row[k] == 0 for k in ("notes", "codex", "experiments", "logs"))


@pytest.mark.parametrize("end", ["expired", "cancel", "restart", "emergency", "revoke_all"])
def test_pending_invitation_does_not_resume(end, lab, phone, monkeypatch):
    phone.invite(lab.project())
    phone.begin()
    phone.mock_registration(monkeypatch)
    phone.ready()
    if end == "expired":
        with lab.store.tx(True) as db:
            db.execute("UPDATE remote_pairs SET expires_at=?", (now() - 1,))
        lab.pc.post(phone.path + "/confirm", phone.version, candidate=phone.device, code=410)
    elif end == "cancel":
        lab.pc.post(phone.path + "/cancel", phone.version)
    elif end == "emergency":
        lab.pc.post("/remote/disable", phone.version)
        with pytest.raises(Problem, match="remote_disabled"):
            Mobile(phone.app.cfg)
        with pytest.raises(Problem, match="remote_disabled"):
            phone.app.route()
    elif end == "revoke_all":
        lab.pc.post("/devices/revoke-mobile", phone.version)
    else:
        phone.app = Mobile(phone.app.cfg)
        phone.app.status("online")
    if end != "emergency":
        assert phone.app.route() == ("", 0)
    with lab.store.tx() as db:
        for name in (
            "remote_installations",
            "remote_pairs",
            "remote_sessions",
            "remote_challenges",
        ):
            assert not db.execute("SELECT 1 FROM " + name).fetchone()


def test_proof_must_match_each_channel_and_login_uses_separate_challenge(phone, lab, monkeypatch):
    phone.invite(lab.project())
    phone.begin()
    phone.mock_registration(monkeypatch)
    phone.ready()
    phone.confirm()
    stranger = Peer(phone.next_alias)
    hello = phone.app.hello(stranger)
    phone.call("login.options", code=403, peer=stranger)
    phone.call(
        "install.prove",
        {"candidate": phone.device, "proof": prove(signing_key(), hello)},
        403,
        peer=stranger,
    )
    phone.call(
        "install.prove",
        {"candidate": phone.device, "proof": prove(phone.key, hello)},
        410,
        peer=stranger,
    )
    proof = phone.reconnect()
    phone.call("install.prove", proof, 410)
    phone.call("login.finish", {"credential": {}}, 410)
    phone.call("login.options")
    phone.call("login.finish", {"credential": {}}, 403)
    phone.call("login.finish", {"credential": {}}, 410)
    phone.call("session.me", code=401)
    phone.mock_login(monkeypatch)
    me = phone.call("session.me")
    assert me["role"] == "mobile" and not {"session_id", "csrf", "token_hash"} & me.keys()
    first = phone.peer
    phone.reconnect()
    assert phone.call("session.me") == me
    phone.call("session.me", code=401, peer=first)
    with lab.store.tx(True) as db:
        user = one(db, "SELECT * FROM sessions WHERE device_id=?", phone.device)
        assert user["token_hash"] is None and user["audience"] == phone.app.cfg.app.origin
        assert user["expires_at"] - user["created_at"] == LIFETIME
        assert (
            one(db, "SELECT secret_hash FROM devices WHERE device_id=?", phone.device)[
                "secret_hash"
            ]
            is None
        )
        logout(db, phone.device)
    phone.call("session.me", code=401)


@pytest.mark.parametrize(
    "expire", ["idle", "absolute", "installation", "restart", "policy", "revoke", "disable"]
)
def test_lifetimes_and_invalidation(phone, lab, monkeypatch, expire):
    p = lab.project()
    phone.connect(monkeypatch, p)
    old = phone.call("session.me")
    with lab.store.tx(True) as db:
        row = one(db, "SELECT * FROM remote_installations")
        assert row["expires_at"] - row["last_login"] == INSTALL_MS
        if expire == "idle":
            db.execute(
                "UPDATE sessions SET created_at=?,last_active=? WHERE device_id=?",
                (now() - IDLE - 300, now() - IDLE, phone.device),
            )
        elif expire == "absolute":
            db.execute(
                "UPDATE sessions SET created_at=?,expires_at=? WHERE device_id=?",
                (now() - LIFETIME, now(), phone.device),
            )
        elif expire == "installation":
            db.execute("UPDATE remote_installations SET expires_at=?", (now(),))
    status = phone.status()
    if expire == "restart":
        phone.app = Mobile(phone.app.cfg)
        phone.app.status("online")
        phone.reconnect()
    if expire == "policy":
        lab.pc.post(
            "/remote/devices/" + phone.device + "/grants",
            status["version"],
            projects=phone.grants(p, notes=True),
        )
        phone.call("session.me", code=403)
        phone.reconnect()
    if expire == "revoke":
        lab.pc.post("/devices/" + phone.device + "/revoke", 1)
    if expire == "disable":
        lab.pc.post("/remote/disable", status["version"])
    if expire in ("installation", "revoke", "disable"):
        phone.call("session.me", code=403)
        with pytest.raises(Problem):
            phone.app.hello(Peer(phone.next_alias))
    else:
        phone.call("session.me", code=401)
        phone.mock_login(monkeypatch)
        assert phone.call("session.me")["device_id"] == old["device_id"]


def test_active_login_does_not_survive_backup(phone, lab, monkeypatch):
    phone.connect(monkeypatch, lab.project())
    before = phone.call("session.me")
    dest = lab.path / "archive"
    archive.offline(lab.store, dest)
    assert archive.verify(dest)["read_only"]
    with archive.readonly(dest) as db:
        for name in archive.REMOTE_CREDENTIALS:
            assert not db.execute("SELECT 1 FROM " + name).fetchone()
        assert not db.execute("SELECT 1 FROM sessions WHERE revoked_at IS NULL").fetchone()
    phone.reconnect()
    assert phone.call("session.me") == before


def test_emergency_stop_before_first_connection(lab, remote):
    state = lab.pc.get("/remote/status")
    assert state["state"] == "missing"
    lab.phone.post("/remote/disable", state["version"], code=403)
    lab.pc.post("/remote/disable", state["version"])
    assert lab.pc.get("/remote/status")["state"] == "disabled"
    with pytest.raises(Problem, match="remote_disabled"):
        Mobile(remote)


def test_replacement_gets_new_identifiers_without_old_session(phone, lab, monkeypatch):
    project = lab.project()
    phone.connect(monkeypatch, project)
    before = phone.call("session.me")
    saved, old_alias = phone.peer, phone.next_alias
    lab.pc.post("/devices/" + phone.device + "/revoke", 1)
    phone.key = signing_key()
    phone.connect(monkeypatch, project)
    assert before["device_id"] != phone.call("session.me")["device_id"]
    assert old_alias != phone.next_alias
    phone.call("session.me", code=403, peer=saved)
    with pytest.raises(Problem, match="installation_required"):
        phone.app.hello(Peer(old_alias))
    with lab.store.tx() as db:
        assert one(db, "SELECT count(*) AS n FROM remote_installations")["n"] == 1
        assert not db.execute(
            "SELECT 1 FROM sessions WHERE device_id=? AND revoked_at IS NULL",
            (before["device_id"],),
        ).fetchone()
