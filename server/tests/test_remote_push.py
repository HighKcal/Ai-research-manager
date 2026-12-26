"""An in-memory recipient and dispatcher. No Apple or DNS calls."""

import os
from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from airm import notices, private, push
from airm.common import Problem, encode, uid
from airm.db import one
from airm.files import atomic
from airm.remote.config import configured
from airm.remote.service import delivery_policy
from tests.remote_support import Phone
from tests.test_conversations import Demo
from tests.test_notices import b64, point


def subscription(key):
    return {
        "endpoint": "https://web.push.apple.com/" + b64(os.urandom(24)),
        "keys": {
            "auth": b64(os.urandom(16)),
            "p256dh": point(ec.generate_private_key(ec.SECP256R1()).public_key()),
        },
        "application_key": key,
        "consent": True,
        "op_id": uid(),
        "version": 0,
    }


def setup(lab, remote, monkeypatch, *projects):
    private.generate_keys(lab.store)
    contact = "mailto:test@example.invalid"
    settings = remote.options.model_copy(
        update={"allow_apple_push": True, "vapid_contact": contact}
    )
    atomic(lab.store.root / "secrets/remote.json", settings.model_dump_json().encode())
    cfg = configured(lab.store)
    assert delivery_policy(cfg, False)[1] is None
    local = replace(cfg, options=settings.model_copy(update={"rehearsal": True}))
    with pytest.raises(Problem, match="push_disabled"):
        delivery_policy(local, True)
    phone = Phone(lab, cfg, monkeypatch, send_push=True).connect(monkeypatch, *projects)
    info = phone.call("session.me")
    assert info["push_key"] and not info["subscription"] and contact not in encode(info)
    body = subscription(info["push_key"])
    phone.call("push.subscribe", {**body, "consent": False}, 403)
    phone.call("push.subscribe", {**body, "endpoint": "https://localhost/unavailable"}, 422)
    phone.call("push.subscribe", {**body, "application_key": "other"}, 403)
    phone.call("push.subscribe", body)
    assert phone.call("session.me")["subscription"]["state"] == "active"
    assert body["endpoint"] not in encode(phone.call("operation.read", {"op_id": body["op_id"]}))
    return phone


def test_recipient_is_scoped_before_scheduling(lab, remote, monkeypatch):
    with pytest.raises(Problem, match="push_disabled"):
        delivery_policy(remote, True)
    allowed = lab.project("permitted")
    phone = setup(lab, remote, monkeypatch, allowed)
    demo = Demo(lab)
    try:
        demo.begin()
        demo.waiting()
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM notices").fetchone()
        phone.call("notice.read", {"ref": uid()}, 404)
        assert not notices.dispatch(phone.app.boundary, lambda *_: pytest.fail("no reservation"))
    finally:
        demo.stop()


@pytest.mark.parametrize(
    "change", ["none", "project", "configuration", "policy", "origin", "device"]
)
def test_reservation_to_delivery_and_notice_open(lab, remote, monkeypatch, change):
    demo = Demo(lab)
    other = lab.project("other")
    try:
        phone = setup(lab, remote, monkeypatch, demo.p)
        demo.begin()
        original = demo.waiting()
        with lab.store.tx() as db:
            row = one(db, "SELECT * FROM notices")
            ref = row["notice_id"]
            assert row["request_id"] == demo.rid and row["state"] == "reserved"
        phone.call("notice.read", {"ref": ref}, 404)
        sent = []
        vpn = replace(phone.app.boundary, mode="vpn", origin=private.TEST_ORIGIN)
        assert not notices.dispatch(vpn, lambda *_: pytest.fail("no VPN forwarding"))
        with lab.store.tx() as db:
            assert one(db, "SELECT state FROM notices")["state"] == "reserved"

        def prepare(data, key):
            assert data["endpoint"].startswith("https://web.push.apple.com/") and ref == key
            if change == "project":
                with lab.store.tx(True) as db:
                    db.execute("UPDATE remote_grants SET root_version=999")
            if change == "origin":
                with lab.store.tx(True) as db:
                    db.execute("UPDATE subscriptions SET origin='https://old.invalid'")
            if change == "configuration":
                atomic(
                    lab.store.root / "secrets/remote.json",
                    remote.options.model_dump_json().encode(),
                )
            if change == "policy":
                lab.pc.post(
                    "/remote/devices/" + phone.device + "/grants",
                    phone.status()["version"],
                    projects=phone.grants(other),
                )
            if change == "device":
                lab.pc.post("/devices/" + phone.device + "/revoke", 1)

            def send(ttl):
                sent.append((key, ttl))
                return 201

            return send

        assert notices.dispatch(phone.app.boundary, prepare)
        assert not notices.dispatch(phone.app.boundary, prepare)
        assert len(sent) == (1 if change == "none" else 0)
        if change == "none":
            assert sent[0][0] == ref and sent[0][1] > 0
            for _ in range(2):
                view = phone.call("notice.read", {"ref": ref})
                assert view == {
                    k: original[k] for k in ("request_id", "state", "version", "project_id")
                }
            assert "last_notice" not in phone.call("session.me")
            item = phone.call("session.me")["subscription"]
            phone.call(
                "push.unsubscribe",
                {
                    "subscription_id": item["subscription_id"],
                    "op_id": uid(),
                    "version": item["version"],
                },
            )
            phone.call("notice.read", {"ref": ref}, 404)
            assert not phone.call("session.me")["subscription"]
        with lab.store.tx() as db:
            state = one(db, "SELECT state FROM notices")["state"]
            assert state == ("accepted" if change == "none" else "discarded")
        assert demo.req()["state"] == "pending" and demo.req()["delivery"] == "none"
        assert demo.marker() == "first\n"
    finally:
        demo.stop()


def test_real_web_push_encoder_is_intercepted(lab, remote, monkeypatch):
    demo = Demo(lab)
    try:
        phone = setup(lab, remote, monkeypatch, demo.p)
        demo.begin()
        demo.waiting()
        sent = []
        monkeypatch.setattr(push, "resolve", lambda _: "1.1.1.1")

        def accept(host, ip, path, body, headers):
            assert host == "web.push.apple.com"
            sent.append(body)
            return 201

        monkeypatch.setattr(push, "post", accept)
        transport = phone.app.transport
        assert transport is not None and notices.dispatch(phone.app.boundary, transport)
        assert len(sent) == 1 and demo.rid.encode() not in sent[0]
        with lab.store.tx(True) as db:
            db.execute("UPDATE remote_grants SET root_version=999")
            ref = one(db, "SELECT notice_id FROM notices")["notice_id"]
        phone.call("notice.read", {"ref": ref}, 404)
    finally:
        demo.stop()
