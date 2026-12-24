"""Private test client, ephemeral recipients and no external DNS or sends."""

import base64
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import http_ece
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from py_vapid import Vapid

from airm import notices, push
from airm.access import Boundary, create_device
from airm.api import build
from airm.common import Problem, decode, now
from airm.db import one, seq
from airm.files import atomic
from airm.private import TEST_ORIGIN
from tests.support import API, Client
from tests.test_conversations import Demo


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def point(public):
    return b64(
        public.public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
        )
    )


class Phone:
    receipt: dict
    ref: str

    def __init__(self, lab):
        self.signer = Vapid()
        self.signer.generate_keys()
        self.recipient = ec.generate_private_key(ec.SECP256R1())
        self.auth = os.urandom(16)
        pub = point(self.signer.public_key)
        self.body = {
            "endpoint": "https://web.push.apple.com/" + b64(os.urandom(32)),
            "consent": True,
            "application_key": pub,
            "keys": {"auth": b64(self.auth), "p256dh": point(self.recipient.public_key())},
        }
        self.boundary = Boundary(lab.store, TEST_ORIGIN, True, pub)
        atomic(lab.store.root / "secrets/subscriptions.key", Fernet.generate_key())
        self.app = build(self.boundary)
        self.client = Client(self.app, lab.mobile_secret, standalone=True)

    def subscribe(self):
        return self.client.post("/subscriptions", 0, **self.body, code=201)


@pytest.fixture
def service(lab):
    phone = Phone(lab)
    phone.receipt = phone.subscribe()
    d = Demo(lab)
    try:
        d.begin()
        d.waiting()
        with lab.store.tx() as db:
            phone.ref = one(db, "SELECT notice_id FROM notices WHERE request_id=?", d.rid)[
                "notice_id"
            ]
        yield phone, d
    finally:
        d.stop()


def test_moved_origin_does_not_forward_or_replace_an_old_subscription(service):
    f, d = service
    moved = Boundary(d.lab.store, TEST_ORIGIN + ":8443", True, f.boundary.push_key)
    new = Client(build(moved), d.lab.mobile_secret, standalone=True)

    def refuse(*_):
        pytest.fail("stale origin must not prepare a delivery")

    assert notices.dispatch(moved, refuse)
    status = new.get("/me")
    assert status["last_notice"]["state"] == "discarded"
    assert status["subscription"]["other_origin"]
    assert not f.client.get("/me")["subscription"]["other_origin"]
    assert not {"origin", "secret", "endpoint_hash", "key_hash"} & status["subscription"].keys()
    assert d.req()["delivery"] == "none" and d.marker() == "first\n"
    sub = status["subscription"]
    new.post("/subscriptions", status["subscriptions_version"], **f.body, code=409)
    new.post("/subscriptions/" + sub["subscription_id"] + "/revoke", sub["version"])
    assert not new.get("/me")["subscription"]


def test_subscriptions_and_private_auth(lab):
    f = Phone(lab)
    lab.phone.post("/subscriptions", 0, **f.body, code=403)
    browser = Client(f.app, lab.mobile_secret)
    browser.post("/subscriptions", 0, **f.body, code=403)
    browser.client.headers["x-airm-display"] = "standalone"
    browser.post("/subscriptions", 0, **f.body, code=401)
    del f.client.client.headers["x-airm-display"]
    f.client.post("/subscriptions", 0, **f.body, code=403)
    f.client.client.headers["x-airm-display"] = "standalone"
    f.client.post("/subscriptions", 0, **(f.body | {"consent": False}), code=403)
    f.client.post(
        "/subscriptions", 0, **(f.body | {"keys": {**f.body["keys"], "auth": "X"}}), code=422
    )
    receipt = f.subscribe()
    with lab.store.tx(True) as db:
        new_secret = create_device(db, "mobile", "different")[1]
    other = Client(f.app, new_secret, standalone=True)
    other.post("/subscriptions", 0, **f.body, code=409)
    other.post("/subscriptions/" + receipt["subscription_id"] + "/revoke", code=404)
    raw = lab.store.path.read_bytes()
    assert f.body["endpoint"].encode() not in raw
    assert f.body["keys"]["auth"].encode() not in raw
    for k in ["endpoint", "p256dh", "auth"]:
        assert k not in f.client.get("/me")["subscription"]
    f.client.post("/subscriptions/" + receipt["subscription_id"] + "/revoke")
    assert f.client.get("/me")["subscription"] is None
    assert f.client.get("/operations/" + receipt["op_id"])["state"] == "revoked"
    with lab.store.tx() as db:
        row = one(db, "SELECT * FROM subscriptions")
        assert row["secret"] is None and row["endpoint_hash"] is None


@pytest.mark.parametrize(
    "url",
    [
        "http://web.push.apple.com/x",
        "https://push.apple.com/x",
        "https://web.push.apple.com:443/x",
        "https://web.push.apple.com@localhost/x",
        "https://web.push.apple.com/x?y",
        "https://web.push.apple.com.evil/x",
        "https://localhost/x",
        "https://web.push.apple.com/../posting",
        "https://web.push.apple.com/a%2Fb",
        "https://web.push.apple.com/abc\n",
    ],
)
def test_endpoint(url):
    with pytest.raises(Problem, match="invalid_endpoint"):
        push.address(url)


@pytest.mark.parametrize(
    "other",
    [
        "127.0.0.1",
        "169.254.169.254",
        "::1",
        "::ffff:10.0.0.1",
        "10.0.0.1",
        "192.168.1.1",
        "224.0.0.1",
    ],
)
def test_mixed_dns_rejected(monkeypatch, other):
    monkeypatch.setattr(
        push.socket,
        "getaddrinfo",
        lambda *a, **kw: [(None, None, None, None, (ip, 443)) for ip in ["1.1.1.1", other]],
    )
    with pytest.raises(Problem, match="invalid_destination"):
        push.resolve("web.push.apple.com")


def test_sign_encrypt_and_reopen(service, monkeypatch):
    f, d = service
    sent = []
    monkeypatch.setattr(push, "resolve", lambda host: "1.1.1.1")

    def accept(host, ip, path, body, headers):
        sent.append((host, ip, path, body, headers))
        return 201

    monkeypatch.setattr(push, "post", accept)
    assert notices.dispatch(
        f.boundary, push.AppleTransport(f.signer, "mailto:test@example.invalid")
    )
    assert len(sent) == 1
    host, ip, path, body, headers = sent[0]
    assert ip == "1.1.1.1"
    assert host == "web.push.apple.com" and "https://" + host + path == f.body["endpoint"]
    assert headers["Authorization"].startswith("vapid t=")
    assert 0 < int(headers["TTL"]) <= 600 and headers["Content-Encoding"] == "aes128gcm"
    decrypted = http_ece.decrypt(
        body, private_key=f.recipient, auth_secret=f.auth, version="aes128gcm"
    )
    assert decode(decrypted) == {"ref": f.ref}
    assert f.client.get("/me")["last_notice"]["state"] == "accepted"
    link = "/notices/" + f.ref
    d.lab.pc.get(link, 404)
    with d.lab.store.tx(True) as db:
        secret = create_device(db, "mobile", "other")[1]
    Client(f.app, secret).get(link, 404)
    with d.lab.store.tx() as db:
        before = seq(db)
    for _ in range(2):
        assert f.client.get(link)["state"] == "pending"
        assert f.client.get("/requests/" + d.rid)["state"] == "pending"
    assert d.marker() == "first\n"
    with d.lab.store.tx() as db:
        assert before == seq(db)
    d.choose("decline")
    d.until(lambda: d.t()["state"] == "completed")
    assert f.client.get(link)["state"] == "declined"
    assert f.client.get("/requests/" + d.rid)["state"] == d.req()["state"]
    assert d.marker() == "first\n"
    assert not notices.dispatch(f.boundary, lambda *_: lambda ttl: 204)
    assert len(sent) == 1


@pytest.mark.parametrize(
    "collision", ["device", "subscription", "expiry", "resolved", "decision", "project"]
)
def test_recheck_after_preparation(service, collision):
    f, d = service
    sent = []

    def prepare(data, key):
        if collision == "device":
            d.lab.pc.post("/devices/" + f.client.auth["device_id"] + "/revoke")
        elif collision == "subscription":
            f.client.post("/subscriptions/" + f.receipt["subscription_id"] + "/revoke")
        elif collision == "decision":
            d.choose("decline")
        elif collision == "project":
            (d.lab.path / "P/AGENTS.md").write_text("changed")
        else:
            with d.lab.store.tx(True) as db:
                field = "expires_at" if collision == "expiry" else "closed_at"
                db.execute(f"UPDATE requests SET {field}=? WHERE request_id=?", (now() - 1, d.rid))
        return lambda ttl: sent.append(key) or 204

    assert notices.dispatch(f.boundary, prepare)
    assert not sent
    with d.lab.store.tx() as db:
        assert one(db, "SELECT state FROM notices")["state"] == "discarded"
        if collision == "device":
            assert not one(db, "SELECT secret FROM subscriptions")["secret"]
    if collision == "device":
        f.client.get("/me", 401)
        d.lab.phone.get("/me", 401)
        assert (
            f.client.client.post(
                API + "/sessions", json={"secret": d.lab.mobile_secret, "standalone": True}
            ).status_code
            == 401
        )


@pytest.mark.parametrize("code", [302, 410, 500, 0])
def test_delivery_failure_never_retries_or_decides(service, code):
    f, d = service
    gate = Barrier(2)
    calls = []

    def prepare(data, k):
        gate.wait(3)

        def send(ttl):
            calls.append(k)
            if not code:
                raise TimeoutError
            return code

        return send

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda _: notices.dispatch(f.boundary, prepare), [1, 2]))
    assert calls == [f.ref]
    assert not notices.dispatch(f.boundary, prepare)
    assert d.req()["state"] == "pending" and d.marker() == "first\n"
    assert f.client.get("/me")["last_notice"]["state"] == "failed"
    assert bool(f.client.get("/me")["subscription"]) == (code != 410)
    if code == 410:
        f.client.get("/notices/" + f.ref, 410)
