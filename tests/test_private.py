"""Separate, socket-only private listener. No VPN/certificate or remote device needed."""

import stat
import time

import httpx

from airm.common import uid
from airm.private import TEST_ORIGIN
from tests.support import API


def test_local_proxy_boundary_and_cleanup(lab, services):
    proc = services.spawn("proxy-check")
    services.active["proxy-check"] = proc
    path = lab.store.root / "mobile.sock"
    end = time.monotonic() + 10
    while not path.exists():
        assert proc.poll() is None and time.monotonic() < end
        time.sleep(0.03)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with httpx.Client(
        transport=httpx.HTTPTransport(uds=str(path)),
        base_url="http://airm.invalid",
        headers={
            "Origin": TEST_ORIGIN,
            "x-forwarded-for": "127.0.0.1",
            "forwarded": "for=127.0.0.1",
        },
    ) as remote:
        assert remote.post(API + "/sessions", json={"secret": lab.admin_secret}).status_code == 401
        r = remote.post(API + "/sessions", json={"secret": lab.mobile_secret})
        assert r.status_code == 201
        assert all(
            value in r.headers["set-cookie"]
            for value in ["__Host-airm", "Secure", "HttpOnly", "SameSite=strict", "Path=/"]
        )
        remote.headers.update(
            {"cookie": r.headers["set-cookie"].split(";")[0], "x-csrf-token": r.json()["csrf"]}
        )
        me = remote.get(API + "/me")
        assert me.status_code == 200 and me.json()["private"] and not me.json()["push_key"]
        assert remote.get(API + "/snapshot?view=admin").status_code == 403
        assert remote.get(API + "/me", headers={"host": "127.0.0.1:8741"}).status_code == 403
        assert remote.get(API + "/me", headers={"origin": services.origin}).status_code == 403
        admin = lab.pc.auth["device_id"]
        assert (
            remote.post(
                API + "/devices/" + admin + "/revoke", json={"op_id": uid(), "version": 1}
            ).status_code
            == 403
        )
        assert (
            remote.post(
                API + "/projects",
                json={"op_id": uid(), "version": 0, "root_id": "x", "scope_hash": "s"},
            ).status_code
            == 403
        )
        assert remote.get(API + "/original?path=x").status_code == 403
        assert "access-control-allow-origin" not in me.headers
        assert remote.get("/").status_code == 200
        assert (
            remote.get(
                API + "/me",
                headers={"cookie": "__Host-airm=" + lab.pc.client.cookies["airm_loopback"]},
            ).status_code
            == 401
        )
        old = r.json()["session_id"]
        assert (
            remote.post(API + "/sessions", json={"secret": lab.mobile_secret}).json()["session_id"]
            != old
        )
        assert remote.get(API + "/me").status_code == 401
    services.stop("proxy-check")
    assert not path.exists()


def test_configured_socket_without_delivery(lab, services):
    from tests.private_service import ORIGIN
    from tests.test_private_options import configure

    assert services.spawn("private").wait(6) == 2
    path = configure(lab, origin=ORIGIN, allow_apple_push=False)
    assert services.spawn("private", "--send-push").wait(6) == 2
    proc = services.spawn("private")
    services.active["private"] = proc
    socket = lab.store.root / "mobile.sock"
    end = time.monotonic() + 10
    while not socket.exists():
        assert proc.poll() is None and time.monotonic() < end
        time.sleep(0.03)
    with httpx.Client(
        transport=httpx.HTTPTransport(uds=str(socket)),
        base_url=ORIGIN.replace("https:", "http:"),
        headers={"Origin": ORIGIN},
    ) as remote:
        r = remote.post(API + "/sessions", json={"secret": lab.mobile_secret})
        assert r.status_code == 201
        remote.headers["cookie"] = r.headers["set-cookie"].split(";")[0]
        me = remote.get(API + "/me")
        assert me.status_code == 200 and me.json()["private"] and not me.json()["push_key"]
        assert remote.post(API + "/logout", json={"op_id": uid(), "version": 1}).status_code == 403
        assert remote.get(API + "/snapshot?view=admin").status_code == 403
        path.chmod(0o644)
        assert remote.get(API + "/me").status_code == 403
    services.stop("private")
    assert not socket.exists()
