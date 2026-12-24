"""Socket-only, test-only sender. Never permit DNS or any network connection."""

import os
import socket
from unittest.mock import patch

from py_vapid import Vapid

from airm import push
from airm.db import Store
from airm.files import atomic
from airm.private import configured, serve

ORIGIN = "https://phone.airm.invalid"
TEST_ORIGINS = (ORIGIN, ORIGIN + ":8443")


def main():
    os.umask(0o077)
    store = Store.configured()
    policy, transport = configured(store, True)
    if policy.origin not in TEST_ORIGINS or not policy.push_key or transport is None:
        raise SystemExit(2)
    public = policy.push_key
    count = 0

    def capture(host, ip, path, body, headers):
        nonlocal count
        assert host == "web.push.apple.com" and ip == "192.0.2.8"
        assert path.startswith("/mock-") and headers["Content-Encoding"] == "aes128gcm"
        auth = headers["Authorization"]
        assert Vapid.verify(auth) and auth.endswith("k=" + public)
        assert 0 < int(headers["TTL"]) <= 600
        count += 1
        atomic(store.root / f"delivery-{count}", body)
        return 410 if (store.root / "gone").exists() else 201

    with (
        patch.object(push, "resolve", return_value="192.0.2.8"),
        patch.object(push, "post", capture),
        patch.object(socket, "getaddrinfo", side_effect=AssertionError("unexpected DNS")),
        patch.object(
            socket, "create_connection", side_effect=AssertionError("external connection")
        ),
    ):
        serve(policy, transport)


if __name__ == "__main__":
    main()
