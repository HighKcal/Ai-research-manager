"""A distinct Unix socket and cookie audience. No real VPN or certificate configuration."""

import base64
import os
import re
import signal
import socket
import threading
from contextlib import contextmanager

import uvicorn
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from py_vapid import Vapid

from . import notices
from .access import Boundary
from .api import build
from .catalog import Input
from .common import Problem, digest, fingerprint, require
from .db import Store
from .push import AppleTransport, Prepare
from .secrets import create_secret, local_file, setting

TEST_ORIGIN = "https://airm.invalid"


class Options(Input):
    enabled: bool
    origin: str
    vpn_only_confirmed: bool
    tls_proxy_confirmed: bool
    allow_apple_push: bool = False
    vapid_contact: str = ""


def generate_keys(store: Store):
    """A separate, local operator command. Never print, replace or export either key."""
    with store.lock("maintenance", shared=True), store.lock("private"):
        folder = store.root / "secrets"
        with store.tx() as db:
            require(
                not db.execute("SELECT 1 FROM subscriptions WHERE state='active'").fetchone(),
                "active_subscriptions",
                409,
            )
        for name in ("vapid.pem", "subscriptions.key"):
            require(not os.path.lexists(folder / name), "already_configured", 409)
        signer = Vapid()
        signer.generate_keys()
        create_secret(folder / "vapid.pem", signer.private_pem())
        create_secret(folder / "subscriptions.key", Fernet.generate_key())


def push_credentials(store: Store, contact: str) -> tuple[str, AppleTransport, dict[str, str]]:
    require(
        len(contact) <= 254
        and re.fullmatch(
            r"mailto:[a-zA-Z0-9._+-]+@(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}",
            contact,
        ),
        "vapid_contact",
    )
    try:
        pem = local_file(store, "vapid.pem")
        private = serialization.load_pem_private_key(pem, password=None)
        require(
            isinstance(private, ec.EllipticCurvePrivateKey)
            and isinstance(private.curve, ec.SECP256R1),
            "vapid_key",
        )
        assert isinstance(private, ec.EllipticCurvePrivateKey)
        encryption_key = local_file(store, "subscriptions.key", 256)
        Fernet(encryption_key)
    except ValueError, OSError, TypeError, Problem, UnsupportedAlgorithm:
        raise Problem(403, "push_keys_invalid") from None
    hashes = {"vapid.pem": digest(pem), "subscriptions.key": digest(encryption_key)}
    point = private.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
    )
    public = base64.urlsafe_b64encode(point).rstrip(b"=").decode()
    transport = AppleTransport(Vapid(private), contact)
    return public, transport, hashes


def configured(store: Store, send_push: bool = False) -> tuple[Boundary, Prepare | None]:
    """A file change invalidates this listener until the operator explicitly restarts it."""
    config = setting(store, "private", "private_disabled")
    options = Options.model_validate(config)
    require(options.vpn_only_confirmed and options.tls_proxy_confirmed, "private_unverified", 403)
    transport = None
    public = None
    hashes = {}
    if send_push:
        require(options.allow_apple_push, "push_disabled", 403)
        public, transport, hashes = push_credentials(store, options.vapid_contact)

    disabled = threading.Event()
    expected = fingerprint(config)

    def permitted() -> bool:
        if disabled.is_set():
            return False
        try:
            if fingerprint(setting(store, "private", "private_disabled")) == expected and all(
                digest(local_file(store, name)) == value for name, value in hashes.items()
            ):
                return not disabled.is_set()
        except OSError, Problem, ValueError:
            pass
        disabled.set()
        return False

    return Boundary(store, options.origin, True, public, permitted), transport


@contextmanager
def delivery(policy: Boundary, transport: Prepare | None):
    stop = threading.Event()

    def loop():
        assert transport
        while not stop.is_set():
            try:
                active = notices.dispatch(policy, transport)
            except Problem, OSError:
                active = False
            stop.wait(0.1 if active else 1.0)

    if transport is None:
        require(not policy.push_key, "push_disabled", 409)
        yield
        return
    require(policy.mobile and policy.push_key, "push_disabled", 409)
    dispatcher = threading.Thread(target=loop, name="push")
    dispatcher.start()
    try:
        yield
    finally:
        stop.set()
        dispatcher.join()


def serve(policy: Boundary, transport: Prepare | None = None):
    require(
        policy.private
        and (policy.origin == TEST_ORIGIN or policy.permitted is not None)
        and policy.enabled(),
        "private_unverified",
        403,
    )
    store = policy.store
    with (
        store.lock("maintenance", shared=True),
        store.lock("private"),
        socket.socket(socket.AF_UNIX) as listener,
    ):
        with store.tx():
            pass
        path = store.root / "mobile.sock"
        # The proxy connects by the full path. Linux sun_path includes a trailing NUL.
        require(len(os.fsencode(path)) < 108, "private_socket_path_too_long")
        require(not os.path.lexists(path), "private_socket_exists", 409)
        listener.bind(str(path))
        identity = path.lstat()

        def finish(*_):
            # Uvicorn re-raises SIGTERM after a graceful drain. Unwind our private socket first.
            raise SystemExit(0)

        original = signal.signal(signal.SIGTERM, finish)
        try:
            path.chmod(0o600)
            listener.listen(64)
            server = uvicorn.Server(
                uvicorn.Config(
                    build(policy),
                    proxy_headers=False,
                    access_log=False,
                    server_header=False,
                    log_level="warning",
                )
            )
            with delivery(policy, transport):
                server.run(sockets=[listener])
        finally:
            signal.signal(signal.SIGTERM, original)
            if path.exists() and path.lstat().st_ino == identity.st_ino:
                path.unlink()
