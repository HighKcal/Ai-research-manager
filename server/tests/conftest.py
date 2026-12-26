import pytest

from .support import make_lab


@pytest.fixture
def lab(tmp_path):
    return make_lab(tmp_path)


@pytest.fixture
def remote(lab):
    import secrets

    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    from airm.common import digest, uid
    from airm.remote.config import Release, Settings, configured, public_pin
    from airm.secrets import create_secret

    key = X25519PrivateKey.generate().private_bytes_raw()
    token = secrets.token_urlsafe(32).encode()
    app = Release(
        protocol_version=2,
        origin="https://airm-sample.web.app",
        relay="wss://room.user-example.workers.dev",
        release=uid(),
    )
    settings = Settings(enabled=True, app=app, pin=public_pin(key), credential_hash=digest(token))
    for name, data in (
        ("remote-x25519.key", key),
        ("remote-pc.key", token),
        ("remote.json", settings.model_dump_json().encode()),
    ):
        create_secret(lab.store.root / "secrets" / name, data)
    return configured(lab.store)
