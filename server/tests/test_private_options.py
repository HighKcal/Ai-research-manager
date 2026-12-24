"""The local operator, the installed app and the provider act independently."""

import stat

import pytest
from pydantic import ValidationError

from airm import notices
from airm.api import build
from airm.common import PLATFORM, Problem, decode, encode
from airm.db import Store, one
from airm.files import atomic
from airm.private import TEST_ORIGIN, configured, generate_keys, serve
from airm.push import AppleTransport, key
from tests.support import API, Client
from tests.test_conversations import Demo
from tests.test_notices import Phone, point


def options(**changes):
    data = decode((PLATFORM / "configs/private.example.json").read_bytes())
    return (
        data
        | {
            "enabled": True,
            "origin": TEST_ORIGIN,
            "vpn_only_confirmed": True,
            "tls_proxy_confirmed": True,
            "allow_apple_push": True,
            "vapid_contact": "mailto:tests@example.invalid",
        }
        | changes
    )


def configure(lab, **changes):
    path = lab.store.root / "secrets/private.json"
    atomic(path, encode(options(**changes)).encode())
    return path


def test_private_socket_and_keys_require_distinct_consent(lab):
    with pytest.raises(Problem, match="private_disabled"):
        configured(lab.store)
    path = configure(lab, enabled=False)
    with pytest.raises(Problem, match="private_disabled"):
        configured(lab.store)
    configure(lab, allow_apple_push=False)
    policy, transport = configured(lab.store)
    assert policy.private and not policy.push_key and transport is None
    with pytest.raises(Problem, match="push_disabled"):
        configured(lab.store, True)
    configure(lab)
    with pytest.raises(Problem, match="push_keys_invalid"):
        configured(lab.store, True)
    generate_keys(lab.store)
    for name in ("vapid.pem", "subscriptions.key"):
        assert stat.S_IMODE((path.parent / name).stat().st_mode) == 0o600
    with pytest.raises(Problem, match="already_configured"):
        generate_keys(lab.store)
    assert configured(lab.store)[1] is None
    policy, transport = configured(lab.store, True)
    assert isinstance(transport, AppleTransport)
    assert policy.push_key and policy.push_key == point(transport.signer.public_key)
    assert key(policy.push_key, 65)[0] == 4
    app = build(policy)
    mobile = Client(app, lab.mobile_secret, standalone=True)
    assert mobile.get("/me")["push_key"] == policy.push_key
    assert (
        mobile.client.post(API + "/sessions", json={"secret": lab.mobile_secret}).status_code == 403
    )
    configure(lab, allow_apple_push=False)
    mobile.get("/me", 403)
    configure(lab)
    assert not policy.enabled()
    assert configured(lab.store, True)[0].enabled()


def test_long_data_directory_explains_the_proxy_socket_limit(tmp_path):
    from airm.access import Boundary

    store = Store(tmp_path / ("연구" * 19))
    store.initialize()
    with pytest.raises(Problem, match="private_socket_path_too_long"):
        serve(Boundary(store, TEST_ORIGIN, True))
    assert not (store.root / "mobile.sock").exists()


def test_https_high_port_is_an_exact_session_audience(lab):
    from airm.access import Boundary

    origin = TEST_ORIGIN + ":8443"
    configure(lab, origin=origin, allow_apple_push=False)
    policy, transport = configured(lab.store)
    assert policy.origin == origin and transport is None
    mobile = Client(build(policy), lab.mobile_secret)
    assert mobile.get("/me")["private"]
    assert mobile.client.get(API + "/me", headers={"host": "airm.invalid"}).status_code == 403
    assert mobile.client.get(API + "/me", headers={"origin": TEST_ORIGIN}).status_code == 403
    assert mobile.client.get(API + "/me", headers={"host": "airm.invalid:9443"}).status_code == 403
    # HTTPS cookies do not distinguish ports. A copied token still belongs to the old origin.
    token = mobile.client.cookies[policy.cookie]
    for other in [TEST_ORIGIN, TEST_ORIGIN + ":9443"]:
        client = Client(build(Boundary(lab.store, other, True)), lab.mobile_secret)
        response = client.client.get(API + "/me", headers={"cookie": policy.cookie + "=" + token})
        assert response.status_code == 401


@pytest.mark.parametrize(
    "changes",
    [
        {"origin": "http://airm.invalid"},
        {"origin": "https://127.0.0.1"},
        {"origin": "https://airm.invalid/path"},
        {"origin": "https://airm.invalid:443"},
        {"origin": "https://airm.invalid:0"},
        {"origin": "https://airm.invalid:1023"},
        {"origin": "https://airm.invalid:65536"},
        {"origin": "https://airm.invalid:08443"},
        {"origin": "https://airm.invalid:"},
        {"origin": "https://airm.invalid:8443/path"},
        {"origin": "https://user@airm.invalid"},
        {"vpn_only_confirmed": False},
        {"tls_proxy_confirmed": False},
        {"tls_proxy_confirmed": 1},
        {"proxy_to_admin": True},
        {"vapid_contact": "mailto:a@b.invalid\nexample"},
        {"vapid_contact": "https://127.0.0.1"},
    ],
)
def test_private_config_rejects_unsafe_values(lab, changes):
    configure(lab, **changes)
    generate_keys(lab.store)
    with pytest.raises((Problem, ValidationError)):
        configured(lab.store, True)


@pytest.mark.parametrize("name", ["vapid.pem", "subscriptions.key", "private.json"])
def test_private_permissions_are_checked_again(lab, name):
    path = configure(lab)
    generate_keys(lab.store)
    policy, _ = configured(lab.store, True)
    (path.parent / name).chmod(0o644)
    assert not policy.enabled()
    with pytest.raises(Problem):
        configured(lab.store, True)


def test_pc_disables_after_prepare_before_dispatch(lab):
    phone = Phone(lab)
    configure(lab)
    atomic(lab.store.root / "secrets/vapid.pem", phone.signer.private_pem())
    policy, _ = configured(lab.store, True)
    phone.subscribe()
    demo = Demo(lab)
    sent = []
    try:
        demo.begin()
        demo.waiting()

        def prepare(data, ref):
            configure(lab, allow_apple_push=False)
            return lambda ttl: sent.append(ref) or 201

        assert notices.dispatch(policy, prepare)
        assert not sent and demo.req()["state"] == "pending"
        with lab.store.tx() as db:
            assert one(db, "SELECT state FROM notices")["state"] == "discarded"
        with pytest.raises(Problem, match="active_subscriptions"):
            generate_keys(lab.store)
    finally:
        demo.stop()
