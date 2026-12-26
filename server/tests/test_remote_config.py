"""Local-only checks of the release gate and bounded reconnect policy."""

from contextlib import asynccontextmanager
from dataclasses import replace
from threading import Event
from unittest.mock import MagicMock, create_autospec

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

from airm.common import Problem, uid
from airm.remote import channel


@pytest.mark.parametrize(
    "part,value",
    [
        ("origin", "https://localhost:8888"),
        ("origin", "https://airm-sample.firebaseapp.com"),
        ("origin", "https://airm-sample.web.app/"),
        ("relay", "wss://room.user-example.workers.dev/api"),
        ("relay", "ws://room.user-example.workers.dev"),
        ("relay", "wss://127.0.0.1:8443"),
    ],
)
def test_release_cannot_switch_destination(remote, part, value):
    remote.app.check(False)
    with pytest.raises(Problem, match="remote_origin"):
        remote.app.model_copy(update={part: value}).check(False)
    with pytest.raises(Problem, match="loopback_required"):
        remote.app.check(True)
    assert remote.credential not in repr(remote)
    assert not replace(remote, credential=uid()).current()
    key = remote.store.root / "secrets" / "remote-pc.key"
    key.chmod(0o644)
    assert not remote.current()


def test_release_failure_stops_before_socket(remote, monkeypatch):
    waits, states = [], []
    stop = create_autospec(Event, instance=True)
    stop.is_set.return_value = False
    stop.wait.side_effect = waits.append
    app = create_autospec(channel.Application, instance=True)
    app.status.side_effect = states.append

    def blocked(*args, **kwargs):
        pytest.fail("no PC socket before a verified release")

    def unavailable(self):
        raise Problem(503, "remote_unavailable")

    def moved(self):
        raise Problem(409, "release_changed")

    monkeypatch.setattr(channel.socket, "create_connection", blocked)
    monkeypatch.setattr(channel.Config, "check_release", unavailable)
    channel.run(remote, app, stop)
    assert [int(x) for x in waits] == [1, 2, 4, 8, 16, 30]
    assert states == ["offline"] * 7
    monkeypatch.setattr(channel.Config, "check_release", moved)
    channel.run(remote, app, stop)
    assert states[-1] == "blocked" and len(waits) == 6


@pytest.mark.parametrize("code,expected", [(429, "quota"), (403, "blocked"), (302, "blocked")])
def test_static_host_stops_without_fallback(remote, monkeypatch, code, expected):
    client = MagicMock()
    client.getresponse.return_value.status = code
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(channel.http.client, "HTTPSConnection", factory)
    monkeypatch.setattr(
        channel.socket, "create_connection", lambda *_a, **_k: pytest.fail("no socket")
    )
    app = create_autospec(channel.Application, instance=True)
    channel.run(remote, app, Event())
    factory.assert_called_once()
    client.request.assert_called_once_with(
        "GET", "/release.json", headers={"Cache-Control": "no-cache"}
    )
    client.close.assert_called_once()
    app.status.assert_called_once_with(expected)


@pytest.mark.parametrize(
    "code,expected",
    [(429, "quota"), (403, "blocked"), (410, "blocked"), (4029, "quota"), (4001, "blocked")],
)
def test_relay_denials_never_evict_another_pc_or_change_provider(
    remote, monkeypatch, code, expected
):
    app = create_autospec(channel.Application, instance=True)
    sock = MagicMock()
    monkeypatch.setattr(channel.Config, "check_release", lambda *_: None)
    monkeypatch.setattr(channel.socket, "create_connection", sock)
    reason = (
        InvalidStatus(Response(code, "", Headers()))
        if code < 1000
        else ConnectionClosedError(Close(code, ""), None)
    )
    connect = MagicMock(side_effect=reason)
    monkeypatch.setattr(channel, "connect", connect)
    stop = create_autospec(Event, instance=True)
    stop.is_set.return_value = False
    stop.wait.side_effect = lambda *_: pytest.fail("no immediate retry")
    channel.run(remote, app, stop)
    sock.assert_called_once()
    connect.assert_called_once()
    assert connect.call_args.args[0] == remote.app.relay + "/v2/" + remote.app.release
    tcp = sock.return_value.__enter__.return_value
    tcp.setblocking.assert_called_once_with(False)
    options = connect.call_args.kwargs
    assert options["sock"] is tcp and options["proxy"] is None
    assert options["ssl"].check_hostname and options["compression"] is None
    assert options["open_timeout"] == 8 and options["close_timeout"] == 2
    sock.return_value.__exit__.assert_called_once()
    app.status.assert_called_once_with(expected)


def test_pause_during_upgrade_closes_without_waiting_for_the_room(remote, monkeypatch):
    stop = Event()
    app = create_autospec(channel.Application, instance=True)
    socket = create_autospec(channel.ClientConnection, instance=True)
    closed = Event()

    @asynccontextmanager
    async def connecting(cfg):
        assert cfg is remote
        stop.set()
        try:
            yield socket
        finally:
            closed.set()

    monkeypatch.setattr(channel.Config, "check_release", lambda *_: None)
    monkeypatch.setattr(channel, "outgoing", connecting)
    channel.run(remote, app, stop)
    assert closed.is_set()
    socket.recv.assert_not_called()
    socket.send.assert_not_called()


def test_managed_installation_slows_down_then_stops(remote, monkeypatch):
    from airm.remote.config import Binding

    record = Binding(signer="1" * 64, machine="2" * 64, database=uid(), generation=uid())
    cfg = replace(remote, options=remote.options.model_copy(update={"binding": record}))
    app = create_autospec(channel.Application, instance=True)
    stop = create_autospec(Event, instance=True)
    stop.is_set.return_value = False
    stop.wait.return_value = False
    elapsed = []
    monkeypatch.setattr(channel.secrets, "randbelow", lambda n: 0)
    monkeypatch.setattr(channel.Config, "current", lambda _: True)

    def unavailable(_):
        elapsed.append(stop.wait.call_count)
        raise Problem(503, "remote_unavailable")

    monkeypatch.setattr(channel.Config, "check_release", unavailable)
    channel.run(cfg, app, stop)
    assert elapsed == [0, 1, 3, 7, 15, 31, 61, 181, 481, 1381]
    assert app.status.call_count == 10
    app.route.side_effect = [("", 0), Problem(403, "remote_disabled")]
    elapsed.clear()
    stop.reset_mock()
    channel.run(cfg, app, stop)
    assert elapsed == [0] and stop.wait.call_count == 1


def test_pc_stop_while_checking_static_site_prevents_reopening_room(remote, monkeypatch):
    from airm.api import disable_remote
    from airm.remote.service import Mobile

    mobile = Mobile(remote)

    def block(_):
        with remote.store.tx(True) as db:
            disable_remote(db)

    monkeypatch.setattr(channel.Config, "check_release", block)
    monkeypatch.setattr(
        channel.socket, "create_connection", lambda *_a, **_k: pytest.fail("PC blocked")
    )
    channel.run(remote, mobile, Event())
    with remote.store.tx() as db:
        assert db.execute("SELECT state FROM remote_control").fetchone()["state"] == "disabled"
