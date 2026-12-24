"""Boundary checks with Python as the only peer. No CLI, account, internet or App Server."""

import fcntl
import select
import socket
import subprocess
import time
import tomllib
from pathlib import Path

import pytest

from airm import codex_isolation as iso
from airm.common import Problem, encode
from airm.db import Store
from airm.isolate import PYTHON
from airm.protocol import VERSION


def test_offline_checks_are_separate_from_starting_the_server(lab, monkeypatch):
    calls = []
    monkeypatch.setattr(iso, "check_binary", lambda: None)

    def capture(command, **opts):
        args = command[command.index(iso.PEER) + 1 :] if iso.PEER in command else []
        assert opts["env"] == {"OUTER_SECRET": "fixture"} and opts["stdin"] == subprocess.DEVNULL
        calls.append(args)
        data = b"ok\n"
        if args and args[0] == "app-server":
            assert args == ["app-server", "--print-startup-config", "--strict-config"]
            data = encode(
                {
                    "appServerVersion": VERSION,
                    "configRequirements": {
                        "requirements": {"allowedLoginMethods": ["chatgpt"], "allowLocal": True}
                    },
                }
            ).encode()
        return subprocess.CompletedProcess(command, 0, stdout=data, stderr=b"")

    monkeypatch.setattr(iso.subprocess, "run", capture)
    iso.check_isolation(lab.store)
    assert len(calls) == 4 and calls[0] == []
    assert calls[2][:4] == ["sandbox", "-P", "airm", "--"] and calls[3][:2] == ["sandbox", "--"]
    assert all("--stdio" not in args for args in calls)
    profile = tomllib.loads(iso.configuration(iso.PROBE_MODEL, iso.PROBE_ID))
    assert profile["shell_environment_policy"] == {"inherit": "none", "set": {"PATH": "/usr/bin"}}
    assert profile["default_permissions"] == "airm" and not profile["features"]["shell_tool"]
    assert profile["agents"] == {"enabled": False} and "multi_agent" not in profile["features"]
    assert profile["chatgpt_base_url"] == "https://127.0.0.1:18453/backend-api"
    assert (
        profile["model_providers"]["airm"]["base_url"]
        == "https://127.0.0.1:18453/backend-api/codex"
    )
    permissions = profile["permissions"]["airm"]
    assert permissions["network"] == {"enabled": False}
    for path in (":root", "/state", "/tmp", "/lease", "/model.sock"):
        assert permissions["filesystem"][path] == "deny"
    assert permissions["filesystem"]["/work"] == "read"


def test_long_data_directory_does_not_prevent_the_offline_probe(tmp_path, monkeypatch):
    store = Store(tmp_path / ("연구" * 19))
    store.initialize()
    assert len(bytes(store.root)) > 107
    monkeypatch.setattr(iso, "check_binary", lambda: None)

    def stop_before_cli(cmd, **kwargs):
        # The listener must already be in place for the first, Python-only check.
        assert iso.PEER not in cmd
        assert len(list((store.root / "secrets").glob("*/mock.sock"))) == 1
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"unshare: denied")

    monkeypatch.setattr(iso.subprocess, "run", stop_before_cli)
    with pytest.raises(Problem, match="codex_namespace_denied"):
        iso.check_isolation(store)
    assert not list((store.root / "secrets").iterdir())


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (b"unshare: Operation not permitted", "codex_namespace_denied"),
        (b"setup failed", "codex_outer_isolation"),
    ],
)
def test_namespace_denied_stops_before_cli_or_login(lab, monkeypatch, failure, expected):
    calls = []
    monkeypatch.setattr(iso, "check_binary", lambda: None)

    def denied(cmd, **opts):
        calls.append(cmd)
        assert iso.PEER not in cmd and "app-server" not in cmd
        return subprocess.CompletedProcess(cmd, 1, stderr=failure, stdout=b"")

    monkeypatch.setattr(iso.subprocess, "run", denied)
    with pytest.raises(Problem, match=expected):
        iso.check_isolation(lab.store)
    assert len(calls) == 1 and not list((lab.store.root / "secrets").iterdir())
    iso.report(lab.store, expected)
    assert lab.pc.get("/me")["codex_failure"] == expected
    assert lab.phone.get("/me")["codex_failure"] is None


def locked(path):
    with path.open("rb+") as f:
        try:
            fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


@pytest.mark.parametrize("stop", ["exit", "kill", "owner"])
def test_synthetic_peer_lifetime_and_mounts(tmp_path, monkeypatch, stop):
    monkeypatch.setattr(iso, "CLI", Path(PYTHON))
    work = tmp_path / "work"
    work.mkdir()
    (work / "line.txt").write_text("first\n")
    lease = tmp_path / "lease"
    lease.touch(mode=0o600)
    auth = tmp_path / "canary"
    auth.write_text("synthetic")
    config = tmp_path / "config"
    config.write_text("# synthetic")
    relay = tmp_path / "fake.sock"
    code = """import os,sys,socket,time
from pathlib import Path
assert socket.if_nameindex()==[(1,'lo')]
assert Path('/state/auth.json').read_text()=='synthetic'
assert not os.access('/state/auth.json',os.W_OK) and not os.access('/',os.W_OK)
assert Path('/work/line.txt').read_text()=='first\\n'
assert not list(Path('/dev').glob('nvidia*')) and not Path('/home').exists()
assert not Path('/run').exists() and not Path('/etc').exists()
assert 'FAKE_SECRET' not in os.environ
assert all(int(s.split()[1],16)==0 for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('Cap'))
assert not any((Path('/proc/self/fd')/str(n)).exists() for n in range(3,64))
print('ready',flush=True)
if sys.argv[1]=='exit':
    assert os.read(0,1)==b'1'
else:
    time.sleep(5)
    Path('/work/stray').touch()
"""
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(relay))
        sock.listen(1)
        cmd = iso.base(work, "/work", config, auth, relay, lease=lease) + iso.bridged(
            "-ISc", code, stop
        )
        if stop == "owner":
            # Simulate a hard worker exit. Its stdio stays open in this test,
            # so EOF cannot be the reason the isolated process disappeared.
            host = """import os,sys,subprocess
args=sys.argv[1:]
args[3]=str(os.getpid())
worker=subprocess.Popen(args)
os.read(0,1)
os._exit(42)
"""
            cmd = [PYTHON, "-ISc", host, *cmd]
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={"FAKE_SECRET": "canary"},
            cwd="/",
        ) as proc:
            try:
                assert proc.stdout and proc.stdin
                assert (
                    select.select([proc.stdout], [], [], 4)[0]
                    and proc.stdout.readline() == b"ready\n"
                )
                assert locked(lease)
                if stop == "kill":
                    proc.kill()
                else:
                    proc.stdin.write(b"1")
                    proc.stdin.flush()
                assert proc.wait(3) == {"kill": -9, "owner": 42, "exit": 0}[stop]
                assert select.select([proc.stdout], [], [], 2)[0] and not proc.stdout.read(1)
                until = time.monotonic() + 1
                while locked(lease) and time.monotonic() < until:
                    time.sleep(0.01)
                assert not locked(lease)
                assert not select.select([sock], [], [], 0)[0]
                assert sorted(work.iterdir()) == [work / "line.txt"]
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(3)


def test_namespace_routes_only_to_the_fixture_socket(tmp_path, monkeypatch):
    monkeypatch.setattr(iso, "CLI", Path(PYTHON))
    work = tmp_path / "work"
    work.mkdir()
    lease = tmp_path / "lease"
    lease.touch(mode=0o600)
    config = tmp_path / "config"
    auth = tmp_path / "auth"
    config.write_text("fake")
    auth.write_text("synthetic")
    relay = tmp_path / "model.sock"
    script = """import socket
with socket.create_connection(('127.0.0.1',18453),timeout=3) as channel:
    channel.sendall(b'local canary')
    assert channel.recv(32)==b'fixture reply'
print('ok')
"""
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(relay))
        listener.settimeout(5)
        listener.listen(1)
        args = iso.base(work, "/work", config, auth, relay, lease=lease)
        with subprocess.Popen(
            args + iso.bridged("-ISc", script),
            env={},
            cwd="/",
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        ) as proc:
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(3)
                assert connection.recv(32) == b"local canary"
                connection.sendall(b"fixture reply")
            assert proc.communicate(timeout=4)[0] == b"ok\n" and proc.returncode == 0
            assert not locked(lease)


def test_offline_catalog_keeps_the_exact_model_and_requires_direct_patch():
    from airm.common import decode

    selected = {
        "slug": "gpt-demo",
        "tool_mode": "code_mode_only",
        "use_responses_lite": True,
        "experimental_supported_tools": ["clock"],
        "apply_patch_tool_type": "freeform",
        "base_instructions": "fixture",
        "context_window": 42,
    }
    source = encode({"models": [{"slug": "other"}, selected]}).encode()
    catalog = iso.direct_catalog(source, "gpt-demo")
    assert decode(catalog) == {
        "models": [{**selected, "tool_mode": "direct", "experimental_supported_tools": []}]
    }
    for invalid in [
        [],
        [selected, selected],
        [{**selected, "slug": "gpt-other"}],
        [{**selected, "use_responses_lite": False}],
        [{**selected, "apply_patch_tool_type": None}],
    ]:
        with pytest.raises(Problem, match="codex_catalog"):
            iso.direct_catalog(encode({"models": invalid}).encode(), "gpt-demo")
    config = tomllib.loads(iso.configuration("gpt-demo", iso.PROBE_ID, catalog=True))
    assert config["model_catalog_json"] == "/state/models.json" and config["model"] == "gpt-demo"
    namespace = {
        "type": "namespace",
        "name": "functions",
        "description": "",
        "tools": [{"name": "exec", "type": "custom"}, {"name": "apply_patch", "type": "custom"}],
    }
    items = [
        {"type": "additional_tools", "role": "developer", "tools": [namespace]},
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "offline"}],
            "internal_chat_message_metadata_passthrough": {"provenance": "fixture"},
        },
    ]
    iso.check_offers(encode(items).encode(), "gpt-demo")
    namespace["tools"] = [{"name": "exec", "type": "custom"}]
    with pytest.raises(Problem):
        iso.check_offers(encode(items).encode(), "gpt-demo")
