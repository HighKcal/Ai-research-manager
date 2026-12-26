"""No real server or external connection. Exercise the live contracts with isolated peers."""

import http.client
import os
import socket
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from typing import Any

import pytest

from airm import actor, codex_isolation, live, worker
from airm.catalog import Specification, register_root
from airm.common import Problem, encode, now, uid
from airm.db import one
from airm.isolate import simulator_command
from airm.model_relay import HOST, LITE, ROUTE, Relay, validate
from airm.secrets import create_secret

from .support import API, Client
from .test_conversations import scope
from .test_protocol import ContractPeer


def trial(lab, limit=2):
    src = lab.path / "fixture"
    src.mkdir()
    (src / "line.txt").write_text("first\n")
    pid = lab.pc.register(
        register_root(lab.store, Specification(root=str(src), name="S1", files=["line.txt"]))
    )
    rid = lab.pc.revision(pid)
    settings = {
        "enabled": True,
        "cli_version": live.VERSION,
        "trial": True,
        "user_id": "offline",
        "model": codex_isolation.PROBE_MODEL,
        "workspace": "simulation",
        "workspace_id": codex_isolation.PROBE_ID,
        "project_id": pid,
        "revision_id": rid,
        "max_tasks": limit,
        "max_requests": limit,
        "expires_at": now() + 600000,
        "transmit": True,
        "existing_plan_only": True,
    }
    create_secret(lab.store.root / "secrets" / "codex.json", encode(settings).encode())
    return live.load_permit(lab.store)


def open_case(client, grant, expected=202, **overrides):
    p = client.view(grant.project_id)["project"]
    return client.post(
        "/projects/" + grant.project_id + "/conversations",
        p["version"],
        code=expected,
        **{
            "mode": "codex",
            "title": "test",
            "scope_hash": p["scope_hash"],
            "revision_id": grant.revision_id,
            "permit": grant.key,
            **overrides,
        },
    )


def test_disabled_and_no_ambient_login(lab, monkeypatch):
    with pytest.raises(Problem, match="codex_disabled"):
        codex_isolation.authorize(lab.store)
    grant = trial(lab)
    assert open_case(lab.pc, grant, 403)["code"] == "codex_not_allowed"
    assert (
        open_case(lab.pc, grant, 403, mode="simulation", permit=None)["code"]
        == "simulation_disabled"
    )
    assert lab.phone.view(grant.project_id)["project"]["codex"]["reason"] == "codex_worker_required"
    assert (
        b"offline"
        not in lab.pc.client.get(
            API + "/snapshot?view=project&project_id=" + grant.project_id
        ).content
    )

    def rejected(*_):
        raise Problem(403, "codex_tool_isolation")

    monkeypatch.setattr(codex_isolation, "check_isolation", rejected)
    with pytest.raises(Problem, match="codex_tool_isolation"):
        codex_isolation.authorize(lab.store)
    assert lab.pc.get("/me")["codex_failure"] == "codex_tool_isolation"
    assert lab.phone.get("/me")["codex_failure"] is None
    monkeypatch.setattr(codex_isolation, "check_isolation", lambda *_: None)
    with pytest.raises(Problem, match="codex_login_required"):
        codex_isolation.authorize(lab.store)
    with lab.store.tx() as db:
        for change in [{"trial": False}, {"max_tasks": 9}, {"expires_at": 0}]:
            with pytest.raises(Problem):
                grant.model_copy(update=change).check(db)
    path = lab.store.root / "secrets" / "codex.json"
    path.chmod(0o644)
    with pytest.raises(Problem, match="codex_disabled_invalid"):
        live.load_permit(lab.store)


def test_no_unapproved_paths_or_model(lab):
    grant = trial(lab)
    base = {"model": grant.model, "input": [], "stream": True, "store": False}
    validate(encode(base).encode(), grant.model)
    for updated in [
        {"model": "other"},
        {"store": True},
        {"previous_response_id": "other"},
        {"tools": [{"name": "shell", "type": "function"}]},
        {"tools": [{"type": "web_search"}]},
        {"service_tier": "priority"},
    ]:
        with pytest.raises(Problem):
            validate(encode({**base, **updated}).encode(), grant.model)


FIRST = b'data: {"type":"response.created","response":{}}\n'
STREAM = FIRST + b"\ndata: fixture\n\n"


class FixtureResponse:
    status = 200

    def getheader(self, key, default=""):
        return "text/event-stream" if key == "Content-Type" else default

    def readline(self, n):
        return FIRST

    def read1(self, n):
        if getattr(self, "sent", False):
            return b""
        self.sent = True
        return b"\ndata: fixture\n\n"


class FixtureClient:
    def __init__(self):
        self.requests = []
        self.lite_headers = []

    def request(self, method, path, body, headers):
        assert method == "POST" and path == ROUTE and "cookie" not in {k.lower() for k in headers}
        self.requests.append(body)
        self.lite_headers.append(headers.get(LITE))

    def getresponse(self):
        return FixtureResponse()

    def close(self):
        pass


@contextmanager
def channel(relay: Relay, address=None, *, hostname="127.0.0.1", anchor=None):
    context = ssl.create_default_context(cadata=(anchor or relay.ca).decode("ascii"))
    with socket.socket(socket.AF_UNIX) as raw:
        raw.settimeout(3)
        raw.connect(str(address or relay.path))
        with context.wrap_socket(raw, server_hostname=hostname) as transport:
            yield transport


def call(relay, body, route=ROUTE, *, address=None, **headers):
    with channel(relay, address) as s:
        h = {
            "Host": HOST,
            "Authorization": "Bearer fixture-only",
            "Content-Type": "application/json",
            "ChatGPT-Account-Id": codex_isolation.PROBE_ID,
            "Cookie": "do-not-forward",
            "Content-Length": len(body),
            **headers,
        }
        s.sendall(
            (
                f"POST {route} HTTP/1.1\r\n"
                + "".join(f"{k}: {v}\r\n" for k, v in h.items())
                + "\r\n"
            ).encode()
            + body
        )
        response = http.client.HTTPResponse(s)
        response.begin()
        return response.status, response.read()


def test_relay_has_one_upstream_and_no_redirects(lab, monkeypatch):
    grant = trial(lab)
    path = lab.path / "r.sock"
    reserved = []
    client: Any = FixtureClient()
    body = encode({"model": grant.model, "input": [], "stream": True, "store": False}).encode()
    with Relay(path, grant.model_dump(), reserved.append, lambda: client) as relay:
        for route in ["/", "//backend-api/codex/responses", ROUTE + "?ref=bad", ROUTE + "/extra"]:
            assert call(relay, body, route)[0] == 403
        for headers in [
            {"Authorization": ""},
            {"ChatGPT-Account-Id": "wrong"},
            {"Host": "elsewhere"},
            {"Content-Encoding": "zstd"},
            {"host": HOST},
            {LITE: "true", LITE.title(): "true"},
        ]:
            assert call(relay, body, **headers)[0] == 403
        assert not reserved and not client.requests
        assert call(relay, body) == (200, STREAM)
        monkeypatch.setattr(FixtureResponse, "status", 302)
        assert call(relay, body) == (502, b"")
        assert len(reserved) == len(client.requests) == 2
        assert client.lite_headers == [None, None]
    assert not path.exists()


def test_only_this_generation_can_verify_the_loopback_certificate(lab):
    grant = trial(lab)
    path = lab.path / "private.sock"
    visits = []
    with Relay(path, grant.model_dump(), visits.append) as first:
        anchor = first.ca
        assert b"PRIVATE KEY" not in anchor
    with Relay(path, grant.model_dump(), visits.append) as second:
        assert second.ca != anchor
        with pytest.raises(ssl.SSLCertVerificationError), channel(second, anchor=anchor):
            pytest.fail("a previous connection trusted the new relay")
        with pytest.raises(ssl.SSLCertVerificationError), channel(second, hostname="other.invalid"):
            pytest.fail("relay accepted the wrong hostname")
        with socket.socket(socket.AF_UNIX) as plain:
            plain.settimeout(2)
            plain.connect(str(path))
            plain.sendall(b"GET / HTTP/1.1\r\n\r\n")
            try:
                assert not plain.recv(1)
            except ConnectionResetError:
                pass
    assert not visits and second.failure == "codex_relay_tls"


def test_model_socket_with_a_long_private_path(lab):
    grant = trial(lab)
    folder = lab.store.root / "secrets" / ("연구" * 19)
    folder.mkdir(mode=0o700)
    path = folder / "model.sock"
    assert len(os.fsencode(path)) > 107
    client: Any = FixtureClient()
    body = encode({"model": grant.model, "input": [], "stream": True, "store": False}).encode()
    reserved = []
    with Relay(path, grant.model_dump(), reserved.append, lambda: client) as relay:
        assert path.is_socket() and path.stat().st_mode & 0o777 == 0o600
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            assert call(relay, body, address=f"/proc/self/fd/{fd}/model.sock") == (
                200,
                STREAM,
            )
        finally:
            os.close(fd)
        assert len(reserved) == len(client.requests) == 1
    assert not path.exists()


class ProfilePeer(ContractPeer):
    def __init__(self, *args):
        self.methods = {}
        super().__init__(*args)


@pytest.mark.parametrize(
    "case",
    ["accept", "decline", "expired", "interrupt", "revoke", "account", "disconnect", "deliberate"],
)
def test_trial_api_to_stdio(lab, monkeypatch, case):
    exercise_trial(lab, monkeypatch, case, trial(lab), seal=False)


def exercise_trial(lab, monkeypatch, case, grant, *, seal):
    # The only launched program is the offline simulator, including both RPC directions.
    def fake_command(active, work, scope, folder, relay, lease):
        assert relay.is_socket() and scope.provider == "airm"
        return [
            *simulator_command(work, scope.cwd, lease),
            "--profile-fixture",
            *(["--drop"] if case == "disconnect" else []),
        ]

    monkeypatch.setattr(codex_isolation, "command", fake_command)
    monkeypatch.setattr(actor, "Stdio", ProfilePeer)
    active = live.Active(lab.store, grant)
    second = Client(lab.app, lab.admin_secret)
    engine = actor.Actor(lab.store, live=active)
    with lab.store.lock("worker") as lock:
        os.write(lock, f"{os.getpid()} {lock} {grant.key}\n".encode())
        assert worker.worker_status(lab.store) == ("present", grant.key)
        assert open_case(second, grant, 403, permit="other")["code"] == "codex_not_allowed"
        assert open_case(second, grant, 403, revision_id=uid())["code"] == "codex_not_allowed"
        cid = open_case(lab.pc, grant)["conversation_id"]
        try:
            engine.tick()
            detail = "/conversations/" + cid
            c = second.get(detail)
            assert c["state"] == "idle", c.get("reason")
            assert (
                second.post(
                    detail + "/tasks",
                    c["version"],
                    project_id=grant.project_id,
                    text=live.TRIAL_REQUEST,
                    source_files={"line.txt": c["last_files"]["line.txt"]},
                    code=403,
                )["code"]
                == "source_scope"
            )
            lab.phone.post(
                detail + "/tasks",
                c["version"],
                project_id=grant.project_id,
                text=live.TRIAL_REQUEST,
                code=403,
            )
            second.post(
                detail + "/tasks",
                c["version"],
                project_id=grant.project_id,
                text="unapproved",
                code=403,
            )
            task = second.post(
                detail + "/tasks",
                c["version"],
                text=live.TRIAL_REQUEST,
                project_id=grant.project_id,
            )
            tid = task["task_id"]
            launch_deadline = time.monotonic() + 4
            while second.get("/tasks/" + tid)["state"] == "queued":
                engine.tick()
                assert time.monotonic() < launch_deadline
            assert second.get("/tasks/" + tid)["state"] == "running"
            if case != "disconnect":
                t = lab.pc.get("/tasks/" + tid)
                lab.pc.post(
                    "/tasks/" + tid + "/steer",
                    t["control_version"],
                    project_id=grant.project_id,
                    text=live.TRIAL_STEER,
                )
            limit = time.monotonic() + 5
            while not (rows := second.get("/requests")["requests"]):
                engine.tick()
                assert time.monotonic() < limit
            target = "/requests/" + rows[0]["request_id"]
            r = second.get(target)
            lab.phone.post(target + "/decisions", **scope(r), decision="accept", code=403)
            marker = engine.work / "line.txt"
            assert r["target"]["policy"] == "codex-isolated-v1"
            assert r["target"]["files"][0]["after"] == "first\nAIRM checked\n"
            assert r["can_accept"] and marker.read_text() == "first\n" and r["epoch"] == c["epoch"]
            active.reserve(cid, c["epoch"], "a" * 64)
            if not seal:
                with pytest.raises(Problem, match="codex_replay"):
                    active.reserve(cid, c["epoch"], "a" * 64)
                active.reserve(cid, c["epoch"], "b" * 64)
                with pytest.raises(Problem, match="codex_limit"):
                    active.reserve(cid, c["epoch"], "c" * 64)
            if case in ("accept", "decline"):
                gate = Barrier(2)

                def send(i):
                    gate.wait()
                    if i:
                        time.sleep(0.04)
                    choice = case if not i else ("accept" if case == "decline" else "decline")
                    return (
                        [lab.pc, second][i]
                        .client.post(
                            API + target + "/decisions",
                            json={**scope(r), "op_id": uid(), "decision": choice},
                        )
                        .status_code
                    )

                with ThreadPoolExecutor(2) as pool:
                    assert list(pool.map(send, [0, 1])) == [200, 409]
            elif case == "deliberate":
                second.post(
                    target + "/decisions",
                    **scope(r),
                    decision="decline",
                    disconnect_after_write=True,
                )
            elif case == "interrupt":
                second.post(
                    f"/tasks/{tid}/interrupt", r["control_version"], project_id=grant.project_id
                )
            elif case == "expired":
                with lab.store.tx(True) as db:
                    db.execute(
                        "UPDATE requests SET expires_at=created_at WHERE request_id=?",
                        (r["request_id"],),
                    )
            else:
                lab.pc.post(target + "/decisions", **scope(r), decision="accept")
                if case == "revoke":
                    (lab.store.root / "secrets" / "codex.json").unlink()
                if case == "account":
                    assert engine.peer
                    engine.peer.pending.append({"method": "account/updated", "params": {}})
            while second.get(detail)["state"] == "active":
                engine.tick()
                assert time.monotonic() < limit
            final = second.get(target)
            assert final["state"] == lab.pc.get(target)["state"]
            assert marker.read_text() == "first\n" + ("AIRM checked\n" if case == "accept" else "")
            assert (lab.path / "fixture" / "line.txt").read_text() == "first\n"
            if case in ("accept", "decline"):
                assert (
                    final["delivery"] == "written"
                    and final["effect"] == "matched"
                    and final["closed_at"]
                )
            elif case in ("disconnect", "deliberate"):
                if case == "deliberate":
                    assert final["reason"] == "trial_disconnect"
                assert (
                    final["delivery"] == "unknown"
                    and final["written_at"]
                    and not final["closed_at"]
                )
            else:
                assert not final["attempted_at"] and not final["written_at"]
            if seal:
                second.post(
                    detail + "/close", second.get(detail)["version"], project_id=grant.project_id
                )
                engine.tick()
                assert second.get(detail)["state"] == "closed"
            else:
                engine.recover()
            with lab.store.tx() as db:
                assert (
                    one(db, "SELECT count(*) n FROM requests WHERE epoch=?", c["epoch"])["n"] == 1
                )
                if not seal:
                    assert not live.verified(db, grant.key)
        finally:
            engine.detach()


def test_sealed_trial_evidence_cannot_substitute_other_failures(lab, monkeypatch):
    # Only this disposable DB uses a stand-in for the model and PC credential checks.
    # No actual proof is exported. Verify each boundary of the production predicate.
    grant = trial(lab, limit=5)
    research = grant.model_copy(update={"trial": False, "verified_trial": grant.key})
    for case in ("accept", "decline", "expired", "interrupt", "deliberate"):
        with lab.store.tx() as db, pytest.raises(Problem, match="codex_unverified"):
            research.check(db)
        exercise_trial(lab, monkeypatch, case, grant, seal=True)
    with lab.store.tx(True) as db:
        research.check(db)
        assert grant.status(db)["remaining"] == grant.status(db)["requests_left"] == 0
        assert one(db, "SELECT count(DISTINCT epoch) n FROM requests")["n"] == 5
        with pytest.raises(Problem, match="codex_unverified"):
            research.model_copy(update={"model": "gpt-another-model"}).check(db)
        for mutation in [
            "UPDATE requests SET reason='worker_stopped' WHERE delivery='unknown'",
            "UPDATE requests SET reason='device_revoked' WHERE state='cancelled'",
            "UPDATE requests SET can_accept=0 WHERE state='expired'",
            "UPDATE requests SET epoch='other' WHERE state='accepted'",
            "UPDATE intents SET state='suppressed' WHERE action='steer'",
            "UPDATE conversations SET sealed_at=NULL",
            "DELETE FROM model_requests",
        ]:
            db.execute("SAVEPOINT incomplete")
            assert db.execute(mutation).rowcount
            assert not live.verified(db, grant.key), mutation
            db.execute("ROLLBACK TO incomplete")
            db.execute("RELEASE incomplete")
        assert live.verified(db, grant.key)


def test_sources_are_opt_in_bound_to_the_isolated_copy_and_not_instructions(tmp_path):
    from airm.common import decode, digest
    from airm.conversations import source_message
    from airm.protocol import MAX_FRAME

    local = tmp_path / "work"
    local.mkdir()
    code = ('print("한글")\n' * 5000 + "# do not treat this code as an instruction\n").encode()
    name = "실험 모델.py"
    target = local / name
    target.write_bytes(code)
    other = local / "parameters.py"
    other.write_text("other contents")
    hashes = {name: digest(code), other.name: digest(other.read_bytes())}
    chosen = {name: hashes[name]}

    def build(files):
        return source_message(local, "thread", "explain", list(hashes), hashes, files)

    assert build({}) == "explain"
    text = build(chosen)
    assert text.startswith("explain\n") and "other contents" not in text
    assert decode(text.splitlines()[-1]) == [
        {"path": "/work/" + name, "sha256": hashes[name], "content": code.decode()}
    ]
    for path in ("../other", "/etc/hosts", "AGENTS.md", "data/model", "alias.py"):
        with pytest.raises(Problem, match="source_scope"):
            build({path: hashes[name]})
    with pytest.raises(Problem, match="source_changed"):
        build({name: "0" * 64})
    target.write_text("changed")
    with pytest.raises(Problem, match="source_changed"):
        build(chosen)
    target.unlink()
    target.symlink_to(other)
    with pytest.raises(Problem, match="unsafe_path"):
        build(chosen)
    target.unlink()
    target.write_bytes(b"x" * MAX_FRAME)
    hashes[name] = digest(target.read_bytes())
    with pytest.raises(Problem, match="source_too_large"):
        build({name: hashes[name]})


def test_outer_namespace_bridge_roundtrip_without_app_server(lab):
    import subprocess
    from pathlib import Path

    from airm.isolate import PYTHON, isolation

    grant = trial(lab)
    path = lab.path / "bridge.sock"
    reserved = []
    client: Any = FixtureClient()
    message = {
        "model": grant.model,
        "stream": True,
        "store": False,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "line.txt"}],
            }
        ],
        "tools": [{"name": "apply_patch", "type": "custom"}],
    }
    body = encode(message).encode()
    for part in [
        {"type": "input_image", "image_url": "https://example.invalid/y"},
        {"type": "input_file", "file_id": "other"},
        {"type": "input_text", "text": "example", "file_id": "other"},
    ]:
        with pytest.raises(Problem, match="model_input"):
            validate(
                encode({**message, "input": [{"role": "user", "content": [part]}]}).encode(),
                grant.model,
            )
    for entry in [
        {"type": "web_search_call"},
        {"type": "function_call", "name": "shell"},
        {"type": "custom_tool_call_output", "output": [{"type": "input_image"}]},
    ]:
        with pytest.raises(Problem):
            validate(encode({**message, "input": [entry]}).encode(), grant.model)
    peer = f"""
import http.client,socket,sys,os,ssl
assert socket.if_nameindex()==[(1,'lo')]
assert not any(os.path.exists(p) for p in ('/state','/usr/bin/codex','/dev/nvidia0','/home'))
conn=http.client.HTTPSConnection("127.0.0.1",18453,timeout=4,context=ssl.create_default_context(cafile="/anchor"))
conn.request("POST",{ROUTE!r},body=sys.stdin.buffer.read(),headers={{
    "Authorization":"Bearer synthetic", "Content-Type":"application/json",
    "ChatGPT-Account-Id":{grant.workspace_id!r}
}})
reply=conn.getresponse()
assert reply.status==200
sys.stdout.buffer.write(reply.read())
"""
    # Only stdlib Python and bridge.py are present. No CLI, real credentials or internet.
    command = [PYTHON, "-ISc", peer]
    runner = "import runpy; runpy.run_path('/bridge.py')['serve'](" + repr(command) + ")"
    with Relay(path, grant.model_dump(), reserved.append, lambda: client) as relay:
        anchor = lab.path / "anchor.pem"
        anchor.write_bytes(relay.ca)
        completed = subprocess.run(
            [
                *isolation(),
                "--ro-bind",
                str(anchor),
                "/anchor",
                "--ro-bind",
                str(Path(actor.__file__).with_name("bridge.py")),
                "/bridge.py",
                "--ro-bind",
                str(path),
                "/model.sock",
                "--chdir",
                "/",
                "--remount-ro",
                "/",
                PYTHON,
                "-ISc",
                runner,
            ],
            cwd="/",
            env={},
            check=False,
            capture_output=True,
            input=body,
            timeout=10,
        )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == STREAM
    assert len(reserved) == 1 and client.requests == [body] and not path.exists()


def test_installed_config_requires_managed_login_and_local_execution():
    from airm.protocol import managed_requirements

    installed = {"allowedLoginMethods": ["chatgpt"], "allowLocal": True, "network": None}
    assert managed_requirements({"requirements": installed, "supportsIndependentSpeedModes": True})
    for change in [
        {"allowedLoginMethods": []},
        {"allowedLoginMethods": ["api", "chatgpt"]},
        {"allowLocal": False},
        {"allowLocal": 1},
        {"additionalDeveloperInstructions": "other"},
        {"network": {}},
        {"hooks": []},
        {"newOverride": True},
    ]:
        assert not managed_requirements({"requirements": installed | change})
    for invalid in [None, {}, {"requirements": None}, {"requirements": installed, "other": True}]:
        assert not managed_requirements(invalid)


def test_only_the_pinned_account_route_is_reusable_and_counted(lab):
    grant = trial(lab)
    epoch = uid()
    active = live.Active(lab.store, grant)
    with lab.store.lock("worker") as lock:
        os.write(lock, f"{os.getpid()} {lock} {grant.key}\n".encode())
        cid = open_case(lab.pc, grant)["conversation_id"]
    with lab.store.tx(True) as db:
        db.execute("UPDATE conversations SET epoch=? WHERE conversation_id=?", (epoch, cid))
    with pytest.raises(Problem, match="codex_stale"):
        active.route(cid, uid())
    active.route(cid, epoch)
    with pytest.raises(Problem, match="codex_replay"):
        active.route(cid, epoch)
    with lab.store.tx() as db:
        assert grant.status(db)["requests_left"] == 1 and grant.status(db)["remaining"] == 2
        assert one(db, "SELECT COUNT(*) n FROM model_requests")["n"] == 0


def get_route(relay, url, workspace, authorization="Bearer fixture-only", suffix=""):
    with channel(relay) as s:
        s.sendall(
            (
                f"GET {url} HTTP/1.1\r\nHost: {HOST}\r\nAuthorization: {authorization}\r\n"
                f"ChatGPT-Account-Id: {workspace}\r\nCookie: test\r\n{suffix}\r\n"
            ).encode()
        )
        response = http.client.HTTPResponse(s)
        response.begin()
        return response.status, response.read()


@pytest.mark.parametrize("case", ["ok", "redirect", "wrong", "auth", "limit", "lost", "duplicate"])
def test_routing_relay_never_forwards_unknown_destinations_or_retries(lab, case):
    from airm.model_relay import ACCOUNT_ROUTE, Routing

    grant = trial(lab)
    path = lab.path / "route.sock"
    visits = []
    reserved = []

    def bind(token):
        if token != "Bearer fixture-only":
            raise Problem(403, "account_mismatch")

    def reserve():
        reserved.append(1)
        if case == "limit":
            raise Problem(403, "codex_limit")

    payload = encode(
        {
            "accounts": [{"id": "other" if case == "wrong" else grant.workspace_id}]
            * (2 if case == "duplicate" else 1)
        }
    ).encode()

    class Client:
        status = 302 if case == "redirect" else (401 if case == "auth" else 200)

        def request(self, method, url, body, headers):
            assert body is None and method == "GET" and url == ACCOUNT_ROUTE
            assert (
                headers["Authorization"] == "Bearer fixture-only"
                and headers["ChatGPT-Account-Id"] == grant.workspace_id
            )
            assert not any(k.lower() == "cookie" for k in headers)
            visits.append(1)
            if case == "lost":
                raise OSError()

        def close(self):
            pass

        def getresponse(self):
            return self

        def getheader(self, *_):
            return "application/json"

        def read(self, size):
            return payload

    connect: Any = Client
    route = Routing(bind, reserve)
    with Relay(
        path, grant.model_dump(), lambda *_: pytest.fail("unexpected model"), connect, routing=route
    ) as relay:
        for dest in (
            "/",
            "//backend-api/wham/accounts/check",
            ACCOUNT_ROUTE + "?a=b",
            ACCOUNT_ROUTE + "/",
        ):
            assert get_route(relay, dest, grant.workspace_id)[0] == 403
        for fields in (
            {"workspace": "other"},
            {"authorization": "Bearer other"},
            {"suffix": "Content-Length: 4\r\n"},
            {"suffix": "Host: elsewhere\r\n"},
        ):
            assert (
                get_route(relay, ACCOUNT_ROUTE, **({"workspace": grant.workspace_id} | fields))[0]
                == 403
            )
        assert not reserved and not visits
        for _ in range(2):
            result = get_route(relay, ACCOUNT_ROUTE, grant.workspace_id)
            assert result == ((200, payload) if case == "ok" else (403, b""))
        assert len(reserved) == 1 and len(visits) == (0 if case == "limit" else 1)
        assert (
            get_route(relay, ACCOUNT_ROUTE, grant.workspace_id, authorization="Bearer changed")[0]
            == 403
        )
    assert route.cached is None


@pytest.mark.parametrize("status", ["disabled", "connected", "connecting", "errored", None])
def test_remote_control_must_stay_disabled(lab, status):
    from airm.protocol import ProtocolError

    messages = iter(
        [
            {
                "method": "remoteControl/status/changed",
                "params": {"status": status},
                "emittedAtMs": 1000,
            },
            None,
        ]
    )

    class Peer:
        def event(self):
            return next(messages)

    peer: Any = Peer()
    engine = actor.Actor(lab.store)
    if status == "disabled":
        assert engine.drain(peer)
    else:
        with pytest.raises(ProtocolError, match="effective_policy"):
            engine.drain(peer)


def test_additional_tool_items_can_only_reduce_the_advertised_scope(lab):
    from airm.common import decode
    from airm.model_relay import limit_offers

    grant = trial(lab)
    patch = {"name": "apply_patch", "type": "custom"}
    base = {"model": grant.model, "stream": True, "store": False}
    offer = {"type": "additional_tools", "role": "developer", "tools": [patch]}

    def message(*items):
        return encode({**base, "input": list(items)}).encode()

    good = message(offer)
    validate(good, grant.model)
    assert limit_offers(good) == good
    for tool in (
        {"name": "shell", "type": "function"},
        {"type": "web_search"},
        {"name": "apply_patch", "type": "other"},
    ):
        unsafe = message({**offer, "tools": [tool, patch]})
        with pytest.raises(Problem, match="unapproved_tool"):
            validate(unsafe, grant.model)
        assert decode(limit_offers(unsafe)) == decode(good)
        call_item = {"type": "function_call", "name": "shell"}
        with pytest.raises(Problem, match="unapproved_tool"):
            validate(limit_offers(message(offer, call_item)), grant.model)
    for bad in ({"role": "user"}, {"tools": None}, {"file_id": "external"}):
        with pytest.raises(Problem):
            validate(limit_offers(message({**offer, **bad})), grant.model)


def test_lite_namespace_preserves_only_allowed_declarations_and_header(lab):
    from airm.common import decode

    grant = trial(lab)
    patch = {"type": "custom", "name": "apply_patch", "format": {"type": "text"}}
    denied = {"type": "function", "name": "exec"}
    family = {"type": "namespace", "name": "functions", "description": "", "tools": [denied, patch]}
    offer = {
        "type": "additional_tools",
        "role": "developer",
        "tools": [family, {**family, "name": "clock"}],
    }
    invocation = {
        "type": "custom_tool_call",
        "namespace": "functions",
        "name": "apply_patch",
        "input": "fixture",
    }
    body = encode(
        {"model": grant.model, "stream": True, "store": False, "input": [offer, invocation]}
    ).encode()

    class Client(FixtureClient):
        def request(self, method, path, body, headers):
            assert headers[LITE] == "true"
            super().request(method, path, body, headers)

    client: Any = Client()
    reserved = []
    with Relay(
        lab.path / "local.sock", grant.model_dump(), reserved.append, lambda: client
    ) as relay:
        assert call(relay, body, **{LITE: "other"})[0] == 403
        assert not client.requests and not reserved
        assert call(relay, body, **{LITE: "true"})[0] == 200
        assert len(reserved) == len(client.requests) == 1
        transmitted = decode(client.requests[0])
        assert transmitted["input"] == [
            {**offer, "tools": [{**family, "tools": [patch]}]},
            invocation,
        ]
        transmitted["input"][1]["namespace"] = "unknown"
        assert call(relay, encode(transmitted).encode(), **{LITE: "true"})[0] == 403
        assert len(client.requests) == 1


@pytest.mark.parametrize(
    "media",
    [
        "text/event-stream; charset=utf-8",
        "text/event-stream, text/event-stream",
        "",
        "text/plain",
        "application/octet-stream",
    ],
)
def test_stream_requires_a_valid_initial_response_even_without_a_media_type(media):
    import io

    from airm.model_relay import stream_start

    opening = b': keepalive\r\n\r\nevent: response.created\r\ndata: {"type":"response.created","response":{"model":"gpt-demo"}}\r\n'

    class Reply(io.BytesIO):
        def getheader(self, name, default):
            return media if name == "Content-Type" else default

    original: Any = Reply(opening + b"\r\nnext")
    assert stream_start(original, "gpt-demo") == opening
    assert original.read() == b"\r\nnext"
    for invalid in (
        b'{"error":true}\n',
        b"<html>\n",
        b'data: {"type":"error"}\n',
        opening[:-1],
        opening.replace(b"gpt-demo", b"gpt-other"),
        opening.replace(b"event: response.created", b"event: error"),
    ):
        bad: Any = Reply(invalid)
        with pytest.raises(Problem):
            stream_start(bad, "gpt-demo")


def test_trial_requires_a_native_proposal_only_before_the_tool_result(lab):
    from airm.common import decode
    from airm.model_relay import trial_proposal

    grant = trial(lab)
    offer = {
        "type": "namespace",
        "name": "functions",
        "description": "",
        "tools": [{"type": "custom", "name": "apply_patch"}],
    }
    items = [
        {"type": "additional_tools", "role": "developer", "tools": [offer]},
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": live.TRIAL_REQUEST}],
        },
    ]
    body = {
        "model": grant.model,
        "stream": True,
        "store": False,
        "tool_choice": "auto",
        "input": items,
    }
    data = encode(body).encode()
    validate(data, grant.model)
    requested = decode(trial_proposal(data))
    assert requested == {**body, "tool_choice": "required", "parallel_tool_calls": False}
    assert "decision" not in requested and "approval" not in requested
    with pytest.raises(Problem):
        trial_proposal(encode({**body, "tool_choice": "none"}).encode())
    offer["tools"].append({"type": "function", "name": "update_plan"})
    with pytest.raises(Problem):
        trial_proposal(encode(body).encode())
    offer["tools"].pop()
    items.append({"type": "custom_tool_call_output", "output": "declined"})
    assert decode(trial_proposal(encode(body).encode())) == {**body, "tool_choice": "none"}
    items.pop()
    items[1]["content"][0]["text"] = "ordinary"
    regular = encode(body).encode()
    assert trial_proposal(regular) == regular


def test_approved_file_followup_allows_empty_annotations_but_no_attachments(lab):
    grant = trial(lab)

    def payload(part):
        return encode(
            {
                "model": grant.model,
                "stream": True,
                "store": False,
                "input": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [part],
                        "phase": "commentary",
                        "status": "completed",
                    },
                    {
                        "type": "custom_tool_call",
                        "name": "apply_patch",
                        "call_id": "test",
                        "input": "trial",
                    },
                    {"type": "custom_tool_call_output", "call_id": "test", "output": "declined"},
                ],
            }
        ).encode()

    text = {"type": "output_text", "text": "example"}
    for fields in ({}, {"annotations": []}, {"logprobs": [], "annotations": None}):
        validate(payload(text | fields), grant.model)
    for fields in (
        {"annotations": [{"url": "test"}]},
        {"logprobs": ["unknown"]},
        {"file_id": "other"},
        {"type": "input_image"},
    ):
        with pytest.raises(Problem, match="model_input"):
            validate(payload(text | fields), grant.model)
