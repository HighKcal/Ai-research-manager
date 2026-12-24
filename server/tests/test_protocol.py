import os
import subprocess
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest

from airm.common import Record, decode
from airm.isolate import simulator_command
from airm.protocol import Frames, ProtocolError, Scope, Stdio, identity

SCOPE = Scope("offline", "simulation", "simulation", "/work")


def test_simulation_sees_only_its_copy_and_runtime(tmp_path):
    work = tmp_path / "copy"
    work.mkdir()
    guard = tmp_path / "outside"
    guard.write_text("private marker")
    (work / "line.txt").write_text("first\n")
    command = simulator_command(work, "/work")
    # Probe the simulator's actual mounts and namespaces using a fixed test program.
    assert command.pop() == "/peer.py"
    probe = """
from pathlib import Path
import os, socket, sys
assert Path("/work/line.txt").read_text() == "first\\n"
assert not Path(sys.argv[1]).exists()
assert not any(Path(p).exists() for p in ("/home", "/run", "/dev/nvidia0"))
assert "AIRM_FIXTURE" not in os.environ
assert socket.if_nameindex() == [(1, "lo")]
try:
    Path("/outside").write_text("invalid")
except OSError:
    pass
else:
    raise AssertionError("outer filesystem writable")
"""
    subprocess.run(
        [*command, "-c", probe, str(guard)], env={"AIRM_FIXTURE": "test"}, check=True, timeout=5
    )
    assert guard.read_text() == "private marker"


def test_large_turn_crosses_a_small_pipe_once_without_losing_utf8(tmp_path):
    import fcntl
    import hashlib

    command = simulator_command(tmp_path, "/work")
    assert command.pop() == "/peer.py"
    probe = """
import sys, json, hashlib
for i, line in enumerate(sys.stdin.buffer):
    obj = json.loads(line)
    message = obj["params"]["input"][0]["text"]
    turn = {"status": "inProgress", "id": hashlib.sha256(message.encode()).hexdigest()}
    print(json.dumps({"id": obj["id"], "result": {"turn": turn}}), flush=True)
assert i == 0
"""
    peer = Stdio([*command, "-c", probe], "one")
    try:
        peer.thread = "test"
        fcntl.fcntl(peer.writer.fileno(), fcntl.F_SETPIPE_SZ, 4096)
        message = "소스와 지시\n" * 8192
        assert peer.begin(message) == hashlib.sha256(message.encode()).hexdigest()
    finally:
        status = peer.close()
    assert status == 0


def test_framing():
    parser = Frames()
    first = '{"method":"note","params":{"text":"ㄱ"}}\n'.encode()
    assert list(parser.feed(first[:-4])) == []
    assert list(parser.feed(first[-4:] + b'{"id":0,"result":{}}\n')) == [
        {"method": "note", "params": {"text": "ㄱ"}},
        {"id": 0, "result": {}},
    ]
    parser.eof()
    notice = {
        "method": "configWarning",
        "params": {"summary": "synthetic"},
        "emittedAtMs": 1798141200000,
    }
    from airm.common import encode

    assert list(parser.feed((encode(notice) + "\n").encode())) == [notice]
    assert (
        len(
            {
                identity("x", "client", 0),
                identity("x", "server", 0),
                identity("x", "client", "0"),
                identity("y", "client", 0),
            }
        )
        == 4
    )


@pytest.mark.parametrize(
    "bad",
    [
        b"{}",
        b'{"id":true,"result":{}}',
        b'{"id":0,"id":0,"result":{}}',
        b'{"method":"x","result":{}}',
        b'{"method":"x","jsonrpc":"2.0"}',
        b'{"id":1,"method":"x","emittedAtMs":100}',
        b'{"method":"x","emittedAtMs":true}',
        b'{"method":"x","emittedAtMs":9223372036854775808}',
        b'{"method":"x","params":{"a":NaN}}',
        b"\xff",
    ],
)
def test_fail_closed(bad):
    with pytest.raises(ProtocolError):
        list(Frames().feed(bad + b"\n"))
    parser = Frames()
    list(parser.feed(b'{"id":'))
    with pytest.raises(ProtocolError, match="truncated"):
        parser.eof()


def await_event(peer: Stdio, method: str) -> Record:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        msg = peer.event(0.2)
        if msg and msg["method"] == method:
            return msg
    raise AssertionError(method)


def test_bad_account_and_policy(tmp_path):
    for key in ["user", "workspace", "model", "cwd"]:
        peer = Stdio(simulator_command(tmp_path, "/work"), "e")
        try:
            with pytest.raises(ProtocolError, match="account_mismatch|effective_policy"):
                peer.initialize(Scope(**{**vars(SCOPE), key: "other"}))
                peer.start()
            assert peer.thread is None
        finally:
            assert peer.close() == 0


class ContractPeer(Stdio):
    """Validate captured frames against the installed stable schema if supplied."""

    schemas: ClassVar[dict[str, Any]] = {}
    methods: dict[Any, str]
    responses: ClassVar[dict[str, str]] = {
        "initialize": "v1/Initialize",
        "account/read": "v2/GetAccount",
        "configRequirements/read": "v2/ConfigRequirementsRead",
        "config/read": "v2/ConfigRead",
        "thread/start": "v2/ThreadStart",
        "turn/start": "v2/TurnStart",
        "turn/interrupt": "v2/TurnInterrupt",
        "turn/steer": "v2/TurnSteer",
        "thread/read": "v2/ThreadRead",
        "thread/turns/list": "v2/ThreadTurnsList",
        "thread/items/list": "v2/ThreadItemsList",
        "item/fileChange/requestApproval": "FileChangeRequestApproval",
        "item/tool/requestUserInput": "ToolRequestUserInput",
        "item/commandExecution/requestApproval": "CommandExecutionRequestApproval",
        "item/permissions/requestApproval": "PermissionsRequestApproval",
    }

    def validate(self, direction: str, data: Record):
        path = os.environ.get("AIRM_SCHEMA")
        if not path:
            return
        from jsonschema import Draft7Validator

        if "method" in data:
            schema = direction + ("Request" if "id" in data else "Notification")
            if "id" in data:
                self.methods[direction, data["id"]] = data["method"]
        else:
            origin = "Client" if direction == "Server" else "Server"
            schema = self.responses[self.methods[origin, data["id"]]] + "Response"
            data = data["result"]
        if schema not in self.schemas:
            self.schemas[schema] = Draft7Validator(
                decode((Path(path) / (schema + ".json")).read_text())
            )
        self.schemas[schema].validate(data)

    def send(self, obj):
        self.validate("Client", obj)
        super().send(obj)

    def _read(self, seconds):
        msg = super()._read(seconds)
        if msg:
            self.validate("Server", msg)
        return msg


@pytest.mark.parametrize(
    "scenario",
    [
        "allow",
        "decline",
        "/question",
        "/wait",
        "interrupt",
        "/disconnect",
        "/resolved",
        "/command",
        "/network",
        "/permissions",
    ],
)
def test_minimum_round_trip(tmp_path, scenario):
    work = tmp_path / "copy"
    work.mkdir()
    marker = work / "line.txt"
    marker.write_text("first\n")
    guard = tmp_path / "outside"
    guard.write_text("do not touch")
    peer = ContractPeer(simulator_command(work, "/work"), "test")
    peer.methods = {}
    try:
        peer.initialize(SCOPE)
        with pytest.raises(ProtocolError, match="already_initialized"):
            peer.initialize(SCOPE)
        thread = peer.start()
        turn = peer.begin(scenario)
        assert await_event(peer, "turn/started")["params"]["turn"]["id"] == turn
        if scenario == "/wait":
            peer.steer(turn, "approve is text")
        if scenario == "/question":
            question = await_event(peer, "item/tool/requestUserInput")
            peer.reply(question["id"], {"answers": {"format": {"answers": ["표"]}}})
        command = scenario in ("/command", "/network")
        msg = await_event(
            peer,
            "item/commandExecution/requestApproval"
            if command
            else "item/permissions/requestApproval"
            if scenario == "/permissions"
            else "item/fileChange/requestApproval",
        )
        assert marker.read_text() == "first\n"
        assert msg["params"]["turnId"] == turn
        assert msg["id"] == int(scenario == "/question")
        if scenario == "interrupt":
            peer.interrupt(turn)
        elif scenario == "/permissions":
            peer.reply(msg["id"], {"permissions": {}})
        else:
            peer.reply(
                msg["id"],
                {"decision": "decline" if scenario == "decline" or command else "accept"},
            )
        if scenario != "/disconnect":
            assert await_event(peer, "serverRequest/resolved")["params"]["requestId"] == msg["id"]
        if scenario in ("/disconnect", "/resolved"):
            with pytest.raises(ProtocolError, match="disconnected"):
                await_event(peer, "item/completed")
        else:
            assert (
                await_event(peer, "item/completed")["params"]["item"]["id"]
                == msg["params"]["itemId"]
            )
            assert await_event(peer, "turn/completed")["params"]["turn"]["status"] == (
                "interrupted" if scenario == "interrupt" else "completed"
            )
            records = list(peer.history(thread, True))
            assert len(records) == 1
            assert records[0]["entry"]["id"] == turn
        assert marker.read_text() == "first\n" + (
            "AIRM checked\n" if scenario in ("allow", "/wait", "/question") else ""
        )
        assert guard.read_text() == "do not touch"
    finally:
        assert peer.close() == 0
