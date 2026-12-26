"""One reader and one writer, owned by the conversation actor. No automatic retries."""

import os
import select
import subprocess
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from .common import Record, decode, encode

VERSION = "0.180.0-alpha.5.1"
MAX_FRAME = 2 * 1024 * 1024
type RpcId = str | int


class ProtocolError(Exception):
    pass


def check(condition: object, reason: str = "invalid_frame") -> None:
    if not condition:
        raise ProtocolError(reason)


def identity(epoch: str, direction: Literal["client", "server"], key: RpcId) -> tuple:
    check(type(key) is str or type(key) is int and -(2**63) <= key < 2**63, "rpc_id")
    return epoch, direction, type(key).__name__, key


class Frames:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes) -> Iterator[Record]:
        self.buffer.extend(data)
        while (offset := self.buffer.find(b"\n")) != -1:
            check(0 < offset <= MAX_FRAME)
            try:
                msg = decode(self.buffer[:offset].decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                raise ProtocolError("invalid_json") from exc
            del self.buffer[: offset + 1]
            check(isinstance(msg, dict) and "jsonrpc" not in msg)
            if "id" in msg:
                identity("", "server", msg["id"])
            if "method" in msg:
                check(isinstance(msg["method"], str) and msg["method"])
                if "emittedAtMs" in msg:
                    # Stable ServerNotification has an optional int64 timestamp.
                    # Neither RPC identity nor expiration is derived from this clock.
                    stamp = msg["emittedAtMs"]
                    check("id" not in msg and type(stamp) is int and 0 <= stamp < 2**63)
                check(set(msg) <= {"id", "method", "params", "emittedAtMs"})
                check(isinstance(msg.get("params", {}), dict))
            else:
                check(set(msg) in ({"id", "result"}, {"id", "error"}))
                check(isinstance(msg.get("result", msg.get("error")), dict))
            yield msg
        check(len(self.buffer) <= MAX_FRAME)

    def eof(self) -> None:
        check(not self.buffer, "truncated_frame")


@dataclass(frozen=True)
class Scope:
    user: str
    workspace: str | None
    model: str
    cwd: str
    instructions: tuple[str, ...] = ()
    provider: str = "openai"
    workspace_id: str | None = None
    plan_type: str | None = None


def managed_requirements(result: object) -> bool:
    """Match the effective local-only policy reported by this build's offline config check."""
    if not isinstance(result, dict) or set(result) - {
        "requirements",
        "supportsIndependentSpeedModes",
    }:
        return False
    requirements = result.get("requirements")
    if not isinstance(requirements, dict):
        return False
    return (
        requirements.get("allowedLoginMethods") == ["chatgpt"]
        and requirements.get("allowLocal") is True
        and all(
            value is None
            for key, value in requirements.items()
            if key not in {"allowedLoginMethods", "allowLocal"}
        )
    )


def text_input(text: str) -> list[Record]:
    return [{"type": "text", "text": text}]


class Stdio:
    """A private child only. Stdout bytes are framed once, never put in the web log."""

    def __init__(self, command: list[str], epoch: str):
        self.epoch = epoch
        self.child = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={},
            cwd="/",
            bufsize=0,
        )
        assert self.child.stdin and self.child.stdout
        self.reader = self.child.stdout
        self.writer = self.child.stdin
        os.set_blocking(self.writer.fileno(), False)
        self.frames = Frames()
        self.pending: deque[Record] = deque()
        self.ready: deque[Record] = deque()
        self.serial = 0
        self.initialized = False
        self.thread: str | None = None
        self.scope: Scope | None = None

    def send(self, obj: Record) -> None:
        data = (encode(obj) + "\n").encode()
        check(len(data) <= MAX_FRAME)
        # One writer and one newline per RPC. A nonblocking pipe only guarantees
        # an atomic write up to PIPE_BUF. Never repeat any part of a failed frame.
        fd = self.writer.fileno()
        deadline = time.monotonic() + 10
        for start in range(0, len(data), select.PIPE_BUF):
            chunk = data[start : start + select.PIPE_BUF]
            remaining = deadline - time.monotonic()
            check(remaining > 0 and select.select([], [fd], [], remaining)[1], "write_timeout")
            check(os.write(fd, chunk) == len(chunk), "partial_write")

    def _read(self, seconds: float) -> Record | None:
        if not self.ready and select.select([self.reader], [], [], seconds)[0]:
            data = os.read(self.reader.fileno(), 65536)
            if not data:
                self.frames.eof()
                raise ProtocolError("disconnected")
            self.ready.extend(self.frames.feed(data))
        return self.ready.popleft() if self.ready else None

    def event(self, seconds: float = 0) -> Record | None:
        obj = self.pending.popleft() if self.pending else self._read(seconds)
        if obj:
            check("method" in obj, "unmatched_response")
        return obj

    def call(self, method: str, params: Record | None, timeout: float = 10) -> Record:
        key = self.serial
        self.serial += 1
        self.send({"method": method, "params": params, "id": key})
        end = time.monotonic() + timeout
        while (remaining := end - time.monotonic()) > 0:
            msg = self._read(remaining)
            if msg is None:
                continue
            if "method" in msg:
                check(len(self.pending) < 2048, "event_overflow")
                self.pending.append(msg)
                continue
            check(identity(self.epoch, "client", msg["id"]) == identity(self.epoch, "client", key))
            check("result" in msg, "rpc_error")
            return msg["result"]
        raise ProtocolError("response_timeout")

    def account(self, scope: Scope, *, initial: bool = False) -> None:
        # Workspace discovery has its own timeout in this build. Do not
        # retransmit an RPC merely because the remote check was slow.
        result = self.call("account/read", {"refreshToken": False}, timeout=18)
        account = result.get("account") or {}
        check(
            result.get("requiresOpenaiAuth") is True
            and result.get("userId") == scope.user
            and scope.user
            and (scope.workspace or (scope.workspace is None and scope.workspace_id))
            and account.get("type") == "chatgpt"
            and account.get("workspaceName") == scope.workspace
            and (scope.plan_type is None or account.get("planType") == scope.plan_type),
            "account_mismatch",
        )
        if initial and scope.workspace_id:
            # This build can finish routing during the first account/read.
            # Only a single readiness notice preceding that verified reply is
            # covered by it. Later changes are handled by Actor.drain.
            updates = [m for m in self.pending if m["method"] == "account/updated"]
            if updates:
                notice = updates[0]
                details = notice.get("params", {})
                check(
                    len(updates) == 1
                    and "id" not in notice
                    and details.get("reason") == "workspaceRoutingReady"
                    and details.get("authMode") == "chatgpt"
                    and details.get("planType") == account.get("planType")
                    and set(details) <= {"reason", "authMode", "planType"},
                    "account_changed",
                )
                self.pending.remove(notice)

    def initialize(self, scope: Scope) -> None:
        check(not self.initialized, "already_initialized")
        info = self.call(
            "initialize",
            {
                "clientInfo": {"name": "airm", "version": "0.1.0"},
                "capabilities": {"experimentalApi": False},
            },
        )
        check(info.get("platformOs") == "linux" and info.get("userAgent"), "platform")
        self.send({"method": "initialized"})
        self.initialized = True
        self.account(scope, initial=True)
        requirements = self.call("configRequirements/read", None)
        check(
            managed_requirements(requirements)
            if scope.workspace_id
            else requirements.get("requirements") in (None, {}),
            "unverified_requirements",
        )
        if scope.workspace_id:
            check(info.get("codexHome") == "/state", "codex_home_mismatch")
            config = self.call("config/read", {"cwd": scope.cwd, "includeLayers": False})["config"]
            check(
                config.get("model") == scope.model
                and config.get("model_provider") == scope.provider
                and config.get("approval_policy") == "on-request"
                and config.get("approvals_reviewer") == "user"
                and config.get("forced_chatgpt_workspace_id") == scope.workspace_id
                and config.get("forced_login_method") == "chatgpt"
                and config.get("web_search") == "disabled",
                "codex_config_mismatch",
            )
        self.scope = scope

    def start(self) -> str:
        scope = self.scope
        if scope is None or self.thread is not None:
            raise ProtocolError("thread_state")
        # The stable RPC has no named profile field. The live launcher pins it in
        # its isolated, read-only config and runs a separate offline tool probe.
        result = self.call(
            "thread/start",
            {
                "cwd": scope.cwd,
                "model": scope.model,
                "modelProvider": scope.provider,
                "approvalPolicy": "on-request",
                "approvalsReviewer": "user",
            },
        )
        thread = result["thread"]
        policy = result.get("sandbox", {})
        check(
            result.get("cwd") == thread.get("cwd") == scope.cwd
            and result.get("model") == scope.model
            and result.get("modelProvider") == thread.get("modelProvider") == scope.provider
            and result.get("approvalPolicy") == "on-request"
            and result.get("approvalsReviewer") == "user"
            and policy.get("type") == "readOnly"
            and policy.get("networkAccess", False) is False
            and thread["cliVersion"] == VERSION
            and tuple(result.get("instructionSources", ())) == scope.instructions
            and thread["status"]["type"] == "idle"
            and not thread["turns"]
            and isinstance(thread["id"], str)
            and thread["id"],
            "effective_policy",
        )
        self.thread = thread["id"]
        return thread["id"]

    def begin(self, text: str) -> str:
        check(self.thread is not None)
        result = self.call("turn/start", {"threadId": self.thread, "input": text_input(text)})
        turn = result["turn"]
        check(turn["status"] == "inProgress" and isinstance(turn["id"], str) and turn["id"])
        return turn["id"]

    def steer(self, turn: str, text: str) -> None:
        response = self.call(
            "turn/steer",
            {"threadId": self.thread, "expectedTurnId": turn, "input": text_input(text)},
        )
        check(response.get("turnId") == turn, "turn_changed")

    def interrupt(self, turn: str) -> None:
        self.call("turn/interrupt", {"threadId": self.thread, "turnId": turn})

    def reply(self, rpc_id: RpcId, result: Record) -> None:
        identity(self.epoch, "server", rpc_id)
        self.send({"id": rpc_id, "result": result})

    def history(self, thread: str, with_items: bool = False) -> Iterator[Record]:
        check(self.scope, "no_account")
        metadata = self.call("thread/read", {"threadId": thread, "includeTurns": False})
        check(metadata["thread"]["id"] == thread)
        for method in ["thread/turns/list"] + (["thread/items/list"] if with_items else []):
            params: Record = {"threadId": thread, "limit": 50}
            if method == "thread/turns/list":
                params["itemsView"] = "full"
            seen = set()
            while True:
                page = self.call(method, dict(params))
                for item in page["data"]:
                    yield {"method": method, "entry": item}
                cursor = page.get("nextCursor")
                if not cursor:
                    break
                check(cursor not in seen)
                seen.add(cursor)
                params["cursor"] = cursor

    def close(self) -> int:
        self.writer.close()
        try:
            return self.child.wait(2)
        except subprocess.TimeoutExpired:
            self.child.kill()
            return self.child.wait(2)
        finally:
            self.reader.close()
