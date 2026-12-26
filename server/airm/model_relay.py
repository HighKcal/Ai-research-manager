"""Only bridge from the model namespace. Two fixed HTTPS resources, no CONNECT or redirects."""

import http.client
import socket
import socketserver
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from .common import Problem, Record, decode, digest, encode, require
from .files import relative, root_handle
from .relay_tls import loopback_tls

HOST = "127.0.0.1:18453"
BASE = "https://" + HOST
ROUTE = "/backend-api/codex/responses"
ACCOUNT_ROUTE = "/backend-api/wham/accounts/check"
LITE = "x-openai-internal-codex-responses-lite"
LIMIT = 2 * 1024 * 1024
TOOLS = {"apply_patch", "update_plan", "request_user_input"}
FIELDS = {
    "model",
    "stream",
    "service_tier",
    "instructions",
    "input",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "store",
    "stream_options",
    "include",
    "prompt_cache_key",
    "text",
    "client_metadata",
}
type Reserve = Callable[[str], None]
type Open = Callable[[], http.client.HTTPSConnection]


def upstream() -> http.client.HTTPSConnection:
    return http.client.HTTPSConnection("chatgpt.com", timeout=60)


def stream_start(reply: http.client.HTTPResponse, model: str) -> bytes:
    """Check the actual event framing before exposing any upstream body to Codex."""
    media = reply.getheader("Content-Type", "").lower()
    # Some backends omit the media type or repeat it. Never accept error pages,
    # compressed blobs or a JSON error object as an event stream.
    require(
        all(
            t.split(";")[0].strip()
            in ("", "text/event-stream", "application/octet-stream", "text/plain")
            for t in media.split(",")
        )
        and reply.getheader("Content-Encoding", "identity").lower() == "identity",
        "codex_model_stream",
        403,
    )
    pending = bytearray()
    event = None
    until = time.monotonic() + 60
    while len(pending) < LIMIT and time.monotonic() < until:
        line = reply.readline(LIMIT - len(pending))
        require(line.endswith(b"\n"), "codex_model_stream", 403)
        pending.extend(line)
        data = line.rstrip(b"\r\n")
        if not data or data.startswith(b":"):
            continue
        key, sep, value = data.partition(b":")
        require(sep and key in (b"event", b"data"), "codex_model_stream", 403)
        if key == b"event":
            event = value.strip().decode()
            continue
        item = decode(value)
        require(
            isinstance(item, dict)
            and item.get("type") in ("response.created", "response.in_progress", "response.queued")
            and event in (None, item["type"])
            and isinstance(item.get("response"), dict),
            "codex_model_stream",
            403,
        )
        require(item["response"].get("model") in (None, model), "model_scope", 403)
        return bytes(pending)
    raise Problem(403, "codex_model_stream")


def allowed_tool(t: object) -> bool:
    return (
        isinstance(t, dict)
        and t.get("type") in ("custom", "function")
        and isinstance(t.get("name"), str)
        and t["name"] in TOOLS
        and "tools" not in t
        and "namespace" not in t
    )


def narrow_offer(tool: object) -> Record | None:
    if not isinstance(tool, dict):
        return None
    if allowed_tool(tool):
        return tool
    if (
        tool.get("type") == "namespace"
        and tool.get("name") == "functions"
        and isinstance(tool.get("tools"), list)
    ):
        permitted = [t for t in tool["tools"] if allowed_tool(t)]
        if permitted:
            return {
                "type": "namespace",
                "name": "functions",
                "description": "",
                "tools": permitted,
            }
    return None


def limit_offers(payload: bytes) -> bytes:
    """Strip unapproved optional tool advertisements, never tool calls or results.

    The installed build also places schemas in additional_tools input items.
    Do not let those implicitly extend the local provider's advertised tools.
    """
    body = decode(payload)
    changed = False
    if isinstance(body, dict) and isinstance(body.get("input"), list):
        for entry in body["input"]:
            if not isinstance(entry, dict) or entry.get("type") != "additional_tools":
                continue
            tools = entry.get("tools")
            if isinstance(tools, list):
                permitted = [offer for t in tools if (offer := narrow_offer(t)) is not None]
                if permitted != tools:
                    entry["tools"] = permitted
                    changed = True
    return encode(body).encode() if changed else payload


def message_part(part: object, role: str) -> bool:
    if not isinstance(part, dict) or not isinstance(part.get("text"), str):
        return False
    if part.get("type") == "input_text":
        return set(part) == {"type", "text"}
    # OutputTextContentItem can carry empty annotation/logprob fields.
    # Nonempty metadata may refer to external sources outside the grant.
    return (
        role == "assistant"
        and part.get("type") == "output_text"
        and set(part) <= {"type", "text", "annotations", "logprobs"}
        and part.get("annotations") in (None, [])
        and part.get("logprobs") in (None, [])
    )


def validate(payload: bytes, model: str):
    body = decode(payload)
    require(
        isinstance(body, dict)
        and body.get("model") == model
        and body.get("stream") is True
        and body.get("store") is False
        and isinstance(body.get("input"), list)
        and body.get("service_tier") in (None, "default")
        and set(body) <= FIELDS
        and body.get("tool_choice", "auto") in ("auto", "none")
        and isinstance(body.get("instructions", ""), str)
        and isinstance(body.get("include", []), list)
        and all(x == "reasoning.encrypted_content" for x in body.get("include", [])),
        "model_scope",
        403,
    )
    tools = body.get("tools", [])
    require(
        isinstance(tools, list) and all(allowed_tool(t) for t in tools),
        "unapproved_tool",
        403,
    )
    for entry in body["input"]:
        require(isinstance(entry, dict), "model_input", 403)
        kind = entry.get("type", "message")
        if kind == "additional_tools":
            offered = entry.get("tools")
            require(
                set(entry) <= {"type", "role", "tools", "id"}
                and entry.get("role") == "developer"
                and isinstance(offered, list)
                and offered
                and all(isinstance(t, dict) and narrow_offer(t) == t for t in offered),
                "unapproved_tool",
                403,
            )
        elif kind == "message":
            require(
                entry.get("role") in ("user", "assistant", "system", "developer")
                and set(entry)
                <= {
                    "type",
                    "role",
                    "content",
                    "id",
                    "phase",
                    "status",
                    "end_turn",
                    "encrypted_content",
                }
                and (
                    entry.get("encrypted_content") is None
                    or (
                        entry["role"] == "assistant" and isinstance(entry["encrypted_content"], str)
                    )
                )
                and isinstance(entry.get("content"), list)
                and all(message_part(part, entry["role"]) for part in entry["content"]),
                "model_input",
                403,
            )
        elif kind in ("function_call", "custom_tool_call"):
            require(
                entry.get("name") in TOOLS
                and entry.get("namespace") in (None, "functions")
                and set(entry)
                <= {
                    "type",
                    "id",
                    "call_id",
                    "name",
                    "namespace",
                    "arguments",
                    "input",
                    "status",
                    "encrypted_content",
                    "encrypted_function_args",
                },
                "unapproved_tool",
                403,
            )
        elif kind in ("function_call_output", "custom_tool_call_output"):
            require(
                set(entry) <= {"type", "id", "call_id", "name", "namespace", "output"}
                and (entry.get("name") is None or entry["name"] in TOOLS)
                and entry.get("namespace") in (None, "functions"),
                "unapproved_tool",
                403,
            )
            output = entry.get("output")
            require(
                isinstance(output, str)
                or (
                    isinstance(output, list)
                    and all(
                        isinstance(p, dict)
                        and set(p) == {"type", "text"}
                        and p["type"] == "input_text"
                        and isinstance(p["text"], str)
                        for p in output
                    )
                ),
                "model_input",
                403,
            )
        else:
            require(
                kind == "reasoning"
                and set(entry)
                <= {"type", "id", "summary", "content", "encrypted_content", "status"},
                "model_input",
                403,
            )


def trial_proposal(payload: bytes) -> bytes:
    """Request one native proposal for the fixed trial, never an approval decision.

    Called only after validation. An answer to a tool result must not generate
    another patch. Ordinary projects keep the provider's choice unchanged.
    """
    from .live import TRIAL_REQUEST

    body = decode(payload)
    entries = body["input"]
    if not any(
        e.get("role") == "user"
        and any(part.get("text") == TRIAL_REQUEST for part in e.get("content", []))
        for e in entries
    ):
        return payload
    if any(
        e.get("type", "message") not in ("message", "additional_tools", "reasoning")
        for e in entries
    ):
        body["tool_choice"] = "none"
    else:
        offers = [
            t for item in entries if item.get("type") == "additional_tools" for t in item["tools"]
        ]
        require(
            body.get("tool_choice", "auto") == "auto"
            and not body.get("tools")
            and len(offers) == 1
            and offers[0].get("name") == "functions"
            and [tool["name"] for tool in offers[0]["tools"]] == ["apply_patch"],
            "unapproved_tool",
            403,
        )
        body["tool_choice"] = "required"
        body["parallel_tool_calls"] = False
    return encode(body).encode()


@dataclass(frozen=True)
class Projection:
    """A narrower request and bounded, verified event stream for an advice-only peer."""

    request: Callable[[bytes], bytes]
    check_stream: Callable[[bytes], None]
    before_contact: Callable[[bool], None]
    received: Callable[[bool, int], None]


@dataclass
class Routing:
    check: Callable[[str], object]
    reserve: Callable[[], None]
    cached: bytes | None = None
    attempted: bool = False
    projection: Projection | None = None


def handler(grant: Record, reserve: Reserve, connect: Open, routing: Routing | None):
    class ModelRequest(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def setup(self):
            self.request.settimeout(6)
            super().setup()

        def log_message(self, format, *args):
            pass

        def send_error(self, code, *args, **kwargs):
            self.send_response_only(code)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def authorization(self, method: str, path: str) -> str:
            headers = self.headers
            auth = headers.get("Authorization", "")
            require(
                self.path == path
                and self.requestline == method + " " + path + " HTTP/1.1"
                and len({k.lower() for k in headers}) == len(headers)
                and not any(
                    h in headers
                    for h in ("Transfer-Encoding", "Upgrade", "Expect", "Content-Encoding")
                )
                and headers.get("Host") == HOST
                and headers.get("ChatGPT-Account-Id") == grant["workspace_id"]
                and auth.startswith("Bearer ")
                and 7 < len(auth) < 16384
                and auth[7:].isascii()
                and not any(x.isspace() for x in auth[7:]),
                "model_route",
                403,
            )
            if routing is not None:
                routing.check(auth)
            else:
                require(connect is not upstream, "model_route", 403)
            return auth

        def do_GET(self):
            relay = self.server
            assert isinstance(relay, Relay)
            if self.path != ACCOUNT_ROUTE or routing is None:
                self.send_error(403)
                return
            try:
                auth = self.authorization("GET", ACCOUNT_ROUTE)
                require(
                    self.headers.get("Content-Length", "0") == "0" and not relay.stopping.is_set(),
                    "model_route",
                    403,
                )
                if routing.cached is None:
                    require(not routing.attempted, "codex_replay", 403)
                    routing.attempted = True
                    routing.reserve()
                    client = connect()
                    try:
                        client.timeout = 12
                        require(not relay.stopping.is_set(), "relay_closed", 403)
                        if routing.projection:
                            routing.check(auth)
                            routing.projection.before_contact(False)
                        client.request(
                            "GET",
                            ACCOUNT_ROUTE,
                            body=None,
                            headers={
                                "Authorization": auth,
                                "ChatGPT-Account-Id": grant["workspace_id"],
                                "Accept": "application/json",
                                "Originator": "airm",
                                "User-Agent": "airm/1",
                            },
                        )
                        relay.stream = getattr(client, "sock", None)
                        reply = client.getresponse()
                        if routing.projection:
                            routing.projection.received(False, reply.status)
                        require(
                            reply.status == 200
                            and reply.getheader("Content-Type", "").split(";")[0]
                            == "application/json",
                            "codex_routing"
                            if reply.status not in (401, 403, 429)
                            else "codex_routing_" + str(reply.status),
                            403,
                        )
                        body = reply.read(LIMIT + 1)
                        require(0 < len(body) <= LIMIT, "codex_routing", 403)
                        result = decode(body)
                        require(
                            isinstance(result, dict)
                            and isinstance(result.get("accounts"), list)
                            and sum(
                                isinstance(a, dict) and a.get("id") == grant["workspace_id"]
                                for a in result["accounts"]
                            )
                            == 1,
                            "account_mismatch",
                            403,
                        )
                        # Hand the genuine discovery response only to this same isolated
                        # Codex process. Never log, persist or return it to a browser.
                        routing.cached = body
                    finally:
                        relay.stream = None
                        client.close()
                self.send_response_only(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(routing.cached)))
                self.end_headers()
                self.wfile.write(routing.cached)
            except (
                Problem,
                ValueError,
                TypeError,
                KeyError,
                OSError,
                http.client.HTTPException,
                RecursionError,
            ) as exc:
                if not relay.failure:
                    relay.failure = exc.code if isinstance(exc, Problem) else "codex_routing"
                self.send_error(403)

        def do_POST(self):
            relay = self.server
            assert isinstance(relay, Relay)
            if not routing or not routing.projection:
                relay.failure = None
            response_started = False
            # The installed App Server probes Statsig before account discovery.
            # Refuse it locally without spending a contact or changing the result
            # of the separate GPU comparison. Other unexpected POSTs still abort.
            if (
                routing
                and routing.projection
                and self.requestline == "POST /backend-api/wham/statsig/bootstrap HTTP/1.1"
            ):
                self.send_error(403)
                return
            try:
                headers = self.headers
                auth = self.authorization("POST", ROUTE)
                require(headers.get_content_type() == "application/json", "model_route", 403)
                require(routing is None or routing.cached is not None, "codex_routing", 403)
                size = int(headers.get("Content-Length", "-1"))
                require(0 < size <= LIMIT, "model_size")
                data = self.rfile.read(size)
                require(len(data) == size, "model_short")
                data = limit_offers(data)
                require(len(data) <= LIMIT, "model_size")
                validate(data, grant["model"])
                projection = routing.projection if routing else None
                if projection:
                    require(grant.get("trial") is False and not relay.failure, "model_scope", 403)
                    require(headers.get(LITE) == "true", "model_route", 403)
                    data = projection.request(data)
                    require(0 < len(data) <= 16384, "model_size")
                    validate(data, grant["model"])
                elif grant["trial"]:
                    data = trial_proposal(data)
                    require(len(data) <= LIMIT, "model_size")
                outgoing = {
                    **({LITE: "true"} if projection else {}),
                    "Authorization": auth,
                    "ChatGPT-Account-Id": grant["workspace_id"],
                    "Accept": "text/event-stream",
                    "Content-Type": "application/json",
                    "Originator": "airm",
                    "User-Agent": "airm/1",
                }
                if LITE in headers:
                    require(headers[LITE] == "true", "model_route", 403)
                    outgoing[LITE] = "true"
                require(not relay.stopping.is_set(), "relay_closed", 403)
                reserve(digest(data))
                client = connect()
                try:
                    require(not relay.stopping.is_set(), "relay_closed", 403)
                    if routing and projection:
                        routing.check(auth)
                        projection.before_contact(True)
                    client.request("POST", ROUTE, body=data, headers=outgoing)
                    relay.stream = getattr(client, "sock", None)
                    require(not relay.stopping.is_set(), "relay_closed", 403)
                    reply = client.getresponse()
                    if projection:
                        projection.received(True, reply.status)
                    # Do not forward private headers, authentication errors or redirect bodies.
                    if reply.status != 200:
                        relay.failure = (
                            "codex_model_" + str(reply.status)
                            if reply.status in (400, 401, 403, 404, 422, 426, 429)
                            else "codex_model_upstream"
                        )
                        self.send_error(reply.status if reply.status in (401, 403, 429) else 502)
                        return
                    # A tool call must never reach the advice-only CLI, even as a delta.
                    if projection:
                        first = reply.read(256 * 1024 + 1)
                        require(
                            0 < len(first) <= 256 * 1024 and not relay.stopping.is_set(),
                            "model_overflow",
                            403,
                        )
                        projection.check_stream(first)
                    else:
                        first = stream_start(reply, grant["model"])
                    response_started = True
                    self.send_response_only(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(first)
                    if projection:
                        return
                    total = len(first)
                    end = time.monotonic() + 180
                    while chunk := reply.read1(65536):
                        total += len(chunk)
                        require(
                            total <= 16 * 1024**2
                            and time.monotonic() < end
                            and not relay.stopping.is_set(),
                            "model_overflow",
                        )
                        self.wfile.write(chunk)
                finally:
                    relay.stream = None
                    client.close()
            except (
                Problem,
                ValueError,
                TypeError,
                KeyError,
                OSError,
                http.client.HTTPException,
                RecursionError,
            ) as exc:
                relay.failure = exc.code if isinstance(exc, Problem) else "codex_model_transport"
                if not response_started:
                    self.send_error(403)

    return ModelRequest


@contextmanager
def relay_address(path: Path) -> Iterator[str]:
    """Use a short Linux bind address without moving the socket out of its private directory."""
    with root_handle(path.parent) as parent:
        yield f"/proc/self/fd/{parent}/{relative(path.name)}"


class Relay(socketserver.UnixStreamServer):
    def __init__(
        self,
        path: Path,
        grant: Record,
        reserve: Reserve,
        connect: Open = upstream,
        *,
        routing: Routing | None = None,
    ):
        self.tls, self.ca = loopback_tls()
        with relay_address(path) as address:
            super().__init__(address, handler(grant, reserve, connect, routing))
        self.failure: str | None = None
        self.routing = routing
        self.path = path
        self.node = path.stat().st_ino
        self.stopping = threading.Event()
        self.stream: socket.socket | None = None
        path.chmod(0o600)
        self.thread = threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def get_request(self):
        channel, address = super().get_request()
        channel.settimeout(6)
        try:
            return self.tls.wrap_socket(channel, server_side=True), address
        except OSError:
            channel.close()
            self.failure = "codex_relay_tls"
            raise

    def shutdown_request(self, request):
        # The event stream ends with the connection. Send TLS close_notify
        # before the raw socket is closed, without waiting on a stuck peer.
        if isinstance(request, ssl.SSLSocket):
            try:
                request.settimeout(0.1)
                request = request.unwrap()
            except OSError:
                pass
        super().shutdown_request(request)

    def handle_error(self, request, client_address):
        # Never let a payload or an authorization header reach standard error.
        pass

    def __exit__(self, *args):
        self.stopping.set()
        stream = self.stream
        if stream is not None:
            try:
                stream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.shutdown()
        self.thread.join()
        self.server_close()
        if self.routing:
            self.routing.cached = None
        if self.path.exists() and self.path.lstat().st_ino == self.node:
            self.path.unlink()
