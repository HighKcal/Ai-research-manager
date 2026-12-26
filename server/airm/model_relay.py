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


def allowed_tool(t: object) -> bool:
    return (
        isinstance(t, dict)
        and t.get("type") in ("custom", "function")
        and isinstance(t.get("name"), str)
        and t["name"] in TOOLS
    )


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
            if isinstance(tools, list) and any(not allowed_tool(t) for t in tools):
                entry["tools"] = [t for t in tools if allowed_tool(t)]
                changed = True
    return encode(body).encode() if changed else payload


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
                and entry.get("role") in ("developer", "system")
                and isinstance(offered, list)
                and all(allowed_tool(t) for t in offered),
                "unapproved_tool",
                403,
            )
        elif kind == "message":
            require(
                entry.get("role") in ("user", "assistant", "system", "developer")
                and set(entry) <= {"type", "role", "content", "id", "phase", "status", "end_turn"}
                and isinstance(entry.get("content"), list)
                and all(
                    isinstance(part, dict)
                    and set(part) == {"type", "text"}
                    and part["type"] in ("input_text", "output_text")
                    and isinstance(part["text"], str)
                    for part in entry["content"]
                ),
                "model_input",
                403,
            )
        elif kind in ("function_call", "custom_tool_call"):
            require(entry.get("name") in TOOLS, "unapproved_tool", 403)
        elif kind in ("function_call_output", "custom_tool_call_output"):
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
                outgoing = {
                    **({LITE: "true"} if projection else {}),
                    "Authorization": auth,
                    "ChatGPT-Account-Id": grant["workspace_id"],
                    "Accept": "text/event-stream",
                    "Content-Type": "application/json",
                    "Originator": "airm",
                    "User-Agent": "airm/1",
                }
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
                    if (
                        reply.status != 200
                        or reply.getheader("Content-Type", "").split(";")[0] != "text/event-stream"
                    ):
                        relay.failure = (
                            "codex_model_" + str(reply.status)
                            if reply.status in (400, 401, 403, 429)
                            else "codex_model_upstream"
                        )
                        self.send_error(reply.status if reply.status in (401, 403, 429) else 502)
                        return
                    # A tool call must never reach the advice-only CLI, even as a delta.
                    filtered = None
                    if projection:
                        filtered = reply.read(256 * 1024 + 1)
                        require(
                            0 < len(filtered) <= 256 * 1024 and not relay.stopping.is_set(),
                            "model_overflow",
                            403,
                        )
                        projection.check_stream(filtered)
                    response_started = True
                    self.send_response_only(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if filtered is not None:
                        self.wfile.write(filtered)
                        return
                    total = 0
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
