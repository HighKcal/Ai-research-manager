"""Verify the signed release at the two fixed endpoints without joining a phone."""

import asyncio
import http.client
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from ..common import Problem, decode, encode, require
from .bundle import Bundle, headers
from .channel import ID, obj, outgoing, receive
from .config import Config


def static(cfg: Config, bundle: Bundle) -> int:
    app = bundle.app
    require(app == cfg.app and cfg.options.rehearsal == bundle.local, "release_changed", 409)
    expected = headers(app)
    client = http.client.HTTPSConnection(
        app.rp, urlsplit(app.origin).port or 443, context=cfg.tls(), timeout=6
    )
    transferred = 0
    try:
        for name, body in bundle.public.items():
            asset = name.startswith("assets/")
            path = "/" if name == "index.html" else "/" + name
            client.request(
                "GET", path, headers={"Cache-Control": "no-cache", "Accept-Encoding": "identity"}
            )
            response = client.getresponse()
            require(response.status != 429, "remote_quota", 429)
            require(
                response.status == 200 and response.getheader("Location") is None,
                "remote_unavailable",
                503,
            )
            require(
                all(response.getheader(k) == v for k, v in expected.items()), "hosting_headers", 409
            )
            cache = {v.strip() for v in response.getheader("Cache-Control", "").lower().split(",")}
            require(
                {"public", "immutable", "max-age=31536000"} <= cache
                if asset
                else "no-store" in cache,
                "hosting_cache",
                409,
            )
            types = {
                "wasm": {"application/wasm"},
                "js": {"application/javascript", "text/javascript"},
                "css": {"text/css"},
                "html": {"text/html"},
                "webmanifest": {"application/manifest+json", "application/json"},
                "json": {"application/json"},
                "png": {"image/png"},
            }
            require(
                response.headers.get_content_type() in types[name.rsplit(".", 1)[1]],
                "hosting_type",
                409,
            )
            require(response.read(len(body) + 1) == body, "release_changed", 409)
            transferred += len(body)
    finally:
        client.close()
    return transferred


def relay(cfg: Config):
    # The synchronous operator may already be driving a browser event loop.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="remote-probe") as pool:
        pool.submit(asyncio.run, _relay(cfg)).result()


async def _relay(cfg: Config):
    async with outgoing(cfg) as ws:
        greeting = await receive(ws, 8)
        require(isinstance(greeting, str), "invalid_room")
        try:
            ready = obj(greeting)
            require(
                ready.get("type") == "ready" and ID.fullmatch(str(ready.get("generation"))),
                "invalid_room",
            )
            await ws.send(encode({"type": "join", "alias": "", "until": 0}))
            reply = await receive(ws, 8)
            require(
                isinstance(reply, str) and decode(reply) == {"type": "join", "alias": ""},
                "invalid_room",
            )
        except ValueError, TypeError, RecursionError:
            raise Problem(409, "invalid_room") from None
