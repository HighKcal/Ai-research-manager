"""Exercise both release bindings with a secure browser context and no external requests."""

from pathlib import Path
from urllib.parse import urlsplit

import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from playwright.sync_api import Route

from airm.remote._noise import Responder

ASSETS = Path(__file__).resolve().parents[1] / "web/noise"
ORIGIN = "https://airm.invalid"


def serve(route: Route):
    url = urlsplit(route.request.url)
    if url.netloc != "airm.invalid":
        route.abort()
    elif url.path == "/":
        route.fulfill(
            content_type="text/html",
            headers={
                "Content-Security-Policy": "default-src 'none'; script-src 'self' "
                "'wasm-unsafe-eval'; connect-src 'self'"
            },
            body="<!doctype html><title>AIRM</title>",
        )
    elif url.path in ("/channel.js", "/channel_bg.wasm"):
        route.fulfill(
            path=ASSETS / url.path[1:],
            content_type="application/wasm" if url.path.endswith("wasm") else "text/javascript",
        )
    else:
        route.abort()


def test_browser_native_release_bindings(browser):
    private = X25519PrivateKey.generate()
    pc = Responder(private.private_bytes_raw(), ORIGIN.encode())
    pin = list(private.public_key().public_bytes_raw())
    with browser.new_context() as context:
        context.route("**/*", serve)
        page = context.new_page()
        page.goto(ORIGIN)
        start = page.evaluate(
            """async pin => {
                const {default: init, Initiator} = await import('/channel.js');
                await init();
                const bytes = new TextEncoder().encode(location.origin);
                window.link = new Initiator(pin, bytes);
                return [...link.handshake([])];
            }""",
            pin,
        )
        response = pc.handshake(bytes(start))
        assert len(response) == len(start) == 48
        sealed = page.evaluate(
            """reply => {
                if (link.handshake(reply).length) throw Error('early payload');
                return [...link.seal(new TextEncoder().encode("합성 연구 표식".repeat(4100)))];
            }""",
            list(response),
        )
        plain = ("합성 연구 표식" * 4100).encode()
        encrypted = bytes(sealed)
        assert plain[:45] not in encrypted
        for i in range(0, len(encrypted), 32752):
            result = pc.open(encrypted[i : i + 32752])
            assert result == (b"" if i + 32752 < len(encrypted) else plain)
        response = pc.seal(plain[::-1])
        assert page.evaluate(
            """data => {
                let result;
                for (let i=0;i<data.length;i+=32752)
                    result = link.open(data.slice(i,i+32752));
                return new TextDecoder().decode(result.reverse())==="합성 연구 표식".repeat(4100);
            }""",
            list(response),
        )
        with pytest.raises(ValueError, match="noise_failed"):
            pc.open(encrypted[:32752])  # replay
        assert page.evaluate(
            """async pin => {
                const { Initiator } = await import('/channel.js');
                const other = new Initiator(pin, new TextEncoder().encode(location.origin));
                other.handshake([]);
                try { other.handshake(new Uint8Array(48)); return false; }
                catch { return true; }
                finally { other.free(); link.free(); }
            }""",
            pin,
        )
