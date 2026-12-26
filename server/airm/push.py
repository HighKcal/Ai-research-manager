"""Apple Web Push transport. Requires the operator's explicit opt-in on a mobile boundary.

The caller must provide its VAPID signer and separately enable delivery. Tests supply
a local recipient and intercept the transport without contacting a DNS or push service.
"""

import base64
import http.client
import ipaddress
import re
import socket
import ssl
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric import ec
from py_vapid import Vapid
from pywebpush import WebPusher

from .common import Problem, Record, encode, now, require

type Deliver = Callable[[int], int]
type Prepare = Callable[[Record, str], Deliver]


def address(endpoint: str) -> tuple[str, str]:
    require(
        re.fullmatch(
            r"https://(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+push\.apple\.com/[a-zA-Z0-9_./+=~-]{1,3072}",
            endpoint,
        ),
        "invalid_endpoint",
    )
    parts = urlsplit(endpoint)
    require(
        len(parts.netloc) <= 253
        and all(p not in (".", "..", "") for p in parts.path.split("/")[1:]),
        "invalid_endpoint",
    )
    return parts.netloc, parts.path


def key(data: str, size: int) -> bytes:
    require(re.fullmatch("[A-Za-z0-9_-]+", data), "invalid_key")
    try:
        raw = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
    except ValueError:
        raise Problem(422, "invalid_key") from None
    require(
        len(raw) == size and base64.urlsafe_b64encode(raw).rstrip(b"=") == data.encode(),
        "invalid_key",
    )
    return raw


def validate(subscription: Record):
    address(subscription["endpoint"])
    keys = subscription["keys"]
    key(keys["auth"], 16)
    point = key(keys["p256dh"], 65)
    try:
        ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), point)
    except ValueError:
        raise Problem(422, "invalid_key") from None


def resolve(host: str) -> str:
    addresses = [
        ipaddress.ip_address(item[4][0])
        for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    ]
    require(
        addresses
        and all(
            ip.is_global
            and not ip.is_multicast
            and not ip.is_reserved
            and not ip.is_loopback
            and not ip.is_link_local
            and not ip.is_unspecified
            and not getattr(ip, "ipv4_mapped", None)
            for ip in addresses
        ),
        "invalid_destination",
    )
    return str(addresses[0])


def post(host: str, ip: str, path: str, body: bytes, headers: dict[str, str]) -> int:
    # Connect only to the validated address. Verify TLS against the original host.
    # No proxy discovery, redirect handling or retry loop.
    context = ssl.create_default_context()
    connection = http.client.HTTPSConnection(host, 443, timeout=4, context=context)
    with socket.socket(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM) as raw:
        raw.settimeout(4)
        raw.connect((ip, 443))
        connection.sock = context.wrap_socket(raw, server_hostname=host)
        try:
            connection.request("POST", path, body=body, headers=headers)
            with connection.getresponse() as response:
                return response.status
        finally:
            connection.close()


@dataclass(frozen=True)
class AppleTransport:
    signer: Vapid
    contact: str

    def __call__(self, subscription: Record, notice_id: str) -> Deliver:
        validate(subscription)
        host, path = address(subscription["endpoint"])
        ip = resolve(host)
        headers = self.signer.sign(
            {"aud": "https://" + host, "sub": self.contact, "exp": now() // 1000 + 3600}
        )
        encrypted = WebPusher(subscription).encode(encode({"ref": notice_id}).encode(), "aes128gcm")

        def send(ttl: int) -> int:
            return post(
                host,
                ip,
                path,
                encrypted["body"],
                {
                    **headers,
                    "Content-Encoding": "aes128gcm",
                    "Content-Type": "application/octet-stream",
                    "TTL": str(ttl),
                },
            )

        return send
