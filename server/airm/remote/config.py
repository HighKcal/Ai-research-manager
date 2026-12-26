"""Pinned release metadata and locally confined secrets. No service discovery from a QR."""

import base64
import http.client
import re
import ssl
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from pydantic import Field

from ..catalog import Input
from ..common import Problem, decode, digest, now, require
from ..db import Store, machine
from ..secrets import local_file, setting


class Release(Input):
    protocol_version: Literal[2]
    origin: str
    relay: str
    release: str = Field(pattern=r"^[0-9a-f]{32}$")

    def check(self, local: bool) -> None:
        if local:
            require(
                re.fullmatch(r"https://localhost:[1-9][0-9]{3,4}", self.origin)
                and re.fullmatch(r"wss://127\.0\.0\.1:[1-9][0-9]{3,4}", self.relay)
                and all(
                    1024 <= (urlsplit(url).port or 0) <= 65535 for url in (self.origin, self.relay)
                ),
                "loopback_required",
                403,
            )
        else:
            require(
                re.fullmatch(r"https://[a-z][a-z0-9-]{4,28}[a-z0-9]\.web\.app", self.origin)
                and re.fullmatch(
                    r"wss://[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.workers\.dev",
                    self.relay,
                ),
                "remote_origin",
                403,
            )

    @property
    def rp(self) -> str:
        return urlsplit(self.origin).hostname or ""


class Trial(Input):
    project_id: str = Field(pattern="^[a-f0-9]{32}$")
    start: int = Field(gt=0)
    until: int = Field(gt=0)

    def check(self):
        require(self.start <= now() < self.until <= self.start + 3_600_000, "trial_expired", 410)


class Binding(Input):
    signer: str = Field(pattern="^[a-f0-9]{64}$")
    machine: str = Field(pattern="^[a-f0-9]{64}$")
    database: str = Field(pattern="^[a-f0-9]{32}$")
    generation: str = Field(pattern="^[a-f0-9]{32}$")


class Settings(Input):
    enabled: Literal[True]
    app: Release
    pin: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    credential_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    rehearsal: bool = False
    trial: Trial | None = None
    binding: Binding | None = None
    allow_apple_push: bool = False
    vapid_contact: str | None = None

    @property
    def keyfile(self):
        return f"remote-pc-{self.binding.generation}.key" if self.binding else "remote-pc.key"


def public_pin(secret: bytes) -> str:
    public = X25519PrivateKey.from_private_bytes(secret).public_key().public_bytes_raw()
    return base64.urlsafe_b64encode(public).decode().rstrip("=")


@dataclass(frozen=True)
class Config:
    store: Store
    options: Settings
    secret: bytes = field(repr=False)
    credential: str = field(repr=False)
    ca: str | None = field(default=None, repr=False)

    @property
    def app(self) -> Release:
        return self.options.app

    def tls(self) -> ssl.SSLContext:
        return ssl.create_default_context(cadata=self.ca)

    def current(self) -> bool:
        try:
            return self == configured(self.store, self.options.rehearsal)
        except Problem, OSError, ValueError:
            return False

    def check_release(self) -> None:
        src = urlsplit(self.app.origin)
        client = http.client.HTTPSConnection(
            self.app.rp, src.port or 443, timeout=5, context=self.tls()
        )
        try:
            client.request("GET", "/release.json", headers={"Cache-Control": "no-cache"})
            response = client.getresponse()
            require(response.status != 429, "remote_quota", 429)
            if response.status in (301, 302, 303, 307, 308, 401, 403, 404, 410):
                raise Problem(409, "release_changed")
            require(response.status == 200, "remote_unavailable", 503)
            raw = response.read(1025)
            require(
                len(raw) <= 1024 and decode(raw) == self.app.model_dump(), "release_changed", 409
            )
        except ValueError, RecursionError:
            raise Problem(409, "release_changed") from None
        finally:
            client.close()


def configured(store: Store, local: bool = False) -> Config:
    # A partially activated release cannot start after a crash. Only the local
    # installer may finish that exact handover or remove it.
    require(
        not (store.root / "secrets" / "remote-pending.json").exists(), "installation_pending", 409
    )
    options = Settings.model_validate(setting(store, "remote", "remote_disabled"))
    return load_config(store, options, local)


def load_config(store: Store, options: Settings, local: bool) -> Config:
    require(options.rehearsal == local, "remote_mode", 403)
    if options.binding:
        require(machine() == options.binding.machine, "different_pc", 403)
    options.app.check(local)
    if options.trial:
        options.trial.check()
        require(not options.allow_apple_push, "push_disabled", 403)
    secret = local_file(store, "remote-x25519.key", 32)
    credential = local_file(store, options.keyfile, 43)
    require(
        re.fullmatch(rb"[A-Za-z0-9_-]{43}", credential)
        and digest(credential) == options.credential_hash
        and len(secret) == 32
        and public_pin(secret) == options.pin,
        "remote_key_changed",
        403,
    )
    ca = local_file(store, "remote-test.pem", 4096).decode("ascii") if local else None
    return Config(store, options, secret, credential.decode("ascii"), ca)
