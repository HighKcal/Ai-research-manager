"""One dedicated Workers Free script and its single SQL-backed Durable Object class."""

import re
from dataclasses import dataclass

from ..common import Record, encode, require, uid
from .bundle import COMPATIBILITY, Bundle
from .config import Trial
from .provider import CLOUDFLARE, Credentials, bindings
from .targets import Target, one_page


def multipart(bundle: Bundle, verifier: str, trial: Trial | None, *, first: bool):
    require(not bundle.local and re.fullmatch("[a-f0-9]{64}", verifier), "worker_secret", 403)
    variables = bindings(bundle)
    variables.append({"name": "PC_SHA256", "type": "secret_text", "text": verifier})
    if trial:
        trial.check()
        variables.append({"name": "TRIAL_UNTIL", "type": "secret_text", "text": str(trial.until)})
    meta: Record = {
        "main_module": "room.js",
        "bindings": variables,
        "compatibility_date": COMPATIBILITY,
        "tags": ["airm-" + bundle.app.release],
        "observability": {"enabled": False},
        "logpush": False,
    }
    if first:
        meta["migrations"] = {"new_tag": "v1", "steps": [{"new_sqlite_classes": ["PersonalRoom"]}]}
    boundary = "airm-" + uid()
    line = b"--" + boundary.encode()
    require(line not in bundle.room, "worker_multipart")
    body = b"\r\n".join(
        [
            line,
            b'Content-Disposition: form-data; name="metadata"',
            b"Content-Type: application/json",
            b"",
            encode(meta).encode(),
            line,
            b'Content-Disposition: form-data; name="room.js"; filename="room.js"',
            b"Content-Type: application/javascript+module",
            b"",
            bundle.room,
            line + b"--",
            b"",
        ]
    )
    return body, "multipart/form-data; boundary=" + boundary


@dataclass(frozen=True)
class Worker:
    auth: Credentials
    target: Target

    @property
    def path(self):
        return self.target.api + "/workers/scripts/" + self.target.worker

    def current(self, allowed: set[str], tag: str) -> tuple[str, str] | None:
        rows = one_page(
            self.auth.request(CLOUDFLARE, "GET", self.target.api + "/workers/scripts"), "result"
        )
        if not rows:
            return None
        require(
            len(rows) == 1 and rows[0].get("id") == self.target.worker,
            "dedicated_worker_required",
            409,
        )
        row = rows[0]
        identifier = next((v for v in allowed if row.get("tags") == ["airm-" + v]), "")
        actual = row.get("tag", "")
        require(
            identifier
            and row.get("migration_tag") == "v1"
            and re.fullmatch("[0-9a-f]{32}", actual)
            and (not tag or actual == tag),
            "foreign_worker",
            409,
        )
        return identifier, actual

    def upload(
        self, bundle: Bundle, verifier: str, trial: Trial | None, prior: str | None, tag: str
    ):
        require(
            bundle.app.relay == self.target.relay and bundle.app.origin == self.target.origin,
            "different_service",
            409,
        )
        before = self.current({prior} if prior else set(), tag)
        require(bool(before) == bool(prior), "worker_changed", 409)
        body, mime = multipart(bundle, verifier, trial, first=before is None)
        self.auth.request(CLOUDFLARE, "PUT", self.path, body, mime)

    def online(self):
        state = self.auth.request(CLOUDFLARE, "GET", self.path + "/subdomain")["result"]
        require(
            isinstance(state.get("enabled"), bool) and state.get("previews_enabled") is False,
            "worker_subdomain",
            409,
        )
        return state["enabled"]

    def switch(self, enabled: bool):
        self.auth.request(
            CLOUDFLARE,
            "POST",
            self.path + "/subdomain",
            {"enabled": enabled, "previews_enabled": False},
        )
        require(self.online() is enabled, "worker_subdomain", 409)

    def withdraw(self, allowed: set[str], tag: str):
        self.target.check_worker(self.auth)
        initial = self.current(allowed, tag)
        if initial:
            self.switch(False)
            require(initial == self.current(allowed, tag), "worker_changed", 409)
            self.auth.request(CLOUDFLARE, "DELETE", self.path)
            require(self.current(allowed, tag) is None, "withdrawal_unconfirmed", 409)
