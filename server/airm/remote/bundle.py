"""Build once. Authenticate exactly the public shell and the separate Worker before use."""

import base64
import hashlib
import os
import re
import subprocess
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from ..common import PLATFORM, Problem, Record, decode, digest, encode, require
from ..db import private_directory
from ..files import materialize, read, root_handle, scan
from .config import Release

COMPATIBILITY = "2026-12-01"
STATIC = frozenset({"index.html", "sw.js", "manifest.webmanifest", "release.json"})
ASSET = re.compile(
    r"assets/(?:index-[\w-]{8,}\.(?:js|css)|jsQR-[\w-]{8,}\.js|"
    r"channel_bg-[\w-]{8,}\.wasm|mark-(?:180|192|512)-[0-9a-f]{16}\.png)"
)
MAX_PUBLIC = 5_000_000
MAX_WORKER = 1_000_000
SIGNATURE = "release.ed25519"
INDEX = "inventory.json"
ROOM = "worker/room.js"


def headers(app: Release) -> dict[str, str]:
    return {
        "Content-Security-Policy": (
            "default-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; "
            "script-src 'self' 'wasm-unsafe-eval'; manifest-src 'self'; style-src 'self'; "
            f"worker-src 'self'; img-src 'self' blob:; connect-src 'self' {app.relay}"
        ),
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "microphone=(), geolocation=(), camera=(self)",
        "Cross-Origin-Resource-Policy": "same-origin",
    }


def config(app: Release) -> dict[str, bytes]:
    # No default site, shared Firebase project, extra Worker routes or preview URLs.
    hosting = {
        "public": "public",
        "site": app.rp.split(".")[0],
        "headers": [
            {"source": "**", "headers": [{"key": k, "value": v} for k, v in headers(app).items()]},
            {
                "source": "/assets/**",
                "headers": [
                    {"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}
                ],
            },
            *[
                {"source": path, "headers": [{"key": "Cache-Control", "value": "no-store"}]}
                for path in ["/", *sorted("/" + f for f in STATIC)]
            ],
        ],
    }
    worker = {
        "name": app.relay.removeprefix("wss://").split(".")[0],
        "main": ROOM,
        "compatibility_date": COMPATIBILITY,
        "workers_dev": True,
        "preview_urls": False,
        "no_bundle": True,
        "send_metrics": False,
        "upload_source_maps": False,
        "observability": {"enabled": False},
        "vars": {"APP_ORIGIN": app.origin, "RELEASE": app.release},
        "durable_objects": {"bindings": [{"name": "ROOM", "class_name": "PersonalRoom"}]},
        "migrations": [{"tag": "v1", "new_sqlite_classes": ["PersonalRoom"]}],
    }
    return {
        "firebase.json": encode({"hosting": hosting}).encode(),
        "wrangler.json": encode(worker).encode(),
    }


def contents(folder: Path) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    left = MAX_PUBLIC + MAX_WORKER + 65536
    with root_handle(folder) as fd:
        for name in scan(fd, max_files=32):
            value = read(fd, name, left)
            left -= len(value)
            result[name] = value
    return result


def validate(public: dict[str, bytes], room: bytes, local: bool, generation: str) -> Release:
    require(STATIC <= public.keys() and len(public) == len(STATIC) + 7, "asset_list")
    assets = public.keys() - STATIC
    require(all(ASSET.fullmatch(f) for f in assets), "asset_list")
    require(re.fullmatch("[0-9a-f]{32}", generation), "pc_generation")
    require(
        0 < len(room) <= MAX_WORKER
        and b"PersonalRoom" in room
        and b"PC_SHA256" in room
        and b"sourceMappingURL" not in room,
        "worker_bundle",
    )
    require(sum(map(len, public.values())) <= MAX_PUBLIC, "asset_size")
    app = Release.model_validate(decode(public["release.json"]))
    app.check(local)
    meta = f'<meta name="airm-release" content="{app.release}"/>'.encode()
    page = public["index.html"]
    require(page.count(meta) == 1, "release_changed")
    pins = 0
    for name in assets:
        raw = public[name]
        pin = base64.b64encode(hashlib.sha256(raw).digest())
        require(
            len(raw) > 0 and pin in public["sw.js"] and ("/" + name).encode() in public["sw.js"],
            "asset_integrity",
        )
        if name.startswith("assets/index-"):
            attr = "href" if name.endswith(".css") else "src"
            require(
                b'integrity="sha256-' + pin + b'" ' + f'{attr}="/{name}"'.encode() in page,
                "asset_integrity",
            )
            pins += 1
    require(pins == 2 and any(f.endswith(".wasm") for f in assets), "asset_integrity")
    h = hashlib.sha256(f"airm-generation {generation}\n".encode())
    for name, raw in sorted(public.items()):
        require(
            not any(
                t in raw
                for t in (
                    b"/api/v1/",
                    b"PC_SHA256",
                    b"sourceMappingURL=",
                    b"PRIVATE KEY-----",
                    b"Bearer ",
                    b"/home/",
                )
            ),
            "non_public_bytes",
        )
        if name != "release.json":
            h.update(f"remote-dist/{name}\n".encode())
            h.update(
                hashlib.sha256(raw.replace(meta, b"") if name == "index.html" else raw).digest()
            )
    h.update(room)
    require(h.hexdigest()[:32] == app.release, "release_changed")
    return app


def gzip(raw: bytes) -> bytes:
    # This same payload is hashed for Hosting and uploaded, without a build timestamp.
    return zlib.compress(raw, level=9, wbits=31)


@dataclass(frozen=True)
class Bundle:
    app: Release
    local: bool
    generation: str
    public: dict[str, bytes] = field(repr=False)
    room: bytes = field(repr=False)

    def files(self) -> dict[str, bytes]:
        app = validate(self.public, self.room, self.local, self.generation)
        require(app == self.app, "release_changed")
        return {
            **{"public/" + k: v for k, v in self.public.items()},
            ROOM: self.room,
            **({} if self.local else config(app)),
        }

    def inventory(self) -> Record:
        files = self.files()
        return {
            "schema": 1,
            "app": self.app.model_dump(),
            "rehearsal": self.local,
            "generation": self.generation,
            "public_bytes": sum(map(len, self.public.values())),
            "gzip_bytes": sum(len(gzip(v)) for v in self.public.values()),
            "files": {p: {"sha256": digest(v), "bytes": len(v)} for p, v in files.items()},
        }

    def save(self, destination: Path, signer: Ed25519PrivateKey):
        private_directory(destination.parent)
        inventory = encode(self.inventory()).encode()
        materialize(
            destination, {**self.files(), INDEX: inventory, SIGNATURE: signer.sign(inventory)}
        )

    @classmethod
    def verify(cls, folder: Path, trusted: Ed25519PublicKey, *, local: bool):
        private_directory(folder)
        files = contents(folder)
        require({SIGNATURE, INDEX, ROOM} <= files.keys(), "missing_release")
        inventory = files.pop(INDEX)
        try:
            trusted.verify(files.pop(SIGNATURE), inventory)
        except InvalidSignature:
            raise Problem(403, "untrusted_release") from None
        meta = decode(inventory)
        require(meta["rehearsal"] is local, "remote_mode", 403)
        app = Release.model_validate(meta["app"])
        pub = {k[7:]: v for k, v in files.items() if k.startswith("public/")}
        candidate = cls(app, local, meta["generation"], pub, files[ROOM])
        require(
            files == candidate.files() and encode(candidate.inventory()).encode() == inventory,
            "release_changed",
            409,
        )
        return candidate


def build(origin: str, relay: str, generation: str, *, local: bool) -> Bundle:
    expected = Release(protocol_version=2, origin=origin, relay=relay, release="0" * 32)
    expected.check(local)
    require(re.fullmatch("[0-9a-f]{32}", generation), "pc_generation")
    # Neither reuse nor clear a developer's dist, test build, env or private settings.
    source = PLATFORM / "web"
    with tempfile.TemporaryDirectory(prefix="airm-build-") as scratch:
        web = Path(scratch) / "web"
        files = {}
        for part in ("src", "noise", "remote", "scripts", "relay/src"):
            with root_handle(source / part) as tree:
                for name in scan(tree):
                    files[part + "/" + name] = read(tree, name, MAX_PUBLIC)
        with root_handle(source) as tree:
            for name in (
                "package.json",
                "tsconfig.json",
                "relay/package.json",
                "relay/tsconfig.json",
            ):
                files[name] = read(tree, name)
        materialize(web, files)
        for name in ("node_modules", "relay/node_modules"):
            deps = source / name
            require(deps.is_dir() and deps.resolve() == deps, "build_dependencies")
            (web / name).symlink_to(deps, target_is_directory=True)
        env = {
            "HOME": scratch,
            "PATH": os.environ["PATH"],
            "LANG": "C.UTF-8",
            "npm_config_offline": "true",
        }
        for cwd, argv in (
            (web / "relay", ["npm", "run", "build"]),
            (
                web,
                [
                    "node",
                    "scripts/remote.mjs",
                    origin,
                    relay,
                    *(["--local"] if local else []),
                    generation,
                ],
            ),
        ):
            subprocess.run(argv, cwd=cwd, env=env, check=True, timeout=120, capture_output=True)
        pub = contents(web / "remote-dist")
        with root_handle(web / "relay/dist") as fd:
            room = read(fd, "room.js", MAX_WORKER)
    app = validate(pub, room, local, generation)
    require(app.origin == origin and app.relay == relay, "remote_origin", 403)
    return Bundle(app, local, generation, pub, room)
