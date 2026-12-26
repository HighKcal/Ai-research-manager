"""Single-PC provisioning. Only the verifier leaves the private PC store."""

import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from pydantic import ConfigDict, Field

from ..catalog import Input, project
from ..common import Problem, Record, decode, digest, require, uid
from ..db import DB, Store, control, machine, private_directory
from ..files import atomic, sync_dir
from ..secrets import create_secret, local_file
from . import probe, registry
from .bundle import Bundle
from .config import Binding, Config, Settings, Trial, configured, load_config, public_pin

PENDING = "remote-pending.json"
ACTIVE = "remote.json"
NOISE = "remote-x25519.key"
CA = "remote-test.pem"


@dataclass(frozen=True)
class Source:
    folder: Path
    publisher: Ed25519PublicKey
    local: bool

    def verified(self):
        return Bundle.verify(self.folder, self.publisher, local=self.local)

    @property
    def signer(self):
        return digest(self.publisher.public_bytes_raw())


class Pending(Input):
    # Keep the exact PEM bytes (including the final LF) across interrupted installs.
    model_config = ConfigDict(str_strip_whitespace=False)
    options: Settings
    prior: Settings | None
    devices_version: int
    reactivating: bool
    token: str = Field(repr=False, pattern="^[A-Za-z0-9_-]{43}$")
    private: str = Field(repr=False, pattern="^[a-f0-9]{64}$")
    ca: str | None = Field(repr=False)


@contextmanager
def exclusive(store: Store):
    with store.lock("maintenance", shared=True), store.lock("remote-setup"), store.lock("private"):
        private_directory(store.root / "secrets")
        yield


def _get(store: Store, name: str) -> bytes | None:
    try:
        return local_file(store, name)
    except FileNotFoundError:
        return None
    except Problem as exc:
        if exc.code == "path_missing":
            return None
        raise


def pending(store: Store) -> Pending | None:
    raw = _get(store, PENDING)
    return Pending.model_validate(decode(raw)) if raw is not None else None


def active(store: Store) -> Settings | None:
    raw = _get(store, ACTIVE)
    if raw is None:
        return None
    options = Settings.model_validate(decode(raw))
    require(options.binding, "unmanaged_remote", 409)
    return options


def _ensure(store: Store, name: str, value: bytes):
    current = _get(store, name)
    if current is None:
        create_secret(store.root / "secrets" / name, value)
    else:
        require(current == value, "remote_key_changed", 403)


def _erase(store: Store, name: str, expected: bytes | None = None):
    data = _get(store, name)
    if data is None:
        return
    require(expected is None or data == expected, "remote_key_changed", 403)
    path = store.root / "secrets" / name
    path.unlink()
    sync_dir(path.parent)


def _disabled(db: DB) -> bool:
    return db.execute("SELECT 1 FROM remote_control WHERE enabled=0").fetchone() is not None


def _bind(store: Store, source: Source, release: Bundle) -> Binding:
    with store.tx() as db:
        database = control(db)["generation"]
    return Binding(
        signer=source.signer, machine=machine(), database=database, generation=release.generation
    )


def _check(db: DB, request: Pending):
    settings = request.options
    binding = settings.binding
    ctl = control(db)
    require(
        binding and binding.machine == machine() and binding.database == ctl["generation"],
        "different_pc",
        403,
    )
    require(
        request.devices_version == ctl["devices_version"]
        and (request.reactivating or not _disabled(db)),
        "installation_cancelled",
        409,
    )
    if settings.trial:
        settings.trial.check()
        project(db, settings.trial.project_id)


def _load(store: Store, source: Source, bundle: Bundle, request: Pending) -> Config:
    opts = request.options
    require(
        opts.binding == _bind(store, source, bundle)
        and opts.app == bundle.app
        and opts.rehearsal == bundle.local,
        "different_release",
        409,
    )
    require(active(store) in (request.prior, opts), "different_release", 409)
    with store.tx() as db:
        _check(db, request)
    _ensure(store, NOISE, bytes.fromhex(request.private))
    _ensure(store, opts.keyfile, request.token.encode("ascii"))
    if request.ca:
        _ensure(store, CA, request.ca.encode("ascii"))
    return load_config(store, opts, bundle.local)


def issue(
    store: Store,
    source: Source,
    *,
    trial: Trial | None = None,
    ca: str | None = None,
    rotate: bool = False,
    reactivate: bool = False,
) -> str:
    """Return only the Worker secret verifier. Reopening a pending release reuses it."""
    with exclusive(store):
        bundle = source.verified()
        require(bool(ca) == bundle.local, "remote_mode", 403)
        staged = pending(store)
        if staged:
            require(staged.options.trial == trial and staged.ca == ca, "different_release", 409)
            return _load(store, source, bundle, staged).options.credential_hash
        old = active(store)
        binding = _bind(store, source, bundle)
        if old:
            require(
                old.binding
                and old.binding.signer == source.signer
                and old.binding.machine == binding.machine
                and old.binding.database == binding.database
                and old.app.origin == bundle.app.origin
                and old.app.relay == bundle.app.relay
                and old.rehearsal == bundle.local,
                "different_service",
                409,
            )
            cfg = configured(store, bundle.local)
            require(cfg.ca == ca, "different_service", 409)
            if old.binding == binding:
                require(old.app == bundle.app and old.trial == trial, "different_release", 409)
                with store.tx() as db:
                    require(not _disabled(db), "remote_disabled", 403)
                return old.credential_hash
            require(rotate and not old.trial and not trial, "rotation_required", 409)
            private = cfg.secret
        else:
            require(
                not rotate and all(_get(store, f) is None for f in (NOISE, "remote-pc.key", CA)),
                "unmanaged_remote",
                409,
            )
            private = X25519PrivateKey.generate().private_bytes_raw()
        with store.tx() as db:
            disabled = _disabled(db)
            require(not disabled or reactivate, "remote_disabled", 403)
            version = control(db)["devices_version"]
            if trial:
                trial.check()
                project(db, trial.project_id)
                require(
                    not db.execute("SELECT 1 FROM remote_installations").fetchone(),
                    "already_paired",
                    409,
                )
        token = secrets.token_urlsafe(32)
        opts = Settings(
            enabled=True,
            app=bundle.app,
            pin=public_pin(private),
            credential_hash=digest(token.encode()),
            rehearsal=bundle.local,
            binding=binding,
            trial=trial,
        )
        require(_get(store, opts.keyfile) is None, "remote_key_changed", 403)
        request = Pending(
            options=opts,
            prior=old,
            devices_version=version,
            reactivating=disabled,
            token=token,
            private=private.hex(),
            ca=ca,
        )
        # Journal before writing either slot. PC launch refuses every unfinished swap.
        atomic(store.root / "secrets" / PENDING, request.model_dump_json().encode())
        return _load(store, source, bundle, request).options.credential_hash


def assert_issued(store: Store, source: Source, release: str, verifier: str):
    """Re-check a staged credential before each external write, without creating a new one."""
    with exclusive(store):
        request = pending(store)
        opts = request.options if request else active(store)
        if opts is None or opts.binding is None:
            raise Problem(409, "installation_cancelled")
        require(
            opts.binding.signer == source.signer
            and opts.app.release == release
            and opts.credential_hash == verifier,
            "different_release",
            409,
        )
        load_config(store, opts, source.local)
        with store.tx() as db:
            if request:
                _check(db, request)
            else:
                require(
                    not _disabled(db) and opts.binding.database == control(db)["generation"],
                    "installation_cancelled",
                    409,
                )


def check_hosted(store: Store, source: Source):
    """Read back the published assets before handing the verifier to the relay."""
    with exclusive(store):
        request = pending(store)
        if not request:
            raise Problem(409, "installation_cancelled")
        bundle = source.verified()
        return probe.static(_load(store, source, bundle, request), bundle)


def activate(store: Store, source: Source) -> Record:
    with exclusive(store):
        bundle = source.verified()
        request = pending(store)
        if not request:
            cfg = configured(store, bundle.local)
            require(
                cfg.app == bundle.app and cfg.options.binding == _bind(store, source, bundle),
                "different_release",
                409,
            )
            with store.tx() as db:
                require(not _disabled(db), "remote_disabled", 403)
            return {"release": cfg.app.release, "state": "installed"}
        cfg = _load(store, source, bundle, request)
        transferred = probe.static(cfg, bundle)
        with store.tx() as db:
            _check(db, request)
        probe.relay(cfg)
        # Recheck under the writer lock. A concurrent emergency stop increments
        # devices_version and wins even if the sockets and hashes were all good.
        require(
            request == pending(store) and _load(store, source, bundle, request) == cfg,
            "installation_cancelled",
            409,
        )
        with store.tx(True) as db:
            _check(db, request)
            if request.reactivating:
                db.execute("DELETE FROM remote_control WHERE enabled=0")
            registry.start(db, cfg, uid())
            db.execute("UPDATE remote_control SET state='offline'")
            atomic(store.root / "secrets" / ACTIVE, cfg.options.model_dump_json().encode())
        if request.prior:
            retired = _get(store, request.prior.keyfile)
            if retired is not None:
                require(digest(retired) == request.prior.credential_hash, "remote_key_changed", 403)
                _erase(store, request.prior.keyfile, retired)
        _erase(store, PENDING)
        return {"release": cfg.app.release, "state": "installed", "verified_bytes": transferred}


def block(store: Store):
    from ..api import disable_remote

    with store.lock("maintenance", shared=True), store.tx(True) as db:
        stage = pending(store)
        require(stage or active(store), "not_installed", 409)
        if not _disabled(db) or (stage and stage.devices_version == control(db)["devices_version"]):
            disable_remote(db)


def remove(store: Store):
    """Power off first. Only remove the managed remote files. Retain the disable tombstone."""
    with exclusive(store):
        working = active(store)
        request = pending(store)
        if working is None and request is None:
            return
        with store.tx(True) as db:
            require(_disabled(db), "block_remote_first", 409)
            require(
                not db.execute("SELECT 1 FROM remote_installations").fetchone(),
                "already_paired",
                409,
            )
            database = control(db)["generation"]
        slots = [
            p
            for p in (
                working,
                request.options if request else None,
                request.prior if request else None,
            )
            if p
        ]
        for opts in slots:
            require(
                opts.binding
                and opts.binding.machine == machine()
                and opts.binding.database == database,
                "different_pc",
                403,
            )
            raw = _get(store, opts.keyfile)
            require(raw is None or digest(raw) == opts.credential_hash, "remote_key_changed", 403)
        private = _get(store, NOISE)
        require(
            private is None or all(public_pin(private) == p.pin for p in slots),
            "remote_key_changed",
            403,
        )
        for opts in slots:
            _erase(store, opts.keyfile)
        _erase(store, NOISE, private)
        if slots[0].rehearsal:
            _erase(store, CA)
        _erase(store, ACTIVE)
        _erase(store, PENDING)
