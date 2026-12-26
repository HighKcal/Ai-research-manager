"""An operator-owned journal. No login, PC credential or research content in the journal."""

import socket
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from time import sleep
from typing import Annotated, Literal

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import Field
from websockets.exceptions import InvalidStatus

from ..catalog import Input
from ..common import Problem, Record, decode, require, uid
from ..db import Store, control, overlaps, private_directory
from ..files import atomic, sync_dir
from ..secrets import create_secret, local_file
from . import provision as pc
from .bundle import build
from .config import Trial
from .hosting import Hosting
from .provider import Credentials, dry_run
from .targets import Target
from .workers import Worker

type Key = Annotated[str, Field(pattern="^[0-9a-f]{32}$")]
type Phase = Literal[
    "local",
    "issued",
    "creating",
    "upload",
    "publishing",
    "hosted",
    "updating",
    "worker",
    "opening",
    "connect",
    "ready",
    "withdraw",
    "retired",
]


class Plan(Input):
    target: Target
    database: Key
    signer: str = Field(pattern="^[0-9a-f]{64}$")
    release: Key
    previous: Key | None = None
    trial: Trial | None = None
    versions: dict[Key, str] = Field(default_factory=dict)
    tag: str = Field(default="", pattern="^([0-9a-f]{32})?$")
    phase: Phase = "local"
    reactivate: bool = False


type Approve = Callable[[Plan, Record, bool], bool]


def _probe_when_ready[T](probe: Callable[[], T], guard: Callable[[], None]) -> T:
    """Retry endpoint propagation only. Never repeat issue, publication or app actions."""
    delays = iter((2, 4, 8, 16, 30))
    while True:
        try:
            return probe()
        except (socket.gaierror, InvalidStatus, Problem) as exc:
            if isinstance(exc, Problem) and exc.code != "remote_unavailable":
                raise
            if isinstance(exc, InvalidStatus) and exc.response.status_code not in (
                404,
                502,
                503,
                504,
            ):
                raise
            delay = next(delays, None)
            if delay is None:
                raise
            guard()
            sleep(delay)


class Journal:
    def __init__(self, folder: Path):
        self.folder = folder
        self.local = Store(folder)

    @contextmanager
    def lock(self):
        private_directory(self.folder, True)
        with self.local.lock("operator"):
            private_directory(self.folder / "secrets", True)
            private_directory(self.folder / "releases", True)
            yield self

    @property
    def path(self):
        return self.folder / "secrets" / "operator.json"

    def read(self):
        if not self.path.exists():
            return None
        return Plan.model_validate(decode(local_file(self.local, "operator.json")))

    def checkpoint(self, plan: Plan, phase: Phase):
        plan.phase = phase
        atomic(self.path, plan.model_dump_json().encode())

    def _signer(self, *, create=False):
        path = self.folder / "secrets" / "publisher.key"
        if create and not path.exists():
            create_secret(path, Ed25519PrivateKey.generate().private_bytes_raw())
        return Ed25519PrivateKey.from_private_bytes(local_file(self.local, path.name, 32))

    def source(self, plan: Plan):
        signer = self._signer()
        source = pc.Source(self.folder / "releases" / plan.release, signer.public_key(), False)
        require(source.signer == plan.signer, "untrusted_release", 403)
        return source

    def _binding(self, store: Store):
        require(not overlaps(store.root, self.folder), "operator_directory")
        with store.tx() as db:
            return control(db)["generation"]

    def prepare(
        self,
        store: Store,
        target: Target,
        *,
        trial: Trial | None = None,
        action: Literal["install", "rotate", "rollback"] = "install",
        reactivate: bool = False,
    ):
        """Only local work. Do not replace the journal until the operator confirms publication."""
        existing = self.read()
        database = self._binding(store)
        key = self._signer(create=existing is None or existing.phase == "retired")
        if action == "install":
            require(existing is None or existing.phase == "retired", "already_configured", 409)
            require(not pc.active(store) and not pc.pending(store), "already_configured", 409)
            if trial:
                trial.check()
            versions, previous, tag = {}, None, ""
        else:
            if not existing:
                raise Problem(409, "not_installed")
            require(
                existing.phase == "ready"
                and not existing.trial
                and not trial
                and existing.database == database
                and existing.target == target,
                "different_service",
                409,
            )
            self.source(existing).verified()
            prior = pc.active(store)
            require(
                prior and prior.app.release == existing.release and not pc.pending(store),
                "different_release",
                409,
            )
            versions, previous, tag = dict(existing.versions), existing.release, existing.tag
        if action == "rollback":
            if not existing or not existing.previous:
                raise Problem(409, "no_previous_release")
            release = existing.previous
        else:
            bundle = build(target.origin, target.relay, uid(), local=False)
            release = bundle.app.release
            bundle.save(self.folder / "releases" / release, key)
        source = pc.Source(self.folder / "releases" / release, key.public_key(), False)
        bundle = source.verified()
        require(
            bundle.app.origin == target.origin
            and bundle.app.relay == target.relay
            and bundle.app.release == release,
            "different_service",
            409,
        )
        return Plan(
            target=target,
            database=database,
            signer=source.signer,
            release=release,
            previous=previous,
            trial=trial,
            versions=versions,
            tag=tag,
            reactivate=reactivate,
        )

    def publish(self, store: Store, auth: Credentials, plan: Plan, approve: Approve):
        """There is no unattended publish path, including after a crash."""
        saved = self.read()
        require(self._binding(store) == plan.database, "different_database", 403)
        require(plan.phase not in ("withdraw", "retired"), "deployment_closed", 409)
        if saved != plan:
            require(
                plan.phase == "local"
                and (
                    saved is None
                    or saved.phase == "retired"
                    or (
                        saved.phase == "ready"
                        and saved.release == plan.previous
                        and saved.target == plan.target
                    )
                ),
                "deployment_changed",
                409,
            )
        if plan.trial:
            plan.trial.check()
        source = self.source(plan)
        bundle = source.verified()
        target, key = plan.target, plan.release
        require(
            bundle.app.origin == target.origin
            and bundle.app.relay == target.relay
            and bundle.app.release == key,
            "different_release",
            409,
        )
        dry_run(bundle)
        hosting, worker = Hosting(auth, target), Worker(auth, target)
        checked = target.free(auth)
        known = hosting.inventory(plan.versions)
        live = hosting.live(known)
        current = worker.current(set(plan.versions), plan.tag)
        if plan.phase == "local":
            require(
                live == plan.previous and (current[0] if current else None) == plan.previous,
                "provider_changed",
                409,
            )
        require(
            approve(plan.model_copy(deep=True), bundle.inventory(), checked) is True,
            "publication_declined",
            403,
        )
        require(self.read() == saved and target.free(auth) == checked, "deployment_changed", 409)
        if plan.phase == "ready":
            require(
                live == key and current and current[0] == key and worker.online(),
                "provider_changed",
                409,
            )
            return pc.activate(store, source)
        if plan.phase == "local":
            self.checkpoint(plan, "local")
        else:
            require(pc.pending(store) or pc.active(store), "installation_cancelled", 409)
        verifier = pc.issue(
            store, source, trial=plan.trial, rotate=bool(plan.previous), reactivate=plan.reactivate
        )
        if plan.phase == "local":
            self.checkpoint(plan, "issued")

        def guard():
            if plan.trial:
                plan.trial.check()
            require(self.read() == plan, "installation_cancelled", 409)
            pc.assert_issued(store, source, key, verifier)

        def public_step():
            require(target.free(auth) == checked, "deployment_changed", 409)
            guard()

        guard()
        if plan.phase == "issued":
            if key in plan.versions:
                require(key in known, "hosting_changed", 409)
            else:
                # A lost create response is reconciled by the release label.
                # If the provider cannot confirm it, never issue a second create.
                public_step()
                plan.versions[key] = ""
                self.checkpoint(plan, "creating")
                plan.versions[key] = hosting.create(bundle)
            self.checkpoint(plan, "upload")
        if plan.phase == "creating":
            require(key in known, "provider_unconfirmed", 503)
            plan.versions[key] = known[key]["name"]
            self.checkpoint(plan, "upload")
        if plan.phase == "upload":
            known = hosting.inventory(plan.versions)
            require(key in known and hosting.live(known) == plan.previous, "hosting_changed", 409)
            hosting.populate(bundle, known[key], guard)
            public_step()
            require(hosting.live(known) == plan.previous, "hosting_changed", 409)
            guard()
            self.checkpoint(plan, "publishing")
            hosting.release(plan.versions[key], key)
        if plan.phase == "publishing":
            require(
                hosting.live(hosting.inventory(plan.versions)) == key, "provider_unconfirmed", 503
            )
            self.checkpoint(plan, "hosted")

        def still_pending():
            guard()
            require(pc.pending(store), "installation_cancelled", 409)

        def check_public_app():
            guard()
            return pc.check_hosted(store, source)

        if plan.phase == "hosted":
            # Do not register this PC with the relay until the actual public app, headers and
            # bytes match the signed release. Activation independently checks them again.
            _probe_when_ready(check_public_app, still_pending)
            public_step()
            require(hosting.live(hosting.inventory(plan.versions)) == key, "hosting_changed", 409)
            guard()
            self.checkpoint(plan, "updating")
            worker.upload(bundle, verifier, plan.trial, plan.previous, plan.tag)
        if plan.phase == "updating":
            remote = worker.current(set(plan.versions), plan.tag)
            if not remote or remote[0] != key:
                raise Problem(503, "provider_unconfirmed")
            plan.tag = remote[1]
            self.checkpoint(plan, "worker")
        if plan.phase == "worker":
            public_step()
            require(worker.current({key}, plan.tag), "worker_changed", 409)
            guard()
            self.checkpoint(plan, "opening")
            worker.switch(True)
        if plan.phase == "opening":
            require(
                worker.current({key}, plan.tag) and worker.online(), "provider_unconfirmed", 503
            )
            self.checkpoint(plan, "connect")
        require(plan.phase == "connect", "deployment_changed", 409)

        def connect():
            public_step()
            require(
                worker.current({key}, plan.tag)
                and worker.online()
                and hosting.live(hosting.inventory(plan.versions)) == key,
                "provider_changed",
                409,
            )
            return pc.activate(store, source)

        result = _probe_when_ready(connect, still_pending)
        self.checkpoint(plan, "ready")
        return result

    def stop(self, store: Store, plan: Plan):
        """Run locally before a withdrawal login. The disable tombstone survives interruptions."""
        require(
            self.read() == plan and self._binding(store) == plan.database, "deployment_changed", 409
        )
        if plan.phase == "retired":
            return
        current = pc.active(store)
        pending = pc.pending(store)
        for slot in [current, pending.options if pending else None]:
            if slot:
                require(
                    slot.binding
                    and slot.binding.signer == plan.signer
                    and slot.app.origin == plan.target.origin
                    and slot.app.relay == plan.target.relay
                    and slot.app.release in (plan.previous, plan.release),
                    "different_service",
                    409,
                )
        self.checkpoint(plan, "withdraw")
        if current or pending:
            pc.block(store)

    def withdraw(self, store: Store, auth: Credentials, plan: Plan):
        require(
            self.read() == plan
            and self._binding(store) == plan.database
            and plan.phase == "withdraw",
            "block_remote_first",
            409,
        )
        # Independent cleanup. Always try both providers and the private key slots.
        errors = []
        for action in (
            lambda: Worker(auth, plan.target).withdraw(set(plan.versions), plan.tag),
            lambda: Hosting(auth, plan.target).withdraw(plan.versions),
            lambda: pc.remove(store),
        ):
            try:
                action()
            except (Problem, OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(exc)
        if errors:
            raise Problem(409, "withdrawal_unconfirmed") from None
        self.checkpoint(plan, "retired")
        if plan.trial:
            (self.folder / "secrets" / "publisher.key").unlink(missing_ok=True)
            sync_dir(self.folder / "secrets")
