"""Explicit mobile actions. Neither HTTP credentials nor routes cross the channel."""

from .. import api, conversations, notices, worker
from ..access import Boundary, Id, OpId, Service, Write, session_valid
from ..catalog import Input
from ..common import Problem, Record, fingerprint, now, require
from ..db import DB, control, expect, seq
from . import confirmation, plans, registry, views
from .actions import ACTIONS, Action, Preview
from .auth import Identity
from .channel import Peer
from .scope import grant


class Close(Write):
    original_op_id: OpId


class Unsubscribe(Write):
    subscription_id: Id


class Relay(Service[Record]):
    """A single packet, with credentials obtained from the live channel only."""

    def __init__(self, identity: Identity, peer: Peer, action: str, boundary: Boundary):
        require(
            boundary.mode == "relay"
            and boundary.origin == identity.cfg.app.origin
            and boundary.store is identity.store,
            "action_denied",
            403,
        )
        super().__init__(boundary)
        self.identity = identity
        self.peer = peer
        self.action = action
        self.original: str | None = None
        self.scope = "device"
        self.snapshot: Record = {}
        self.session = ""
        self.command: Action | None = None
        self.proof: str | None = None
        self.preview: Preview | None = None

    @property
    def standalone(self) -> bool:
        return True

    def auth(self, db: DB, admin: bool = False) -> Record:
        require(not admin, "admin_only", 403)
        user = self.identity.user(db, self.peer)
        require(not self.session or self.session == user["session_id"], "sign_in", 401)
        if self.command:
            self.command.authorize(db, user)
        self.session = user["session_id"]
        return user

    def signature(self, body: Write) -> str:
        if self.command:
            return self.command.signature()
        return fingerprint([self.action, self.original, body.model_dump(exclude={"op_id"})])

    def authorize_new(self, db: DB, actor: Record, body: Write, committing: bool):
        if self.command:
            if self.command.risky:
                self.preview = confirmation.verify(
                    db, self.identity, self.peer, actor, self.command, self.proof, committing
                )
            else:
                require(self.proof is None, "confirmation_unexpected", 422)
        elif self.action == "operation.close":
            require(
                self.original and self.original == self.peer.missing, "read_original_first", 409
            )
        else:
            require(
                self.action in ("session.logout", "push.subscribe", "push.unsubscribe"),
                "action_denied",
                403,
            )

    def recorded(self, db: DB, actor: Record, body: Write, result: Record):
        db.execute(
            "INSERT INTO remote_receipts(op_id,action,scope) VALUES(?,?,?)",
            (body.op_id, self.action, self.scope),
        )
        if self.command:
            require(result.get("project_id") == self.command.pid, "scope_changed", 409)
        if self.preview and self.scope == "experiments":
            plans.verify_saved(db, self.preview.data["plans"], result)
        require(session_valid(actor), "sign_in", 401)
        if self.action == "session.logout":
            self.identity.device(db, self.peer)
        else:
            self.auth(db)
        if self.preview:
            runtime, permit = worker.worker_status(self.store)
            require(runtime == "present", "worker_required", 409)
            if self.preview.permit:
                require(permit == self.preview.permit, "codex_not_allowed", 403)
            # A slow business commit can outlive its proof. Reject in the same write
            # transaction so the mutation, receipt and ticket use roll back together.
            require(self.preview.until and now() < self.preview.until, "confirmation_expired", 410)
        if self.command and self.command.kind == "request":
            require(
                not conversations.expired(conversations.latest_request(db, self.command.key)),
                "expired",
                410,
            )
        self.peer.check()

    def output(self, db: DB, result: Record, status: int) -> Record:
        self.snapshot = {
            "as_of_seq": seq(db),
            "generation": control(db)["generation"],
            "server_time": now(),
        }
        return result

    def view(self, values: Record) -> Record:
        def select(db: DB, actor: Record) -> Record:
            if self.action == "session.me":
                Input.model_validate(values)
                return {
                    **self.identity.me(db, self.peer),
                    "worker": worker.worker_status(self.store)[0],
                    **views.pick(
                        notices.status(db, actor, self.boundary),
                        "subscription subscriptions_version subscription_gone",
                    ),
                    "push_key": self.boundary.push_key if self.boundary.enabled() else None,
                }
            return views.read(db, self.store, actor, self.action, values)

        try:
            result = self.read(select)
        except Problem as exc:
            if self.action == "operation.read" and exc.code == "not_recorded" and exc.status == 404:
                self.peer.missing = views.Operation.model_validate(values).op_id
            raise
        # A slow file inspection must not carry old credentials or an old registration
        # across the point where its result leaves the PC.
        with self.store.tx() as db:
            actor = self.auth(db)
            if values.get("project_id"):
                grant(
                    db,
                    actor["device_id"],
                    values["project_id"],
                    history=values.get("history", False),
                )
        self.snapshot = {k: result.pop(k) for k in ("generation", "as_of_seq", "server_time")}
        if self.action == "session.me":
            self.peer.cursor = self.snapshot["as_of_seq"]
        return result

    def confirm(self, values: Record) -> Record:
        if self.action == "confirm.options":
            request = confirmation.Request.model_validate(values)
            result = confirmation.options(
                self.identity, self.peer, Action.parse(request.action, request.input)
            )
        else:
            request = confirmation.Finish.model_validate(values)
            result = confirmation.finish(
                self.identity,
                self.peer,
                Action.parse(request.action, request.input),
                request.credential,
            )
        with self.store.tx() as db:
            self.auth(db)
            return self.output(db, result, 200)

    def dispatch(self, values: Record, confirmation: str | None) -> Record:
        if self.identity.cfg.options.trial and self.action != "session.logout":
            # Auth and pairing have their own channel-bound handlers. All other
            # trial traffic must pass the explicit read-only projection list.
            require(confirmation is None, "trial_read_only", 403)
            return self.view(values)
        if self.action in ACTIONS:
            self.command = Action.parse(self.action, values)
            self.scope = self.command.scope
            self.proof = confirmation
            return self.command.apply(self)
        require(confirmation is None, "action_denied", 403)
        if self.action in ("confirm.options", "confirm.finish"):
            return self.confirm(values)
        if self.action == "push.subscribe":
            result = notices.subscribe(notices.Subscribe.model_validate(values), self)
            assert isinstance(result, dict)
            return result
        if self.action == "push.unsubscribe":
            cancel = Unsubscribe.model_validate(values)
            self.original = cancel.subscription_id
            result = notices.revoke(
                self.original, Write(op_id=cancel.op_id, version=cancel.version), self
            )
            assert isinstance(result, dict)
            return result
        if self.action == "session.logout":
            body = Write.model_validate(values)

            def revoke(db: DB, actor: Record):
                expect(actor, body.version)
                registry.logout(db, actor["device_id"])
                return {"state": "revoked", "version": body.version + 1}

            result = self.write(body, revoke)
            self.peer.cursor = self.peer.missing = None
            return result
        if self.action == "operation.close":
            close = Close.model_validate(values)
            self.original = close.original_op_id
            result = api.close_operation(
                self.original, Write(op_id=close.op_id, version=close.version), self
            )
            assert isinstance(result, dict)
            self.peer.missing = None
            return result
        return self.view(values)
