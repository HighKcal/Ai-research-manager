"""A WebAuthn assertion authorizes one canonical action on one channel, never a session."""

import secrets

from ..access import IDLE
from ..catalog import Input
from ..common import Record, boot_id, digest, now, require
from ..db import DB, one
from . import proofs
from .actions import Action, Preview
from .auth import Identity
from .channel import Peer


class Request(Input):
    action: str
    input: Record


class Finish(Request):
    credential: Record


def match(row: Record, actor: Record, action: Action, preview: Preview):
    require(
        row["session_id"] == actor["session_id"]
        and row["op_id"] == action.body.op_id
        and row["action"] == action.name
        and row["project_id"] == action.pid
        and row["binding"] == preview.binding,
        "confirmation_changed",
        409,
    )


def options(identity: Identity, peer: Peer, action: Action) -> Record:
    with identity.store.tx(True) as db:
        actor = identity.user(db, peer)
        device = identity.device(db, peer)
        preview = action.preview(db, actor, identity.store)
        require(
            not db.execute(
                "SELECT 1 FROM operations WHERE op_id=?", (action.body.op_id,)
            ).fetchone(),
            "check_receipt",
            409,
        )
        until = min(
            device["expires_at"],
            actor["expires_at"],
            actor["last_active"] + IDLE,
            preview.until or actor["expires_at"],
        )
        value = identity.challenge(
            db,
            peer,
            "confirm",
            device["device_id"],
            peer.policy,
            session=actor["session_id"],
            op=action.body.op_id,
            action=action.name,
            project=action.pid,
            binding=preview.binding,
            until=until,
        )
        deadline = one(db, "SELECT expires_at FROM remote_challenges WHERE challenge=?", value)[
            "expires_at"
        ]
        return {
            "preview": preview.data,
            "options": proofs.login(identity.cfg.app, device, value),
            "expires_at": deadline,
        }


def finish(identity: Identity, peer: Peer, action: Action, credential: Record) -> Record:
    with identity.store.tx(True) as db:
        identity.user(db, peer)
        device = identity.device(db, peer)
        row = identity.take(db, peer, "confirm", device["device_id"], peer.policy)
    # An invalid or cancelled ceremony must not be usable again.
    count = proofs.verify_login(identity.cfg.app, row["challenge"], device, credential)
    with identity.store.tx(True) as db:
        identity.fresh(db, peer, row)
        actor = identity.user(db, peer)
        current = identity.device(db, peer)
        require(current["sign_count"] == device["sign_count"], "passkey", 403)
        preview = action.preview(db, actor, identity.store)
        match(row, actor, action, preview)
        require(now() < row["expires_at"], "challenge_expired", 410)
        db.execute(
            "UPDATE remote_installations SET sign_count=? WHERE device_id=?",
            (count, device["device_id"]),
        )
        token = secrets.token_urlsafe(32)
        db.execute(
            "INSERT INTO remote_confirmations(token_hash,challenge,expires_at) VALUES(?,?,?)",
            (digest(token.encode()), row["challenge"], row["expires_at"]),
        )
        peer.check()
        return {"confirmation": token, "expires_at": row["expires_at"]}


def verify(
    db: DB,
    identity: Identity,
    peer: Peer,
    actor: Record,
    action: Action,
    token: str | None,
    committing: bool,
) -> Preview:
    require(token, "confirmation_required", 403)
    key = digest((token or "").encode())
    row = one(
        db,
        "SELECT c.*,t.expires_at AS ticket_until FROM remote_challenges c JOIN remote_confirmations t "
        "USING(challenge) WHERE t.token_hash=? AND c.purpose='confirm' AND c.subject=? AND c.policy=? "
        "AND c.instance=? AND c.channel=? AND c.boot=? AND c.consumed_at IS NOT NULL "
        "AND c.created_at<=? AND c.expires_at>? AND t.expires_at>? AND t.consumed_at IS NULL",
        key,
        actor["device_id"],
        peer.policy,
        identity.instance,
        peer.channel,
        boot_id(),
        now(),
        now(),
        now(),
        code="confirmation_expired",
        status=410,
    )
    preview = action.preview(db, actor, identity.store)
    match(row, actor, action, preview)
    if committing:
        changed = db.execute(
            "UPDATE remote_confirmations SET consumed_at=? "
            "WHERE token_hash=? AND consumed_at IS NULL AND expires_at>?",
            (now(), key, now()),
        )
        require(changed.rowcount == 1, "confirmation_expired", 410)
        preview.until = min(
            row["expires_at"], row["ticket_until"], preview.until or row["expires_at"]
        )
    return preview
