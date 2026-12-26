"""One-use challenges and PC-side sessions, always bound to the current Noise channel."""

import secrets

from pydantic import Field

from ..access import IDLE, LIFETIME, Id, check_session
from ..catalog import Input
from ..common import Problem, Record, boot_id, encode, now, require, uid
from ..db import DB, control, one
from . import proofs
from .channel import Peer
from .config import Config
from .registry import INSTALL_MS, current, installed, logout, pairing


class Begin(Input):
    key: proofs.InstallKey
    proof: str = Field(min_length=1, max_length=512)


class Candidate(Input):
    candidate: Id


class Proof(Candidate):
    proof: str = Field(min_length=1, max_length=512)


class Registration(Candidate):
    credential: Record


class Ready(Candidate):
    alias: Id


class Login(Input):
    credential: Record


class Identity:
    def __init__(self, cfg: Config, instance: str):
        self.cfg = cfg
        self.instance = instance
        self.store = cfg.store

    def check(self, db: DB, peer: Peer) -> Record:
        peer.check()
        require(self.cfg.current(), "remote_disabled", 403)
        return current(db, self.instance)

    def device(self, db: DB, peer: Peer) -> Record:
        row = installed(db, self.check(db, peer), alias=peer.alias)
        require(
            peer.device == row["device_id"] and peer.policy == row["policy"],
            "installation_required",
            403,
        )
        return row

    def user(self, db: DB, peer: Peer) -> Record:
        row = self.device(db, peer)
        session = one(
            db,
            "SELECT * FROM remote_sessions WHERE device_id=? AND policy=? AND "
            "instance=? AND channel=? AND generation=?",
            row["device_id"],
            peer.policy,
            self.instance,
            peer.channel,
            control(db)["generation"],
            code="sign_in",
            status=401,
        )
        actor = check_session(db, session["session_id"], by_id=True)
        require(
            actor["device_id"] == row["device_id"]
            and actor["role"] == "mobile"
            and actor["token_hash"] is None
            and actor["audience"] == self.cfg.app.origin
            and actor["standalone"],
            "sign_in",
            401,
        )
        return actor

    def challenge(
        self,
        db: DB,
        peer: Peer,
        purpose: str,
        subject: str,
        policy: str = "",
        *,
        session: str | None = None,
        op: str | None = None,
        action: str | None = None,
        project: str | None = None,
        binding: str | None = None,
        until: int | None = None,
    ) -> str:
        challenge = secrets.token_urlsafe(32)
        stamp = now()
        deadline = min(stamp + 90000, until if until is not None else stamp + 90000)
        require(deadline > stamp, "expired", 410)
        db.execute(
            "DELETE FROM remote_challenges WHERE expires_at<=? OR (channel=? AND purpose=?)",
            (stamp, peer.channel, purpose),
        )
        db.execute(
            "INSERT INTO remote_challenges(challenge,purpose,subject,instance,boot,channel,policy,"
            "session_id,op_id,action,project_id,binding,created_at,expires_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                challenge,
                purpose,
                subject,
                self.instance,
                boot_id(),
                peer.channel,
                policy,
                session,
                op,
                action,
                project,
                binding,
                stamp,
                deadline,
            ),
        )
        return challenge

    def take(self, db: DB, peer: Peer, purpose: str, subject: str, policy: str = "") -> Record:
        stamp = now()
        return one(
            db,
            "UPDATE remote_challenges SET consumed_at=? WHERE purpose=? AND subject=? "
            "AND instance=? AND boot=? AND channel=? AND policy=? AND consumed_at IS NULL "
            "AND created_at<=? AND expires_at>? RETURNING *",
            stamp,
            purpose,
            subject,
            self.instance,
            boot_id(),
            peer.channel,
            policy,
            stamp,
            stamp,
            code="challenge_expired",
            status=410,
        )

    def fresh(self, db: DB, peer: Peer, row: Record):
        self.check(db, peer)
        require(
            row["created_at"] <= now() < row["expires_at"]
            and db.execute(
                "SELECT 1 FROM remote_challenges WHERE challenge=? AND consumed_at IS NOT NULL "
                "AND channel=? AND instance=?",
                (row["challenge"], peer.channel, self.instance),
            ).fetchone(),
            "challenge_expired",
            410,
        )

    def hello(self, peer: Peer) -> Record:
        with self.store.tx(True) as db:
            ctl = self.check(db, peer)
            db.execute("DELETE FROM remote_challenges")
            if db.execute("SELECT 1 FROM remote_pairs WHERE alias=?", (peer.alias,)).fetchone():
                pair = pairing(db, self.instance, alias=peer.alias)
                require(pair["attempts"] < 8, "pair_limit", 429)
                db.execute("UPDATE remote_pairs SET attempts=attempts+1")
                challenge = self.challenge(
                    db, peer, "claim", pair["pair_id"], until=pair["expires_at"]
                )
                return {"kind": "pair", "challenge": challenge}
            row = installed(db, ctl, alias=peer.alias)
            challenge = self.challenge(
                db, peer, "prove", row["device_id"], row["policy"], until=row["expires_at"]
            )
            return {"kind": "installation", "challenge": challenge}

    def claim(self, peer: Peer, body: Begin) -> Record:
        with self.store.tx(True) as db:
            self.check(db, peer)
            row = pairing(db, self.instance, alias=peer.alias)
            proof = self.take(db, peer, "claim", row["pair_id"])
        proofs.verify_install(body.key, body.proof, proof["challenge"])
        with self.store.tx(True) as db:
            self.fresh(db, peer, proof)
            row = pairing(db, self.instance, alias=peer.alias)
            key = body.key.model_dump()
            if row["state"] == "open":
                db.execute(
                    "UPDATE remote_pairs SET state='claimed',candidate=?,install_json=?,digits=?,user_handle=?",
                    (
                        uid(),
                        encode(key),
                        f"{secrets.randbelow(1000000):06d}",
                        secrets.token_urlsafe(32),
                    ),
                )
            else:
                require(row["install"] == key, "other_candidate", 403)
            db.execute("UPDATE remote_pairs SET channel=?", (peer.channel,))
            row = pairing(db, self.instance, alias=peer.alias)
            result = {
                k: row[k] for k in ("candidate", "digits", "state", "next_alias", "expires_at")
            }
            if not row["passkey"]:
                value = self.challenge(
                    db, peer, "register", row["pair_id"], until=row["expires_at"]
                )
                result["options"] = proofs.registration(self.cfg.app, row["user_handle"], value)
            peer.check()
            return result

    def candidate(self, db: DB, peer: Peer, key: str) -> Record:
        self.check(db, peer)
        row = pairing(db, self.instance, alias=peer.alias)
        require(row["channel"] == peer.channel and row["candidate"] == key, "other_candidate", 403)
        return row

    def register(self, peer: Peer, body: Registration) -> Record:
        with self.store.tx(True) as db:
            row = self.candidate(db, peer, body.candidate)
            proof = self.take(db, peer, "register", row["pair_id"])
        cred = proofs.verify_registration(self.cfg.app, proof["challenge"], body.credential)
        with self.store.tx(True) as db:
            self.fresh(db, peer, proof)
            row = self.candidate(db, peer, body.candidate)
            require(row["state"] == "claimed" and not row["passkey"], "pair_not_ready", 409)
            alias = uid()
            db.execute("UPDATE remote_pairs SET passkey_json=?,next_alias=?", (encode(cred), alias))
            peer.check()
            return {"next_alias": alias}

    def ready(self, peer: Peer, body: Ready) -> Record:
        with self.store.tx(True) as db:
            row = self.candidate(db, peer, body.candidate)
            require(row["next_alias"] == body.alias and row["passkey"], "pair_not_ready", 409)
            db.execute("UPDATE remote_pairs SET ready_at=?, state='pending_pc'", (now(),))
            peer.check()
            return {"state": "pending_pc"}

    def prove(self, peer: Peer, body: Proof) -> Record:
        with self.store.tx(True) as db:
            row = installed(db, self.check(db, peer), alias=peer.alias)
            require(row["device_id"] == body.candidate, "installation_required", 403)
            proof = self.take(db, peer, "prove", row["device_id"], row["policy"])
        proofs.verify_install(
            proofs.InstallKey.model_validate(row["install"]), body.proof, proof["challenge"]
        )
        with self.store.tx(True) as db:
            self.fresh(db, peer, proof)
            row = installed(db, self.check(db, peer), alias=peer.alias)
            require(
                row["policy"] == proof["policy"] and row["device_id"] == proof["subject"],
                "installation_required",
                403,
            )
            db.execute(
                "DELETE FROM remote_challenges WHERE subject=? AND channel!=? AND purpose IN ('login','confirm')",
                (row["device_id"], peer.channel),
            )
            db.execute(
                "UPDATE remote_sessions SET channel=? WHERE device_id=? AND instance=? AND policy=?",
                (peer.channel, row["device_id"], self.instance, row["policy"]),
            )
            peer.check()
        peer.device = row["device_id"]
        peer.policy = row["policy"]
        return {"state": "active"}

    def options(self, peer: Peer) -> Record:
        with self.store.tx(True) as db:
            row = self.device(db, peer)
            value = self.challenge(
                db, peer, "login", row["device_id"], row["policy"], until=row["expires_at"]
            )
            return {"options": proofs.login(self.cfg.app, row, value)}

    def login(self, peer: Peer, body: Login) -> Record:
        with self.store.tx(True) as db:
            row = self.device(db, peer)
            proof = self.take(db, peer, "login", row["device_id"], row["policy"])
        count = proofs.verify_login(self.cfg.app, proof["challenge"], row, body.credential)
        with self.store.tx(True) as db:
            self.fresh(db, peer, proof)
            active = self.device(db, peer)
            require(active["sign_count"] == row["sign_count"], "passkey", 403)
            key = active["device_id"]
            logout(db, key)
            stamp = now()
            db.execute(
                "UPDATE remote_installations SET sign_count=?,last_login=?,expires_at=? WHERE device_id=?",
                (count, stamp, stamp + INSTALL_MS, key),
            )
            sid = uid()
            db.execute(
                "INSERT INTO sessions(session_id,device_id,audience,boot,created_at,last_active,expires_at,standalone) "
                "VALUES(?,?,?,?,?,?,?,1)",
                (sid, key, self.cfg.app.origin, boot_id(), stamp, stamp, stamp + LIFETIME),
            )
            db.execute(
                "INSERT INTO remote_sessions(session_id,device_id,instance,channel,policy,generation) "
                "VALUES(?,?,?,?,?,?)",
                (
                    sid,
                    key,
                    self.instance,
                    peer.channel,
                    active["policy"],
                    control(db)["generation"],
                ),
            )
            peer.check()
            peer.cursor = peer.missing = None
        return {"state": "signed_in"}

    def me(self, db: DB, peer: Peer) -> Record:
        actor = self.user(db, peer)
        return {
            "role": "mobile",
            "name": actor["name"],
            "device_id": actor["device_id"],
            "version": actor["version"],
            "expires_at": actor["expires_at"],
            "idle_until": actor["last_active"] + IDLE,
        }

    def authenticate(self, peer: Peer, action: str, values: Record) -> Record:
        match action:
            case "pair.begin":
                return self.claim(peer, Begin.model_validate(values))
            case "pair.register":
                return self.register(peer, Registration.model_validate(values))
            case "pair.ready":
                return self.ready(peer, Ready.model_validate(values))
            case "pair.status":
                candidate = Candidate.model_validate(values)
                with self.store.tx() as db:
                    if peer.device:
                        require(
                            self.device(db, peer)["device_id"] == candidate.candidate,
                            "installation_required",
                            403,
                        )
                        return {"state": "active"}
                    return {"state": self.candidate(db, peer, candidate.candidate)["state"]}
            case "install.prove":
                return self.prove(peer, Proof.model_validate(values))
            case "login.options":
                Input.model_validate(values)
                return self.options(peer)
            case "login.finish":
                return self.login(peer, Login.model_validate(values))
            case _:
                raise Problem(403, "action_denied")
