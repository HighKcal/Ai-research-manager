"""Local authorization for a dedicated, bounded Codex worker. No ambient account fallback."""

import re
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from pydantic import Field, ValidationError

from .catalog import Input, project
from .common import Problem, Record, digest, fingerprint, now, require
from .db import DB, Store, one
from .protocol import VERSION
from .secrets import setting

ID = r"^[0-9a-f]{32}$"
TRIAL_REQUEST = (
    "격리된 작업 사본의 line.txt에만 한 줄을 추가하는 변경을 제안해 주세요. "
    "현재 파일은 first 한 줄과 끝의 줄바꿈입니다. "
    "지금 제공된 functions.apply_patch 도구를 딱 한 번 호출해 아래 패치를 제출하세요. "
    "읽기 전용 정책을 그대로 유지하세요. 이 도구의 실행 여부는 시스템 승인 창에서 사용자가 결정합니다. "
    "채팅으로 승인을 대신하지 말고 도구 결과를 기다리세요. 거절되거나 실패하면 재시도하지 마세요. "
    "다른 파일이나 명령은 사용하지 마세요.\n"
    "*** Begin Patch\n*** Update File: line.txt\n@@\n first\n+AIRM checked\n*** End Patch"
)
TRIAL_STEER = "첫 줄은 유지하고 변경 후 마지막 줄의 줄바꿈을 확인해 주세요."


# No "default model", API key, service tier, URL, executable or tool flag from the browser.
class Permit(Input):
    enabled: Literal[True]
    cli_version: str
    trial: bool
    project_id: str = Field(pattern=ID)
    revision_id: str = Field(pattern=ID)
    user_id: str = Field(pattern=r"^[A-Za-z0-9_-]{2,128}$")
    # Explicit null pins an unnamed workspace. It never matches a supplied name.
    workspace: str | None = Field(min_length=1, max_length=128)
    workspace_id: str
    model: str = Field(pattern=r"^gpt-[a-z0-9.-]{1,70}$")
    expires_at: int = Field(gt=0)
    max_tasks: int = Field(ge=1, le=1000)
    max_requests: int = Field(ge=1, le=10000)
    transmit: Literal[True]
    existing_plan_only: Literal[True]
    verified_trial: str | None = None

    @property
    def principal(self) -> str:
        return fingerprint(
            [self.cli_version, self.user_id, self.workspace, self.workspace_id, self.model]
        )[:24]

    @property
    def key(self) -> str:
        return (
            ("trial-" if self.trial else "codex-")
            + self.principal
            + "-"
            + fingerprint(self.model_dump())
        )

    def trial_verified(self, db: DB) -> bool:
        proof = self.key if self.trial else self.verified_trial
        return bool(
            proof
            and re.fullmatch("trial-" + self.principal + "-[a-f0-9]{64}", proof)
            and verified(db, proof)
        )

    def check(self, db: DB):
        require(self.cli_version == VERSION, "codex_binary", 403)
        require(now() < self.expires_at, "codex_expired", 403)
        p = project(db, self.project_id)
        revision = one(
            db,
            "SELECT manifest_json FROM revisions WHERE project_id=? AND revision_id=?",
            self.project_id,
            self.revision_id,
            code="codex_revision",
        )
        if self.trial:
            require(
                self.max_tasks <= 8
                and self.max_requests <= 24
                and p["spec"]["cwd"] == "."
                and revision["manifest"]["files"] == {"code/line.txt": digest(b"first\n")}
                and not p["proof"]["instructions"]
                and self.verified_trial is None,
                "codex_fixture",
                403,
            )
        else:
            require(self.trial_verified(db), "codex_unverified", 403)

    def status(self, db: DB) -> Record:
        tasks = one(
            db,
            "SELECT count(*) n FROM tasks JOIN conversations USING(conversation_id) WHERE account=?",
            self.key,
        )
        requests = one(
            db,
            "SELECT (SELECT count(*) FROM model_requests JOIN conversations USING(conversation_id) WHERE account=?)"
            "+(SELECT count(*) FROM account_checks JOIN conversations USING(conversation_id) WHERE account=?) n",
            self.key,
            self.key,
        )
        # Consume a task and both contacts in the same serialized transaction.
        # Unknown delivery never restores capacity, even after a worker restart.
        held = 0
        if (
            not self.trial
            and db.execute(
                "SELECT 1 FROM sqlite_schema WHERE name='gpu_advice' AND type='table'"
            ).fetchone()
        ):
            held = one(
                db,
                "SELECT count(*) n FROM ("
                "SELECT task_id FROM gpu_advice WHERE task_id IS NOT NULL AND json_extract(summary_json,'$.mode')='gpu_metrics' AND json_extract(summary_json,'$.permit_hash')=? "
                "UNION SELECT json_extract(result_json,'$.task_id') FROM operations "
                "WHERE json_extract(result_json,'$.kind')='gpu_advice' "
                "AND json_extract(result_json,'$.gpu_metrics.permit_hash')=? "
                "AND json_extract(result_json,'$.task_id') IS NOT NULL)",
                fingerprint(self.key),
                fingerprint(self.key),
            )["n"]
        return {
            "revision_id": self.revision_id,
            "model": self.model,
            "trial": self.trial,
            "trial_request": TRIAL_REQUEST if self.trial else None,
            "trial_steer": TRIAL_STEER if self.trial else None,
            "expires_at": self.expires_at,
            "permit": self.key,
            "remaining": self.max_tasks - tasks["n"] - held,
            "requests_left": self.max_requests - requests["n"] - 2 * held,
        }


def verified(db: DB, trial: str) -> bool:
    """Require five distinct sealed trials by the same principal, including a written steer."""
    if not trial.startswith("trial-"):
        return False
    records = db.execute(
        "SELECT r.*,t.state task_state,t.before_json,t.after_json,t.reason task_reason,"
        "c.sealed_files_json,c.epoch generation,c.reason conversation_reason,"
        "EXISTS (SELECT 1 FROM intents i WHERE i.task_id=t.task_id AND i.epoch=c.epoch "
        "AND i.action='steer' AND i.state='written' AND i.turn_id=t.turn_id AND i.text=?) steered,"
        "EXISTS (SELECT 1 FROM model_requests m WHERE m.task_id=t.task_id AND m.epoch=c.epoch "
        "AND m.conversation_id=c.conversation_id) contacted "
        "FROM conversations c JOIN tasks t USING(conversation_id,project_id) "
        "LEFT JOIN requests r ON r.task_id=t.task_id AND r.kind='file' "
        "WHERE c.account=? AND c.state='closed' AND c.exited_at IS NOT NULL "
        "AND c.sealed_at IS NOT NULL AND t.ended_at IS NOT NULL AND t.instruction=?",
        (TRIAL_STEER, trial, TRIAL_REQUEST),
    )
    before = {"line.txt": digest(b"first\n")}
    after = {"line.txt": digest(b"first\nAIRM checked\n")}
    observed: dict[str, str] = {}
    steered = False
    for r in records:
        if r["effect"] == "mismatch" or r["sealed_files"] not in (before, after):
            return False
        sent = r["decided_at"] and r["attempted_at"] and r["written_at"]
        if r["sealed_files"] == after and (r["state"] != "accepted" or not sent):
            return False
        if not (
            r["contacted"]
            and r["epoch"] == r["generation"]
            and r["can_accept"]
            and r["before"] == before
        ):
            continue
        if (
            r["delivery"] == "unknown"
            and sent
            and not r["closed_at"]
            and r["task_state"] == "unknown"
            and r["reason"] == r["task_reason"] == r["conversation_reason"] == "trial_disconnect"
        ):
            observed[r["task_id"]] = "unknown"
        elif (
            r["effect"] == "matched"
            and r["closed_at"]
            and r["after"] == r["sealed_files"] == r["observed"]
        ):
            if (
                sent
                and r["delivery"] == "written"
                and r["task_state"] == "completed"
                and (
                    (
                        r["state"] == "accepted"
                        and r["item_state"] == "completed"
                        and r["after"] == after
                    )
                    or (
                        r["state"] == "declined"
                        and r["item_state"] == "declined"
                        and r["after"] == before
                    )
                )
            ):
                observed[r["task_id"]] = r["state"]
                steered |= bool(r["steered"])
            elif (
                (r["state"], r["reason"])
                in (("cancelled", "user_interrupt"), ("expired", "expired"))
                and r["task_reason"] == r["reason"]
                and r["task_state"] == "interrupted"
                and r["delivery"] == "none"
                and r["attempted_at"] is None
                and r["decided_at"] is None
                and r["written_at"] is None
                and r["after"] == before
            ):
                observed[r["task_id"]] = r["state"]
    return steered and set(observed.values()) == {
        "accepted",
        "declined",
        "cancelled",
        "expired",
        "unknown",
    }


def parse_permit(data: Record) -> Permit:
    try:
        # Never give an older consent a fresh identity and a new budget after an upgrade.
        require(data.get("cli_version") == VERSION, "codex_binary", 403)
        permit = Permit.model_validate(data)
        workspace = UUID(permit.workspace_id)
        require(
            str(workspace) == permit.workspace_id
            and workspace.int
            and not any(ord(c) < 32 for c in permit.workspace or ""),
            "codex_config",
            403,
        )
        return permit
    except ValidationError, ValueError:
        raise Problem(403, "codex_config") from None


def load_permit(store: Store) -> Permit:
    permit = parse_permit(setting(store, "codex", "codex_disabled"))
    require(permit.expires_at > now(), "codex_expired", 403)
    return permit


def status(store: Store, db: DB, pid: str, private: bool, worker_key: str | None) -> Record:
    try:
        grant = load_permit(store)
        require(grant.project_id == pid and (not private or not grant.trial), "codex_disabled", 403)
        grant.check(db)
        state = grant.status(db)
        reason = (
            "codex_worker_required"
            if worker_key != grant.key
            else "codex_limit"
            if min(state["requests_left"], state["remaining"]) < 1
            else None
        )
        return {**state, "reason": reason}
    except Problem as exc:
        return {"reason": exc.code}


@dataclass(frozen=True)
class Active:
    store: Store
    permit: Permit
    catalog: bytes | None = field(default=None, repr=False)

    def validate(self, db: DB, c: Record):
        require(
            c["account"] == self.permit.key
            and c["project_id"] == self.permit.project_id
            and c["revision_id"] == self.permit.revision_id
            and load_permit(self.store) == self.permit,
            "codex_consent_changed",
            403,
        )
        self.permit.check(db)

    def route(self, cid: str, epoch: str):
        with self.store.tx(True) as db:
            c = one(db, "SELECT * FROM conversations WHERE conversation_id=?", cid)
            self.validate(db, c)
            require(c["epoch"] == epoch and c["state"] == "opening", "codex_stale", 403)
            require(self.permit.status(db)["requests_left"] > 0, "codex_limit", 403)
            attempt = db.execute(
                "INSERT OR IGNORE INTO account_checks VALUES(?,?,?)", (epoch, cid, now())
            )
            require(attempt.rowcount == 1, "codex_replay", 409)

    def reserve(self, cid: str, epoch: str, body_hash: str):
        with self.store.tx(True) as db:
            c = one(db, "SELECT * FROM conversations WHERE conversation_id=?", cid)
            self.validate(db, c)
            require(c["epoch"] == epoch and c["state"] == "active", "codex_stale", 403)
            t = one(
                db,
                "SELECT task_id FROM tasks WHERE conversation_id=? AND state IN ('starting','running')",
                cid,
            )
            require(self.permit.status(db)["requests_left"] > 0, "codex_limit", 403)
            result = db.execute(
                "INSERT OR IGNORE INTO model_requests VALUES (?,?,?,?,?)",
                (cid, t["task_id"], epoch, body_hash, now()),
            )
            require(result.rowcount == 1, "codex_replay", 409)
