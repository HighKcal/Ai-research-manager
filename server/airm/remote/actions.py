"""One input model and one existing business operation per mobile action."""

import time
from dataclasses import dataclass
from functools import partial

from .. import conversations as chat
from .. import evidence, experiments, jobs, live, worker
from ..access import Business, Id, Write
from ..catalog import Input
from ..common import Problem, Record, fingerprint, now, require
from ..db import DB, Store, expect
from . import plans, views
from .scope import Scope, grant, target

# Only fields explicitly accepted by the mobile contract reach the PC operation.
_RULES: dict[str, tuple[Scope, str, type[Write]]] = {
    "batch.create": ("experiments", "project", jobs.Batch),
    "run.retry": ("experiments", "run", experiments.Retry),
    "run.cancel": ("experiments", "run", experiments.Cancel),
    "citation.note": ("notes", "citation", evidence.AppendNote),
    "conversation.open": ("codex", "project", chat.Open),
    "conversation.close": ("codex", "conversation", chat.End),
    "task.start": ("codex", "conversation", chat.Begin),
    "task.steer": ("codex", "task", chat.Instruction),
    "task.stop": ("codex", "task", chat.End),
    "review.decide": ("codex", "request", chat.Decision),
    "review.answer": ("codex", "request", chat.Answer),
}
ACTIONS = frozenset(_RULES)


class Owner(Input):
    project_id: Id
    key: Id


@dataclass
class Preview:
    data: Record
    binding: str
    until: int | None
    permit: str | None = None


@dataclass
class Action:
    name: str
    scope: Scope
    kind: str
    pid: str
    key: str
    body: Write

    @classmethod
    def parse(cls, name: str, values: Record):
        if name not in _RULES:
            raise Problem(403, "action_denied")
        scope, kind, schema = _RULES[name]
        fields = values.copy()
        pid = fields.get("project_id")
        key = pid if kind == "project" else fields.pop(kind + "_id", None)
        owner = Owner.model_validate({"project_id": pid, "key": key})
        if "project_id" not in schema.model_fields:
            fields.pop("project_id")
        require(
            not fields.keys()
            & {
                "registration_version",
                "disconnect_after_write",
                "source_files",
                "permit",
                "gpu_choices",
            },
            "pc_only",
            403,
        )
        body = schema.model_validate(fields)
        if isinstance(body, evidence.AppendNote):
            require(body.note.kind == "personal", "personal_note_only", 403)
        return cls(name, scope, kind, owner.project_id, owner.key, body)

    @property
    def risky(self) -> bool:
        if isinstance(self.body, chat.Decision):
            return self.body.decision == "accept"
        return self.name in {
            "batch.create",
            "run.retry",
            "conversation.open",
            "task.start",
            "task.steer",
            "review.answer",
        }

    def normalized(self) -> Record:
        return self.body.model_dump(exclude={"op_id", "permit", "source_files"})

    def signature(self) -> str:
        return fingerprint([self.name, self.pid, self.key, self.normalized()])

    def authorize(self, db: DB, actor: Record) -> Record:
        project, _ = grant(db, actor["device_id"], self.pid, self.scope)
        target(db, self.kind, self.key, self.pid)
        if isinstance(self.body, chat.Target):
            target(db, "task", self.body.task_id, self.pid)
        if isinstance(self.body, chat.Open):
            target(db, "revision", self.body.revision_id, self.pid)
        if isinstance(self.body, jobs.Batch):
            for condition in self.body.conditions:
                target(db, "revision", condition.revision_id, self.pid)
                if isinstance(condition.baseline, str):
                    target(db, "run", condition.baseline, self.pid)
        return project

    def preview(self, db: DB, actor: Record, store: Store) -> Preview:
        p = self.authorize(db, actor)
        require(self.risky, "confirmation_unnecessary", 422)
        runtime, permit = worker.worker_status(store)
        require(runtime == "present", "worker_required", 409)
        data = {
            "project": p["name"],
            "project_id": self.pid,
            "action": self.name,
            self.kind + "_id": self.key,
            "input": self.normalized(),
        }
        if isinstance(self.body, (jobs.Batch, experiments.Retry)):
            entries = plans.preview(db, p, self.key, self.body)
            data.update(count=len(entries), plans=entries)
            return Preview(data, fingerprint([self.signature(), p["scope_hash"], data]), None)
        until = None
        revision = ""
        account = "simulation"
        thread = None
        body = self.body
        if isinstance(body, chat.Open):
            expect(p, body.version)
            require(p["scope_hash"] == body.scope_hash, "scope_changed", 409)
            require(
                not db.execute("SELECT 1 FROM conversations WHERE state!='closed'").fetchone(),
                "active_work",
                409,
            )
            revision = body.revision_id
            if body.mode == "codex":
                require(permit, "codex_worker_required", 403)
                account = permit or ""
                body.permit = account
        elif isinstance(body, chat.Begin):
            thread = chat.conversation(db, self.key)
            expect(thread, body.version)
            require(
                thread["state"] == "idle" and thread["thread_id"] and thread["epoch"],
                "not_idle",
                409,
            )
        elif isinstance(body, chat.Instruction):
            task = chat.control_task(db, self.key, body)
            require(
                task["state"] == "running"
                and not db.execute(
                    "SELECT 1 FROM requests WHERE task_id=? AND closed_at IS NULL", (self.key,)
                ).fetchone(),
                "answer_first",
                409,
            )
            thread = chat.conversation(db, task["conversation_id"])
        elif isinstance(body, (chat.Decision, chat.Answer)):
            row, _, _, _ = chat.check_decision(db, actor, self.key, body)
            require(views.reviewable(row), "target_changed", 409)
            require(
                row["kind"] == ("file" if isinstance(body, chat.Decision) else "question"),
                "unsafe_approval",
                403,
            )
            thread = chat.conversation(db, row["conversation_id"])
            require(row["target"]["account"] == thread["account"], "target_changed", 409)
            until = min(
                row["expires_at"], now() + (row["deadline_ns"] - time.monotonic_ns()) // 1_000_000
            )
            data["target"] = {
                **row["target"],
                "account": "simulation" if thread["account"] == "simulation" else "codex",
            }
        else:
            raise Problem(403, "action_denied")
        if thread:
            require(thread["scope_hash"] == p["scope_hash"], "scope_changed", 409)
            revision, account = thread["revision_id"], thread["account"]
            data.update(
                conversation_id=thread["conversation_id"],
                title=thread["title"],
                epoch=thread["epoch"],
            )
        data.update(revision_id=revision, mode="simulation" if account == "simulation" else "codex")
        if account == "simulation":
            require(p["spec"]["simulation"], "simulation_disabled", 403)
        else:
            state = live.status(store, db, self.pid, True, permit)
            require(
                state.get("permit") == account == permit and state["revision_id"] == revision,
                "codex_not_allowed",
                403,
            )
            if isinstance(body, (chat.Open, chat.Begin)):
                require(not state["reason"], "codex_limit", 409)
            data["codex"] = views.pick(state, "model remaining requests_left expires_at")
            until = min(until or state["expires_at"], state["expires_at"])
        return Preview(
            data,
            fingerprint([self.signature(), p["scope_hash"], account, data]),
            until,
            None if account == "simulation" else account,
        )

    def apply(self, api: Business) -> Record:
        body = self.body
        if isinstance(body, jobs.Batch):
            result = experiments.batch(self.key, body, api)
        elif isinstance(body, experiments.Retry):
            result = experiments.retry(self.key, body, api)
        elif isinstance(body, experiments.Cancel):
            result = experiments.cancel(self.key, body, api)
        elif isinstance(body, evidence.AppendNote):
            result = evidence.citation_note(self.key, body, api)
        elif isinstance(body, chat.Open):
            # The PC router may also dispatch PC-only advice. Bind only the ordinary
            # transaction to this channel, keeping every check in Service.write.
            result = api.write(
                body, partial(chat.open_conversation, self.key, body, api), status=202
            )
        elif isinstance(body, chat.Begin):
            result = api.write(body, partial(chat.begin_task, self.key, body, api), status=202)
        elif isinstance(body, chat.Instruction):
            result = chat.steer(self.key, body, api)
        elif isinstance(body, chat.End):
            if self.name == "conversation.close":
                result = chat.close_conversation(self.key, body, api)
            else:
                result = chat.stop(self.key, body, api)
        elif isinstance(body, chat.Decision):
            result = chat.decision(self.key, body, api)
        elif isinstance(body, chat.Answer):
            result = chat.answer(self.key, body, api)
        else:
            raise Problem(403, "action_denied")
        assert isinstance(result, dict)
        return result
