"""Project registration and object ownership checks for all mobile projections."""

from typing import Literal

from ..catalog import project
from ..common import Problem, Record, now, require
from ..db import DB, all_rows, one

type Scope = Literal["read", "notes", "codex", "experiments", "logs"]


def grant(
    db: DB, device: str, pid: str, scope: Scope = "read", *, history: bool = False
) -> tuple[Record, Record]:
    rights = one(
        db,
        "SELECT g.* FROM remote_grants g JOIN projects p USING(project_id,root_id,scope_hash) "
        "JOIN roots r ON r.root_id=g.root_id AND r.version=g.root_version "
        "JOIN remote_installations i USING(device_id) JOIN devices d USING(device_id) "
        "WHERE g.device_id=? AND g.project_id=? AND p.owner=d.owner AND d.revoked_at IS NULL "
        "AND i.expires_at>? AND (p.state='active' OR ?)",
        device,
        pid,
        now(),
        history and scope == "read",
    )
    require(scope == "read" or rights[scope], "scope_required", 403)
    try:
        p = project(db, pid, history=history and scope == "read")
    except Problem as exc:
        if exc.status in (403, 404, 409, 410):
            raise Problem(404, "not_found") from None
        raise
    return p, rights


def permitted(db: DB, device: str, *, history: bool = False) -> dict[str, tuple[Record, Record]]:
    allowed = {}
    for row in all_rows(
        db,
        "SELECT g.project_id FROM remote_grants g JOIN projects p USING(project_id) "
        "WHERE g.device_id=? ORDER BY p.created_at DESC,p.project_id",
        device,
    ):
        key = row["project_id"]
        try:
            allowed[key] = grant(db, device, key, history=history)
        except Problem as exc:
            if exc.status != 404:
                raise
    return allowed


# A conversation may be a PC-only trial or contain GPU advice. Never expose or
# act on such a thread through generic task and request endpoints.
THREAD = (
    "c.account NOT LIKE 'trial-%' AND NOT EXISTS (SELECT 1 FROM gpu_advice ga "
    "WHERE ga.conversation_id=c.conversation_id OR EXISTS (SELECT 1 FROM tasks gt "
    "WHERE gt.task_id=ga.task_id AND gt.conversation_id=c.conversation_id))"
)
# GPU recommendation selections and automatic attempts use separate ledgers.
RUN = (
    "NOT EXISTS (SELECT 1 FROM gpu_attempts ga WHERE ga.run_id=r.run_id) "
    "AND NOT EXISTS (SELECT 1 FROM gpu_choices gc WHERE gc.run_id=r.run_id)"
)

_TARGETS = {
    "conversation": "SELECT c.project_id FROM conversations c WHERE c.conversation_id=? AND "
    + THREAD,
    "task": "SELECT c.project_id FROM tasks t JOIN conversations c USING(project_id,conversation_id) "
    "WHERE t.task_id=? AND " + THREAD,
    "request": "SELECT c.project_id FROM requests r JOIN tasks t USING(project_id,task_id) "
    "JOIN conversations c USING(project_id,conversation_id) WHERE r.request_id=? AND " + THREAD,
    "item": "SELECT c.project_id FROM items i JOIN tasks t USING(project_id,task_id) "
    "JOIN conversations c USING(project_id,conversation_id) WHERE i.item_id=? AND " + THREAD,
    "intent": "SELECT c.project_id FROM intents i JOIN conversations c USING(project_id,conversation_id) "
    "WHERE i.intent_id=? AND " + THREAD,
    "run": "SELECT r.project_id FROM runs r WHERE r.run_id=? AND " + RUN,
    "batch": "SELECT b.project_id FROM batches b WHERE b.batch_id=? AND NOT EXISTS "
    "(SELECT 1 FROM runs r WHERE r.batch_id=b.batch_id AND NOT (" + RUN + "))",
    "citation": "SELECT project_id FROM citations WHERE citation_id=? AND detached_at IS NULL",
    "application": "SELECT a.project_id FROM applications a JOIN citations c USING(project_id,citation_id) "
    "WHERE a.application_id=? AND c.detached_at IS NULL",
    "revision": "SELECT project_id FROM revisions WHERE revision_id=?",
    "project": "SELECT project_id FROM projects WHERE project_id=?",
}


def owned(db: DB, kind: str, key: str, pid: str) -> bool:
    if kind not in _TARGETS:
        return False
    row = db.execute(_TARGETS[kind], (key,)).fetchone()
    return bool(row and row["project_id"] == pid)


def target(db: DB, kind: str, key: str, pid: str):
    require(owned(db, kind, key, pid), "not_found", 404)


def recipient(
    db: DB, device: str, origin: str, request: str | None = None, *, history=False
) -> bool:
    """Re-evaluate the installation and project on reservation, claim and open."""
    from .registry import current, installed

    try:
        ctl = current(db)
        if (
            not ctl["send_push"]
            or ctl["origin"] != origin
            or installed(db, ctl)["device_id"] != device
        ):
            return False
        if request is not None:
            pid = one(db, "SELECT project_id FROM requests WHERE request_id=?", request)[
                "project_id"
            ]
            grant(db, device, pid, history=history)
            target(db, "request", request, pid)
        return True
    except Problem:
        return False
