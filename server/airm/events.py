"""Ordered inbound frames. A callback never authorizes its own effect."""

import time
from pathlib import Path

from .common import Record, encode, fingerprint, now, uid
from .conversations import change, conversation, interrupt, invalidate, task, task_change, touch
from .db import DB, Store, all_rows, event, one
from .files import hash_tree
from .notices import reserve
from .protocol import ProtocolError, check
from .review import QUESTION, approval

REQUEST_LIFETIME = 600000


def callback(db: DB, work: Path, c: Record, t: Record, msg: Record):
    params = msg["params"]
    rpc = encode(msg["id"])
    earlier = db.execute(
        "SELECT * FROM requests WHERE epoch=? AND rpc_key_json=?", (c["epoch"], rpc)
    ).fetchone()
    if earlier:
        check(earlier["callback_hash"] == fingerprint(msg), "callback_replaced")
        return
    check(t["state"] == "running" and c["state"] == "active", "stale_callback")
    if msg["method"] == QUESTION:
        db.execute(
            "INSERT OR IGNORE INTO items(item_id,project_id,task_id,remote_id,item_type,state,"
            "body_json,created_at) VALUES(?,?,?,?,'question','inProgress','{}',?)",
            (uid(), c["project_id"], t["task_id"], params["itemId"], now()),
        )
    item = one(
        db,
        "SELECT * FROM items WHERE task_id=? AND remote_id=?",
        t["task_id"],
        params["itemId"],
        code="missing_item",
    )
    kind, allowed, target = approval(work, c, t, item, msg["method"], params)
    target["rpc_id"] = msg["id"]
    key = uid()
    stamp = now()
    db.execute(
        "INSERT INTO requests(request_id,project_id,task_id,item_id,epoch,rpc_key_json,method,"
        "callback_hash,target_json,target_hash,kind,can_accept,created_at,expires_at,deadline_ns) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            key,
            c["project_id"],
            t["task_id"],
            item["item_id"],
            c["epoch"],
            rpc,
            msg["method"],
            fingerprint(msg),
            encode(target),
            fingerprint(target),
            kind,
            allowed,
            stamp,
            stamp + REQUEST_LIFETIME,
            time.monotonic_ns() + REQUEST_LIFETIME * 1_000_000,
        ),
    )
    if not c["account"].startswith("trial-"):
        reserve(db, key)
    event(db, "request", key, 1, c["project_id"])


def resolved(db: DB, c: Record, params: Record):
    row = one(
        db,
        "SELECT * FROM requests WHERE epoch=? AND rpc_key_json=?",
        c["epoch"],
        encode(params["requestId"]),
        code="unmatched_resolution",
    )
    if row["closed_at"] is not None:
        return
    row = change(db, "request", row, closed_at=now())
    invalidate(db, row, "callback_closed")
    if row["kind"] == "question":
        item = one(db, "SELECT * FROM items WHERE item_id=?", row["item_id"])
        change(db, "item", item, state="completed", completed_at=now())


def expected_files(db: DB, t: Record) -> Record:
    expected = dict(t["before"] or {})
    for r in all_rows(
        db,
        "SELECT target_json FROM requests WHERE task_id=? AND state='accepted' "
        "AND attempted_at IS NOT NULL AND item_state='completed' ORDER BY rowid",
        t["task_id"],
    ):
        for file in r["target"].get("files", []):
            expected[file["name"]] = file["after_hash"]
    return expected


def verify_interrupted_copy(db: DB, c: Record, files: Record):
    """Use a sealed copy as effect evidence, never as a missing item/receipt.

    The installed peer may end the turn and resolve the callback on interrupt
    without a fileChange completion. Only the last turn can use the final tree.
    """
    t = db.execute(
        "SELECT * FROM tasks WHERE conversation_id=? ORDER BY rowid DESC LIMIT 1",
        (c["conversation_id"],),
    ).fetchone()
    if not t or t["state"] != "interrupted" or not t["ended_at"] or t["after"] is None:
        return
    for r in all_rows(
        db,
        "SELECT * FROM requests WHERE task_id=? AND epoch=? AND kind='file' "
        "AND delivery='none' AND closed_at IS NOT NULL AND item_state IS NULL "
        "AND state IN ('cancelled','expired') AND effect='unverified' "
        "AND decided_at IS NULL AND attempted_at IS NULL AND written_at IS NULL",
        t["task_id"],
        c["epoch"],
    ):
        targets = r["target"].get("files")
        if not targets:
            continue
        intact = files == t["after"] == t["before"] and all(
            files.get(f["name"]) == f["before_hash"] for f in targets
        )
        change(
            db,
            "request",
            r,
            observed_json=encode(files),
            effect="matched" if intact else "mismatch",
        )


def check_item(db: DB, item: Record, body: Record, actual: Record):
    for r in all_rows(db, "SELECT * FROM requests WHERE item_id=?", item["item_id"]):
        effect = "unverified"
        if r["kind"] == "file" and r["target"].get("files"):
            expected = (
                "after_hash"
                if (
                    r["state"] == "accepted"
                    and r["attempted_at"] is not None
                    and body["status"] == "completed"
                )
                else "before_hash"
            )
            effect = (
                "matched"
                if all(actual.get(f["name"]) == f[expected] for f in r["target"]["files"])
                else "mismatch"
            )
        updated = change(
            db,
            "request",
            r,
            effect=effect,
            item_state=body.get("status", "completed"),
            exit_code=body.get("exitCode"),
            observed_json=encode(actual),
        )
        invalidate(db, updated, "item_ended")


def final_text(db: DB, task_id: str) -> str:
    messages = all_rows(
        db,
        "SELECT body_json FROM items WHERE task_id=? AND item_type='agentMessage' ORDER BY rowid",
        task_id,
    )
    return "\n".join(i["body"].get("text", "") for i in messages)


def finish(db: DB, c: Record, t: Record, turn: Record, actual: Record):
    status = turn["status"]
    check(status in ("completed", "failed", "interrupted"), "unknown_completion")
    if t["ended_at"]:
        check(status == t["state"], "conflicting_terminal")
        return
    for r in all_rows(db, "SELECT * FROM requests WHERE task_id=?", t["task_id"]):
        invalidate(db, r, "turn_ended")
    for intent in all_rows(
        db, "SELECT * FROM intents WHERE task_id=? AND state='queued'", t["task_id"]
    ):
        change(db, "intent", intent, state="suppressed", reason="turn_ended")
    task_change(
        db,
        task(db, t["task_id"]),
        status,
        ended_at=now(),
        after_json=encode(actual),
        result=final_text(db, t["task_id"]),
    )
    reconcile_turn(db, c, t, actual)


def reconcile_turn(db: DB, c: Record, t: Record, actual: Record):
    if db.execute(
        "SELECT 1 FROM items WHERE task_id=? AND completed_at IS NULL", (t["task_id"],)
    ).fetchone():
        return
    if db.execute(
        "SELECT 1 FROM requests WHERE task_id=? AND delivery IN ('written','attempted') "
        "AND closed_at IS NULL",
        (t["task_id"],),
    ).fetchone():
        return
    mismatch = (
        expected_files(db, t) != actual
        or db.execute(
            "SELECT 1 FROM requests WHERE task_id=? AND effect='mismatch'", (t["task_id"],)
        ).fetchone()
    )
    if c["state"] == "active":
        change(
            db,
            "conversation",
            c,
            state="blocked" if mismatch else "idle",
            reason="effect_mismatch" if mismatch else None,
            last_files_json=encode(actual),
        )


def item_event(db: DB, t: Record, method: str, params: Record, actual: Record):
    body = params.get("item", {})
    remote = params.get("itemId") or body.get("id")
    check(isinstance(remote, str) and remote, "missing_item_id")
    item = db.execute(
        "SELECT * FROM items WHERE task_id=? AND remote_id=?", (t["task_id"], remote)
    ).fetchone()
    if method == "item/started":
        check(not item and not t["ended_at"], "duplicate_item")
        db.execute(
            "INSERT INTO items(item_id,project_id,task_id,remote_id,item_type,state,body_json,"
            "created_at) VALUES(?,?,?,?,?,?,?,?)",
            (
                uid(),
                t["project_id"],
                t["task_id"],
                remote,
                body["type"],
                body.get("status", "inProgress"),
                encode(body),
                params["startedAtMs"],
            ),
        )
        touch(db, "task", t)
        return
    check(item and item["completed_at"] is None, "stale_item")
    if method == "item/completed":
        check(item["item_type"] == body["type"], "changed_item")
        # An explicitly empty final message also supersedes earlier deltas.
        output = body.get("aggregatedOutput")
        if output is None:
            output = body.get("text", item["output"])
        check(isinstance(output, str), "invalid_output")
        item = change(
            db,
            "item",
            item,
            state=body.get("status", "completed"),
            body_json=encode(body),
            output=output,
            completed_at=params["completedAtMs"],
        )
        check_item(db, item, body, actual)
    elif method == "item/fileChange/patchUpdated":
        check(item["item_type"] == "fileChange")
        if item["body"]["changes"] != params["changes"]:
            change(
                db, "item", item, body_json=encode({**item["body"], "changes": params["changes"]})
            )
            rows = all_rows(
                db, "SELECT * FROM requests WHERE item_id=? AND closed_at IS NULL", item["item_id"]
            )
            for r in rows:
                invalidate(db, r, "patch_changed")
            if rows and t["state"] == "running":
                interrupt(db, task(db, t["task_id"]), "patch_changed")
    elif method in {
        "item/agentMessage/delta",
        "item/plan/delta",
        "item/commandExecution/outputDelta",
        "item/fileChange/outputDelta",
    }:
        check(len(item["output"]) + len(params["delta"]) < 2**22, "output_overflow")
        change(db, "item", item, output=item["output"] + params["delta"])
    elif method not in (
        "item/reasoning/summaryTextDelta",
        "item/reasoning/textDelta",
        "item/reasoning/summaryPartAdded",
    ):
        raise ProtocolError("unhandled_item")


def observe(
    store: Store, cid: str, epoch: str, msg: Record, *, provider_failure: str | None = None
):
    method = msg["method"]
    params = msg.get("params", {})
    work = store.root / "work" / cid
    actual = (
        hash_tree(work)
        if method in ("item/completed", "turn/completed", "serverRequest/resolved")
        else {}
    )
    with store.tx(True) as db:
        c = conversation(db, cid)
        if method == "thread/started" and "id" not in msg:
            thread = params["thread"]
            check(
                c["epoch"] == epoch
                and c["thread_id"] == thread.get("id")
                and thread.get("cwd") == c["cwd"],
                "epoch_or_thread",
            )
            return
        check(c["epoch"] == epoch and c["thread_id"] == params.get("threadId"), "epoch_or_thread")
        if method == "warning" and "id" not in msg:
            # Advisory notices have a thread but no turn ID. Do not copy raw
            # provider messages or conflate them with policy/account changes.
            check(
                set(params) == {"message", "threadId"} and isinstance(params["message"], str),
                "unsupported_event",
            )
            active = db.execute(
                "SELECT * FROM tasks WHERE conversation_id=? AND state IN ('starting','running')",
                (cid,),
            ).fetchone()
            if active and not active["reason"]:
                change(db, "task", active, reason="codex_warning")
            return
        if method == "serverRequest/resolved":
            resolved(db, c, params)
            t = db.execute(
                "SELECT * FROM tasks WHERE conversation_id=? ORDER BY rowid DESC LIMIT 1", (cid,)
            ).fetchone()
            if t and t["ended_at"]:
                reconcile_turn(db, c, t, actual)
            return
        if (
            method
            in (
                "thread/status/changed",
                "thread/tokenUsage/updated",
                "thread/readState/changed",
                "thread/name/updated",
                "thread/queue/changed",
            )
            and "id" not in msg
        ):
            return
        turn_id = params.get("turnId") or params.get("turn", {}).get("id")
        t = one(
            db,
            "SELECT * FROM tasks WHERE conversation_id=? AND turn_id=?",
            cid,
            turn_id,
            code="turn_unknown",
        )
        if "id" in msg:
            callback(db, work, c, t, msg)
        elif method == "turn/started":
            check(t["state"] in ("running", "interrupting"))
        elif method == "turn/plan/updated":
            return
        elif method == "turn/diff/updated":
            change(db, "task", t, diff=params["diff"])
        elif method == "turn/completed":
            finish(db, c, t, params["turn"], actual)
        elif method.startswith("item/"):
            item_event(db, t, method, params, actual)
            if method == "item/completed" and t["ended_at"]:
                t = change(
                    db,
                    "task",
                    task(db, t["task_id"]),
                    result=final_text(db, t["task_id"]),
                    after_json=encode(actual),
                )
                reconcile_turn(db, c, t, actual)
        elif method == "error":
            if t["state"] != "interrupting" and not t["ended_at"]:
                change(
                    db,
                    "task",
                    t,
                    reason=provider_failure
                    or ("remote_retry" if params["willRetry"] else "remote_error"),
                )
        else:
            raise ProtocolError("unsupported_event")
