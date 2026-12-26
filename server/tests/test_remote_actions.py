"""The PC ledger, actor and simulator run unchanged. Only WebAuthn and worker presence are mocked."""

import pytest

from airm import conversations, worker
from airm.common import encode, now, uid
from airm.db import one
from tests.remote_support import Phone
from tests.test_conversations import Demo, scope
from tests.test_evidence import initial


@pytest.fixture
def running(lab, remote, monkeypatch):
    demo = Demo(lab)
    try:
        phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, demo.p, codex=True)
        monkeypatch.setattr(worker, "worker_status", lambda *_: ("present", None))
        yield demo, phone
    finally:
        demo.stop()


def begin(d, text="/wait"):
    return {
        "project_id": d.p,
        "version": d.c()["version"],
        "op_id": uid(),
        "conversation_id": d.cid,
        "text": text,
    }


def decide(d, row, choice="accept"):
    return {**scope(row), "request_id": d.rid, "op_id": uid(), "decision": choice}


def reject_http_dispatch(*args, **kwargs):
    pytest.fail("remote conversation actions must not enter the PC-only HTTP dispatch")


def test_mobile_confirmation_rejects_pc_advice_modes_before_creating_a_challenge(running):
    d, phone = running
    project = phone.call("project.snapshot", {"project_id": d.p})["project"]
    opening = {
        "version": project["version"],
        "project_id": d.p,
        "scope_hash": project["scope_hash"],
        "title": "demo",
        "revision_id": d.revision,
    }
    for name, data in (("conversation.open", opening), ("task.start", begin(d))):
        for mode in ("gpu_metrics", "gpu_simulation"):
            op = uid()
            body = {**data, "op_id": op, "mode": mode}
            req = {"action": name, "input": body}
            assert phone.call("confirm.options", req, 422)["code"] == "invalid_input"
            assert phone.call(name, body, 422)["code"] == "invalid_input"
            with d.lab.store.tx() as db:
                assert not db.execute(
                    "SELECT 1 FROM remote_challenges WHERE op_id=?", (op,)
                ).fetchone()
                assert not db.execute("SELECT 1 FROM operations WHERE op_id=?", (op,)).fetchone()


def test_open_requires_worker_grant_and_fresh_assertion(lab, remote, monkeypatch):
    pid = lab.project("demo")
    revision = lab.pc.revision(pid)
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, pid)
    project = phone.call("project.snapshot", {"project_id": pid})["project"]
    body = {
        "op_id": uid(),
        "version": project["version"],
        "project_id": pid,
        "scope_hash": project["scope_hash"],
        "title": "TEST CONTROL",
        "revision_id": revision,
    }
    monkeypatch.setattr(conversations, "create_conversation", reject_http_dispatch)
    req = {"action": "conversation.open", "input": body}
    phone.call("confirm.options", req, 403)
    phone.call("conversation.open", body, 403)
    lab.pc.post(
        "/remote/devices/" + phone.device + "/grants",
        phone.status()["version"],
        projects=phone.grants(pid, codex=True),
    )
    phone.reconnect()
    phone.mock_login(monkeypatch)
    assert phone.call("confirm.options", req, 409)["code"] == "worker_required"
    monkeypatch.setattr(worker, "worker_status", lambda *_: ("present", None))
    for k, v in (("permit", None), ("registration_version", 1), ("source_files", {})):
        phone.call("conversation.open", {**body, k: v}, 403)
    phone.call("confirm.options", {**req, "input": {**body, "mode": "codex"}}, 403)
    phone.call("confirm.finish", {**req, "credential": {}}, 410)
    assert phone.call("conversation.open", body, 403)["code"] == "confirmation_required"
    phone.call("confirm.options", req)
    phone.call(
        "confirm.finish", {**req, "credential": {}, "input": {**body, "title": "other"}}, 409
    )
    phone.call("confirm.finish", {**req, "credential": {}}, 410)
    token = phone.ticket("conversation.open", body)
    with lab.store.tx() as db:
        row = one(db, "SELECT * FROM remote_challenges WHERE purpose='confirm'")
        assert row["expires_at"] - row["created_at"] == 90_000
        assert body["title"] not in encode(row) and token not in encode(
            one(db, "SELECT * FROM remote_confirmations")
        )
        assert not db.execute("SELECT 1 FROM conversations").fetchone()
    for key in ("op_id", "title"):
        phone.call("conversation.open", {**body, key: uid()}, 409, confirmation=token)
    result = phone.call("conversation.open", body, confirmation=token)
    assert result["state"] == "opening"
    assert phone.call("conversation.open", body)["conversation_id"] == result["conversation_id"]
    phone.call("conversation.open", {**body, "title": "new"}, 409)
    phone.call("conversation.open", {**body, "op_id": uid()}, 410, confirmation=token)
    with lab.store.tx() as db:
        assert one(db, "SELECT COUNT(*) n FROM conversations")["n"] == 1
        assert one(db, "SELECT COUNT(*) n FROM intents")["n"] == 1
        assert one(db, "SELECT consumed_at FROM remote_confirmations")["consumed_at"]


def test_full_task_steer_stop_question_approval_and_close(running, monkeypatch):
    monkeypatch.setattr(conversations, "create_task", reject_http_dispatch)
    d, phone = running
    first = begin(d)
    d.tid = phone.submit("task.start", first)["task_id"]
    d.until(lambda: d.t()["state"] == "running")
    steer = {
        "project_id": d.p,
        "task_id": d.tid,
        "version": d.t()["control_version"],
        "op_id": uid(),
        "text": "accept",
    }
    phone.call("task.steer", steer, 403)
    phone.submit("task.steer", steer)
    row = d.waiting()
    assert row["state"] == "pending" and d.marker() == "first\n"
    stop = {"project_id": d.p, "task_id": d.tid, "version": row["control_version"], "op_id": uid()}
    phone.call("task.stop", {**stop, "registration_version": None}, 403)
    phone.call("task.stop", stop)
    d.until(lambda: d.c()["state"] == "idle")
    assert d.t()["state"] == "interrupted" and d.req()["state"] == "cancelled"
    d.tid = phone.submit("task.start", begin(d, "/question"))["task_id"]
    q = d.waiting()
    answer = {**scope(q), "op_id": uid(), "request_id": d.rid, "answers": {"format": "표"}}
    phone.call("review.answer", answer, 403)
    phone.call(
        "confirm.options",
        {"action": "review.answer", "input": {**answer, "answers": {"format": "accept"}}},
        422,
    )
    assert phone.submit("review.answer", answer)["state"] == "answered"
    r = d.waiting()
    assert r["kind"] == "file" and d.marker() == "first\n"
    approve = decide(d, r)
    phone.call("review.decide", approve, 403)
    phone.call("review.decide", {**approve, "disconnect_after_write": False}, 403)
    proof = phone.ticket("review.decide", approve)
    assert d.req()["state"] == "pending"
    receipt = phone.call("review.decide", approve, confirmation=proof)
    assert receipt["state"] == "accepted"
    d.until(lambda: d.c()["state"] == "idle")
    assert d.t()["state"] == "completed" and d.marker().count("AIRM checked") == 1
    latest = phone.call("review.decide", approve)
    assert latest["operation"] == "recorded" and latest["delivery"] == d.req()["delivery"]
    assert phone.call("operation.read", {"op_id": approve["op_id"]})["effect"] == d.req()["effect"]
    phone.call("review.decide", {**approve, "decision": "decline"}, 409)
    phone.call(
        "conversation.close",
        {"op_id": uid(), "project_id": d.p, "conversation_id": d.cid, "version": d.c()["version"]},
    )
    d.until(lambda: d.c()["state"] == "closed")


@pytest.mark.parametrize(
    "reason", ["new_channel", "expires", "worker", "deadline", "file", "task", "policy", "sign_out"]
)
def test_confirmation_stops_on_change_or_expiry(running, monkeypatch, reason):
    d, phone = running
    d.begin()
    row = d.waiting()
    body = decide(d, row)
    before = phone.call("session.me")
    token = phone.ticket("review.decide", body)
    assert before == phone.call("session.me")
    code = 409
    if reason == "new_channel":
        phone.reconnect()
        code = 410
    if reason in {"expires", "deadline"}:
        with d.lab.store.tx(True) as db:
            if reason == "expires":
                db.execute("UPDATE remote_confirmations SET expires_at=?", (now(),))
            else:
                db.execute("UPDATE requests SET deadline_ns=1")
        code = 410
    if reason == "worker":
        monkeypatch.setattr(worker, "worker_status", lambda *_: ("unknown", None))
    if reason == "file":
        (d.lab.store.root / "work" / d.cid / "line.txt").write_text("changed\n")
    if reason == "task":
        with d.lab.store.tx(True) as db:
            db.execute("UPDATE tasks SET control_version=control_version+1")
    if reason == "policy":
        d.lab.pc.post(
            "/remote/devices/" + phone.device + "/grants",
            phone.status()["version"],
            projects=phone.grants(d.p),
        )
        code = 403
    if reason == "sign_out":
        phone.call("session.logout", {"op_id": uid(), "version": before["version"]})
        code = 401
    phone.call("review.decide", body, code, confirmation=token)
    assert d.req()["state"] != "accepted"
    with d.lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM operations WHERE op_id=?", (body["op_id"],)).fetchone()
        assert not db.execute(
            "SELECT 1 FROM remote_confirmations WHERE consumed_at IS NOT NULL"
        ).fetchone()


def test_decline_stays_immediate_when_worker_is_unavailable(running, monkeypatch):
    d, phone = running
    d.begin()
    row = d.waiting()
    monkeypatch.setattr(worker, "worker_status", lambda *_: ("stopped", None))
    review = phone.call("review.read", {"project_id": d.p, "request_id": d.rid})
    assert review["can_decline"] and not review["can_accept"]
    decline = decide(d, row, "decline")
    assert phone.call("review.decide", decline)["state"] == "declined"
    d.until(lambda: d.c()["state"] == "idle")
    assert d.marker() == "first\n"


def test_personal_citation_note_scope_and_replay(lab, remote, monkeypatch):
    pid = lab.project("one")
    key = initial(lab, pid)["citation_id"]
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, pid, notes=True)
    note = {
        "project_id": pid,
        "citation_id": key,
        "version": 1,
        "op_id": uid(),
        "note": {"kind": "personal", "body": "only this citation"},
    }
    phone.call("citation.note", {**note, "note": {"kind": "author", "body": "claimed"}}, 403)
    phone.call("citation.note", {**note, "citation_id": uid()}, 404)
    phone.call("citation.note", note)
    phone.call("citation.note", note)
    citation = phone.call("citation.read", {"project_id": pid, "citation_id": key})
    assert sum(row["body"] == note["note"]["body"] for row in citation["notes"]["rows"]) == 1
    lab.pc.post(
        "/remote/devices/" + phone.device + "/grants",
        phone.status()["version"],
        projects=phone.grants(pid),
    )
    phone.reconnect()
    phone.mock_login(monkeypatch)
    phone.call("citation.note", note, 403)
    receipt = phone.call("operation.read", {"op_id": note["op_id"]})
    assert receipt["kind"] == "restricted" and key not in encode(receipt)
