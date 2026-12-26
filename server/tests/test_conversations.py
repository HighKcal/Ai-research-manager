import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier, Event

import pytest

from airm import conversations
from airm.actor import Actor
from airm.common import uid
from airm.db import Store, one
from airm.protocol import ProtocolError

from .support import API, Lab


def scope(r):
    return {
        k: r[k]
        for k in ("version", "task_id", "project_id", "target_hash", "epoch", "control_version")
    }


class Demo:
    def __init__(self, lab: Lab):
        self.lab = lab
        self.p = lab.project()
        self.revision = lab.pc.revision(self.p)
        self.actor = Actor(lab.store)
        self.cid = self.open()
        self.actor.tick()
        assert self.c()["state"] == "idle", self.c()

    def open(self):
        p = self.lab.phone.view(self.p)["project"]
        return self.lab.phone.post(
            "/projects/" + self.p + "/conversations",
            p["version"],
            title="case",
            scope_hash=p["scope_hash"],
            revision_id=self.revision,
        )["conversation_id"]

    def c(self):
        return self.lab.pc.get("/conversations/" + self.cid)

    def t(self):
        return self.lab.pc.get("/tasks/" + self.tid)

    def req(self):
        return self.lab.pc.get("/requests/" + self.rid)

    def begin(self, text="add"):
        self.tid = self.lab.phone.post(
            "/conversations/" + self.cid + "/tasks",
            self.c()["version"],
            project_id=self.p,
            text=text,
        )["task_id"]
        self.actor.tick()

    def waiting(self):
        self.until(lambda: len(self.lab.pc.get("/requests")["requests"]) > 0)
        self.rid = self.lab.pc.get("/requests")["requests"][0]["request_id"]
        return self.req()

    def until(self, predicate):
        until = time.monotonic() + 4
        while time.monotonic() < until:
            self.actor.tick()
            if predicate():
                return
            time.sleep(0.01)
        raise AssertionError((self.c()["state"], self.c()["reason"], self.c()["tasks"]))

    def choose(self, decision="accept", client=None):
        r = self.req()
        return (client or self.lab.pc).post(
            f"/requests/{self.rid}/decisions", **scope(r), decision=decision
        )

    def marker(self):
        return (self.lab.store.root / "work" / self.cid / "line.txt").read_text()

    def stop(self):
        self.actor.detach()


@pytest.fixture
def demo(lab):
    demo = Demo(lab)
    try:
        yield demo
    finally:
        demo.stop()


@pytest.mark.parametrize("decision", ["accept", "decline"])
@pytest.mark.parametrize("first_device", ["pc", "phone"])
def test_competing_decisions(demo, monkeypatch, decision, first_device):
    d = demo
    d.begin()
    r = d.waiting()
    assert r["target"]["files"][0]["after"] == "first\nAIRM checked\n"
    assert d.marker() == "first\n"
    # Hashing an approval can take longer than sending a rejection. Coordinate
    # the real SQLite writers instead of predicting their order with a sleep.
    locked, competing = Event(), Event()
    tx = Store.tx
    clients = (d.lab.pc, d.lab.phone)
    if first_device == "phone":
        clients = clients[::-1]
    keys = (uid(), uid())

    @contextmanager
    def overlap(store, write=False, *, migrate=False):
        if write and locked.is_set():
            competing.set()
        with tx(store, write, migrate=migrate) as db:
            if write and not locked.is_set():
                assert db.in_transaction
                locked.set()
                assert competing.wait(5)
            yield db

    def send(first):
        index = 0 if first else 1
        pick = decision if first else ("accept" if decision == "decline" else "decline")
        if not first:
            assert locked.wait(5)
        result = clients[index].client.post(
            API + "/requests/" + d.rid + "/decisions",
            json={**scope(r), "decision": pick, "op_id": keys[index]},
        )
        return result.status_code

    with monkeypatch.context() as patch, ThreadPoolExecutor(2) as pool:
        patch.setattr(Store, "tx", overlap)
        assert list(pool.map(send, [True, False])) == [200, 409]
    assert competing.is_set()
    with d.lab.store.tx() as db:
        ops = db.execute("SELECT op_id FROM operations WHERE op_id IN (?,?)", keys).fetchall()
        assert [op["op_id"] for op in ops] == [keys[0]]
    stages = []
    d.actor.hook = stages.append
    d.until(lambda: d.c()["state"] == "idle")
    assert stages.count("attempted") == stages.count("after_write") == 1
    final = d.req()
    assert final["decision_by"] == clients[0].auth["device_id"]
    assert final["delivery"] == "written" and final["effect"] == "matched"
    assert final["decided_at"] <= final["attempted_at"] <= final["written_at"] <= final["closed_at"]
    assert final["state"] == ("accepted" if decision == "accept" else "declined")
    assert final["state"] == d.lab.phone.get("/requests/" + d.rid)["state"]
    assert final["item_state"] == ("completed" if decision == "accept" else "declined")
    assert d.marker() == "first\n" + ("AIRM checked\n" if decision == "accept" else "")
    assert (d.lab.path / "P/line.txt").read_text() == "first\n"
    assert d.t()["state"] == "completed"


def test_steer_question_chat_and_interrupt(demo):
    d = demo
    d.begin("/wait")
    first = d.t()
    d.lab.phone.post(
        f"/tasks/{d.tid}/steer", first["control_version"], project_id=d.p, text="승인 accept"
    )
    r = d.waiting()
    assert d.t()["turn_id"] == first["turn_id"]
    assert len(d.c()["tasks"]) == 1
    assert d.t()["intents"][1]["state"] == "written"
    d.lab.phone.post(
        f"/tasks/{d.tid}/steer", r["control_version"], project_id=d.p, text="late", code=409
    )
    d.lab.pc.post(f"/questions/{d.rid}/answer", **scope(r), answers={"a": "yes"}, code=422)
    d.lab.pc.post(f"/tasks/{d.tid}/interrupt", r["control_version"], project_id=d.p)
    d.until(lambda: d.c()["state"] == "idle")
    assert d.t()["state"] == "interrupted"
    assert d.req()["state"] == "cancelled"
    assert d.marker() == "first\n"
    d.begin("/question")
    q = d.waiting()
    assert q["kind"] == "question"
    d.lab.pc.post(f"/requests/{d.rid}/decisions", **scope(q), decision="accept", code=422)
    d.lab.pc.post(f"/questions/{d.rid}/answer", **scope(q), answers={"format": "accept"}, code=422)
    d.lab.phone.post(f"/questions/{d.rid}/answer", **scope(q), answers={"format": "표"})
    r = d.waiting()
    assert d.lab.pc.get("/requests/" + q["request_id"])["state"] == "answered"
    assert r["kind"] == "file" and r["state"] == "pending" and d.marker() == "first\n"
    d.choose("decline")
    d.until(lambda: d.c()["state"] == "idle")
    d.lab.phone.post(
        f"/tasks/{d.tid}/steer", d.t()["control_version"], project_id=d.p, text="new", code=409
    )
    assert len(d.c()["tasks"]) == 2


@pytest.mark.parametrize(
    "case",
    [
        "interrupt",
        "expired",
        "expire_after",
        "revoke",
        "path",
        "target",
        "account",
        "logout",
        "patch_changed",
        "callback_replaced",
    ],
)
def test_before_attempt(demo, case):
    d = demo
    d.begin()
    r = d.waiting()
    if case != "expired":
        d.choose(client=d.lab.phone)
    if case == "interrupt":
        d.lab.pc.post(f"/tasks/{d.tid}/interrupt", r["control_version"], project_id=d.p)
    elif case.startswith("expire"):
        with d.lab.store.tx(True) as db:
            db.execute("UPDATE requests SET expires_at=created_at WHERE request_id=?", (d.rid,))
        if case == "expired":
            d.lab.pc.post(f"/requests/{d.rid}/decisions", **scope(r), decision="accept", code=410)
    elif case == "revoke":
        d.lab.pc.post("/devices/" + d.lab.phone.auth["device_id"] + "/revoke")
    elif case == "logout":
        d.lab.phone.post("/logout")
    elif case == "path":
        (d.lab.path / "P").rename(d.lab.path / "moved")
        (d.lab.path / "P").mkdir()
    elif case == "target":
        (d.actor.work / "line.txt").write_text("external\n")
    elif case == "account":
        d.actor.peer.pending.append({"method": "account/updated", "params": {}})
    elif case == "patch_changed":
        params = r["target"]["params"]
        d.actor.peer.pending.append(
            {"method": "item/fileChange/patchUpdated", "params": {**params, "changes": []}}
        )
    elif case == "callback_replaced":
        d.actor.peer.pending.append(
            {
                "id": r["rpc_key"],
                "method": r["method"],
                "params": {**r["target"]["params"], "reason": "replacement"},
            }
        )
    d.until(lambda: d.c()["state"] in ("idle", "blocked")) if case != "path" else d.actor.tick()
    with d.lab.store.tx() as db:
        row = one(db, "SELECT * FROM requests WHERE request_id=?", d.rid)
        assert row["attempted_at"] is None and row["written_at"] is None
        if case == "expired":
            assert row["state"] == "expired"
        else:
            assert row["state"] == "accepted" and row["delivery"] == "suppressed"
    assert "AIRM checked" not in d.marker()


@pytest.mark.parametrize("case", ["attempted", "after_write", "/resolved", "/disconnect"])
def test_loss_is_not_replayed_and_epoch_isolation(demo, case):
    d = demo
    d.begin(case)
    old = d.waiting()
    receipt = d.choose()

    def fail(stage):
        if stage == case:
            raise ProtocolError("injected_loss")

    d.actor.hook = fail
    d.until(lambda: d.c()["state"] == "blocked")
    d.actor.hook = lambda _: None
    d.actor.recover()
    for _ in range(3):
        d.actor.tick()
    result = d.req()
    assert result["attempted_at"]
    assert result["delivery"] == ("written" if case == "/resolved" else "unknown")
    assert bool(result["closed_at"]) == (case == "/resolved")
    assert result["effect"] == "unverified"
    assert d.marker().count("AIRM checked") <= int(case == "after_write")
    op = d.lab.pc.get("/operations/" + receipt["op_id"])
    assert op["request_id"] == old["request_id"]
    assert op["delivery"] == result["delivery"] and op["effect"] == "unverified"
    d.lab.phone.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p, code=403)
    d.lab.pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
    d.actor.tick()
    assert d.c()["sealed_at"] and d.c()["state"] == "closed"
    sealed = d.req()
    assert sealed["effect"] == "unverified" and sealed["delivery"] == result["delivery"]
    assert sealed["seal"]["at"] == d.c()["sealed_at"]
    assert sealed["seal"]["files"][0]["hash"] == d.c()["sealed_files"]["line.txt"]
    assert sealed["seal"]["files"][0]["matches"] == (
        "after" if "AIRM checked" in d.marker() else "before"
    )
    d.cid = d.open()
    d.actor.tick()
    d.begin()
    fresh = d.waiting()
    assert fresh["epoch"] != old["epoch"] and fresh["rpc_key"] == old["rpc_key"] == 0
    d.lab.pc.post(f"/requests/{d.rid}/decisions", **scope(old), decision="accept", code=404)
    for stale in ("epoch", "target_hash"):
        d.lab.pc.post(
            f"/requests/{d.rid}/decisions",
            **{**scope(fresh), stale: old[stale]},
            decision="accept",
            code=409,
        )
    assert d.req()["state"] == "pending" and d.marker() == "first\n"


@pytest.mark.parametrize("stage", ["before_other", "before_same", "after_same", "interrupt_after"])
def test_revocation_boundary(demo, stage):
    d = demo
    d.begin()
    r = d.waiting()
    d.choose(client=d.lab.pc if stage == "before_other" else d.lab.phone)

    def revoke():
        d.lab.pc.post("/devices/" + d.lab.phone.auth["device_id"] + "/revoke")

    if stage.startswith("before"):
        revoke()
    calls = []

    def inspect(point):
        if point == "attempted":
            calls.append(point)
            if stage == "after_same":
                revoke()
            if stage == "interrupt_after":
                d.lab.pc.post(f"/tasks/{d.tid}/interrupt", r["control_version"], project_id=d.p)

    d.actor.hook = inspect
    d.until(lambda: d.c()["state"] == "idle")
    assert len(calls) == int(stage != "before_same")
    assert d.req()["delivery"] == ("suppressed" if stage == "before_same" else "written")
    assert d.marker().count("AIRM checked") == int(stage != "before_same")


@pytest.mark.parametrize("kind", ["command", "network", "permissions"])
def test_not_approvable(demo, kind):
    d = demo
    d.begin("/" + kind)
    r = d.waiting()
    assert r["can_accept"] == 0 and r["kind"] == kind
    if kind == "command":
        assert r["target"]["command"].endswith("second-end.txt")
    if kind == "network":
        assert r["target"]["network"] == {"host": "example.invalid", "protocol": "https"}
    d.lab.pc.post(f"/requests/{d.rid}/decisions", **scope(r), decision="accept", code=403)
    d.choose("decline")
    d.until(lambda: d.c()["state"] == "idle")
    expected = {"permissions": {}} if kind == "permissions" else {"decision": "decline"}
    assert d.req()["response"] == expected and d.req()["item_state"] == "declined"
    assert d.marker() == "first\n"


def test_close_required_and_ids(demo):
    d = demo
    p = d.lab.pc.view(d.p)["project"]
    assert (
        d.lab.pc.post(f"/projects/{d.p}/archive", p["version"], code=409)["code"] == "active_work"
    )
    q = d.lab.project("Q")
    d.lab.phone.post(
        "/conversations/" + d.cid + "/tasks", d.c()["version"], project_id=q, text="x", code=404
    )
    d.lab.phone.get(f"/conversations/{d.cid}?project_id={q}", 404)
    d.lab.phone.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
    d.actor.tick()
    assert d.c()["state"] == "closed"
    d.lab.pc.post(f"/projects/{d.p}/archive", p["version"])
    assert d.lab.phone.get("/conversations/" + d.cid + "?history=true")["state"] == "closed"


def test_archive_inbox_is_explicit_scoped_history_without_reopening_the_root(demo):
    d = demo
    pc, phone = d.lab.pc, d.lab.phone
    d.begin()
    request = d.waiting()
    d.choose("decline")
    d.until(lambda: d.c()["state"] == "idle")
    pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
    d.actor.tick()
    pc.post(f"/projects/{d.p}/archive", pc.view(d.p)["project"]["version"])
    (d.lab.path / "P").rename(d.lab.path / "moved")
    other = d.lab.project("Q")
    listing = "/requests?all_states=true"
    for client in (pc, phone):
        assert client.get(listing)["requests"] == []
        client.get(listing + "&project_id=" + d.p, 410)
        assert not client.get("/requests?history=true")["requests"]
        past = listing + "&history=true"
        assert not client.get(past + "&project_id=" + other)["requests"]
        for query in (past, past + "&project_id=" + d.p):
            (row,) = client.get(query)["requests"]
            assert (row["project_id"], row["request_id"], row["state"]) == (d.p, d.rid, "declined")
        client.get(f"/requests/{d.rid}?history=true&project_id={other}", 404)
        client.post(f"/requests/{d.rid}/decisions", **scope(request), decision="accept", code=410)
    assert d.marker() == "first\n"


@pytest.mark.parametrize("active", [False, True])
def test_admin_can_stop_and_seal_after_the_root_disappears(demo, active):
    d = demo
    pc, phone = d.lab.pc, d.lab.phone
    r = None
    if active:
        d.begin()
        r = d.waiting()
    original = (d.lab.path / "P").rename(d.lab.path / "moved")

    def blocked():
        admin = pc.get("/snapshot?view=admin")
        assert not any(admin[k] for k in ("conversations", "tasks", "requests"))
        (p,) = admin["recovery"]
        assert p["project_id"] == d.p and p["conversation"]["conversation_id"] == d.cid
        assert "instruction" not in str(p) and "epoch" not in str(p)
        return p

    p = blocked()
    close = f"/conversations/{d.cid}/close"
    args = {"project_id": d.p, "registration_version": p["version"]}
    phone.post(close, p["conversation"]["version"], project_id=d.p, code=409)
    phone.post(close, p["conversation"]["version"], **args, code=403)
    pc.post(f"/projects/{d.p}/archive", p["version"], code=409)
    if r is not None:
        assert p["task"]["task_id"] == d.tid
        control = p["task"]["control_version"]
        pc.post(close, p["conversation"]["version"], **args, code=409)
        stop = f"/tasks/{d.tid}/interrupt"
        phone.post(stop, control, **args, code=403)
        pc.post(stop, control, project_id=d.p, code=409)
        pc.post(f"/requests/{d.rid}/decisions", **scope(r), decision="accept", code=409)
        pc.post(stop, control, **args, code=202)
        d.until(lambda: blocked()["conversation"]["state"] == "blocked")
        p = blocked()
        assert p["task"] is None
    result = pc.post(close, p["conversation"]["version"], **args, code=202)
    pc.post(f"/projects/{d.p}/archive", p["version"], code=409)
    d.actor.tick()
    assert pc.get("/operations/" + result["op_id"])["state"] == "closed"
    pc.post(f"/projects/{d.p}/archive", p["version"])
    assert not pc.get("/snapshot?view=admin")["recovery"]
    if active:
        past = pc.get(f"/requests/{d.rid}?history=true")
        assert past["state"] != "pending" and not past["attempted_at"]
    assert d.marker() == (original / "line.txt").read_text() == "first\n"


def test_failed_steer_does_not_spawn_another_turn(demo):
    d = demo
    d.begin("/wait")
    t = d.t()
    d.lab.phone.post(f"/tasks/{d.tid}/steer", t["control_version"], project_id=d.p, text="더")
    d.lab.pc.post("/devices/" + d.lab.phone.auth["device_id"] + "/revoke")
    assert d.t()["intents"][-1]["state"] == "suppressed"
    assert len(d.c()["tasks"]) == 1


def test_simultaneous_opposite_decisions_with_lost_http_response(demo):
    d = demo
    d.begin()
    r = d.waiting()
    gate = Barrier(2)
    sent = []

    def post(which):
        client = [d.lab.pc, d.lab.phone][which]
        obj = {**scope(r), "op_id": uid(), "decision": ["accept", "decline"][which]}
        gate.wait()
        return (
            client,
            obj,
            client.client.post(API + f"/requests/{d.rid}/decisions", json=obj).status_code,
        )

    with ThreadPoolExecutor(2) as pool:
        first, second = sorted(pool.map(post, [0, 1]), key=lambda x: x[-1])
    assert [first[-1], second[-1]] == [200, 409]
    winner, data, _ = first
    assert winner.get("/operations/" + data["op_id"])["request_id"] == d.rid
    assert winner.post(f"/requests/{d.rid}/decisions", **data)["request_id"] == d.rid
    original = d.actor.peer.reply

    def log(key, result):
        sent.append((key, result))
        original(key, result)

    d.actor.peer.reply = log
    d.until(lambda: d.c()["state"] == "idle")
    assert sent == [(0, {"decision": data["decision"]})]
    assert d.marker().count("AIRM checked") == int(data["decision"] == "accept")


@pytest.mark.parametrize("mode", ["same", "different", "revoked", "closed"])
def test_slow_approval_rechecks_a_receipt_after_the_patch(demo, monkeypatch, mode):
    d = demo
    d.begin()
    request = d.waiting()
    url = f"/requests/{d.rid}/decisions"
    body = {**scope(request), "op_id": uid(), "decision": "accept"}
    slow = body | ({"op_id": uid()} if mode in {"different", "closed"} else {})
    start, release = Event(), Event()
    original = conversations.hash_tree
    stages = []
    d.actor.hook = stages.append

    def pause_first(path):
        if not start.is_set():
            start.set()
            assert release.wait(8)
        return original(path)

    monkeypatch.setattr(conversations, "hash_tree", pause_first)
    phone = d.lab.phone
    with ThreadPoolExecutor(1) as pool:
        delayed = pool.submit(phone.client.post, API + url, json=slow)
        try:
            assert start.wait(4)
            if mode == "closed":
                phone.post(f"/operations/{slow['op_id']}/close", 0)
            assert phone.post(url, **body)["request_id"] == d.rid
            d.until(lambda: d.c()["state"] == "idle")
            assert d.marker() == "first\nAIRM checked\n"
            if mode == "revoked":
                d.lab.pc.post("/devices/" + phone.auth["device_id"] + "/revoke")
        finally:
            release.set()
        replay = delayed.result(timeout=4)
    assert (
        replay.status_code == {"same": 200, "different": 409, "revoked": 401, "closed": 410}[mode]
    )
    if mode == "same":
        receipt = phone.get("/operations/" + body["op_id"])
        assert replay.json()["seq"] == receipt["as_of_seq"]
        for key in ("op_id", "request_id", "state", "delivery", "effect", "version", "closed_at"):
            assert replay.json()[key] == receipt[key]
    assert stages.count("attempted") == stages.count("after_write") == 1
    assert d.req()["effect"] == "matched"


def test_long_instruction_failure_after_a_full_chunk_is_not_replayed(demo, monkeypatch):
    import os
    import select

    d = demo
    original = os.write
    writer = d.actor.peer.writer.fileno()
    sent = []

    def partial(fd, data):
        if fd == writer and (sent or b'"method":"turn/start"' in data):
            sent.append(data)
            if len(sent) == 2:
                return original(fd, data[:8])
        return original(fd, data)

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", partial)
        d.begin("한글" * 4000)
        d.until(lambda: d.c()["state"] == "blocked")
        d.actor.recover()
        d.actor.tick()
    assert len(sent) == 2 and len(sent[0]) == select.PIPE_BUF
    assert d.c()["reason"] == "partial_write" and d.actor.peer is None
    (begin,) = d.t()["intents"]
    assert begin["state"] == "unknown" and begin["attempted_at"] and not begin["written_at"]
    assert not d.t()["requests"] and d.marker() == "first\n"


def test_short_stdio_write_poisoned_connection_is_not_reused(demo, monkeypatch):
    import os

    d = demo
    d.begin()
    d.waiting()
    d.choose()
    original = os.write
    writer = d.actor.peer.writer.fileno()
    attempts = []

    def partial(fd, data):
        if fd == writer and b'"decision":"accept"' in data:
            attempts.append(fd)
            return original(fd, data[:8])
        return original(fd, data)

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", partial)
        d.until(lambda: d.c()["state"] == "blocked")
        d.actor.recover()
        d.actor.tick()
    r = d.req()
    assert attempts == [writer] and d.c()["reason"] == "partial_write"
    assert r["attempted_at"] and not r["written_at"] and not r["closed_at"]
    assert r["delivery"] == "unknown" and r["effect"] == "unverified"
    assert d.marker() == "first\n" and d.actor.peer is None


def test_missing_diff_grant_delete_and_duplicate(demo):
    from airm.common import fingerprint
    from airm.events import observe
    from airm.review import approval

    d = demo
    d.begin()
    r = d.waiting()
    item = d.t()["items"][-1]
    params = r["target"]["params"]
    message = {"method": r["method"], "id": r["rpc_key"], "params": params}
    assert fingerprint(message) == r["callback_hash"]
    observe(d.lab.store, d.cid, r["epoch"], message)
    assert len(d.t()["requests"]) == 1
    for changes in [
        [],
        [{"kind": {"type": "delete"}, "path": "line.txt", "diff": "bad"}],
        [{"kind": {"type": "update"}, "diff": "@@ -1 +1 @@\n-first\n", "path": "/work/line.txt"}],
        [{"kind": {"type": "add"}, "path": "../other", "diff": "abc"}],
        [
            {
                "kind": {"type": "update"},
                "path": "/work/line.txt",
                "diff": "--- a/other.txt\n+++ b/other.txt\n@@ -1 +1 @@\n-first\n+second\n",
            }
        ],
    ]:
        _, allowed, target = approval(
            d.actor.work, d.c(), d.t(), {**item, "body": {"changes": changes}}, r["method"], params
        )
        assert not allowed and target["blocked"]
    assert not approval(
        d.actor.work, d.c(), d.t(), item, r["method"], {**params, "grantRoot": "/work"}
    )[1]
    observe(d.lab.store, d.cid, r["epoch"], {**message, "id": "0"})
    assert len(d.t()["requests"]) == 2
    d.choose("decline")
    assert d.lab.pc.get("/requests")["requests"][0]["state"] == "pending"


def test_drift_during_review_invalidates_instead_of_accepting(demo):
    d = demo
    d.begin()
    r = d.waiting()
    (d.actor.work / "line.txt").write_text("changed during review\n")
    d.lab.phone.post(f"/requests/{d.rid}/decisions", **scope(r), decision="accept", code=409)
    d.until(lambda: d.c()["state"] == "blocked")
    after = d.req()
    assert after["state"] == "invalidated"
    assert after["reason"] == "target_changed"
    assert not after["decided_at"] and not after["attempted_at"]
    assert d.marker() == "changed during review\n"


def test_boot_change_disables_old_sessions_decision_and_queue(demo):
    from airm.scheduler import boot_check
    from tests.support import Client

    d = demo
    d.begin()
    r = d.waiting()
    d.choose()
    generation = d.lab.pc.get("/me")["generation"]
    d.stop()
    with d.lab.store.tx(True) as db:
        db.execute("UPDATE control SET boot='previous'")
        db.execute("UPDATE sessions SET boot='previous'")
        db.execute("UPDATE conversations SET child_boot='previous'")
    boot_check(d.lab.store)
    d.actor.recover()
    for client in [d.lab.pc, d.lab.phone]:
        client.get("/me", 401)
        client.post("/logout", code=401)
    admin = Client(d.lab.app, d.lab.admin_secret)
    mobile = Client(d.lab.app, d.lab.mobile_secret)
    result = admin.get("/requests/" + d.rid)
    assert result["state"] == "accepted" and result["delivery"] == "suppressed"
    assert not result["attempted_at"] and d.marker() == "first\n"
    assert admin.get("/changes?after=0&generation=" + generation)["reset"]
    view = admin.get("/snapshot?view=admin")
    assert view["paused"] and view["generation"] != generation
    mobile.post("/queue/resume", view["queue_version"], boot_id=view["boot_id"], code=403)
    admin.post("/queue/resume", view["queue_version"], boot_id=view["boot_id"])
    assert not admin.get("/snapshot?view=admin")["paused"]
    assert admin.get("/conversations/" + d.cid)["state"] == "blocked"
    mobile.post("/requests/" + d.rid + "/decisions", **scope(r), decision="accept", code=409)


def test_early_disconnect_cannot_seal_while_process_alive(demo):
    from airm.actor import freeze

    d = demo
    d.begin()
    d.waiting()
    with d.lab.store.tx(True) as db:
        freeze(db, d.cid, "injected")
    orphan = d.actor.peer
    d.actor.peer = None
    try:
        d.lab.pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
        d.actor.tick()
        assert d.c()["state"] == "blocked" and not d.c()["sealed_at"]
        d.lab.pc.post(
            f"/projects/{d.p}/archive", d.lab.pc.view(d.p)["project"]["version"], code=409
        )
    finally:
        orphan.close()
    d.lab.pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
    d.actor.tick()
    assert d.c()["state"] == "closed" and d.req()["state"] == "invalidated"


def test_attempted_response_stays_unknown_through_seal_archive_and_switch(demo):
    d = demo
    d.begin()
    before = d.waiting()
    receipt = d.choose()
    cid, rid, tid, p = d.cid, d.rid, d.tid, d.p
    actor = d.actor
    peer = actor.peer
    sent = []
    peer.reply = lambda *a: sent.append(a)

    def disconnect(stage):
        if stage == "attempted":
            actor.peer = None  # The old child remains alive after the actor loses its handle.
            raise ProtocolError("lost_handle")

    actor.hook = disconnect
    try:
        d.until(lambda: d.c()["state"] == "blocked")
        actor.recover()
        assert d.req()["delivery"] == "unknown" and not d.req()["written_at"]
        d.lab.pc.post(f"/conversations/{cid}/close", d.c()["version"], project_id=p)
        actor.tick()
        assert not d.c()["sealed_at"] and peer.child.poll() is None
        pv = d.lab.pc.view(p)["project"]["version"]
        d.lab.pc.post(f"/projects/{p}/archive", pv, code=409)
    finally:
        peer.close()
        actor.hook = lambda _: None
    d.lab.pc.post(f"/conversations/{cid}/close", d.c()["version"], project_id=p)
    actor.tick()
    assert d.req()["seal"]["files"][0]["matches"] == "before"
    d.lab.pc.post(f"/projects/{p}/archive", pv)
    d.p = d.lab.project("Q")
    d.revision = d.lab.pc.revision(d.p)
    d.cid = d.open()
    actor.tick()
    d.begin()
    new = d.waiting()
    assert new["state"] == "pending" and before["rpc_key"] == new["rpc_key"] == 0
    assert before["epoch"] != new["epoch"] and d.marker() == "first\n"
    d.lab.pc.get(f"/requests/{rid}", 410)
    old = d.lab.phone.get(f"/requests/{rid}?history=true&project_id={p}")
    assert old["delivery"] == "unknown" and old["state"] == "accepted"
    assert old["effect"] == "unverified" and not old["written_at"] and not sent
    assert d.lab.pc.get(f"/tasks/{tid}?history=true")["state"] == "unknown"
    assert d.lab.pc.get("/operations/" + receipt["op_id"])["delivery"] == "unknown"
    assert (d.lab.path / "P/line.txt").read_text() == "first\n"
    assert (d.lab.store.root / "work" / cid / "line.txt").read_text() == "first\n"


def test_missing_work_does_not_become_a_sealed_empty_copy(demo):
    d = demo
    d.begin("/disconnect")
    d.waiting()
    d.choose()
    d.until(lambda: d.c()["state"] == "blocked")
    moved = d.lab.path / "moved"
    d.actor.work.rename(moved)
    d.lab.pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
    d.actor.tick()
    assert d.c()["state"] == "blocked" and d.c()["sealed_at"] is None
    assert d.req()["seal"] is None and d.req()["delivery"] == "unknown"
    moved.rename(d.actor.work)
    d.lab.pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
    d.actor.tick()
    assert d.c()["state"] == "closed" and d.req()["seal"]["files"][0]["matches"] == "before"


@pytest.mark.parametrize("final", ["", "updated final text"])
def test_late_item_completion_replaces_provisional_text(demo, final):
    from airm.common import now
    from airm.events import observe

    d = demo
    d.begin("/wait")
    d.until(lambda: any(i["completed_at"] for i in d.t()["items"]))
    c, t = d.c(), d.t()
    item = {"type": "agentMessage", "id": "late", "text": ""}

    def frame(method, **data):
        params = {"threadId": c["thread_id"], "turnId": t["turn_id"], **data}
        observe(d.lab.store, d.cid, c["epoch"], {"method": method, "params": params})

    frame("item/started", item=item, startedAtMs=now())
    frame("item/agentMessage/delta", itemId="late", delta="temporary fragment")
    frame("turn/completed", turn={"id": t["turn_id"], "status": "completed"})
    assert d.c()["state"] == "active" and d.t()["items"][-1]["output"] == "temporary fragment"
    frame("item/completed", item={**item, "text": final}, completedAtMs=now())
    assert d.c()["state"] == "idle" and d.t()["items"][-1]["output"] == final
    assert d.t()["result"] == t["items"][0]["output"] + "\n" + final


def test_thread_warning_does_not_resolve_or_replace_a_request(demo):
    from airm.events import observe

    demo.begin()
    original = demo.waiting()
    c = demo.c()
    params = {"message": "redacted provider detail", "threadId": c["thread_id"]}
    observe(demo.lab.store, demo.cid, c["epoch"], {"method": "warning", "params": params})
    assert demo.t()["reason"] == "codex_warning" and params["message"] not in str(demo.t())
    assert demo.req()["version"] == original["version"] and demo.req()["state"] == "pending"
    with pytest.raises(ProtocolError, match="epoch_or_thread"):
        observe(demo.lab.store, demo.cid, uid(), {"method": "warning", "params": params})
    demo.choose("decline")
    demo.until(lambda: demo.t()["state"] == "completed")
    assert demo.marker() == "first\n"


@pytest.mark.parametrize("cause", ["cancel", "expire", "changed", "unresolved"])
def test_interrupted_without_item_needs_verified_seal(demo, cause):
    d = demo
    d.begin("/no-final-item")
    r = d.waiting()
    if cause == "expire":
        with d.lab.store.tx(True) as db:
            db.execute("UPDATE requests SET expires_at=created_at WHERE request_id=?", (d.rid,))
    else:
        d.lab.pc.post(f"/tasks/{d.tid}/interrupt", r["control_version"], project_id=d.p)
    d.until(lambda: d.t()["state"] == "interrupted" and d.req()["closed_at"])
    assert d.req()["item_state"] is None and d.req()["effect"] == "unverified"
    d.until(lambda: d.c()["state"] == "blocked")
    assert d.c()["reason"] == "incomplete_terminal"
    assert d.req()["delivery"] == "none" and not d.req()["decided_at"]
    assert d.marker() == "first\n"
    if cause == "changed":
        (d.lab.store.root / "work" / d.cid / "line.txt").write_text("different\n")
    if cause == "unresolved":
        with d.lab.store.tx(True) as db:
            db.execute("UPDATE requests SET closed_at=NULL WHERE request_id=?", (d.rid,))
    d.lab.pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
    d.until(lambda: d.c()["state"] == "closed")
    end = d.req()
    assert end["item_state"] is None and end["delivery"] == "none"
    assert not end["attempted_at"] and not end["written_at"]
    assert end["state"] == ("expired" if cause == "expire" else "cancelled")
    assert end["effect"] == {"changed": "mismatch", "unresolved": "unverified"}.get(
        cause, "matched"
    )


def test_account_notice_does_not_keep_a_finished_turn_active(demo, monkeypatch):
    d = demo
    d.begin("/no-final-item")
    r = d.waiting()
    d.lab.pc.post(f"/tasks/{d.tid}/interrupt", r["control_version"], project_id=d.p)
    d.until(lambda: d.t()["state"] == "interrupted" and d.req()["closed_at"])
    peer = d.actor.peer
    original = peer.account
    calls = []

    def notify(scope):
        original(scope)
        calls.append(scope)
        peer.pending.append({"method": "account/rateLimits/updated", "params": {}})

    monkeypatch.setattr(peer, "account", notify)
    d.until(lambda: d.c()["state"] == "blocked")
    assert len(calls) == 1 and d.c()["reason"] == "incomplete_terminal"
    assert d.req()["delivery"] == "none" and not d.req()["written_at"]


def test_provider_error_uses_safe_label_and_preserves_interrupt(demo):
    from airm.events import observe

    d = demo
    d.begin()
    r = d.waiting()
    c, t = d.c(), d.t()
    msg = {
        "method": "error",
        "params": {
            "threadId": c["thread_id"],
            "turnId": t["turn_id"],
            "willRetry": False,
            "error": {"message": "provider detail to withhold"},
        },
    }
    observe(d.lab.store, d.cid, c["epoch"], msg, provider_failure="codex_model_stream")
    assert d.t()["reason"] == "codex_model_stream" and "provider detail" not in str(d.t())
    d.lab.pc.post(f"/tasks/{d.tid}/interrupt", r["control_version"], project_id=d.p)
    observe(d.lab.store, d.cid, c["epoch"], msg, provider_failure="codex_model_429")
    assert d.t()["reason"] == "user_interrupt"
    d.until(lambda: d.t()["state"] == "interrupted")
    observe(d.lab.store, d.cid, c["epoch"], msg, provider_failure="codex_model_429")
    assert d.t()["reason"] == "user_interrupt"
