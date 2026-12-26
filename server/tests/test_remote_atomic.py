"""SQLite contention, loss of authority during preparation and commit-time rollback."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import pytest

from airm import conversations, worker
from airm.common import Problem, now, uid
from airm.db import Store, one
from airm.remote import gateway
from tests.remote_support import Phone
from tests.support import API
from tests.test_conversations import Demo, scope
from tests.test_remote_actions import decide


@pytest.fixture
def submitted(lab, remote, monkeypatch):
    d = Demo(lab)
    try:
        phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, d.p, codex=True)
        monkeypatch.setattr(worker, "worker_status", lambda *_: ("present", None))
        d.begin()
        body = decide(d, d.waiting())
        yield d, phone, body, phone.ticket("review.decide", body)
    finally:
        d.stop()


def compete(patch, first, second):
    tx = Store.tx
    acquired, contender = Event(), Event()

    @contextmanager
    def holding(store, write=False, *, migrate=False):
        if write and acquired.is_set():
            contender.set()
        with tx(store, write, migrate=migrate) as db:
            if write and not acquired.is_set():
                assert db.in_transaction
                acquired.set()
                assert contender.wait(5)
            yield db

    with patch.context() as scoped, ThreadPoolExecutor(2) as pool:
        scoped.setattr(Store, "tx", holding)
        a = pool.submit(first)
        assert acquired.wait(5)
        b = pool.submit(second)
        return a.result(), b.result()


@pytest.mark.parametrize("pc_first", [True, False])
def test_competing_writers(submitted, monkeypatch, pc_first):
    d, phone, body, token = submitted
    peer_key = uid()
    decline = {**scope(d.req()), "decision": "decline", "op_id": peer_key}

    def pc():
        response = d.lab.pc.client.post(API + "/requests/" + d.rid + "/decisions", json=decline)
        assert response.status_code == (200 if pc_first else 409)

    def mobile():
        phone.call("review.decide", body, 409 if pc_first else 200, confirmation=token)

    compete(monkeypatch, *((pc, mobile) if pc_first else (mobile, pc)))
    stages = []
    d.actor.hook = stages.append
    d.until(lambda: d.c()["state"] == "idle")
    assert stages.count("attempted") == stages.count("after_write") == 1
    assert d.marker() == "first\n" + ("" if pc_first else "AIRM checked\n")
    assert d.req()["decision_by"] == (d.lab.pc.auth["device_id"] if pc_first else phone.device)
    with d.lab.store.tx() as db:
        records = db.execute(
            "SELECT op_id FROM operations WHERE op_id IN (?,?)", (peer_key, body["op_id"])
        ).fetchall()
        assert [r["op_id"] for r in records] == [peer_key if pc_first else body["op_id"]]
        consumed = one(db, "SELECT consumed_at FROM remote_confirmations")["consumed_at"]
        assert (consumed is None) == pc_first


@pytest.mark.parametrize("close_first", [True, False])
def test_close_races_late_submission(submitted, monkeypatch, close_first):
    # The wire is serialized. Exercise the harder interleaving at the transaction boundary.
    d, phone, body, token = submitted
    key = body["op_id"]
    close = {"op_id": uid(), "original_op_id": key, "version": 0}
    assert phone.call("operation.read", {"op_id": key}, 404)["code"] == "not_recorded"
    expected = "closed" if close_first else "recorded"

    def settle():
        assert phone.call("operation.close", close)["state"] == expected

    def submit():
        phone.call("review.decide", body, 410 if close_first else 200, confirmation=token)

    compete(monkeypatch, *((settle, submit) if close_first else (submit, settle)))
    assert phone.call("operation.read", {"op_id": key})["operation"] == expected
    assert d.req()["state"] == ("pending" if close_first else "accepted")
    if not close_first:
        d.until(lambda: d.c()["state"] == "idle")
    assert d.marker() == "first\n" + ("" if close_first else "AIRM checked\n")
    with d.lab.store.tx() as db:
        assert one(db, "SELECT COUNT(*) n FROM operations WHERE op_id=?", key)["n"] == 1


@pytest.mark.parametrize(
    "failure", ["peer", "device", "permissions", "cancel", "deadline", "logout"]
)
def test_loss_during_file_inspection(submitted, monkeypatch, failure):
    d, phone, body, token = submitted
    inspect = conversations.hash_tree
    entered, finish = Event(), Event()

    def delay(*args, **kwargs):
        result = inspect(*args, **kwargs)
        entered.set()
        assert finish.wait(5)
        return result

    monkeypatch.setattr(conversations, "hash_tree", delay)
    with ThreadPoolExecutor(1) as pool:
        expected = {
            "device": 403,
            "permissions": 403,
            "cancel": 409,
            "deadline": 410,
            "logout": 401,
        }.get(failure, 401)
        task = pool.submit(phone.call, "review.decide", body, expected, confirmation=token)
        try:
            assert entered.wait(5)
            if failure == "peer":
                phone.peer.closed.set()
            if failure == "device":
                d.lab.pc.post("/devices/" + phone.device + "/revoke", 1)
            if failure == "permissions":
                d.lab.pc.post(
                    "/remote/devices/" + phone.device + "/grants",
                    phone.status()["version"],
                    projects=phone.grants(d.p),
                )
            if failure == "cancel":
                d.lab.pc.post(
                    "/tasks/" + d.tid + "/interrupt", body["control_version"], project_id=d.p
                )
            if failure == "deadline":
                with d.lab.store.tx(True) as db:
                    db.execute("UPDATE requests SET deadline_ns=1 WHERE request_id=?", (d.rid,))
            if failure == "logout":
                phone.call(
                    "session.logout",
                    {"op_id": uid(), "version": phone.call("session.me")["version"]},
                )
        finally:
            finish.set()
        if failure == "peer":
            with pytest.raises(Problem, match="channel_closed"):
                task.result()
        else:
            task.result()
    assert d.req()["state"] != "accepted" and d.marker() == "first\n"
    with d.lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM operations WHERE op_id=?", (body["op_id"],)).fetchone()
        assert not db.execute(
            "SELECT 1 FROM remote_confirmations WHERE consumed_at IS NOT NULL"
        ).fetchone()


@pytest.mark.parametrize("failure", ["challenge", "worker", "work_deadline"])
def test_expiry_after_mutation_rolls_back_decision_and_ticket(submitted, monkeypatch, failure):
    d, phone, body, token = submitted
    original = conversations.decide

    def change(db, *args):
        result = original(db, *args)
        assert one(db, "SELECT consumed_at FROM remote_confirmations")["consumed_at"]
        if failure == "challenge":
            monkeypatch.setattr(gateway, "now", lambda: now() + 91000)
        elif failure == "worker":
            monkeypatch.setattr(worker, "worker_status", lambda *_: ("stopped", None))
        else:
            db.execute("UPDATE requests SET deadline_ns=1")
        return result

    monkeypatch.setattr(conversations, "decide", change)
    phone.call("review.decide", body, 409 if failure == "worker" else 410, confirmation=token)
    assert d.req()["state"] == "pending"
    with d.lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM operations WHERE op_id=?", (body["op_id"],)).fetchone()
        assert one(db, "SELECT consumed_at FROM remote_confirmations")["consumed_at"] is None
