"""T19. Local worker -> App Server protocol double -> real Unix TLS relay -> fake upstream."""

import sys
import threading
from pathlib import Path
from typing import cast

import pytest

from airm import codex_account, codex_isolation, gpu_consult, gpu_exchange, model_relay
from airm.common import Problem, decode, encode
from tests.test_gpu_exchange import Comparison


def stream(model: str, case: str) -> bytes:
    result = {"candidate": "B", "evidence": ["A", "B"], "reason": "higher_throughput"}
    if case == "untrue":
        result["candidate"] = "A"
    if case == "extra":
        result.update(command="arbitrary")
    message = {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": encode(result)}],
    }
    context = {"model": model, "id": "r"}
    start = {"type": "response.created", "response": context}
    complete = {
        "type": "response.completed",
        "response": context | {"status": "completed", "output": [message]},
    }
    if case == "reroute":
        complete["response"]["model"] = "other"
    if case == "reply_id":
        complete["response"]["id"] = "other"
    parts = [start, complete]
    if case == "tool":
        parts.insert(
            1,
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "name": "apply_patch"},
            },
        )
    if case == "short":
        parts.pop()
    return b"".join(
        ("event: " + item["type"] + "\ndata: " + encode(item) + "\n\n").encode() for item in parts
    )


class Fake:
    """The CLI only opens an AF_UNIX connection. No real account, keys or HTTP."""

    def __init__(self, c, monkeypatch, case="ok"):
        self.case = case
        self.contacts = []
        self.folders = []
        self.stop = threading.Event()

        def credential(store, grant, authorization):
            assert grant == c.permit and authorization == "Bearer fixture-only"

        def command(active, work, scope, folder, relay, lease):
            assert not any(work.iterdir()) and work.parent == folder and scope.cwd == "/work"
            assert lease.stat().st_mode & 0o777 == 0o600 and relay.is_socket()
            self.folders.append(folder)
            return [
                sys.executable,
                "-ISB",
                str(Path(__file__).with_name("metrics_peer.py")),
                str(folder),
                c.permit.workspace_id,
                c.permit.model,
                codex_isolation.VERSION,
                case,
            ]

        contacts = self.contacts

        class Client:
            def request(self, method, path, body, headers):
                self.post = method == "POST"
                assert path == (model_relay.ROUTE if self.post else model_relay.ACCOUNT_ROUTE)
                assert headers["Authorization"] == "Bearer fixture-only"
                assert headers["ChatGPT-Account-Id"] == c.permit.workspace_id
                assert body == (c.pre["wire"].encode() if self.post else None)
                assert len(contacts) == int(self.post)
                with c.store.tx(True) as db:
                    r = gpu_consult.get(db, c.key)
                    assert r["attempted_at"] and r["state"] == "requested"
                    assert c.permit.status(db)["requests_left"] == 0
                    gpu_consult.check_record(db, r)
                contacts.append((method, body))
                self.status = (
                    429 if case == ("model_limit" if self.post else "account_limit") else 200
                )

            def getresponse(self):
                return self

            def getheader(self, name, default):
                return "text/event-stream" if self.post else "application/json"

            def read(self, size):
                if self.post:
                    return stream(c.permit.model, case)
                if case == "revoked":
                    c.allow = False
                return encode({"accounts": [{"id": c.permit.workspace_id}]}).encode()

            def close(self):
                pass

        def relay(path, grant, reserve, *, routing):
            return model_relay.Relay(
                path, grant, reserve, cast(model_relay.Open, Client), routing=routing
            )

        monkeypatch.setattr(codex_account, "credential", credential)
        monkeypatch.setattr(codex_isolation, "command", command)
        monkeypatch.setattr(gpu_exchange, "Relay", relay)

    def run(self, c):
        gpu_exchange.once(c.fixture, self.stop)
        gpu_exchange.once(c.fixture, self.stop)
        assert all(not folder.exists() for folder in self.folders)
        return c.read()


@pytest.mark.parametrize(
    ("case", "expected", "n"),
    [
        ("ok", "verified", 2),
        ("bootstrap", "verified", 2),
        ("unexpected_path", "unknown", 1),
        ("account_limit", "limited", 1),
        ("model_limit", "limited", 2),
        ("plan", "unknown", 1),
        ("loss_before", "unknown", 1),
        ("loss_after", "unknown", 2),
        ("revoked", "unknown", 1),
        ("changed", "invalid", 1),
        ("duplicate", "unknown", 2),
        ("answer", "invalid", 2),
        ("turn", "invalid", 2),
        ("request", "invalid", 2),
        ("repeated", "invalid", 2),
        ("untrue", "invalid", 2),
        ("reroute", "invalid", 2),
        ("reply_id", "invalid", 2),
        ("extra", "invalid", 2),
        ("tool", "invalid", 2),
        ("early_notice", "invalid", 1),
        ("late_notice", "invalid", 1),
        ("short", "invalid", 2),
    ],
)
def test_t19_static_summary_over_real_local_relay(lab, monkeypatch, case, expected, n):
    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch, case)
    c.submit()
    assert not fake.contacts and not fake.folders
    result = fake.run(c)
    assert result["state"] == expected and result["contacts"] == n, (
        result["state"],
        result["contacts"],
        len(fake.contacts),
    )
    assert n == len(fake.contacts) and len(fake.folders) == 1
    assert all(
        k not in encode(result)
        for k in ("private", "fixture-only", "test-turn", "test-thread", "test-item")
    )
    if case in ("ok", "bootstrap"):
        assert result["result"]["candidate"] == "B" and len(result["result"]["peer_hash"]) == 64
        assert c.preview()["advice"]["result_hash"] == result["result_hash"]
        assert decode(fake.contacts[-1][1])["tools"] == []
        with c.store.tx(True) as db:
            db.execute("SAVEPOINT before_damage")
            db.execute("DELETE FROM changes WHERE kind='gpu_metrics_model.changed'")
            with pytest.raises(Problem):
                gpu_consult.check_records(db)
            db.execute("ROLLBACK TO before_damage")
            db.execute("RELEASE before_damage")
    else:
        assert "result" not in result
    c.check(1)
    c.submit(409)
    assert len(fake.contacts) == n


@pytest.mark.parametrize("case", ["recover", "stop", "revoked", "source"])
def test_t19_no_retry_after_worker_loss_or_scope_change(lab, monkeypatch, case):
    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch)
    c.submit()
    if case == "recover":
        gpu_exchange.recover(c.store)
    if case == "stop":
        fake.stop.set()
    if case == "revoked":
        c.allow = False
    if case == "source":
        (lab.path / "masked" / "adapter.py").write_text("# changed")
    assert fake.run(c)["state"] == ("unknown" if case == "recover" else "stale")
    assert not fake.folders and not fake.contacts
    c.check(1)


def test_t19_reject_contact_and_end_clock_rollback(lab, monkeypatch):
    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch)
    c.submit()
    assert fake.run(c)["state"] == "verified"
    with c.store.tx(True) as db:
        for index in range(2):
            db.execute("SAVEPOINT pristine")
            get = db.execute(
                "SELECT occurred_at FROM changes WHERE kind='gpu_metrics_route.changed'"
            ).fetchone()["occurred_at"]
            if index == 0:
                db.execute(
                    "UPDATE changes SET occurred_at=? WHERE kind='gpu_metrics_model.changed'",
                    (get - 1,),
                )
            else:
                db.execute("UPDATE gpu_advice SET ended_at=?", (get,))
            with pytest.raises(Problem):
                gpu_consult.check_records(db)
            db.execute("ROLLBACK TO pristine")
            db.execute("RELEASE pristine")


@pytest.mark.parametrize("stage", ["review", "pending", "verified", "lost"])
def test_t19_t21_gpu_comparison_cannot_send_from_a_backup(lab, monkeypatch, stage):
    from airm import archive

    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch, "loss_after" if stage == "lost" else "ok")
    if stage != "review":
        c.submit()
    if stage in ("verified", "lost"):
        fake.run(c)
    dest = lab.path / "preserved"
    assert archive.offline(c.store, dest)["read_only"]
    with archive.readonly(dest) as db:
        gpu_consult.check_records(db)
        record = gpu_consult.get(db, c.key)
        assert (
            record["state"]
            == {
                "review": "expired",
                "pending": "unknown",
                "verified": "verified",
                "lost": "unknown",
            }[stage]
        )
        assert c.permit.status(db)["requests_left"] == (2 if stage == "review" else 0)
    assert not (dest / "secrets" / "codex.json").exists()
    assert len(fake.contacts) == (2 if stage in ("verified", "lost") else 0)


@pytest.mark.parametrize("already_recorded", [False, True])
def test_t19_notice_during_request_reservation_never_reaches_model(
    lab, monkeypatch, already_recorded
):
    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch)
    c.submit()
    pending = threading.Event()
    closing = threading.Event()
    reserve = gpu_exchange.reserve
    read = gpu_exchange.Stdio.event
    close = gpu_exchange.Stdio.close

    def stall(active, ticket, stop, sha, *args, **kwargs):
        if not sha or already_recorded:
            reserve(active, ticket, stop, sha, *args, **kwargs)
        if sha:
            pending.set()
            assert closing.wait(3)
            if not already_recorded:
                reserve(active, ticket, stop, sha, *args, **kwargs)

    def account_change(peer, seconds=0):
        if pending.is_set():
            return {"method": "account/updated", "params": {}}
        return read(peer, seconds)

    def closing_peer(peer):
        closing.set()
        return close(peer)

    monkeypatch.setattr(gpu_exchange, "reserve", stall)
    monkeypatch.setattr(gpu_exchange.Stdio, "event", account_change)
    monkeypatch.setattr(gpu_exchange.Stdio, "close", closing_peer)
    result = fake.run(c)
    assert pending.is_set() and closing.is_set()
    assert [method for method, _ in fake.contacts] == ["GET"]
    assert result["state"] == "invalid" and "result" not in result
    c.check(1)
