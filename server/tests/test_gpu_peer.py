"""T19. Local worker -> App Server protocol double -> real Unix TLS relay -> fake upstream."""

import sys
import threading
from pathlib import Path
from typing import cast

import pytest

from airm import codex_account, codex_isolation, gpu_consult, gpu_exchange, gpu_metrics, model_relay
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
    if case in ("tier_auto", "tier_default", "tier_changed"):
        start["response"]["service_tier"] = "auto"
        complete["response"]["service_tier"] = {
            "tier_auto": "auto",
            "tier_default": "default",
            "tier_changed": "priority",
        }[case]
    if case == "reroute":
        complete["response"]["model"] = "other"
    if case == "reply_id":
        complete["response"]["id"] = "other"
    parts = [start, complete]
    if case in ("metadata", "metadata_tool", "metadata_reroute"):
        info = {
            "type": "response.metadata",
            "response_id": "r",
            "sequence_number": 1,
            "headers": {"openai-model": model},
            "metadata": {"openai_chatgpt_moderation_metadata": {"presentation": "inline"}},
        }
        if case == "metadata_tool":
            info["item"] = {"type": "function_call", "name": "apply_patch"}
        if case == "metadata_reroute":
            info["headers"] = {"OPENAI-MODEL": "other"}
        parts[1:1] = [
            info,
            {"type": "codex.response.metadata", "metadata": {}},
            {
                "type": "codex.rate_limits",
                "plan_type": "plus",
                "rate_limits": {"primary": {"used_percent": 0.0}},
            },
        ]
    if case == "foreign_delta":
        parts.insert(
            1,
            {
                "type": "response.output_text.delta",
                "response_id": "another-response",
                "item_id": message["id"],
                "delta": message["content"][0]["text"],
            },
        )
    if case == "tool":
        parts.insert(
            1,
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "name": "apply_patch"},
            },
        )
    if case in ("moderation", "moderation_control"):
        check = {
            "flagged": False,
            "presentation": {"text": "private-moderation"},
            "details": [{"type": 1}],
        }
        if case == "moderation_control":
            check["details"] = [{"item": {"type": "function_call"}}]
        parts.insert(
            1,
            {
                "type": "response.metadata",
                "sequence_number": 1,
                "response_id": "r",
                "metadata": {"openai_chatgpt_moderation_metadata": {"checks": [check]}},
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
        self.lite_headers = []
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
        lite_headers = self.lite_headers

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
                lite_headers.append(headers.get("x-openai-internal-codex-responses-lite"))
                contacts.append((method, body))
                stage = "model" if self.post else "account"
                self.status = {
                    **{f"{stage}_{code}": code for code in (400, 401, 403, 404, 422, 426, 429)},
                    stage + "_limit": 429,
                    stage + "_refused": 400 if self.post else 403,
                    stage + "_upstream": 503,
                }.get(case, 200)

            def getresponse(self):
                return self

            def getheader(self, name, default):
                return "text/event-stream" if self.post else "application/json"

            def read(self, size):
                assert self.status == 200, "never read the upstream error body"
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


@pytest.mark.parametrize("part", ["start", "read_state", "duplicate"])
def test_t19_consume_partial_notice_before_turn(monkeypatch, part):
    from collections import deque

    from airm import gpu_reply
    from airm.protocol import Frames, Stdio

    thread = "작업"
    start = {"method": "thread/started", "params": {"thread": {"id": thread, "cwd": "/work"}}}
    read = {"method": "thread/readState/changed", "params": {"threadId": thread}}
    peer = object.__new__(Stdio)
    peer.pending = deque([] if part == "start" else [start])
    peer.frames = Frames()
    wire = (encode(read if part == "read_state" else start) + "\n").encode()
    cut = wire.index(thread.encode()) + 1
    assert list(peer.frames.feed(wire[:cut])) == []

    # The rest arrives after a nonblocking poll, within the wait for a complete frame.
    def remainder(self, seconds):
        if not seconds:
            return None
        assert 0 < seconds <= 2 and self.frames.buffer
        (frame,) = self.frames.feed(wire[cut:])
        return frame

    monkeypatch.setattr(Stdio, "_read", remainder)
    if part == "duplicate":
        with pytest.raises(Problem, match=gpu_reply.INVALID):
            gpu_reply.before_turn(peer, thread)
    else:
        gpu_reply.before_turn(peer, thread)
    assert not peer.frames.buffer and not peer.pending


@pytest.mark.parametrize("before", ["ready", "requested", "verified", "model_refused"])
@pytest.mark.parametrize("legacy", [True, False], ids=["pre-lite", "missing-context"])
def test_t19_old_consent_is_read_only_after_upgrade(lab, monkeypatch, before, legacy):
    c = Comparison(lab, monkeypatch)
    fake = Fake(c, monkeypatch, "model_refused" if before == "model_refused" else "ok")
    payload = gpu_metrics.payload

    def missing_context(candidates, model):
        return payload(candidates, model) | {"reasoning": {}}

    with monkeypatch.context() as old:
        old.setattr(
            gpu_metrics, "payload", gpu_metrics._legacy_payload if legacy else missing_context
        )
        c.open()
        if before != "ready":
            c.submit()
        if before in ("verified", "model_refused"):
            last = fake.run(c)
            assert last["state"] == ("verified" if before == "verified" else "unknown")
    original = c.pre["wire"]
    if legacy:
        assert decode(original)["tools"] == []
    else:
        assert decode(original)["reasoning"] == {}
    with pytest.raises(Problem):
        gpu_metrics.project_request(c.pre["summary"], original.encode())
    if before == "ready":
        assert c.read()["state"] == "expired"
        assert c.submit(409)["code"] == "gpu_advice_stale"
        assert c.preview()["input_hash"] != c.pre["input_hash"]
    contacts = len(fake.contacts)
    row = fake.run(c)
    assert (
        row["state"]
        == {
            "ready": "expired",
            "requested": "stale",
            "verified": "verified",
            "model_refused": "unknown",
        }[before]
    )
    assert row["wire"] == original and row["bytes"] == len(original.encode())
    assert len(fake.contacts) == contacts == (2 if before in ("verified", "model_refused") else 0)
    if before != "ready":
        assert c.preview()["reason"] == "gpu_advice_spent"
    c.check(int(before != "ready"))


@pytest.mark.parametrize(
    ("case", "expected", "n"),
    [
        ("ok", "verified", 2),
        ("bootstrap", "verified", 2),
        ("delayed_start", "verified", 2),
        ("tier_auto", "verified", 2),
        ("metadata", "verified", 2),
        ("metadata_tool", "invalid", 2),
        ("metadata_reroute", "invalid", 2),
        ("tier_default", "verified", 2),
        ("tier_changed", "invalid", 2),
        ("duplicate_start", "invalid", 1),
        ("wrong_folder", "invalid", 1),
        ("wrong_thread", "invalid", 1),
        ("missing_start", "invalid", 1),
        ("unexpected_path", "unknown", 1),
        ("missing_lite", "unknown", 1),
        ("bad_lite", "unknown", 1),
        ("account_upstream", "unknown", 1),
        ("account_refused", "unknown", 1),
        ("model_refused", "unknown", 2),
        ("moderation", "verified", 2),
        ("moderation_control", "invalid", 2),
        ("model_upstream", "unknown", 2),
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
        ("foreign_delta", "invalid", 2),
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
    assert fake.lite_headers == [None, "true"][:n]
    assert all(
        k not in encode(result)
        for k in ("private", "fixture-only", "test-turn", "test-thread", "test-item")
    )
    refusal = {
        "account_refused": {"stage": "account", "status": 403},
        "model_refused": {"stage": "model", "status": 400},
        "account_limit": {"stage": "account", "status": 429},
        "model_limit": {"stage": "model", "status": 429},
    }.get(case)
    assert result.get("refusal") == refusal
    if refusal:
        assert c.preview()["advice"]["refusal"] == refusal
        for client in (c.pc, lab.phone):
            feed = client.get("/changes?after=0&limit=500")
            assert not feed["more"] and "gpu_http_" not in encode(feed)
            assert client.get(f"/changes?after={feed['next']}")["changes"] == []
        lab.phone.get(c.path + "?mode=gpu_metrics&project_id=" + c.pid, 403)
    if expected == "verified":
        assert result["result"]["candidate"] == "B" and len(result["result"]["peer_hash"]) == 64
        assert c.preview()["advice"]["result_hash"] == result["result_hash"]
        body = decode(fake.contacts[-1][1])
        assert "tools" not in body and "instructions" not in body and "service_tier" not in body
        assert body["tool_choice"] == "none" and body["reasoning"] == {"context": "all_turns"}
        assert [item["role"] for item in body["input"]] == ["developer", "user"]
        assert all(item["type"] == "message" for item in body["input"])
        with c.store.tx(True) as db:
            if case == "moderation":
                assert "private-moderation" not in encode(gpu_consult.get(db, c.key))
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


def test_t19_release_pair_still_needs_a_separate_pc_decision(lab, monkeypatch):
    # Exercise the shipped table. Only the permit, CLI and upstream are doubles.
    model = "gpt-6.2-sol"
    c = Comparison(lab, monkeypatch, verified_pair=False, model=model)
    fake = Fake(c, monkeypatch, "tier_auto")
    c.open()
    assert gpu_exchange.VERIFIED_TARGETS == {("0.180.0-alpha.5.1", model)}
    assert decode(c.pre["wire"])["model"] == model
    lab.phone.post(c.path + "/tasks", code=403, **c.task)
    for key in ("agree_account_check", "agree_model", "agree_existing_plan"):
        c.submit(403, **{key: False})
    assert fake.run(c)["state"] == "ready"
    assert not fake.contacts
    c.check()

    c.submit()
    result = fake.run(c)
    assert result["state"] == "verified" and result["result"]["candidate"] == "B"
    c.submit(409)
    assert c.preview()["advice"]["result_hash"] == result["result_hash"]
    assert fake.contacts == [("GET", None), ("POST", c.pre["wire"].encode())]
    c.check(1)


def test_t19_stop_while_waiting_for_thread_never_begins_turn(lab, monkeypatch):
    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch, "delayed_start")
    c.submit()
    read = gpu_exchange.Stdio.event

    def stop_before_delivery(peer, seconds=0):
        frame = read(peer, seconds)
        if frame and frame.get("method") == "thread/started":
            assert [method for method, _ in fake.contacts] == ["GET"]
            fake.stop.set()
        return frame

    def unexpected_begin(*args):
        pytest.fail("A stopped comparison must not submit even the local turn")

    monkeypatch.setattr(gpu_exchange.Stdio, "event", stop_before_delivery)
    monkeypatch.setattr(gpu_exchange.Stdio, "begin", unexpected_begin)
    row = fake.run(c)
    assert fake.stop.is_set() and row["state"] == "stale" and "result" not in row
    assert [method for method, _ in fake.contacts] == ["GET"]
    c.check(1)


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


@pytest.mark.parametrize(
    ("stage", "status"),
    [
        *(("model", code) for code in (400, 401, 403, 404, 422, 426, 429)),
        *(("account", code) for code in (401, 403, 429)),
    ],
)
def test_t19_http_refusal_survives_local_broken_pipe(lab, monkeypatch, stage, status):
    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch, f"{stage}_{status}")
    handler = model_relay.handler
    lost = []

    def broken(*args):
        class Disconnected(handler(*args)):
            def send_error(self, code, *args, **kwargs):
                lost.append(code)
                raise BrokenPipeError

        return Disconnected

    monkeypatch.setattr(model_relay, "handler", broken)
    c.submit()
    result = fake.run(c)
    assert lost and len(fake.contacts) == (2 if stage == "model" else 1)
    assert result.get("refusal") == {"stage": stage, "status": status}
    assert result["state"] == ("limited" if status == 429 else "unknown")
    c.check(1)


def test_t19_http_refusal_must_match_final_contact_and_receipt(lab, monkeypatch):
    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch, "model_refused")
    c.submit()
    assert fake.run(c)["refusal"] == {"stage": "model", "status": 400}
    with c.store.tx(True) as db:
        for change in (
            "UPDATE changes SET occurred_at=0",
            "UPDATE changes SET version=1",
            "UPDATE changes SET kind='gpu_http_account_403.changed'",
            "UPDATE changes SET kind='gpu_http_model_429.changed'",
            "UPDATE changes SET kind='gpu_http_model_999.changed'",
            (
                "INSERT INTO changes(kind,project_id,entity_id,version,occurred_at) "
                "SELECT kind,project_id,entity_id,version,occurred_at FROM changes"
            ),
        ):
            db.execute("SAVEPOINT before_damage")
            db.execute(change + " WHERE kind GLOB 'gpu_http_*'")
            with pytest.raises(Problem):
                gpu_consult.check_records(db)
            db.execute("ROLLBACK TO before_damage")
            db.execute("RELEASE before_damage")
    c.check(1)


@pytest.mark.parametrize("stage", ["review", "pending", "verified", "lost", "refused"])
def test_t19_t21_gpu_comparison_cannot_send_from_a_backup(lab, monkeypatch, stage):
    from airm import archive

    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch, {"lost": "loss_after", "refused": "model_refused"}.get(stage, "ok"))
    if stage != "review":
        c.submit()
    if stage in ("verified", "lost", "refused"):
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
                "refused": "unknown",
            }[stage]
        )
        if stage == "refused":
            assert gpu_metrics.contacts(db, record) == (2, {"stage": "model", "status": 400})
        assert c.permit.status(db)["requests_left"] == (2 if stage == "review" else 0)
    assert not (dest / "secrets" / "codex.json").exists()
    assert len(fake.contacts) == (2 if stage in ("verified", "lost", "refused") else 0)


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
