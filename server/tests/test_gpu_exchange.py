"""T19. Never use a real grant, credential, worker or upstream for these tests."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from airm import codex_account, codex_isolation, gpu_consult, gpu_exchange, live, worker
from airm.common import Problem, digest, encode, now, uid
from airm.secrets import create_secret
from tests.test_cuda_flow import Synthetic


class Comparison:
    def __init__(self, lab, patch, *, verified_pair=True, **overrides):
        self.rig = Synthetic(lab, patch, "select")
        assert self.rig.run()["state"] == "completed"
        self.lab, self.pc, self.store = lab, lab.pc, lab.store
        self.pid, self.rid = self.rig.p["project_id"], self.rig.row["revision_id"]
        self.url = "/gpu-plans/" + self.rig.key + "/advice"
        self.start = "/projects/" + self.pid + "/conversations"
        self.allow = True
        self.present = True
        self.known = True
        configured = {
            "enabled": True,
            "trial": False,
            "user_id": "offline",
            "model": codex_isolation.PROBE_MODEL,
            "workspace": "simulation",
            "workspace_id": codex_isolation.PROBE_ID,
            "project_id": self.pid,
            "revision_id": self.rid,
            "max_tasks": 1,
            "max_requests": 2,
            "expires_at": now() + 600000,
            "transmit": True,
            "existing_plan_only": True,
        } | overrides
        if "cli_version" in live.Permit.model_fields:
            configured["cli_version"] = live.VERSION
        example = live.Permit.model_validate(configured)
        configured["verified_trial"] = "trial-" + example.principal + "-" + "1" * 64
        if example.trial:
            configured["verified_trial"] = None
        self.permit = live.Permit.model_validate(configured)
        if verified_pair:
            pair = self.permit.cli_version, self.permit.model
            patch.setattr(gpu_exchange, "VERIFIED_TARGETS", frozenset({pair}))
        self.fixture = live.Active(self.store, self.permit)
        create_secret(self.store.root / "secrets" / "codex.json", encode(configured).encode())
        patch.setattr(
            live, "verified", lambda db, trial: self.allow and trial == configured["verified_trial"]
        )
        patch.setattr(
            worker,
            "worker_status",
            lambda s: ("present", self.permit.key) if self.present else ("stopped", None),
        )
        patch.setattr(
            codex_account,
            "inspect",
            lambda s, **kw: codex_account.Account(
                "offline", self.permit.workspace_id, "plus" if self.known else "unknown"
            ),
        )
        patch.setattr(codex_isolation, "command", lambda *a: pytest.fail("no real CLI"))
        patch.setattr(
            gpu_consult, "request_summary", lambda *_: pytest.fail("no simulated response")
        )

    def preview(self):
        return self.pc.get(self.url)

    def open(self):
        self.pre = self.preview()
        assert self.pre["reason"] is None, self.pre
        self.body = {
            "mode": "gpu_metrics",
            "gpu_plan_id": self.rig.key,
            "scope_hash": self.pre["scope_hash"],
            "input_hash": self.pre["input_hash"],
        }
        self.version = self.pre["project_version"]
        self.c = self.pc.post(self.start, self.version, code=201, **self.body)
        self.key = self.c["conversation_id"]
        self.path = "/conversations/" + self.key
        self.task = {
            "mode": "gpu_metrics",
            "project_id": self.pid,
            "epoch": self.c["epoch"],
            "input_hash": self.c["input_hash"],
            "consent_hash": self.c["consent_hash"],
            "agree_account_check": True,
            "agree_model": True,
            "agree_existing_plan": True,
        }
        return self

    def submit(self, code: int | None = 202, **kw):
        return self.pc.post(self.path + "/tasks", self.c["version"], code=code, **(self.task | kw))

    def read(self):
        return self.pc.get(self.path + "?mode=gpu_metrics&project_id=" + self.pid)

    def check(self, tasks=0):
        with self.store.tx() as db:
            gpu_consult.check_records(db)
            status = self.permit.status(db)
            assert status["remaining"] == self.permit.max_tasks - tasks
            assert status["requests_left"] == self.permit.max_requests - 2 * tasks
            assert (
                db.execute(
                    "SELECT count(*) n FROM gpu_advice WHERE task_id IS NOT NULL"
                ).fetchone()["n"]
                == tasks
            )
            assert (
                len(list(db.execute("SELECT 1 FROM runs"))) == 3 and len(set(self.rig.starts)) == 3
            )
            assert db.execute("SELECT run_id FROM slot").fetchone()["run_id"] is None
            for name in (
                "tasks",
                "conversations",
                "model_requests",
                "account_checks",
                "requests",
                "intents",
            ):
                assert not db.execute(f"SELECT 1 FROM {name}").fetchone()


def test_t19_preview_does_not_require_enabled_account(lab, monkeypatch):
    rig = Synthetic(lab, monkeypatch, "select")
    rig.run()
    url = "/gpu-plans/" + rig.key + "/advice"
    data = lab.pc.get(url)
    assert (
        data["reason"] == "codex_disabled" and len(data["candidates"]) == 2 and "wire" not in data
    )
    lab.phone.get(url, 403)
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_advice").fetchone()


def test_t19_ordinary_permit_does_not_enable_unverified_metrics(lab, monkeypatch):
    c = Comparison(lab, monkeypatch, verified_pair=False)
    monkeypatch.setattr(codex_account, "inspect", lambda *_: pytest.fail("no account check"))
    preview = c.preview()
    assert len(preview["candidates"]) == 2 and preview["reason"] == "gpu_metrics_unverified"
    assert {"wire", "summary", "input_hash"}.isdisjoint(preview)
    lab.phone.get(c.url, 403)
    reply = c.pc.post(
        c.start,
        preview["project_version"],
        mode="gpu_metrics",
        gpu_plan_id=c.rig.key,
        scope_hash=preview["scope_hash"],
        input_hash="0" * 64,
        code=403,
    )
    assert reply["code"] == "gpu_metrics_unverified"
    c.check()
    with c.store.tx() as db:
        c.permit.check(db)
        assert not db.execute("SELECT 1 FROM gpu_advice").fetchone()


@pytest.mark.parametrize("pending", [False, True])
def test_t19_check_verified_metrics_pair_again_before_contact(lab, monkeypatch, pending):
    from threading import Event

    c = Comparison(lab, monkeypatch).open()
    pair = c.permit.cli_version, c.permit.model
    if pending:
        c.submit()
    monkeypatch.setattr(
        gpu_exchange,
        "VERIFIED_TARGETS",
        frozenset({("different", pair[1]), (pair[0], "different")}),
    )
    monkeypatch.setattr(gpu_exchange, "exchange", lambda *_: pytest.fail("no external exchange"))
    if pending:
        gpu_exchange.once(c.fixture, Event())
        assert c.read()["state"] == "stale"
    else:
        assert c.submit(403)["code"] == "gpu_metrics_unverified"
        assert c.read()["state"] == "ready"
    assert c.read()["contacts"] == 0
    c.check(int(pending))


def test_t19_pc_only_no_switch_from_simulation_and_one_explicit_task(lab, monkeypatch):
    c = Comparison(lab, monkeypatch).open()
    assert c.preview()["advice"]["conversation_id"] == c.key
    initial = c.read()
    assert (
        initial["contacts"] == 0
        and initial["wire"] == c.pre["wire"]
        and initial["state"] == "ready"
    )
    assert c.pc.post(c.start, c.version, **c.body)["conversation_id"] == c.key
    lab.phone.post(c.start, c.version, code=403, **c.body)
    lab.phone.get(c.path + "?mode=gpu_metrics&project_id=" + c.pid, 403)
    lab.phone.post(c.path + "/tasks", code=403, **c.task)
    c.pc.get(c.path + "?mode=gpu_simulation&project_id=" + c.pid, 404)
    c.pc.post(
        c.path + "/tasks",
        mode="gpu_simulation",
        code=404,
        **{k: c.task[k] for k in ("epoch", "project_id", "input_hash", "consent_hash")},
    )
    for k in ("agree_account_check", "agree_model", "agree_existing_plan"):
        c.submit(403, **{k: False})
    for k in ("epoch", "input_hash", "consent_hash"):
        c.submit(409, **{k: "0" * len(c.task[k])})
    c.submit(422, tools=["execution"])
    # The V1 task route also accepts selected project files and free text.
    # A comparison may only send the previewed metrics, even for a valid file.
    selected = {"adapter.py": digest((lab.path / "masked" / "adapter.py").read_bytes())}
    for extra in ({"source_files": selected}, {"source_files": selected, "text": "review"}):
        rejected = uid()
        reply = c.submit(422, op_id=rejected, **extra)
        assert selected["adapter.py"] not in encode(reply)
        with c.store.tx() as db:
            assert not db.execute("SELECT 1 FROM operations WHERE op_id=?", (rejected,)).fetchone()
    assert c.read()["state"] == "ready" and c.read()["contacts"] == 0
    c.check()
    op = uid()
    first = c.submit(op_id=op)
    replay = c.submit(200, op_id=op)
    assert (
        replay["state"] == first["state"] == "requested" and first["task_id"] == replay["task_id"]
    )
    c.submit(409)
    assert c.preview()["reason"] == "gpu_advice_spent"
    c.check(1)
    with c.store.tx() as db:
        row = gpu_consult.get(db, c.key)
        ticket = gpu_consult.bound(row)
        assert not gpu_consult.pending(row, ticket)
        with pytest.raises(Problem):
            gpu_consult.evidence(db, row, {}, row["profile_id"])
    gpu_consult.deliver(c.store, ticket)
    gpu_consult.settle(c.store, ticket, b"{}")
    assert c.read()["state"] == "requested" and c.read()["contacts"] == 0
    c.check(1)


def test_t19_concurrent_receipt_consumes_only_one_pair_of_requests(lab, monkeypatch):
    c = Comparison(lab, monkeypatch).open()
    op = uid()
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda _: c.submit(None, op_id=op), range(2)))
    assert len({r["task_id"] for r in rows}) == 1
    c.check(1)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("allow", "codex_unverified"),
        ("present", "codex_worker_required"),
        ("known", "gpu_metrics_target"),
    ],
)
def test_t19_recheck_after_open(lab, monkeypatch, name, reason):
    c = Comparison(lab, monkeypatch).open()
    setattr(c, name, False)
    assert c.submit(403)["code"] == reason
    assert c.preview()["reason"] == reason
    c.check()


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"trial": True}, "gpu_metrics_target"),
        ({"max_requests": 1}, "codex_limit"),
        ({"revision_id": "a" * 32}, "gpu_metrics_target"),
    ],
)
def test_t19_real_permit_restrictions(lab, monkeypatch, overrides, reason):
    c = Comparison(lab, monkeypatch, **overrides)
    assert c.preview()["reason"] == reason
    c.check()


def test_t19_rolled_back_advice_never_returns_the_expense_or_allows_another_permit(
    lab, monkeypatch
):
    from airm import gpu_metrics

    c = Comparison(lab, monkeypatch).open()
    c.submit()
    with c.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_advice SET state='ready',version=1,task_op=NULL,task_id=NULL,turn_id=NULL,"
            "item_id=NULL,requested_at=NULL,attempted_at=NULL,ended_at=NULL,result_json=NULL,result_hash=NULL"
        )
        state = c.permit.status(db)
        assert (state["remaining"], state["requests_left"]) == (0, 0)
        with pytest.raises(Problem):
            gpu_metrics.prior(db, c.pid, c.rig.key)


def test_t19_permit_deadline_caps_monotonic_consent(lab, monkeypatch):
    c = Comparison(lab, monkeypatch, expires_at=now() + 15000).open()
    with c.store.tx() as db:
        row = gpu_consult.get(db, c.key)
    with monkeypatch.context() as patch:
        patch.setattr(gpu_consult.time, "monotonic_ns", lambda: row["created_ns"] + 16 * 10**9)
        assert not gpu_consult.valid_time(row, row["created_at"] + 5000)
