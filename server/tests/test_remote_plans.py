"""Queue only. Actual CPU execution is exercised by the two-profile browser tests."""

import copy

import pytest

from airm import experiments, jobs, worker
from airm.common import Problem, encode, fingerprint, now, uid
from airm.db import one
from tests.remote_support import Phone, batch, experiment
from tests.test_research import register, submit


@pytest.fixture
def room(lab, remote, monkeypatch):
    p, rev = experiment(lab)
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, p, experiments=True)
    monkeypatch.setattr(worker, "worker_status", lambda *_: ("present", None))
    return p, rev, phone


def test_fixed_conditions_retry_cancel_and_revocation(lab, room):
    p, rev, phone = room
    body = {"project_id": p, **batch(lab, p, rev, 1, 2)}
    body["conditions"][1]["depends_on"] = 1
    phone.call("batch.create", body, 403)
    request = {"action": "batch.create", "input": body}
    info = phone.call("confirm.options", request)["preview"]
    assert info["count"] == 2 and info["plans"][0]["argv"][-2:] == ["--case", "1"]
    assert [item["seed"] for item in info["plans"]] == [17, 17]
    assert all(
        item["device"] == "cpu" and item["limits"]["timeout_s"] is None for item in info["plans"]
    )
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs").fetchone()
    token = phone.call("confirm.finish", {**request, "credential": {}})["confirmation"]
    modified = copy.deepcopy(body)
    modified["conditions"][0]["seed"] = 123
    phone.call("batch.create", modified, 409, confirmation=token)
    result = phone.call("batch.create", body, confirmation=token)
    a, b = result["run_ids"]
    assert phone.call("batch.create", body)["run_ids"] == [a, b]
    assert phone.call("operation.read", {"op_id": body["op_id"]})["runs"][0]["run_id"] == a
    second = phone.call("run.read", {"project_id": p, "run_id": b})
    assert second["dependency_id"] == a == second["baseline_id"] and second["can_cancel"]
    cancel = {"op_id": uid(), "project_id": p, "run_id": b, "version": second["version"]}
    phone.call("run.cancel", {**cancel, "registration_version": 1}, 403)
    assert phone.call("run.cancel", cancel)["state"] == "cancelled"
    assert not phone.call("run.read", {"project_id": p, "run_id": b})["can_retry"]
    with lab.store.tx(True) as db:
        db.execute("UPDATE runs SET state='failed',version=version+1 WHERE run_id=?", (a,))
    run = phone.call("run.read", {"project_id": p, "run_id": a})
    assert run["can_retry"] and not run["can_cancel"]
    retry = {k: run[k] for k in ("project_id", "run_id", "plan_hash", "version", "project_version")}
    retry["op_id"] = uid()
    phone.call("run.retry", retry, 403)
    child = phone.submit("run.retry", retry)["run_ids"][0]
    assert child not in (a, b)
    assert phone.call("run.read", {"project_id": p, "run_id": child})["retry_of"] == a
    lab.pc.post(
        "/remote/devices/" + phone.device + "/grants",
        phone.status()["version"],
        projects=phone.grants(p),
    )
    with lab.store.tx() as db:
        assert one(db, "SELECT state FROM runs WHERE run_id=?", child)["state"] == "cancelled"
        assert one(db, "SELECT COUNT(*) n FROM runs")["n"] == 3


def test_no_hidden_references_or_pc_options(lab, room):
    p, rev, phone = room
    other, other_rev = experiment(lab, "private")
    key = lab.pc.post("/projects/" + other + "/batches", **batch(lab, other, other_rev, 1))[
        "run_ids"
    ][0]
    body = {"project_id": p, **batch(lab, p, rev, 1)}
    for add, code in (
        ({"revision_id": other_rev}, 404),
        ({"baseline": key}, 404),
        ({"depends_on": 1}, 422),
        ({"parameters": {"case": 7}}, 422),
        ({"research": {"timeout_s": 999}}, 403),
        ({"device": "gpu"}, 422),
        ({"command": "custom"}, 422),
        ({"form_version": 2}, 409),
    ):
        altered = {**body, "conditions": [{**body["conditions"][0], **add}]}
        phone.call("confirm.options", {"action": "batch.create", "input": altered}, code)
    for key_name, value in (
        ("gpu_choices", None),
        ("gpu_choices", [{}]),
        ("registration_version", None),
    ):
        phone.call("batch.create", {**body, key_name: value}, 403)
    phone.call("run.cancel", {"project_id": p, "op_id": uid(), "version": 1, "run_id": key}, 404)
    with lab.store.tx(True) as db:
        db.execute("UPDATE control SET paused=1")
    assert not phone.call("project.snapshot", {"project_id": p})["project"]["can_submit"]
    assert (
        phone.call("confirm.options", {"action": "batch.create", "input": body}, 409)["code"]
        == "queue_unavailable"
    )
    phone.call("queue.resume", {}, 403)


def test_saved_plan_must_equal_confirmed_plan(lab, room, monkeypatch):
    p, rev, phone = room
    body = {"project_id": p, **batch(lab, p, rev, 1)}
    original = experiments.submit

    def drift(db, *args):
        receipt = original(db, *args)
        row = one(db, "SELECT plan_json FROM runs")
        altered = {**row["plan"], "seed": 900}
        db.execute(
            "UPDATE runs SET plan_json=?,plan_hash=?", (encode(altered), fingerprint(altered))
        )
        return receipt

    monkeypatch.setattr(experiments, "submit", drift)
    token = phone.ticket("batch.create", body)
    assert phone.call("batch.create", body, 409, confirmation=token)["code"] == "plan_changed"
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs").fetchone()
        assert not db.execute("SELECT 1 FROM operations WHERE op_id=?", (body["op_id"],)).fetchone()
        assert one(db, "SELECT consumed_at FROM remote_confirmations")["consumed_at"] is None


def test_registered_resources_and_literals_no_raw_overrides(lab, remote, monkeypatch):
    p = register(lab, timeout_s=120, memory_limit_mib=512, vram_limit_mib=768)
    body = {"project_id": p, **submit(lab, p)}
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, p, experiments=True)
    monkeypatch.setattr(worker, "worker_status", lambda *_: ("present", None))
    request = {"action": "batch.create", "input": body}
    # A free-text substitution is not an enumerated option.
    phone.call("confirm.options", request, 403)
    body["conditions"][0]["parameters"]["model"] = "my net"
    for overrides in ({"arguments": ["new"]}, {"memory_limit_mib": None}, {"timeout_s": 3600}):
        body["conditions"][0]["research"] = overrides
        phone.call("confirm.options", request, 403)
    body["conditions"][0].pop("research")
    plan = phone.call("confirm.options", request)["preview"]["plans"][0]
    assert plan["limits"] == {
        "timeout_s": 120,
        "memory_limit_mib": 512,
        "vram_limit_mib": 768,
        "sharing": "available",
    }
    assert plan["argv"][-2:] == ["my net", str(2**32)]
    assert str(lab.path) not in encode(plan)
    phone.submit("batch.create", body)
    with lab.store.tx() as db:
        saved = one(db, "SELECT plan_json FROM runs")["plan"]
        assert plan["argv"] == saved["argv"] and saved["research"]["timeout_s"] == 120


def test_gpu_profile_needs_pc_purpose_check_even_after_copy(lab, room, monkeypatch):
    p, rev, phone = room
    body = {"project_id": p, **batch(lab, p, rev, 1)}
    with lab.store.tx(True) as db:
        db.execute(
            "INSERT INTO gpu_profiles(profile_id,project_id,revision_id,scope_hash,profile_hash,spec_json,created_by,created_at) "
            "VALUES(?,?,?,?,?,'{}',?,?)",
            (uid(), p, rev, body["scope_hash"], "b" * 64, lab.pc.auth["device_id"], now()),
        )
    monkeypatch.delattr(jobs, "check_training_purpose", raising=False)
    error = phone.call("confirm.options", {"action": "batch.create", "input": body}, 403)
    assert error["code"] == "pc_form_only"
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM remote_challenges WHERE purpose='confirm'").fetchone()
        assert not db.execute("SELECT 1 FROM runs").fetchone()


@pytest.mark.parametrize("already_confirmed", [False, True])
def test_gpu_only_forms_never_gain_permission_from_an_ordinary_passkey(
    lab, room, monkeypatch, already_confirmed
):
    p, rev, phone = room
    body = {"project_id": p, **batch(lab, p, rev, 1)}
    ticket = phone.ticket("batch.create", body) if already_confirmed else None

    def reserved(db, project, revision, plan, *, adapter=None):
        assert project["project_id"] == p and revision["revision_id"] == rev and adapter is None
        raise Problem(422, "gpu_transformer")

    monkeypatch.setattr(jobs, "check_training_purpose", reserved, raising=False)
    if ticket:
        error = phone.call("batch.create", body, 422, confirmation=ticket)
    else:
        error = phone.call("confirm.options", {"action": "batch.create", "input": body}, 422)
    assert error["code"] == "gpu_transformer"
    with lab.store.tx() as db:
        if not ticket:
            assert not db.execute(
                "SELECT 1 FROM remote_challenges WHERE purpose='confirm'"
            ).fetchone()
        for name in ("runs", "gpu_plans", "gpu_choices", "gpu_attempts"):
            assert not db.execute("SELECT 1 FROM " + name).fetchone()
        assert not db.execute("SELECT 1 FROM operations WHERE op_id=?", (body["op_id"],)).fetchone()
