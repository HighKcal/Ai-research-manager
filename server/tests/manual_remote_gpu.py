"""On a combined copy only, compare the PC and mobile decisions without starting a worker."""

from importlib import import_module

import pytest

from airm import worker
from airm.common import uid
from airm.db import one
from tests.remote_support import Phone


@pytest.mark.parametrize("purpose", ["train", "probe"])
def test_transformer_pc_only_before_prompt(lab, remote, monkeypatch, purpose):
    p, c, _ = import_module("tests.test_gpu_transformer").example(lab, monkeypatch)
    pid = p["project_id"]
    c["parameters"]["phase"] = purpose
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, pid, experiments=True)
    monkeypatch.setattr(worker, "worker_status", lambda *_: ("present", None))
    body = {
        "project_id": pid,
        "op_id": uid(),
        "version": p["version"],
        "scope_hash": p["scope_hash"],
        "title": "manual",
        "conditions": [c],
    }
    expected = "gpu_probe_reserved" if purpose == "probe" else "gpu_transformer"
    pc = lab.pc.post(
        f"/projects/{pid}/batches",
        p["version"],
        code=422,
        scope_hash=p["scope_hash"],
        title="manual",
        conditions=[c],
    )
    assert pc["code"] == expected
    with lab.store.tx() as db:
        before = one(db, "SELECT count(*) n FROM remote_challenges")["n"]
    response = phone.call("confirm.options", {"action": "batch.create", "input": body}, 422)
    assert response["code"] == expected
    with lab.store.tx() as db:
        assert one(db, "SELECT count(*) n FROM remote_challenges")["n"] == before
        assert not db.execute("SELECT 1 FROM remote_challenges WHERE purpose='confirm'").fetchone()
        for table in ("runs", "gpu_plans", "gpu_choices", "gpu_attempts", "remote_confirmations"):
            assert not db.execute("SELECT 1 FROM " + table).fetchone(), table


@pytest.mark.parametrize("granted", [False, True])
@pytest.mark.parametrize("outcome", ["ok", "model_refused", "loss_after"])
def test_pc_advice_is_private_throughout_exchange(lab, remote, monkeypatch, granted, outcome):
    from airm.common import encode

    comparison = import_module("tests.test_gpu_exchange").Comparison(lab, monkeypatch).open()
    peer = import_module("tests.test_gpu_peer").Fake(comparison, monkeypatch, outcome)
    project = {"project_id": comparison.pid}
    phone = Phone(lab, remote, monkeypatch).connect(
        monkeypatch, comparison.pid, experiments=granted, codex=granted
    )
    with lab.store.tx() as db:
        runs = [r["run_id"] for r in db.execute("SELECT run_id FROM gpu_attempts")]
    assert len(runs) == 3

    def check(stage):
        pc = comparison.read()
        assert pc["state"] == stage
        inbox = phone.call("inbox.read")
        snapshot = phone.call("project.snapshot", project)
        assert snapshot["project"]["project_id"] == comparison.pid
        assert not inbox["rows"]
        for section in ("tasks", "runs", "conversations"):
            assert not snapshot[section]["rows"]
            assert not phone.call("project.snapshot", {**project, "section": section})[section][
                "rows"
            ]
        visible = encode([inbox, snapshot])
        assert all(k not in visible for k in [comparison.key, comparison.rig.key, *runs])
        for run in runs:
            phone.call("run.read", {**project, "run_id": run}, 404)
        phone.call("operation.read", {"op_id": comparison.c["op_id"]}, 404)
        if pc["task_id"]:
            phone.call("task.read", {**project, "task_id": pc["task_id"]}, 404)
        latest = comparison.read()
        assert pc.pop("server_time") <= latest.pop("server_time")
        assert pc == latest

    check("ready")
    receipt = comparison.submit()
    check("requested")
    assert not peer.contacts
    outcome_state = "verified" if outcome == "ok" else "unknown"
    assert peer.run(comparison)["state"] == outcome_state
    check(outcome_state)
    phone.call("operation.read", {"op_id": receipt["op_id"]}, 404)
    assert len(peer.contacts) == 2
    comparison.check(1)


@pytest.mark.parametrize("action", ["remote", "all", "approver", "disable", "grants"])
def test_only_revoking_the_approver_blocks_a_reserved_plan(lab, remote, monkeypatch, action):
    from airm import gpu_plans, jobs, scheduler

    rig = import_module("tests.test_gpu_queue").Rig(lab, monkeypatch)
    project = rig.p["project_id"]
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, project, experiments=True)
    approver = lab.phone.auth["device_id"]
    assert phone.call("session.me")["device_id"] == phone.device != approver
    rig.block_at = "reserved"
    for _ in range(3):
        rig.s.tick()
    row = rig.current()
    assert not rig.starts and not row["consumed_at"] and not row["blocked_at"]
    version = phone.status()["version"]
    if action in ("approver", "remote"):
        device = approver if action == "approver" else phone.device
        lab.pc.post(f"/devices/{device}/revoke", 1)
    elif action == "all":
        lab.pc.post("/devices/revoke-mobile", version)
    elif action == "disable":
        lab.pc.post("/remote/disable", version)
    else:
        lab.pc.post(
            f"/remote/devices/{phone.device}/grants", version, projects=phone.grants(project)
        )

    removed = action in ("remote", "disable", "all")
    stopped = action in ("approver", "all")
    if action == "approver":
        assert phone.call("session.me")["device_id"] == phone.device
    else:
        phone.call("session.me", code=403)
    with lab.store.tx() as db:
        for table in ("remote_installations", "remote_grants"):
            entry = db.execute(
                f"SELECT 1 FROM {table} WHERE device_id=?", (phone.device,)
            ).fetchone()
            assert (entry is None) == removed
        device = one(db, "SELECT revoked_at FROM devices WHERE device_id=?", approver)
        assert (device["revoked_at"] is not None) == stopped
    assert rig.current()["run_id"] == row["run_id"]
    assert bool(rig.current()["blocked_at"]) == stopped
    rig.block_at = None
    rig.supervise(row)
    if stopped:
        for _ in range(4):
            scheduler.Scheduler(lab.store).tick()
        assert not rig.starts and rig.view()["state"] == "stopped"
    else:
        assert rig.run()["state"] == "completed"
        assert len(set(rig.starts)) == len(rig.starts) == 4
    assert not rig.services
    with lab.store.tx() as db:
        assert not jobs.slot(db)["run_id"]
        gpu_plans.check_records(db)


def test_backup_stops_gpu_and_forgets_remote_only_in_the_copy(lab, remote, monkeypatch):
    from airm import archive, gpu_plans

    rig = import_module("tests.test_gpu_queue").Rig(lab, monkeypatch)
    phone = Phone(lab, remote, monkeypatch).connect(
        monkeypatch, rig.p["project_id"], experiments=True
    )
    dest = lab.path / "backup"
    assert archive.offline(lab.store, dest)["schema"] == 16
    with archive.readonly(dest) as db:
        assert not gpu_plans.setting(db)["enabled"]
        assert gpu_plans.get(db, rig.key)["state"] == "stopped"
        for table in archive.REMOTE_CREDENTIALS:
            assert not db.execute("SELECT 1 FROM " + table).fetchone()
    assert rig.view()["state"] == "pending"
    assert phone.call("session.me")["device_id"] == phone.device
    assert rig.run()["state"] == "completed"
