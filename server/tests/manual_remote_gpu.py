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
