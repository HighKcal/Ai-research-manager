"""A delegation applies once, to a bounded recipe and the accepting device only."""

import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from airm import devices, research, units
from airm.catalog import Specification, register_root
from airm.common import PLATFORM, decode, uid
from tests.support import API
from tests.test_gpu_planner import preview, project_case, register_profile
from tests.test_training import IDLE, UUID

AUTO = {
    "mode": "auto",
    "pairs": [[1, 16], [2, 8], [4, 4]],
    "allow": ["micro_accum_pair"],
    "max_probes": 3,
    "allow_unmeasured_probe": True,
    "probe_total_s": 300,
    "probe_timeout_s": 120,
}
ROOT = PLATFORM / "configs/gpu"


def example(lab, monkeypatch, *, changed=False, props=None, simulation=False):
    root = lab.path / "masked"
    root.mkdir()
    shutil.copyfile(ROOT / "adapter.py", root / "adapter.py")
    if changed:
        with (root / "adapter.py").open("a") as f:
            f.write("# edited\n")
    config = decode((ROOT / "project.example.json").read_bytes())
    config.update(root=str(root), gpu_uuid=UUID, simulation=simulation)
    config["research"]["venv"] = None
    original = research.environment
    monkeypatch.setattr(
        research,
        "environment",
        lambda s: (
            original(s)
            | {
                "versions": {"torch": "2.16.0+cu132", "numpy": "2.4.0"},
            }
        ),
    )
    monkeypatch.setattr(units, "units", set)
    monkeypatch.setattr(units, "start", lambda *a: pytest.fail("no services"))
    monkeypatch.setattr(devices, "probe", lambda *a, **kw: IDLE | {"source": "simulated"})
    key = lab.pc.register(register_root(lab.store, Specification.model_validate(config)))
    rid = lab.pc.revision(key)
    p = lab.pc.view(key)["project"]
    row = {
        "device": "gpu",
        "name": "linear",
        "revision_id": rid,
        "form_version": 1,
        "seed": "42",
        "parameters": {"mb": 4, "ga": 4, "phase": "train"},
    }
    profile = decode((ROOT / "profile.example.json").read_bytes()) | (props or {})
    return p, row, register_profile(lab, p, row, profile)["profile_id"]


def enable(lab, **kw):
    return lab.pc.post("/gpu-control", enabled=True, **kw)


def draft(lab, p, row, profile_id, policy=AUTO, *, code=201, **kw):
    view = preview(lab, p, row, profile_id, policy)
    data = {
        "condition": row,
        "profile_id": profile_id,
        "policy": policy,
        "scope_hash": p["scope_hash"],
        "preview_hash": view["preview_hash"],
    }
    return lab.phone.post(
        f"/projects/{p['project_id']}/gpu-plans", p["version"], code=code, **(data | kw)
    )


def decision(client, d, action="accept", **kw):
    return client.post(
        f"/gpu-plans/{d['gpu_plan_id']}/{action}",
        d["version"],
        consent_hash=d["consent_hash"],
        **kw,
    )


def test_t09_race_and_receipts(lab, monkeypatch):
    p, c, profile = example(lab, monkeypatch)
    assert lab.phone.get("/gpu-control")["enabled"] is False
    lab.phone.post("/gpu-control", enabled=True, code=403)
    draft(lab, p, c, profile, code=403)
    enable(lab)
    draft(lab, p, c, profile, code=409, preview_hash="f" * 64)
    d = draft(lab, p, c, profile)
    path = "/gpu-plans/" + d["gpu_plan_id"]
    assert d["state"] == "draft" and d["max_starts"] == 4
    assert lab.pc.get(path)["policy"]["max_extra_runs"] == 0
    assert d["requested"]["parameters"] == c["parameters"]
    assert (
        lab.phone.get("/operations/" + d["op_id"])["grant"]
        == d["grant"]
        == lab.pc.get(path)["grant"]
    )
    with lab.store.tx() as db:
        assert not db.execute("SELECT * FROM runs").fetchall()
    key = uid()
    with ThreadPoolExecutor(max_workers=2) as pool:

        def accept(client):
            return client.client.post(
                API + path + "/accept",
                json={
                    "version": 1,
                    "op_id": key if client is lab.pc else uid(),
                    "consent_hash": d["consent_hash"],
                },
            )

        replies = list(pool.map(accept, (lab.pc, lab.phone)))
    assert sorted(r.status_code for r in replies) == [202, 409]
    winner = 0 if replies[0].status_code == 202 else 1
    accepted = replies[winner].json()
    key = accepted["op_id"]
    owner, other = (lab.pc, lab.phone)[winner], (lab.phone, lab.pc)[winner]
    assert decision(owner, d, op_id=key, code=200)["state"] == "pending"
    other.get("/operations/" + key, 404)
    owner.post(path + "/accept", op_id=key, code=409, consent_hash="1" * 64)
    decision(other, d, code=409)
    decision(other, accepted, "stop", code=200)
    assert owner.get("/operations/" + key)["state"] == "stopped"
    assert decision(owner, d, op_id=key, code=200)["state"] == "stopped"
    assert lab.phone.get(path)["version"] == 3
    assert [h["state"] for h in lab.pc.get(path)["history"]] == ["draft", "pending", "stopped"]
    plans = lab.phone.get(f"/projects/{p['project_id']}/gpu-plans")["plans"]
    assert [item["gpu_plan_id"] for item in plans] == [d["gpu_plan_id"]]
    assert "op_id" not in str(plans) and "op_id" not in str(lab.phone.get(path))


@pytest.mark.parametrize("action", ["retire", "revoke", "disable", "expired", "restart", "stop"])
def test_t10_before_issue(lab, monkeypatch, action):
    from airm import gpu_plans, scheduler

    p, c, profile = example(lab, monkeypatch)
    enable(lab)
    d = draft(lab, p, c, profile)
    lab.pc.post("/projects/" + p["project_id"] + "/archive", p["version"], code=409)
    accepted = decision(lab.phone, d, code=202)
    if action == "retire":
        lab.pc.post("/gpu-profiles/" + profile + "/retire")
    elif action == "revoke":
        lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
    elif action == "disable":
        lab.pc.post("/gpu-control", 2, enabled=False)
    elif action == "expired":
        monkeypatch.setattr(gpu_plans, "now", lambda: d["expires_at"])
        with lab.store.tx(True) as db:
            gpu_plans.expire(db)
    elif action == "restart":
        with lab.store.tx(True) as db:
            db.execute("UPDATE control SET boot='other'")
        scheduler.boot_check(lab.store)
    else:
        decision(lab.pc, accepted, "stop")
    plan = lab.pc.get("/gpu-plans/" + d["gpu_plan_id"])
    assert plan["state"] == "stopped" and not plan["attempts"]
    lab.pc.post("/projects/" + p["project_id"] + "/archive", p["version"])


def test_t11_l1_fixed_only_not_generic_auto(lab, monkeypatch):
    p, c = project_case(lab, monkeypatch)
    profile = register_profile(lab, p, c)["profile_id"]
    enable(lab)
    draft(lab, p, c, profile, code=422)
    draft(lab, p, c, profile, {"mode": "reproduce"}, code=422)
    c["research"]["min_vram_mib"] = 3000
    d = draft(lab, p, c, profile, {"mode": "reproduce"})
    assert d["max_starts"] == 1 and d["pairs"] == [[4, 4]]
    decision(lab.pc, d, code=202)


def test_t13_changed_adapter_and_nonzero_extra_rejected(lab, monkeypatch):
    p, c, profile = example(lab, monkeypatch, changed=True)
    enable(lab)
    draft(lab, p, c, profile, code=422)
    draft(lab, p, c, profile, AUTO | {"max_extra_runs": 1, "reuse": "from_start"}, code=422)


def test_t21_archive_revokes_only_the_copy_and_verifies_receipt(lab, monkeypatch):
    from airm import archive, gpu_plans
    from airm.common import Problem

    p, c, profile = example(lab, monkeypatch)
    enable(lab)
    d = draft(lab, p, c, profile)
    decision(lab.pc, d, code=202)
    dest = lab.path / "backup"
    assert archive.offline(lab.store, dest)["read_only"]
    with archive.readonly(dest) as db:
        assert not gpu_plans.setting(db)["enabled"]
        assert gpu_plans.get(db, d["gpu_plan_id"])["state"] == "stopped"
    with lab.store.tx(True) as db:
        assert (
            gpu_plans.setting(db)["enabled"]
            and gpu_plans.get(db, d["gpu_plan_id"])["state"] == "pending"
        )
        db.execute("UPDATE gpu_plans SET expires_at=expires_at+1")
    with pytest.raises(Problem, match="archive_gpu_consent"):
        archive.offline(lab.store, lab.path / "broken")


def test_t09_stale_hash_deadline_cursor_and_per_plan_consent(lab, monkeypatch):
    from airm import gpu_plans

    p, c, profile = example(lab, monkeypatch)
    enable(lab)
    a, b = draft(lab, p, c, profile), draft(lab, p, c, profile)
    assert a["consent_hash"] != b["consent_hash"]
    key = a["gpu_plan_id"]
    lab.pc.post("/gpu-plans/" + key + "/accept", consent_hash=b["consent_hash"], code=409)
    path = f"/projects/{p['project_id']}/gpu-plans?limit=1"
    first = lab.phone.get(path)
    second = lab.pc.get(path + "&cursor=" + first["next_cursor"])
    assert {first["plans"][0]["gpu_plan_id"], second["plans"][0]["gpu_plan_id"]} == {
        key,
        b["gpu_plan_id"],
    }
    assert second["next_cursor"] is None
    with lab.store.tx() as db:
        plan = gpu_plans.get(db, key)
        assert gpu_plans.expired(plan, plan["created_at"] - 1)
        assert gpu_plans.expired(plan, mono=plan["created_mono_ns"] + 28800 * 10**9)
    monkeypatch.setattr(gpu_plans, "now", lambda: a["expires_at"])
    decision(lab.pc, a, code=409)


@pytest.mark.parametrize("item", ["adapter", "algorithm"])
def test_t09_changed_contract_between_draft_and_accept(lab, monkeypatch, item):
    from airm import gpu_planner, gpu_reports

    p, c, profile = example(lab, monkeypatch)
    enable(lab)
    d = draft(lab, p, c, profile)
    if item == "adapter":
        monkeypatch.setattr(gpu_reports, "ENTRY_HASH", "0" * 64)
    else:
        monkeypatch.setattr(gpu_planner, "ALGORITHM", "next")
    decision(lab.pc, d, code=409)
    assert lab.pc.get("/gpu-plans/" + d["gpu_plan_id"])["state"] == "draft"


@pytest.mark.parametrize("tamper", ["removed", "actor", "op", "reason"])
def test_t21_mixed_accept_history(lab, monkeypatch, tamper):
    from airm import gpu_plans
    from airm.common import Problem

    p, c, profile = example(lab, monkeypatch)
    enable(lab)
    d = draft(lab, p, c, profile)
    accepted = decision(lab.pc, d, code=202)
    decision(lab.pc, accepted, "stop")
    with lab.store.tx(True) as db:
        if tamper == "removed":
            db.execute(
                "UPDATE gpu_plans SET accepted_by=NULL,accepted_at=NULL,accepted_boot=NULL,accepted_mono_ns=NULL"
            )
        elif tamper == "actor":
            db.execute("UPDATE gpu_plan_history SET actor_kind='worker' WHERE version=2")
        elif tamper == "op":
            db.execute("UPDATE gpu_plan_history SET op_id=? WHERE version=2", (d["op_id"],))
        else:
            db.execute("UPDATE gpu_plan_history SET reason='other' WHERE version=3")
        with pytest.raises(Problem, match="archive_gpu_history"):
            gpu_plans.check_records(db)


@pytest.mark.parametrize(
    "issue", ["invalid_baseline", "gpu_minimum", "gpu_adapter", "gpu_disabled", None]
)
def test_t09_draft_preconditions_displayed_before_submission(lab, monkeypatch, issue):
    p, c, pid = example(lab, monkeypatch, changed=issue == "gpu_adapter")
    if issue != "gpu_disabled":
        enable(lab)
    if issue == "gpu_minimum":
        c["research"] = {"min_vram_mib": 0}
    if issue == "invalid_baseline":
        c["baseline"] = lab.pc.post(
            "/projects/" + p["project_id"] + "/batches",
            p["version"],
            title="waiting",
            scope_hash=p["scope_hash"],
            conditions=[c | {"device": "cpu"}],
        )["run_ids"][0]
        p = lab.pc.view(p["project_id"])["project"]
    v = preview(lab, p, c, pid, {"mode": "reproduce"})
    assert v["draft_blocked"] == issue
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()
