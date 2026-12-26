"""Run only in the combined source copy. All devices, starts and GPU observations are fakes."""

from importlib import import_module

import pytest
from playwright.sync_api import expect
from test_queue import sign
from test_reconnect import button, submitted, traffic


@pytest.mark.parametrize("stage", ["draft", "pending", "queued"])
def test_plan_stop_from_blocked_project(lab, services, browser, monkeypatch, stage):
    if stage == "draft":
        plans = import_module("tests.test_gpu_plans")
        p, condition, profile = plans.example(lab, monkeypatch)
        plans.enable(lab)
        draft = plans.draft(lab, p, condition, profile)
        pid, key = p["project_id"], draft["gpu_plan_id"]
    else:
        rig = import_module("tests.test_gpu_queue").Rig(lab, monkeypatch)
        pid, key = rig.p["project_id"], rig.key
        if stage == "queued":
            for _ in range(3):
                rig.s.gpu.advance()
            assert rig.view()["attempts"][0]["state"] == "queued"
    original = (lab.path / "masked").rename(lab.path / "moved")
    baseline = (original / "adapter.py").read_bytes()
    snapshot = lab.pc.get("/snapshot?view=admin")
    (blocked,) = snapshot["recovery"]
    assert blocked["project_id"] == pid
    assert len(snapshot["queue"]) == int(stage == "queued")
    assert (
        lab.pc.post(f"/projects/{pid}/archive", blocked["version"], code=409)["code"]
        == "active_work"
    )
    lab.phone.get("/snapshot?view=admin", 403)
    (plan,) = blocked["plans"]
    assert plan["gpu_plan_id"] == key and "grant" not in plan
    assert bool(plan["run_id"]) == (stage == "queued")
    path = f"/gpu-plans/{key}/stop"
    lab.pc.post(path, plan["version"], consent_hash="0" * 64, code=409)
    with browser.new_context(viewport={"width": 1280, "height": 780}) as context:
        page = context.new_page()
        sign(page, services.origin, lab.admin_secret)
        calls = traffic(page)
        page.locator("#project-" + pid).click()
        panel = page.locator("#recovery-" + pid)
        expect(button(panel, "보관")).to_be_disabled()
        expect(button(panel, "미예약 실행 취소")).to_have_count(0)
        expect(button(panel, "GPU 계획 수락")).to_have_count(0)
        stop = button(panel, "GPU 계획 중지")
        page.once("dialog", lambda dialog: dialog.dismiss())
        stop.click()
        assert not submitted(calls)
        page.once("dialog", lambda dialog: dialog.accept())
        stop.click()
        expect(button(panel, "보관")).to_be_enabled()
        assert submitted(calls) == [path]
        final = lab.pc.get("/gpu-plans/" + key)
        assert final["state"] == "stopped"
        assert [x["state"] for x in final["attempts"]] == (
            ["cancelled"] if stage == "queued" else []
        )
        assert (original / "adapter.py").read_bytes() == baseline
        page.once("dialog", lambda dialog: dialog.accept())
        button(panel, "보관").click()
        expect(page.locator("#project-" + pid)).to_contain_text("보관")
        assert submitted(calls) == [path, f"/projects/{pid}/archive"]
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs WHERE token IS NOT NULL").fetchone()
