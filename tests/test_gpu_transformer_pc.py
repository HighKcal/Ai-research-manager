"""PC rehearsal for the second adapter. Previews use a fake board, no worker."""

import pytest
from fastapi.testclient import TestClient
from manual_cuda_plan import TRANSFORMER, button, pc_session, proposal
from playwright.sync_api import expect
from test_gpu_plans import visible_center
from test_gpu_recommend import intercept_gpu

from airm.api import Boundary, build
from tests.test_gpu_plans import enable
from tests.test_gpu_transformer import UUID, example


@pytest.mark.parametrize("case,cap", tuple(zip(TRANSFORMER, (1, 3, 3), strict=True)))
def test_t09_t22_t23_fixed_or_automatic_then_stop(lab, services, browser, monkeypatch, case, cap):
    p, row, profile = example(lab, monkeypatch)
    pid = p["project_id"]
    enable(lab)
    page = pc_session(browser, lab, services)
    calls = []
    with TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api:
        intercept_gpu(page, services.origin, api, pid, calls)
        key, card = proposal(page, lab, (pid, row["revision_id"], profile), case, None, cap, UUID)
        assert len([path for path in calls if path.endswith("/accept")]) == 1
        if not card.locator("xpath=self::*[@open]").count():
            card.locator(":scope > summary").click()
        for width in (1280, 390, 375, 320):
            page.set_viewport_size({"width": width, "height": 840})
            expect(card).to_contain_text("배정 준비")
            expect(card.get_by_text("7,680토큰", exact=False).first).to_be_visible()
            expect(button(card, "추가 실행 중지")).to_be_visible()
            visible_center(button(card, "추가 실행 중지"))
            expect(button(card, "GPU 계획 수락")).to_have_count(0)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=lab.path / (case + ".accepted-320.png"))
        button(card, "추가 실행 중지").click()
        expect(card.locator(":scope > summary")).to_contain_text("추가 실행 중지")
        page.reload()
        expect(page.locator(".gpu-plan > summary").filter(has_text=case)).to_contain_text(
            "추가 실행 중지"
        )
        assert len([path for path in calls if path.endswith("/accept")]) == 1
        with lab.store.tx() as db:
            stored = db.execute("select * from gpu_plans where gpu_plan_id=?", (key,)).fetchone()
            assert stored["state"] == "stopped"
            assert not db.execute("select 1 from runs").fetchone()
        page.close()
