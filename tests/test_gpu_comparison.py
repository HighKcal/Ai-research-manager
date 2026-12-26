"""T19/T22. The extension uses the real ledger and a local model protocol double."""

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect
from test_gpu_plans import visible_center, within_viewport
from test_gpu_recommend import enter, intercept_gpu

from airm import gpu_exchange
from airm.api import Boundary, build
from tests.support import API
from tests.test_gpu_exchange import Comparison
from tests.test_gpu_peer import Fake

OPEN = "Codex 비교 요약 확인 · 전송 없음"
REVIEW = "동의 화면 열기 · 전송 없음"
SEND = "동의하고 한 번 요청"


def button(page, text):
    return page.get_by_role("button", name=text, exact=True)


@pytest.mark.parametrize("width", [1280, 390, 375, 320])
def test_t19_t22_pc_consent_rejection_and_lost_response(lab, services, browser, monkeypatch, width):
    c = Comparison(lab, monkeypatch)
    fake = Fake(c, monkeypatch)
    posts = []
    errors = []
    c.pre = c.preview()
    origin = services.origin
    with (
        TestClient(build(Boundary(lab.store, origin)), base_url=origin) as api,
        browser.new_context(
            viewport={"width": width, "height": 850},
            has_touch=width < 600,
            is_mobile=width < 600,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        intercept_gpu(page, origin, api, c.pid, posts, consult=True, lose_task=width == 375)

        def preview(route):
            r = route.request
            assert r.method == "GET"
            reply = api.get(
                API + c.url,
                headers={k: v for k, v in r.all_headers().items() if k in ("origin", "cookie")},
            )
            route.fulfill(json=reply.json(), status=reply.status_code)

        page.route(origin + API + c.url, preview)
        enter(page, services, lab.admin_secret, c.pid)
        plan = page.locator(".gpu-plan")
        plan.locator("> summary").click()
        panel = page.get_by_label("Codex 시험 비교")
        button(plan, OPEN).click()
        expect(panel).to_contain_text("합성 시험 두 건")
        expect(panel).to_contain_text(c.pre["summary"]["account_tag"])
        panel.get_by_text("모델에 보낼 본문과 전송 대상").click()
        assert panel.locator("pre").inner_text() == c.pre["wire"]
        within_viewport(page)
        assert posts == [] and not fake.contacts
        button(panel, REVIEW).click()
        send = button(panel, SEND)
        expect(send).to_be_disabled()
        visible_center(send)
        within_viewport(page)
        cancel = button(panel, "보내지 않고 닫기")
        visible_center(cancel)
        cancel.click()
        assert len(posts) == 1
        c.check()
        assert not fake.contacts
        button(plan, OPEN).click()
        expect(send).to_be_disabled()
        checks = panel.get_by_role("checkbox")
        expect(checks).to_have_count(3)
        for i in range(3):
            expect(send).to_be_disabled()
            checks.nth(i).check()
        expect(send).to_be_enabled()
        panel.screenshot(path=lab.path / f"consent-{width}.png")
        visible_center(send)
        send.click()
        expect(panel).to_contain_text("조언 확인 중")
        assert len(posts) == 2 and not fake.contacts
        with c.store.tx() as db:
            c.key = db.execute(
                "SELECT conversation_id FROM gpu_advice WHERE state='requested'"
            ).fetchone()["conversation_id"]
        gpu_exchange.once(c.fixture, fake.stop)
        button(panel, "기록만 다시 조회").click()
        expect(panel).to_contain_text("수치 근거 검증 완료")
        expect(panel).to_contain_text("제안 B")
        expect(panel).to_contain_text("근거 A · B")
        expect(send).to_have_count(0)
        expect(panel).to_contain_text("2/2회")
        assert len(fake.contacts) == 2
        within_viewport(page)
        panel.screenshot(path=lab.path / f"advice-{width}.png")
        page.reload()
        plan.locator("> summary").click()
        button(plan, OPEN).click()
        expect(panel).to_contain_text("수치 근거 검증 완료")
        assert len(posts) == 2 and len(fake.contacts) == 2 and not errors
        c.check(1)
    with browser.new_context(
        viewport={"width": width, "height": 850}, service_workers="block"
    ) as ctx:
        page = ctx.new_page()
        enter(page, services, lab.mobile_secret, c.pid)
        page.locator(".gpu-plan > summary").click()
        expect(button(page, OPEN)).to_have_count(0)
        expect(page.get_by_text(c.pre["summary"]["account_tag"], exact=False)).to_have_count(0)
        within_viewport(page)
