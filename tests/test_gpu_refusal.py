"""T19/T22. Reopen a spent comparison through the ordinary read-only HTTP path."""

import pytest
from playwright.sync_api import expect
from test_gpu_comparison import OPEN, REVIEW, SEND, button
from test_gpu_plans import visible_center, within_viewport
from test_gpu_recommend import enter

from tests.support import API
from tests.test_gpu_exchange import Comparison
from tests.test_gpu_peer import Fake


@pytest.mark.parametrize(
    ("width", "case", "outcome"),
    [
        (1280, "model_refused", "계정 확인 후 모델 요청 거절 (HTTP 400)"),
        (390, "model_limit", "계정 확인 후 모델 요청 한도 도달 (HTTP 429)"),
        (375, "loss_after", "응답 확인 불가"),
        (320, "account_refused", "계정 확인 요청 거절 (HTTP 403)"),
        (320, "model_refused", "계정 확인 후 모델 요청 거절 (HTTP 400)"),
    ],
)
def test_t19_t22_spent_summary(lab, services, browser, monkeypatch, width, case, outcome):
    c = Comparison(lab, monkeypatch).open()
    fake = Fake(c, monkeypatch, case)
    contacts = 1 if case == "account_refused" else 2
    c.submit()
    fake.run(c)
    requests = []
    errors = []
    with browser.new_context(
        viewport={"width": width, "height": 850},
        has_touch=width < 600,
        is_mobile=width < 600,
        service_workers="block",
    ) as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        enter(page, services, lab.admin_secret, c.pid)
        page.on("request", lambda r: requests.append((r.method, r.url)))
        plan = page.locator(".gpu-plan")
        panel = page.get_by_label("Codex 시험 비교")
        for reload in (False, True):
            if reload:
                page.reload()
            plan.locator("> summary").click()
            button(plan, OPEN).click()
            expect(panel).to_contain_text(outcome)
            expect(panel).to_contain_text("다시 보내지 않습니다")
            expect(panel).to_contain_text(f"{contacts}/2회")
            expect(panel).not_to_contain_text("제안 B")
            expect(button(panel, REVIEW)).to_have_count(0)
            expect(button(panel, SEND)).to_have_count(0)
            if case == "loss_after":
                expect(panel).not_to_contain_text("HTTP")
            else:
                expect(panel).not_to_contain_text("응답 확인 불가")
                expect(panel).to_contain_text(
                    "모델 요청은 보내지 않았습니다."
                    if case == "account_refused"
                    else "조언을 받지 못해 로컬 결과를 유지합니다."
                )
            refresh = button(panel, "기록만 다시 조회")
            visible_center(refresh)
            with page.expect_response(lambda r: r.url == services.origin + API + c.url) as reply:
                refresh.click()
            assert reply.value.status == 200
            expect(panel).to_contain_text(outcome)
            visible_center(button(panel, "비교 닫기"))
            within_viewport(page)
        panel.screenshot(path=lab.path / f"advice-{width}.png")
        assert requests.count(("GET", services.origin + API + c.url)) >= 4
        assert not [url for method, url in requests if method == "POST" and "conversations" in url]
        assert not errors
    with browser.new_context(viewport={"width": width, "height": 850}) as ctx:
        page = ctx.new_page()
        enter(page, services, lab.mobile_secret, c.pid)
        page.locator(".gpu-plan > summary").click()
        expect(button(page, OPEN)).to_have_count(0)
        expect(page.get_by_text(outcome, exact=False)).to_have_count(0)
        expect(page.get_by_text(c.pre["summary"]["account_tag"], exact=False)).to_have_count(0)
        within_viewport(page)
    assert len(fake.contacts) == contacts
    c.check(1)
