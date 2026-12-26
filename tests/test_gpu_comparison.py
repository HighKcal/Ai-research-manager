"""T19/T22. The extension uses the real ledger and a local model protocol double."""

import pytest
from playwright.sync_api import expect
from test_gpu_plans import visible_center, within_viewport
from test_gpu_recommend import enter

from airm import gpu_exchange, gpu_metrics
from tests.support import API
from tests.test_gpu_exchange import Comparison
from tests.test_gpu_peer import Fake

OPEN = "Codex 비교 요약 확인 · 전송 없음"
REVIEW = "동의 화면 열기 · 전송 없음"
SEND = "동의하고 한 번 요청"


def button(page, text):
    return page.get_by_role("button", name=text, exact=True)


def test_t19_local_metrics_without_verified_transport(lab, simulated_api, browser, monkeypatch):
    c = Comparison(lab, monkeypatch, verified_pair=False)
    fake = Fake(c, monkeypatch)
    with browser.new_context(viewport={"width": 375, "height": 850}) as ctx:
        page = ctx.new_page()
        enter(page, simulated_api, lab.admin_secret, c.pid)
        writes = []
        page.on("request", lambda r: writes.append(r.method) if r.method != "GET" else None)
        plan = page.locator(".gpu-plan")
        plan.locator("> summary").click()
        button(plan, OPEN).click()
        panel = page.get_by_label("Codex 시험 비교")
        expect(panel).to_contain_text("이 Codex 버전과 모델의 비교 전송은 검증 전입니다")
        expect(panel.locator(".gpu-prior")).to_have_count(2)
        expect(panel).to_contain_text("A · 1 × 16")
        expect(panel).to_contain_text("B · 16 × 1")
        expect(button(panel, REVIEW)).to_have_count(0)
        expect(button(panel, SEND)).to_have_count(0)
        expect(panel.locator("pre")).to_have_count(0)
        within_viewport(page)
        assert not writes and not fake.contacts
        c.check()


@pytest.mark.parametrize("sent", [False, True])
def test_t19_previous_comparison_only_shows_the_agreed_body(
    lab, services, browser, monkeypatch, sent
):
    c = Comparison(lab, monkeypatch, verified_pair=False)
    fake = Fake(c, monkeypatch, "loss_after")
    with monkeypatch.context() as legacy:
        pair = c.permit.cli_version, c.permit.model
        legacy.setattr(gpu_exchange, "VERIFIED_TARGETS", frozenset({pair}))
        legacy.setattr(gpu_metrics, "payload", gpu_metrics._legacy_payload)
        c.open().submit()
        if sent:
            assert fake.run(c)["state"] == "unknown"

    original = c.pre["wire"]
    assert '"tools":[]' in original
    assert fake.run(c)["state"] == ("unknown" if sent else "stale")
    expected = 2 if sent else 0
    assert len(fake.contacts) == expected
    with browser.new_context(viewport={"width": 375, "height": 840}) as ctx:
        page = ctx.new_page()
        enter(page, services, lab.admin_secret, c.pid)
        writes = []
        page.on("request", lambda r: writes.append(r.method) if r.method != "GET" else None)
        plan = page.locator(".gpu-plan")
        plan.locator("> summary").click()
        button(plan, OPEN).click()
        panel = page.get_by_label("Codex 시험 비교")
        expect(panel).to_contain_text(f"전송 시도 기록 {expected}/2회")
        expect(panel).to_contain_text("응답 확인 불가" if sent else "요청 조건 변경")
        expect(panel).not_to_contain_text("수치와 익명 근거 A·B를 보냅니다")
        expect(panel).not_to_contain_text("모델에 보낼 본문")
        panel.get_by_text("요청 당시 본문과 전송 대상").click()
        assert panel.locator("pre").inner_text() == original
        with page.expect_response(lambda r: r.url == services.origin + API + c.url) as reply:
            button(panel, "기록만 다시 조회").click()
        assert reply.value.status == 200
        expect(panel.locator("pre")).to_have_text(original)
        expect(button(panel, REVIEW)).to_have_count(0)
        expect(button(panel, SEND)).to_have_count(0)
        expect(panel.get_by_role("checkbox")).to_have_count(0)
        within_viewport(page)
        assert not writes
    assert len(fake.contacts) == expected
    c.check(1)


@pytest.mark.parametrize("width", [1280, 390, 375, 320])
def test_t19_t22_pc_consent_rejection_and_lost_response(
    lab, simulated_api, browser, monkeypatch, width
):
    c = Comparison(lab, monkeypatch)
    review_on_pc(c, Fake(c, monkeypatch), simulated_api, browser, width)


def test_t19_release_pair_on_pc_with_local_upstream(lab, simulated_api, browser, monkeypatch):
    c = Comparison(lab, monkeypatch, verified_pair=False, model="gpt-6.2-sol")
    fake = Fake(c, monkeypatch, "moderation")
    review_on_pc(c, fake, simulated_api, browser, 1440)
    assert fake.lite_headers == [None, "true"]


def review_on_pc(c, fake, simulated_api, browser, width):
    lab = c.lab
    posts = []
    errors = []
    c.pre = c.preview()
    origin = simulated_api.origin
    with browser.new_context(
        viewport={"width": width, "height": 850},
        has_touch=width < 600,
        is_mobile=width < 600,
        service_workers="block",
    ) as ctx:
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        enter(page, simulated_api, lab.admin_secret, c.pid)
        previews = []
        dropped = []

        def observe(request):
            if request.url == origin + API + c.url:
                previews.append(request.method)
            if request.method == "POST" and request.url.startswith(origin + API + "/"):
                posts.append(request.url.removeprefix(origin + API))

        page.on("request", observe)
        if width == 375:

            def lose_receipt(route):
                assert route.request.method == "POST"
                assert route.fetch(max_retries=0).status == 202
                dropped.append(route.request.url)
                route.abort("failed")

            page.route(origin + API + "/conversations/*/tasks", lose_receipt)

        plan = page.locator(".gpu-plan")
        plan.locator("> summary").click()
        panel = page.get_by_label("Codex 시험 비교")
        button(plan, OPEN).click()
        expect(panel).to_contain_text("합성 시험 두 건")
        expect(panel).to_contain_text(c.pre["summary"]["account_tag"])
        panel.get_by_text("모델에 보낼 본문과 전송 대상").click()
        assert panel.locator("pre").inner_text() == c.pre["wire"]
        within_viewport(page)
        assert previews == ["GET"]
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
        assert posts == [c.start, f"/conversations/{c.key}/tasks"]
        assert len(dropped) == int(width == 375)
        gpu_exchange.once(c.fixture, fake.stop)
        button(panel, "기록만 다시 조회").click()
        expect(panel).to_contain_text("수치 근거 검증 완료")
        expect(panel).to_contain_text("제안 B")
        expect(panel).to_contain_text("요청 당시 본문과 전송 대상")
        expect(panel).not_to_contain_text("모델에 보낼 본문")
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
        assert set(previews) == {"GET"}
        c.check(1)
    with browser.new_context(
        viewport={"width": width, "height": 850}, service_workers="block"
    ) as ctx:
        page = ctx.new_page()
        enter(page, simulated_api, lab.mobile_secret, c.pid)
        page.locator(".gpu-plan > summary").click()
        expect(button(page, OPEN)).to_have_count(0)
        expect(page.get_by_text(c.pre["summary"]["account_tag"], exact=False)).to_have_count(0)
        within_viewport(page)
