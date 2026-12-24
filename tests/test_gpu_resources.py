"""Read-only detail on a real loopback server, against a simulated GPU trace."""

from playwright.sync_api import expect
from test_browser import sign_in

from airm.scheduler import finalize
from tests.test_gpu_profile import pending


def test_t01_t22_recent_and_whole_trace(lab, services, browser, monkeypatch):
    row, _ = pending(lab, monkeypatch)
    finalize(lab.store, row, {})
    for width in (1280, 390, 375, 320):
        with browser.new_context(
            viewport={"width": width, "height": 800}, has_touch=width < 600, is_mobile=width < 600
        ) as context:
            page = context.new_page()
            page.set_default_timeout(10000)
            errors = []
            page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
            sign_in(page, services.origin, lab.admin_secret if width > 600 else lab.mobile_secret)
            posts = []
            page.on(
                "request",
                lambda req, posts=posts: posts.append(req.url) if req.method == "POST" else None,
            )
            page.get_by_label("프로젝트 선택").select_option(row["project_id"])
            page.get_by_role("button", name="실험", exact=True).click()
            page.locator(".run-row").first.click()
            section = page.get_by_label("전체 실행 GPU 요약")
            expect(section).to_contain_text("1200.0 MiB")
            expect(section).to_contain_text("모의")
            expect(section).to_contain_text("구간 내 1200개")
            expect(section).to_contain_text("시작 후 4.00초")
            expect(page.locator("#resources")).to_contain_text("표본 최대 700.0 MiB")
            section.locator("summary").click()
            expect(section).to_contain_text("외부 계산 최대 1개")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not errors and not posts
