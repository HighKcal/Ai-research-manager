"""Real web editor and receipt writes. GPU reads are intercepted in-process."""

from fastapi.testclient import TestClient
from playwright.sync_api import expect
from test_browser import sign_in

from airm.api import Boundary, build
from airm.common import encode
from tests.support import API
from tests.test_gpu_planner import PROFILE, project_case


def intercept_gpu(
    page, origin, api, pid, requests, *, lose_accept=False, consult=False, lose_task=False
):
    def route_gpu(route):
        request = route.request
        assert request.method == "POST"
        path = request.url.removeprefix(origin)
        requests.append(path)
        headers = {
            k: v
            for k, v in request.all_headers().items()
            if k in ("origin", "cookie", "x-csrf-token", "content-type")
        }
        reply = api.post(path, content=request.post_data_buffer, headers=headers)
        if (lose_accept and path.endswith("/accept")) or (lose_task and path.endswith("/tasks")):
            assert reply.status_code == 202
            route.abort("failed")
        else:
            route.fulfill(json=reply.json(), status=reply.status_code)

    for path in ("gpu-preview", "batches", "gpu-plans"):
        page.route(origin + API + f"/projects/{pid}/" + path, route_gpu)
    page.route(origin + API + "/gpu-plans/*/accept", route_gpu)
    if consult:
        page.route(origin + API + f"/projects/{pid}/conversations", route_gpu)
        page.route(origin + API + "/conversations/*/tasks", route_gpu)


def enter(page, services, secret, pid):
    page.set_default_timeout(10000)
    sign_in(page, services.origin, secret)
    page.get_by_label("프로젝트 선택").select_option(pid)
    page.get_by_role("button", name="실험", exact=True).click()


def test_t07_t22_gpu_choice_scope_and_editing(lab, services, browser, monkeypatch):
    p, _ = project_case(lab, monkeypatch)
    pid = p["project_id"]
    with TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api:
        for width in (1280, 390, 375, 320):
            with browser.new_context(
                viewport={"width": width, "height": 850},
                has_touch=width < 600,
                is_mobile=width < 600,
                service_workers="block",
            ) as context:
                page = context.new_page()
                activity = []
                intercept_gpu(page, services.origin, api, pid, activity)
                enter(page, services, lab.admin_secret if width > 600 else lab.mobile_secret, pid)
                if width == 1280:
                    page.get_by_text("GPU 학습 프로필", exact=True).click()
                    page.get_by_label("프로필 JSON").fill(encode(PROFILE))
                    page.get_by_role("button", name="프로필 등록", exact=True).click()
                    expect(page.get_by_text("L1 · transformer", exact=True)).to_be_visible()
                else:
                    expect(page.get_by_label("프로필 JSON")).to_have_count(0)
                page.get_by_role("button", name="새 묶음").click()
                page.get_by_label("묶음 이름").fill("GPU selection")
                page.get_by_label("mb", exact=True).select_option("4")
                page.get_by_label("ga", exact=True).select_option("4")
                page.get_by_label("시드", exact=True).fill("18446744073709551615")
                page.get_by_label("tag", exact=True).fill("   exact ")
                page.get_by_text("GPU 설정 검토", exact=True).click()
                page.get_by_role("button", name="추천 계산", exact=True).click()
                card = page.get_by_label("GPU 후보와 예산")
                expect(card).to_contain_text("6000.0 MiB")
                expect(card).to_contain_text("모의")
                card.screenshot(path=lab.path / f"budget-{width}.png")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                page.get_by_role("button", name="2 × 8 선택", exact=True).click()
                expect(page.get_by_label("mb", exact=True)).to_have_value("2")
                expect(page.get_by_label("ga", exact=True)).to_have_value("8")
                expect(page.get_by_label("시드", exact=True)).to_have_value("18446744073709551615")
                expect(page.get_by_label("tag", exact=True)).to_have_value("   exact ")
                expect(page.get_by_text("추천 적용됨", exact=True)).to_have_count(1)
                page.get_by_role("button", name="복제", exact=True).click()
                expect(page.get_by_text("추천 적용됨", exact=True)).to_have_count(1)
                if width != 320:
                    page.get_by_label("tag", exact=True).first.fill("changed")
                    expect(page.get_by_text("추천 적용됨", exact=True)).to_have_count(0)
                    assert len(activity) == 1 and activity[0].endswith("gpu-preview")
                    # A deleted row must not pass its permissions to the row that slides up.
                    page.get_by_text("GPU 설정 검토", exact=True).last.click()
                    page.get_by_text("독립변수 지정", exact=False).last.click()
                    page.get_by_label("독립변수 mb", exact=True).last.check()
                    page.get_by_role("button", name="조건 1 삭제", exact=True).click()
                    expect(page.get_by_label("독립변수 mb", exact=True)).to_be_checked()
                    page.get_by_role("button", name="추천 계산", exact=True).click()
                    expect(page.get_by_label("GPU 후보와 예산")).to_contain_text("독립변수로 잠겨")
                    assert len(activity) == 2
                else:
                    page.get_by_role("button", name="순서와 명령 확인").click()
                    expect(page.get_by_text("추천 적용됨", exact=True)).to_have_count(1)
                    save = page.get_by_role("button", name="2건 등록", exact=True)
                    save.evaluate("b=>{b.click();b.click()}")
                    expect(page.locator(".run-row")).to_have_count(2)
                    assert len([path for path in activity if path.endswith("/batches")]) == 1
                    with lab.store.tx() as db:
                        runs = db.execute("SELECT run_id FROM runs ORDER BY position").fetchall()
                        assert len(runs) == 2
                        assert db.execute("SELECT run_id FROM gpu_choices").fetchall() == runs[:1]
                    page.locator(".run-row").first.click()
                    expect(page.get_by_text("추천 선택 근거", exact=True)).to_be_visible()
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
