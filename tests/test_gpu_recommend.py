"""Real web editor and receipt writes. GPU reads are intercepted in-process."""

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect
from test_browser import sign_in

from airm.api import Boundary, build
from airm.common import encode
from tests.support import API
from tests.test_gpu_planner import PROFILE, project_case


def intercept_gpu(
    page,
    origin,
    api,
    pid,
    requests,
    *,
    lose_accept=False,
    consult=False,
    lose_task=False,
    hold_first=None,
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
        if hold_first is not None and not hold_first and path.endswith("/gpu-preview"):
            assert reply.status_code == 200
            hold_first.append((route, reply.json()))
            return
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


def test_t07_t08_t22_common_pair_uses_every_current_gpu_row(lab, services, browser, monkeypatch):
    from tests.test_gpu_planner import register_profile

    p, row = project_case(lab, monkeypatch)
    register_profile(lab, p, row)
    pid = p["project_id"]
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 320, "height": 800},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        requests = []
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        intercept_gpu(page, services.origin, api, pid, requests)
        enter(page, services, lab.mobile_secret, pid)

        def button(label):
            return page.get_by_role("button", name=label, exact=True)

        button("새 묶음").click()
        page.get_by_label("묶음 이름").fill("controlled comparison")
        page.get_by_label("mb", exact=True).select_option("4")
        page.get_by_label("ga", exact=True).select_option("4")
        page.get_by_label("시드", exact=True).fill("18446744073709551615")
        button("복제").click()
        page.get_by_label("lr", exact=True).last.fill("0.001")
        for i in range(2):
            page.get_by_text("GPU 설정 검토", exact=True).nth(i).click()
            page.get_by_label("8×2", exact=True).nth(i).uncheck()
            page.get_by_label(["1×16", "4×4"][i], exact=True).nth(i).uncheck()
        panel = page.get_by_role("region", name="GPU 조건 공통 조합", exact=True)
        lock = button("2 × 8로 맞추고 명령 확인")
        button("추천 계산").first.click()
        expect(page.get_by_label("GPU 후보와 예산")).to_have_count(1)
        expect(lock).to_have_count(0)
        button("추천 계산").last.click()
        expect(page.get_by_label("GPU 후보와 예산")).to_have_count(2)
        expect(panel).to_be_visible()
        expect(panel.get_by_role("button")).to_have_count(1)
        expect(lock).to_be_enabled()
        margin = page.get_by_label("남길 여유 (MiB)", exact=True).last
        for invalid, valid in (("7.68e2", "0"), ("", "768")):
            margin.fill(invalid)
            expect(button("추천 계산").last).to_be_disabled()
            expect(lock).to_have_count(0)
            expect(page.get_by_label("GPU 후보와 예산")).to_have_count(1)
            expect(button("순서와 명령 확인")).to_be_enabled()
            margin.fill(valid)
            expect(lock).to_have_count(0)
            button("추천 계산").last.click()
            expect(lock).to_be_enabled()
        page.get_by_label("2×8", exact=True).last.uncheck()
        expect(lock).to_have_count(0)
        button("추천 계산").last.click()
        expect(panel).to_contain_text("공통으로 허용된 조합이 없습니다")
        page.get_by_label("2×8", exact=True).last.check()
        button("추천 계산").last.click()
        expect(lock).to_be_enabled()
        page.get_by_label("tag", exact=True).last.fill("  preserve  ")
        expect(lock).to_have_count(0)
        button("추천 계산").last.click()
        expect(lock).to_be_enabled()
        panel.screenshot(path=lab.path / "common-320.png")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        lock.click()
        expect(page.get_by_text("추천 적용됨", exact=True)).to_have_count(2)
        assert not any(x.endswith("/batches") for x in requests)
        button("2건 등록").evaluate("b=>{b.click();b.click()}")
        expect(page.locator(".run-row")).to_have_count(2)
        assert sum(x.endswith("/batches") for x in requests) == 1 and not errors
        with lab.store.tx() as db:
            runs = db.execute("SELECT run_id,plan_json FROM runs ORDER BY position").fetchall()
            assert len(runs) == 2 and not db.execute("SELECT 1 FROM gpu_plans").fetchone()
            for index, run in enumerate(runs):
                params = run["plan"]["parameters"]
                assert [params["mb"], params["ga"]] == [2, 8]
                assert str(run["plan"]["seed"]) == "18446744073709551615"
                assert params["lr"] == ["0.01", "0.001"][index]
                assert params["tag"] == [" keep me ", "  preserve  "][index]
                choice = db.execute(
                    "SELECT requested_json,basis_json FROM gpu_choices WHERE run_id=?",
                    (run["run_id"],),
                ).fetchone()
                assert choice["requested"]["parameters"]["mb"] == 4
                assert choice["basis"]["selected"]["pair"] == [2, 8]


def confirm_newest_choice(lab, page, newest, earlier, latest, requests):
    route, data = earlier
    assert data["generation"] == latest["generation"] and data["as_of_seq"] < latest["as_of_seq"]
    newest.get_by_role("button", name="2 × 8 선택", exact=True).click()
    expect(page.get_by_text("추천 적용됨", exact=True)).to_have_count(1)
    route.fulfill(json=data, status=200)
    expect(page.get_by_role("button", name="추천 계산", exact=True)).to_have_count(2)
    expect(page.get_by_label("GPU 후보와 예산")).to_have_count(0)
    page.get_by_role("button", name="순서와 명령 확인", exact=True).click()
    expect(page.get_by_text("추천 적용됨", exact=True)).to_have_count(1)
    assert all(p.endswith("/gpu-preview") for p in requests)
    page.get_by_role("button", name="3건 등록", exact=True).click()
    expect(page.locator(".run-row")).to_have_count(3)
    assert sum(p.endswith("/batches") for p in requests) == 1
    with lab.store.tx() as db:
        runs = db.execute("SELECT run_id,plan_json FROM runs ORDER BY position").fetchall()
        assert [r["plan"]["parameters"]["mb"] for r in runs] == [4, 4, 2]
        assert [r["plan"]["parameters"]["ga"] for r in runs] == [4, 4, 8]
        choices = db.execute("SELECT run_id,preview_hash FROM gpu_choices").fetchall()
        assert choices == [{"run_id": runs[2]["run_id"], "preview_hash": latest["preview_hash"]}]


@pytest.mark.parametrize("action", ["cpu", "remove", "late"])
def test_t07_t22_a_newer_preview_survives_row_changes_and_late_replies(
    lab, services, browser, monkeypatch, action
):
    from tests.test_gpu_planner import register_profile

    p, row = project_case(lab, monkeypatch)
    register_profile(lab, p, row)
    pid = p["project_id"]
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 1280, "height": 850}, service_workers="block"
        ) as ctx,
    ):
        page = ctx.new_page()
        requests = []
        held = [] if action == "late" else None
        intercept_gpu(page, services.origin, api, pid, requests, hold_first=held)
        enter(page, services, lab.mobile_secret, pid)
        page.get_by_role("button", name="새 묶음").click()
        page.get_by_label("묶음 이름").fill("concurrent reviews")
        page.get_by_label("mb", exact=True).select_option("4")
        page.get_by_label("ga", exact=True).select_option("4")
        for _ in range(2):
            page.get_by_role("button", name="복제", exact=True).first.click()
        for i in range(3):
            page.get_by_text("GPU 설정 검토", exact=True).nth(i).click()
        compute = page.get_by_role("button", name="추천 계산", exact=True)
        choices = page.get_by_role("region", name="GPU 조건 공통 조합", exact=True).get_by_role(
            "button"
        )
        if held is not None:
            compute.first.click()
            expect(compute).to_have_count(2)
            compute.first.click()
            expect(page.get_by_label("GPU 후보와 예산")).to_have_count(1)
            assert len(held) == 1
        else:
            for i in range(2):
                compute.nth(i).click()
                expect(page.get_by_label("GPU 후보와 예산")).to_have_count(i + 1)
        # Another device writes between two preview reads. Hold the regular
        # poll so the third preview knows more than the snapshot.
        pending = []
        page.route("**/changes?*", lambda route: pending.append(route))
        lab.pc.post("/gpu-control", enabled=True)
        with page.expect_response(lambda r: r.url.endswith("/gpu-preview")) as received:
            compute.last.click()
        assert received.value.status == 200
        newest = (
            page.locator("section.panel")
            .filter(has=page.get_by_role("button", name="조건 3 삭제"))
            .get_by_label("GPU 후보와 예산")
        )
        expect(newest).to_be_visible()
        expect(choices).to_have_count(0)
        if held is not None:
            confirm_newest_choice(lab, page, newest, held[0], received.value.json(), requests)
        else:
            if action == "remove":
                page.get_by_role("button", name="조건 3 삭제").click()
            else:
                page.get_by_role("combobox", name="장치", exact=True).last.select_option("cpu")
            expect(compute).to_have_count(2)
            assert choices.count() == 0
            expect(page.get_by_label("GPU 후보와 예산")).to_have_count(0)
            for i in range(2):
                compute.nth(i).click()
                expect(page.get_by_label("GPU 후보와 예산")).to_have_count(i + 1)
            expect(choices.first).to_be_enabled()
            assert all(p.endswith("/gpu-preview") for p in requests)
        page.unroute("**/changes?*")
        for route in pending:
            route.continue_()


def test_t05_t06_t22_history_is_visible_without_authorizing_a_probe(
    lab, services, browser, monkeypatch
):
    from tests.test_gpu_planner import calibration_case

    p, _, _, keys, rows, _ = calibration_case(lab, monkeypatch)
    pid = p["project_id"]
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 320, "height": 800},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        requests = []
        intercept_gpu(page, services.origin, api, pid, requests)
        enter(page, services, lab.mobile_secret, pid)
        page.get_by_role("button", name="새 묶음").click()
        page.get_by_label("묶음 이름").fill("synthetic history")
        page.get_by_label("mb", exact=True).select_option("4")
        page.get_by_label("ga", exact=True).select_option("4")
        page.get_by_label("시드", exact=True).fill("42")
        page.get_by_text("GPU 설정 검토", exact=True).click()
        calculate = page.get_by_role("button", name="추천 계산", exact=True)
        with page.expect_response(lambda r: r.url.endswith("/gpu-preview")) as first:
            calculate.click()
        data = first.value.json()
        assert data["requested"]["seed"] == 42
        assert data["candidates"][0]["history_key"] == keys[1]
        cards = page.locator(".gpu-candidate")
        expect(cards.first).to_contain_text("과소 예측 0/1건 (0%)")
        expect(cards.nth(1)).to_contain_text("예측 상단 미측정")
        expect(cards.nth(1)).to_contain_text("시험 순서 참고")
        expect(cards.nth(1)).to_contain_text("2304.0 MiB")
        cards.nth(1).get_by_text("내삽 근거", exact=True).click()
        expect(cards.nth(1)).to_contain_text("1" * 32)
        expect(cards.nth(1)).to_contain_text("4" * 32)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        cards.nth(1).screenshot(path=lab.path / "interpolation-320.png")
        a = rows[keys[1]][0]
        rows[keys[1]].extend(
            [
                a | {"run_id": "2" * 32, "valid": False, "failure_class": "cuda_oom_confirmed"},
                a | {"run_id": "3" * 32, "upper_b": a["peak_b"] - 100 * 2**20},
            ]
        )
        calculate.click()
        expect(cards.first).to_contain_text("과소 예측 1/2건 (50%)")
        expect(cards.first).to_contain_text("CUDA 메모리 부족 확인 1/3건 (33.3%)")
        expect(cards.first).to_contain_text("최대 초과 100.0 MiB")
        expect(cards.first).to_contain_text("절대 오차 중앙값 66.0 MiB")
        expect(page.get_by_text("내삽 근거", exact=True)).to_have_count(0)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        cards.first.screenshot(path=lab.path / "calibration-320.png")
        assert len(requests) == 2 and all(s.endswith("/gpu-preview") for s in requests)
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM runs").fetchone()
            assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()


def test_t07_t13_t22_reserved_probe_has_no_l1_choice_or_draft(lab, services, browser, monkeypatch):
    from tests.test_gpu_planner import register_profile
    from tests.test_gpu_plans import enable, example

    p, row, _ = example(lab, monkeypatch)
    pid = p["project_id"]
    l1 = register_profile(lab, p, row, PROFILE | {"bindings": {"micro": "mb", "accum": "ga"}})
    enable(lab)
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 320, "height": 800},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        requests = []
        intercept_gpu(page, services.origin, api, pid, requests)
        enter(page, services, lab.mobile_secret, pid)
        page.get_by_role("button", name="새 묶음").click()
        page.get_by_label("mb", exact=True).select_option("4")
        page.get_by_label("ga", exact=True).select_option("4")
        phase = page.get_by_label("phase", exact=True)
        page.get_by_text("GPU 설정 검토", exact=True).click()
        page.get_by_role("combobox", name="프로필", exact=True).select_option(l1["profile_id"])
        card = page.get_by_label("GPU 후보와 예산")
        compute = page.get_by_role("button", name="추천 계산", exact=True)
        compute.click()
        expect(card).to_be_visible()
        phase.select_option("probe")
        expect(card).to_have_count(0)
        alert = page.get_by_text("시험 목적 인자는 위임된 계획 안에서만 사용할 수 있습니다.")
        draft = page.get_by_role("button", name="GPU 계획 초안 만들기")
        preview = page.get_by_role("button", name="계획 미리보기")
        for prepare in (False, True):
            if prepare:
                page.get_by_role("combobox", name="실행 방식", exact=True).select_option(
                    "reproduce"
                )
                page.get_by_role("combobox", name="비교 기준", exact=True).select_option("")
            with page.expect_response("**/gpu-preview") as reply:
                (preview if prepare else compute).click()
            assert reply.value.status == 422
            expect(alert).to_be_visible()
            expect(card).to_have_count(0)
            expect(draft).to_have_count(0)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        alert.screenshot(path=lab.path / "reserved-320.png")
        phase.select_option("train")
        preview.click()
        expect(draft).to_be_enabled()
        expect(alert).to_have_count(0)
        assert len(requests) == 4 and all(r.endswith("/gpu-preview") for r in requests)
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()
            assert not db.execute("SELECT 1 FROM runs").fetchone()
