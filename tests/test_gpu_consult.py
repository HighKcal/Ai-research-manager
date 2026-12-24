"""Opt-in synthetic advice through the real editor, isolated receipts and a local mock."""

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect
from test_gpu_plans import visible_center, within_viewport
from test_gpu_recommend import enter, intercept_gpu

from airm import gpu_advice, gpu_consult
from airm.api import Boundary, build
from tests.test_gpu_plans import enable, example

OPT = "모의 조언 검토"
OPEN = "조언 대화 준비"
SEND = "동의하고 모의 조언 1회 요청"
LINK = "검증된 조언을 선택 근거로 기록"


def button(page, name):
    return page.get_by_role("button", name=name, exact=True)


def open_editor(page, *, auto=False):
    page.get_by_role("button", name="새 묶음").click()
    page.get_by_label("묶음 이름").fill("private-run-name")
    page.get_by_label("mb", exact=True).select_option("4")
    page.get_by_label("ga", exact=True).select_option("4")
    page.get_by_label("시드", exact=True).fill("86753091234")
    page.get_by_text("GPU 설정 검토", exact=True).click()
    if auto:
        page.get_by_role("combobox", name="실행 방식", exact=True).select_option("auto")
        page.get_by_role("combobox", name="비교 기준", exact=True).select_option("")
        page.get_by_label("시험 횟수 상한").fill("3")
        page.get_by_label("미측정 후보 시험 허용").check()
    return button(page, "계획 미리보기" if auto else "추천 계산")


@pytest.mark.parametrize("width", [1280, 390, 375, 320])
def test_t19_t22_local_advice_and_separate_decision(lab, services, browser, monkeypatch, width):
    auto = width in (1280, 375)
    p, _, _ = example(lab, monkeypatch, simulation=True)
    pid = p["project_id"]
    enable(lab)
    calls = []
    simulate = gpu_advice.simulate

    def consult(raw):
        calls.append(raw)
        return simulate(raw)

    monkeypatch.setattr(gpu_advice, "simulate", consult)
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": width, "height": 800},
            has_touch=width < 600,
            is_mobile=width < 600,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        errors = []
        requests = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        intercept_gpu(page, services.origin, api, pid, requests, consult=True)
        enter(page, services, lab.admin_secret if width > 600 else lab.mobile_secret, pid)
        preview = open_editor(page, auto=auto)
        opt = page.get_by_label(OPT, exact=True)
        expect(opt).not_to_be_checked(timeout=3000)
        preview.click()
        expect(page.get_by_label("GPU 후보와 예산")).to_be_visible()
        panel = page.get_by_role("region", name="모의 조언", exact=True)
        expect(panel).to_have_count(0)
        opt.check()
        preview.click()
        prepare = button(page, OPEN)
        expect(prepare).to_be_visible()
        expect(panel).to_contain_text("airm-gpu-mock-v1")
        expect(panel).to_contain_text("외부 전송 없음")
        expect(panel).to_contain_text("300초")
        panel.get_by_text("전달할 요약 확인", exact=True).click()
        expect(panel.locator("pre").first).to_contain_text("candidate_id")
        assert not calls and all(k.endswith("gpu-preview") for k in requests)
        assert (
            "86753091234" not in panel.inner_text() and "private-run-name" not in panel.inner_text()
        )
        within_viewport(page)
        panel.get_by_text("전달할 요약 확인", exact=True).click()
        visible_center(prepare)
        prepare.evaluate("b=>{b.click();b.click()}")
        send = button(page, SEND)
        expect(send).to_be_enabled()
        assert not calls and len([k for k in requests if k.endswith("/conversations")]) == 1
        expect(page.get_by_label("시드", exact=True)).to_have_value("86753091234")
        visible_center(send)
        panel.screenshot(path=lab.path / f"ready-{width}.png")
        send.evaluate("b=>{b.click();b.click()}")
        expect(panel).to_contain_text("모의 조언 검증 완료", timeout=12000)
        assert (
            len(calls) == 1
            and b"86753091234" not in calls[0]
            and b"private-run-name" not in calls[0]
        )
        assert len([k for k in requests if k.endswith("/tasks")]) == 1
        expect(button(page, SEND)).to_have_count(0)
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM runs").fetchone()
            assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()
            assert not db.execute("SELECT 1 FROM intents").fetchone()
        preview.click()
        link = page.get_by_label(LINK, exact=True)
        expect(link).not_to_be_checked()
        link.check()
        expect(panel).to_contain_text("entry.py 위치 후보")
        panel.locator("summary").filter(has_text="entry.py 위치 후보").click()
        expect(panel).to_contain_text("진입점")
        expect(panel).to_contain_text("역전파")
        panel.screenshot(path=lab.path / f"verified-{width}.png")
        within_viewport(page)
        if auto:
            button(page, "GPU 계획 초안 만들기").click()
            expect(page.locator(".gpu-plan")).to_have_count(1)
            page.locator(".gpu-plan > summary").click()
            expect(page.locator(".gpu-plan")).to_contain_text("모의 조언 근거")
            with lab.store.tx() as db:
                plan = db.execute("SELECT * FROM gpu_plans").fetchone()
                assert plan["state"] == "draft" and plan["grant"]["advice"]["result_hash"]
                assert not db.execute("SELECT 1 FROM runs").fetchone()
        else:
            button(page, "2 × 8 선택").click()
            expect(page.get_by_text("추천 적용됨", exact=True)).to_be_visible()
            expect(page.get_by_label("mb", exact=True)).to_have_value("2")
            expect(page.locator(".gpu-applied").first).to_contain_text("모의 조언 근거")
            button(page, "순서와 명령 확인").click()
            button(page, "1건 등록").click()
            expect(page.locator(".run-row")).to_have_count(1)
            with lab.store.tx() as db:
                row = db.execute("SELECT basis_json FROM gpu_choices").fetchone()
                assert row["basis"]["advice"]["result_hash"]
        assert not errors and len(calls) == 1
        within_viewport(page)


@pytest.mark.parametrize(
    "case",
    [
        "lost",
        "delayed",
        "invalid",
        "offline",
        "limit",
        "edited",
        "conflict",
        "conflict_open",
        "renew",
        "renew_error",
        "renew_quality",
    ],
)
def test_t19_t22_reconnect_and_manual_fallback(lab, services, browser, monkeypatch, case):
    from airm.common import Problem, now

    p, _, _ = example(lab, monkeypatch, simulation=True)
    pid = p["project_id"]
    calls = []
    simulate = gpu_advice.simulate

    def reply(wire):
        calls.append(wire)
        if case == "invalid":
            return b'{"shell":"PRIVATE_RESPONSE"}'
        if case == "offline":
            raise TimeoutError("PRIVATE_RESPONSE")
        if case == "limit":
            raise Problem(429, "limit")
        return simulate(wire)

    monkeypatch.setattr(gpu_advice, "simulate", reply)
    if case == "delayed":
        monkeypatch.setattr(gpu_consult, "now", lambda: now() - 61_000)
        monkeypatch.setattr(gpu_consult, "deliver", lambda *args: None)
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 320, "height": 770},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        requests = []
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        intercept_gpu(
            page, services.origin, api, pid, requests, consult=True, lose_task=case == "lost"
        )
        enter(page, services, lab.mobile_secret, pid)
        preview = open_editor(page)
        opt = page.get_by_label(OPT, exact=True)
        opt.check()
        preview.click()
        if case == "conflict_open":
            page.route(
                "**/projects/*/conversations",
                lambda route: route.fulfill(status=429, json={"code": "gpu_advice_spent"}),
            )
            button(page, OPEN).click()
            expect(page.locator("body")).to_contain_text("이미 요청했습니다")
            expect(button(page, OPEN)).to_have_count(0)
            expect(page.get_by_label("묶음 이름")).to_have_value("private-run-name")
            preview.click()
            expect(button(page, OPEN)).to_be_enabled()
            assert not calls and not errors
            return
        if case == "renew_error":
            page.route("**/conversations/*?mode=gpu_simulation*", lambda route: route.abort())
        button(page, OPEN).click()
        send = button(page, SEND)
        if case == "renew_error":
            expect(page.locator("body")).to_contain_text("최신 상태를 확인하지 못했습니다.")
        else:
            expect(send).to_be_enabled()
        if case == "edited":
            page.get_by_label("시드", exact=True).fill("4433")
            expect(send).to_have_count(0)
            preview.click()
            expect(button(page, OPEN)).to_be_visible()
            assert not calls
            return
        if case.startswith("renew"):
            # A new run of the same revision changes the observation and its digest.
            observation = {
                "source": "simulated",
                "quality": "partial",
                "sample_count": 17,
                "missing_count": 0,
                "max_gap_ns": None,
                "run_peak_b": 1234,
                "free_min_b": 3000,
                "details": {},
            }
            monkeypatch.setattr(gpu_consult, "previous", lambda *args: ("c" * 32, observation))
            preview.click()
            expect(button(page, OPEN)).to_be_enabled()
            if case == "renew_quality":
                expect(page.locator(".gpu-prior")).to_contain_text("일부 관측 · 표본 17건")
                within_viewport(page)
            page.route("**/gpu-preview", lambda route: route.abort())
            with page.expect_event(
                "requestfailed", predicate=lambda req: req.url.endswith("/gpu-preview")
            ):
                preview.click()
            expect(send).to_have_count(0)
            assert not calls and not errors
            return
        if case == "conflict":
            page.route(
                "**/conversations/*/tasks",
                lambda route: route.fulfill(status=409, json={"code": "gpu_advice_stale"}),
            )
            send.click()
            expect(page.locator("body")).to_contain_text("요약을 다시 확인하세요")
            expect(send).to_have_count(0)
            expect(page.get_by_label("묶음 이름")).to_have_value("private-run-name")
            expect(page.get_by_label("시드", exact=True)).to_have_value("86753091234")
            opt.uncheck()
            preview.click()
            button(page, "2 × 8 선택").click()
            assert not calls and not errors
            return
        send.click()
        if case == "lost":
            expect(page.locator("body")).to_contain_text("모의 조언 검증 완료", timeout=5000)
            expect(page.get_by_label("시드", exact=True)).to_have_value("86753091234")
            expect(page.get_by_label("묶음 이름")).to_have_value("private-run-name")
            page.reload()
            preview = open_editor(page)
            expect(opt).not_to_be_checked()
            opt.check()
        if case == "delayed":
            expect(page.locator("body")).to_contain_text("1분 넘게 응답")
            page.reload()
            preview = open_editor(page)
            opt.check()
        panel = page.get_by_role("region", name="모의 조언", exact=True)
        preview.click()
        expected = {
            "lost": "모의 조언 검증 완료",
            "delayed": "1분 넘게 응답",
            "invalid": "검증하지 못한 답변",
            "offline": "다시 보내지 않습니다",
            "limit": "요청 한도 도달",
        }
        expect(panel).to_contain_text(expected[case])
        if case == "delayed":
            button(page, "조언 상태 조회").click()
            expect(panel).to_contain_text("1분 넘게 응답")
        if case == "lost":
            expect(page.get_by_label(LINK, exact=True)).not_to_be_checked()
        else:
            expect(page.get_by_label(LINK, exact=True)).to_have_count(0)
        assert "PRIVATE_RESPONSE" not in page.locator("body").inner_text()
        within_viewport(page)
        button(page, "2 × 8 선택").click()
        button(page, "순서와 명령 확인").click()
        button(page, "1건 등록").click()
        expect(page.locator(".run-row")).to_have_count(1)
        page.reload()
        expect(page.locator(".run-row")).to_have_count(1)
        assert len(calls) == int(case != "delayed") and not errors
        assert len([k for k in requests if k.endswith("/conversations")]) == 1
        assert len([k for k in requests if k.endswith("/tasks")]) == 1
        with lab.store.tx() as db:
            assert (
                "advice" not in db.execute("SELECT basis_json FROM gpu_choices").fetchone()["basis"]
            )
            assert not db.execute("SELECT 1 FROM intents").fetchone()


@pytest.mark.parametrize("gap", ["unrecorded", "newer", "late", "closing"])
def test_t19_t22_reconcile_before_reenabling_editor(lab, services, browser, monkeypatch, gap):
    p, _, _ = example(lab, monkeypatch, simulation=True)
    pid = p["project_id"]
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 375, "height": 812},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        requests = []
        intercept_gpu(page, services.origin, api, pid, requests, consult=True)
        enter(page, services, lab.mobile_secret, pid)
        preview = open_editor(page)
        page.get_by_label(OPT, exact=True).check()
        preview.click()
        button(page, OPEN).click()
        send = button(page, SEND)
        expect(send).to_be_enabled()
        seed = page.get_by_label("시드", exact=True)
        attempts = []
        held = []
        committed = []

        def drop(route):
            r = route.request
            headers = {
                k: v
                for k, v in r.all_headers().items()
                if k in ("origin", "cookie", "x-csrf-token", "content-type")
            }
            attempts.append((r.url.removeprefix(services.origin), r.post_data_buffer, headers))
            route.abort()

        retry = []
        closes = []
        page.on("request", lambda r: closes.append(r.url) if r.url.endswith("/close") else None)

        def receipt(route):
            # The first snapshot is already on screen. Commit only when
            # the client starts looking up the missing receipt.
            if gap == "closing" and closes:
                held.append(route)
                return
            if (gap == "newer" or (gap == "late" and retry)) and not committed:
                path, payload, headers = attempts[0]
                resp = api.post(path, content=payload, headers=headers)
                assert resp.status_code == 202
                committed.append(True)
            route.continue_()

        page.route("**/conversations/*/tasks", drop)
        page.route("**/operations/*", receipt)
        if gap in ("newer", "late"):
            if gap == "late":
                send.click()
                expect(button(page, "미접수로 종결")).to_be_visible()
                retry.append(True)
            page.route(
                "**/me", lambda route: held.append(route) if committed else route.continue_()
            )
            with page.expect_request(lambda r: bool(committed) and r.url.endswith("/me")):
                (button(page, "다시 조회") if gap == "late" else send).click()
            expect(page.locator("body")).to_contain_text("조언 요청 기록")
            # Give React the chance to commit the state of the completed write.
            page.evaluate(
                "()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))"
            )
            assert len(held) == 1
            try:
                assert seed.is_disabled()
                sync = button(page, "작업실 최신 상태 조회")
                assert sync.is_disabled()
                sync.evaluate("b=>b.click()")
                if gap == "late":
                    assert button(page, "미접수로 종결").is_disabled()
                    assert button(page, "다시 조회").is_disabled()
            finally:
                page.unroute("**/me")
                held[0].continue_()
            expect(page.get_by_role("region", name="모의 조언", exact=True)).to_contain_text(
                "모의 조언 검증 완료"
            )
        else:
            send.click()
            expect(button(page, "미접수로 종결")).to_be_visible()
            expect(seed).to_be_disabled()
            with page.expect_response(
                lambda r: "/operations/" in r.url and r.request.method == "GET"
            ):
                button(page, "다시 조회").click()
            expect(seed).to_have_value("86753091234")
            if gap == "closing":
                with page.expect_request(
                    lambda r: bool(closes) and "/operations/" in r.url and r.method == "GET"
                ):
                    button(page, "미접수로 종결").click()
                page.evaluate(
                    "()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))"
                )
                assert len(held) == 1
                try:
                    assert button(page, "미접수로 종결").is_disabled()
                    assert button(page, "다시 조회").is_disabled()
                    button(page, "미접수로 종결").evaluate("b=>{b.click();b.click()}")
                finally:
                    page.unroute("**/operations/*")
                    held[0].continue_()
            else:
                button(page, "미접수로 종결").click()
            expect(button(page, "미접수로 종결")).to_have_count(0)
            assert len(closes) == 1
        expect(seed).to_be_enabled()
        expect(seed).to_have_value("86753091234")
        expect(send).to_have_count(0)
        assert len(attempts) == 1
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM runs").fetchone()
            assert not db.execute("SELECT 1 FROM intents").fetchone()
            assert db.execute("SELECT state FROM gpu_advice").fetchone()["state"] == (
                "verified" if committed else "ready"
            )
