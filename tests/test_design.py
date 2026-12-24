"""Read order, input continuity and explicit user actions on live isolated data."""

import re
from contextlib import contextmanager

from playwright.sync_api import expect
from test_queue import batch_body, clean_exit, example, sign, wait_for
from test_reconnect import button, submitted, traffic

from tests.test_conversations import Demo

PHONE = {"width": 390, "height": 844}
DESKTOP = {"width": 1280, "height": 800}
SMALL = {"width": 320, "height": 650}


@contextmanager
def inset_viewport(page, width, height, side=0, top=0, bottom=21):
    # CSS safe areas only. Chrome does not simulate the iPhone keyboard.
    session = page.context.new_cdp_session(page)
    page.set_viewport_size({"width": width, "height": height})
    session.send(
        "Emulation.setSafeAreaInsetsOverride",
        {"insets": {"left": side, "right": side, "bottom": bottom, "top": top}},
    )
    try:
        yield
    finally:
        session.send("Emulation.setSafeAreaInsetsOverride", {"insets": {}})
        session.detach()


def check_landscape_edges(page):
    for width, height, side in [(844, 390, 47), (932, 430, 59)]:
        with inset_viewport(page, width, height, side):
            if width == 932:
                page.get_by_role("combobox", name="프로젝트 선택").press("Shift+Tab")
                settings = button(page, "설정")
                expect(settings).to_be_focused()
                assert settings.evaluate("""el => {
                    const css = getComputedStyle(el)
                    const pad = parseFloat(css.outlineWidth) + parseFloat(css.outlineOffset)
                    return pad > 0 && el.getBoundingClientRect().bottom + pad <= innerHeight - 21
                }""")
            for name in ["설정", "거절", "한 번 허용"]:
                target = button(page, name)
                target.evaluate("el => el.scrollIntoView({block: 'center'})")
                box = target.bounding_box()
                assert box and side <= box["x"] and box["x"] + box["width"] <= width - side
                assert box["y"] >= 0 and box["y"] + box["height"] <= height - 21
                assert target.evaluate("""el => {
                    const r = el.getBoundingClientRect()
                    return el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2))
                }""")


def test_review_resize_focus_and_keyboard_decision(lab, services, browser):
    d = Demo(lab)
    try:
        d.begin("한 줄 추가")
        d.waiting()
        with browser.new_context(viewport=PHONE, has_touch=True, is_mobile=True) as context:
            page = context.new_page()
            sign(page, services.origin, lab.mobile_secret)
            calls = traffic(page)
            review = page.get_by_role("button", name=re.compile("파일 변경.*한 줄 추가.*검토"))
            expect(review).to_have_count(1)
            review.tap()
            expect(button(page, "한 번 허용")).to_be_enabled()
            expect(button(page, "한 번 허용")).not_to_be_focused()
            page.go_back()
            expect(review).to_be_focused()
            review.press("Enter")
            button(page, "변경 후").tap()
            expect(page.get_by_text("AIRM checked", exact=False).first).to_be_visible()
            if browser.browser_type.name == "chromium":
                check_landscape_edges(page)
            page.set_viewport_size(DESKTOP)
            expect(button(page, "PC 관리")).to_have_count(0)
            expect(button(page, "거절")).to_be_enabled()
            page.set_viewport_size(SMALL)
            expect(button(page, "변경 후")).to_have_attribute("aria-pressed", "true")
            # A narrow page can also have little height while an input surface is open.
            page.set_viewport_size({"width": 320, "height": 318})
            inbox = button(page.get_by_role("navigation", name="주요 메뉴"), "받은함")
            name = inbox.get_by_text("받은함", exact=True).bounding_box()
            count = inbox.get_by_text("1", exact=True).bounding_box()
            assert name and count
            assert (
                name["x"] + name["width"] <= count["x"]
                or count["x"] + count["width"] <= name["x"]
                or name["y"] + name["height"] <= count["y"]
                or count["y"] + count["height"] <= name["y"]
            )
            page.set_viewport_size(SMALL)
            page.get_by_text("요청 원문과 식별자", exact=True).press("Enter")
            assert not submitted(calls) and d.req()["state"] == "pending"
            approve = button(page, "한 번 허용")
            approve.focus()
            expect(approve).to_be_focused()
            scope = page.get_by_role("group", name="프로젝트 작업 범위")
            expect(scope).to_be_in_viewport(ratio=1)
            expect(scope).to_contain_text("/work")
            expect(approve).to_be_in_viewport(ratio=1)
            expect(button(page, "거절")).to_be_in_viewport(ratio=1)
            approve.press("Enter")
            expect(page.get_by_text("허용", exact=True)).to_be_visible()
            d.until(lambda: d.t()["state"] == "completed")
            assert d.marker() == "first\nAIRM checked\n"
            assert submitted(calls) == ["/requests/" + d.rid + "/decisions"]
            assert (lab.path / "P/line.txt").read_text() == "first\n"
    finally:
        d.stop()


def test_review_replaced_during_poll_and_incomplete_or_expired(lab, services, browser):
    d = Demo(lab)
    try:
        d.begin()
        d.waiting()
        with browser.new_context(viewport=PHONE, service_workers="block") as context:
            page = context.new_page()
            sign(page, services.origin, lab.mobile_secret)
            calls = traffic(page)
            state = "normal"

            def altered(route):
                response = route.fetch()
                data = response.json()
                if state == "replaced":
                    data["target"]["files"][0]["after"] = "unexpected replacement\n"
                elif state == "missing":
                    data["target"]["files"] = []
                elif state == "expired":
                    data["expires_at"] = data["server_time"] - 1
                route.fulfill(response=response, json=data)

            page.route("**/api/v1/requests/" + d.rid + "**", altered)
            page.get_by_role("button", name=re.compile("파일 변경.*검토")).click()
            expect(button(page, "한 번 허용")).to_be_enabled()
            state = "replaced"
            expect(page.get_by_text("검토 대상이 바뀌었거나", exact=False)).to_be_visible(
                timeout=9000
            )
            expect(button(page, "한 번 허용")).to_have_count(0)
            state = "missing"
            page.reload()
            expect(button(page, "한 번 허용")).to_be_disabled()
            expect(button(page, "거절")).to_be_enabled()
            state = "expired"
            page.reload()
            expect(page.get_by_text("기한이 지나 결정할 수 없습니다.")).to_be_visible()
            expect(button(page, "한 번 허용")).to_have_count(0)
            assert not submitted(calls)
            assert d.req()["state"] == "pending" and d.marker() == "first\n"
    finally:
        d.stop()


def test_draft_reflow_role_and_project_scope(lab, services, browser):
    project, _ = example(lab)
    other, _ = example(lab, "day")
    with browser.new_context(viewport=SMALL, has_touch=True) as context:
        page = context.new_page()
        sign(page, services.origin, lab.admin_secret)
        calls = traffic(page)
        expect(button(page, "PC 관리")).to_be_visible()
        expect(button(page, "설정")).to_be_visible()
        expect(button(page, "코드")).to_be_visible()
        projects = page.get_by_role("combobox", name="프로젝트 선택")
        projects.select_option(project)
        button(page, "실험").click()
        button(page, "새 묶음").click()
        name = page.get_by_role("textbox", name="묶음 이름")
        name.fill("첫 기준")
        button(page, "복제").click()
        case = page.get_by_role("combobox", name="case", exact=True)
        case.last.select_option("2")
        name.focus()
        page.set_viewport_size(DESKTOP)
        expect(name).to_be_focused()
        with page.expect_response(re.compile("/changes[?]"), timeout=9000):
            page.set_viewport_size(PHONE)
        expect(name).to_have_value("첫 기준")
        expect(name).to_be_focused()
        expect(case).to_have_count(2)
        expect(case.last).to_have_value("2")
        button(page, "순서와 명령 확인").click()
        page.set_viewport_size(DESKTOP)
        expect(button(page, "2건 등록")).to_have_count(1)
        projects.select_option(other)
        button(page, "새 묶음").click()
        expect(name).to_have_value("")
        expect(case).to_have_count(1)
        assert not submitted(calls)


def test_quick_citation_two_fields_and_project_separation(lab, services, browser):
    first = lab.project("P")
    second = lab.project("Q")
    rec = lab.pc.post(
        "/papers",
        lab.pc.view(first)["papers_version"],
        title="문장 검색 방법",
        edition={"label": "preprint v1", "stage": "사전 공개", "source": "test copy"},
    )
    with browser.new_context(viewport=SMALL, has_touch=True, is_mobile=True) as context:
        page = context.new_page()
        sign(page, services.origin, lab.mobile_secret)
        calls = traffic(page)
        projects = page.get_by_role("combobox", name="프로젝트 선택")
        projects.select_option(first)
        button(page, "논문").click()
        page.get_by_role("button", name=re.compile("문장 검색 방법")).click()
        page.get_by_text("P에 인용 추가", exact=True).click()
        equation = page.get_by_role("textbox", name="식", exact=True)
        reason = page.get_by_role("textbox", name="채택 이유", exact=True)
        equation.fill("2")
        reason.fill("표현 길이에 따른 편차")
        if browser.browser_type.name == "chromium":
            reason.press("ArrowLeft")
            caret = reason.evaluate("el => el.selectionStart")
            # Cover both the textarea and its outer ring at the navigation breakpoint.
            for start, bottom in [(216, 21), (217, 21), (238, 21), (239, 21), (238, 0)]:
                with inset_viewport(page, 900, 390, 47 if bottom else 0, bottom=bottom):
                    reason.evaluate(
                        "(el, y) => scrollBy(0, el.getBoundingClientRect().top - y)", start
                    )
                    page.set_viewport_size({"width": 901, "height": 390})
                    page.wait_for_function(
                        """([el, bottom]) => {
                            const r = el.getBoundingClientRect()
                            const css = getComputedStyle(el)
                            const pad = parseFloat(css.outlineWidth) + parseFloat(css.outlineOffset)
                            return pad > 0 && r.top >= pad && r.bottom + pad <= innerHeight - bottom
                        }""",
                        arg=[reason.element_handle(), bottom],
                    )
                    expect(reason).to_be_focused()
                    assert reason.evaluate("el => el.selectionStart") == caret
        page.set_viewport_size(DESKTOP)
        expect(reason).to_be_focused()
        expect(equation).to_have_value("2")
        expect(reason).to_have_value("표현 길이에 따른 편차")
        page.set_viewport_size(PHONE)
        with page.expect_event("dialog") as warning:
            page.once("dialog", lambda d: d.dismiss())
            button(page, "코드").tap()
        assert "계속 작성" in warning.value.message
        expect(reason).to_have_value("표현 길이에 따른 편차")
        expect(equation).to_have_value("2")
        assert not submitted(calls)
        button(page, "인용 임시 저장").tap()
        expect(button(page, "인용 확정")).to_be_disabled()
        expect(page.get_by_text("식 2", exact=True)).to_be_visible()
        recorded_reason = page.get_by_role("definition").filter(has_text="표현 길이에 따른 편차")
        expect(recorded_reason).to_be_visible()
        expect(recorded_reason).to_have_text("표현 길이에 따른 편차")
        projects.select_option(second)
        page.get_by_text("Q에 인용 추가", exact=True).click()
        expect(reason).to_have_value("")
        expect(equation).to_have_value("")
        assert rec["paper_id"] in page.url
        assert submitted(calls) == ["/projects/" + first + "/citations"]
        assert len(lab.pc.view(first)["citations"]) == 1
        assert not lab.pc.view(second)["citations"]


def test_comparison_session_version_and_pinned_reference(lab, services, browser):
    project, revision = example(lab)
    keys = lab.pc.post(
        f"/projects/{project}/batches", **batch_body(lab, project, revision, [1, 2])
    )["run_ids"]
    services.start("worker")
    wait_for(lab, keys[-1], {"succeeded"})
    clean_exit(lab, keys)
    with browser.new_context(viewport=PHONE, service_workers="block") as context:
        page = context.new_page()
        sign(page, services.origin, lab.mobile_secret)
        calls = traffic(page)
        state = "unavailable"

        def comparison(route):
            if state == "expired":
                route.fulfill(status=401, json={"code": "sign_in"})
            elif state == "unavailable":
                route.fulfill(status=503, json={"code": "busy"})
            elif state == "changed":
                response = route.fetch()
                data = response.json()
                data["target"]["version"] += 1
                route.fulfill(response=response, json=data)
            else:
                route.continue_()

        page.route("**/api/v1/compare?**", comparison)
        page.get_by_role("combobox", name="프로젝트 선택").select_option(project)
        button(page, "실험").click()
        row = page.get_by_role("button", name=re.compile("case 2"))
        expect(row).to_contain_text("조회 실패")
        state = "changed"
        status = page.get_by_role("combobox", name="실행 상태 필터")
        status.select_option("succeeded")
        row.click()
        expect(page.get_by_text("실행 기록이 바뀌어", exact=False)).to_be_visible()
        expect(page.get_by_text("−0.05", exact=True)).to_have_count(0)
        state = "current"
        expect(page.get_by_text("−0.05", exact=True)).to_be_visible(timeout=9000)
        page.go_back()
        expect(status).to_have_value("succeeded")
        baseline = page.get_by_role("combobox", name="비교 기준")
        baseline.select_option(keys[0])
        expect(row).to_contain_text("−0.05")
        row.click()
        expect(page.get_by_role("combobox", name="기준 실행")).to_have_value(keys[0])
        button(page, "실험").click()
        expect(baseline).to_have_value(keys[0])
        expect(status).to_have_value("succeeded")
        expect(row).to_contain_text("−0.05")
        if browser.browser_type.name == "chromium":
            with inset_viewport(page, 1024, 205, top=24, bottom=20):
                column = page.get_by_text("장치 · 시드", exact=True)
                column.evaluate("el => scrollBy(0, el.getBoundingClientRect().top + 40)")
                position = column.bounding_box()
                second = row.bounding_box()
                assert position and second and 24 <= position["y"] < second["y"]
            page.set_viewport_size(PHONE)
        state = "expired"
        button(page, "작업실 최신 상태 조회").click()
        expect(button(page, "로그인")).to_be_visible(timeout=2500)
        expect(row).to_have_count(0)
        expect(button(page, "새 묶음")).to_have_count(0)
        assert not submitted(calls)


def test_question_and_instruction_are_not_approval(lab, services, browser):
    d = Demo(lab)
    try:
        with browser.new_context(viewport=PHONE, has_touch=True, is_mobile=True) as context:
            page = context.new_page()
            sign(page, services.origin, lab.mobile_secret)
            calls = traffic(page)
            page.get_by_role("combobox", name="프로젝트 선택").select_option(d.p)
            button(page, "작업").tap()
            field = page.get_by_role("textbox", name="작업 지시")
            field.fill("한 번 허용")
            field.press("Enter")
            assert not submitted(calls)
            field.fill("/question")
            button(page, "작업 시작").tap()
            expect(page.get_by_role("heading", name="작업 기록")).to_be_visible()
            d.actor.tick()
            d.tid = d.c()["tasks"][0]["task_id"]
            r = d.waiting()
            assert r["kind"] == "question"
            page.get_by_role("button", name=re.compile("질문 · P")).tap(timeout=9500)
            expect(button(page, "한 번 허용")).to_have_count(0)
            expect(button(page, "거절")).to_have_count(0)
            submit = button(page, "답변 보내기")
            expect(submit).to_be_disabled()
            choice = page.get_by_role("radio", name="표 · 항목별 비교")
            choice.check()
            page.set_viewport_size(DESKTOP)
            expect(choice).to_be_checked()
            submit.press("Enter")
            expect(page.get_by_text("답변 기록", exact=True)).to_be_visible()
            question_id = d.rid
            proposed = d.waiting()
            assert proposed["kind"] == "file" and proposed["request_id"] != question_id
            assert proposed["state"] == "pending" and d.marker() == "first\n"
            assert submitted(calls) == [
                "/conversations/" + d.cid + "/tasks",
                "/questions/" + question_id + "/answer",
            ]
            d.choose("decline")
            d.until(lambda: d.c()["state"] == "idle")
            assert d.marker() == "first\n"
    finally:
        d.stop()
