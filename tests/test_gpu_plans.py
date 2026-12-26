"""Chrome exercises the real receipts with synthetic hardware and no worker service."""

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect
from test_gpu_recommend import enter, intercept_gpu

from airm.api import Boundary, build
from tests.test_gpu_plans import example
from tests.test_gpu_queue import Rig


def visible_center(element):
    assert element.evaluate("""button=>{
     button.scrollIntoView({block:"center"});
     const b=button.getBoundingClientRect();
     return b.height>=44 && b.top>=0 && b.bottom<=innerHeight &&
       [b.top+2,b.bottom-2].every(y=>button.contains(document.elementFromPoint(b.left+b.width/2,y)));
    }""")


def within_viewport(page):
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")


def test_t09_t10_t22_review_accept_lost_response_and_stop(lab, services, browser, monkeypatch):
    p, _, _ = example(lab, monkeypatch)
    pid = p["project_id"]
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 1280, "height": 850}, service_workers="block"
        ) as desktop,
        browser.new_context(
            viewport={"width": 375, "height": 780},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as mobile,
    ):
        pc = desktop.new_page()
        phone = mobile.new_page()
        errors = []
        requests = []
        for page in pc, phone:
            page.on("pageerror", lambda e: errors.append(str(e)))
            intercept_gpu(page, services.origin, api, pid, requests, lose_accept=page == phone)
        enter(pc, services, lab.admin_secret, pid)
        pc.get_by_text("GPU 학습 프로필", exact=False).first.click()
        pc.get_by_role("button", name="GPU 계획 켜기", exact=True).click()
        expect(pc.locator("body")).to_contain_text("이 서버의 GPU 계획 · 켜짐")
        pc.get_by_role("button", name="새 묶음").click()
        pc.get_by_label("mb", exact=True).select_option("4")
        pc.get_by_label("ga", exact=True).select_option("4")
        pc.get_by_text("GPU 설정 검토", exact=True).click()
        mode = pc.get_by_role("combobox", name="실행 방식", exact=True)
        mode.select_option("auto")
        expect(pc.get_by_text("등록한 코드나 프로필이 변경되었습니다.", exact=False)).to_have_count(
            0
        )
        pc.get_by_label("시험 횟수 상한").fill("3")
        pc.get_by_label("미측정 후보 시험 허용").check()
        device = pc.get_by_role("combobox", name="장치", exact=True)
        device.select_option("cpu")
        expect(pc.get_by_role("button", name="복제")).to_be_enabled()
        device.select_option("gpu")
        pc.get_by_text("GPU 설정 검토", exact=True).click()
        expect(mode).to_have_value("recommend")
        mode.select_option("auto")
        preview = pc.get_by_role("button", name="계획 미리보기", exact=True)
        expect(preview).to_be_disabled()
        pc.get_by_role("combobox", name="비교 기준", exact=True).select_option("")
        expect(pc.get_by_role("button", name="순서와 명령 확인")).to_be_disabled()
        expect(pc.get_by_role("button", name="복제")).to_be_disabled()
        expect(pc.get_by_label("시험 횟수 상한")).to_have_value("0")
        pc.get_by_label("시험 횟수 상한").fill("3")
        pc.get_by_label("미측정 후보 시험 허용").check()
        preview.click()
        save = pc.get_by_role("button", name="GPU 계획 초안 만들기")
        expect(save).to_be_visible()
        assert all(r.endswith("/gpu-preview") for r in requests)
        pc.get_by_label("시험 횟수 상한").fill("2")
        expect(save).to_have_count(0)
        expect(pc.get_by_label("미측정 후보 시험 허용")).not_to_be_checked()
        pc.get_by_label("미측정 후보 시험 허용").check()
        preview.click()
        save.evaluate("b=>{b.click();b.click()}")
        expect(pc.locator(".gpu-plan")).to_have_count(1)
        assert len([k for k in requests if k.endswith("/gpu-plans")]) == 1
        with lab.store.tx() as db:
            assert db.execute("SELECT state FROM gpu_plans").fetchone()["state"] == "draft"
            assert not db.execute("SELECT 1 FROM runs").fetchone()
        enter(phone, services, lab.mobile_secret, pid)
        for page, width in ((pc, 1280), (phone, 375)):
            expect(page.locator(".gpu-plan")).to_contain_text("수락 대기")
            page.locator(".gpu-plan > summary").click()
            card = page.locator(".gpu-plan")
            expect(card).to_contain_text("0 / 2건")
            expect(card).to_contain_text("미측정 시험 허용")
            card.screenshot(path=lab.path / f"accept-{width}.png")
            for name in ("GPU 계획 수락", "추가 실행 중지"):
                visible_center(card.get_by_role("button", name=name, exact=True))
            page.screenshot(path=lab.path / f"decision-{width}.png")
            card.get_by_text("원안 명령·변경 전후·승인 범위").click()
            expect(card).to_contain_text("adapter.py")
            within_viewport(page)
        expect(phone.get_by_role("button", name="GPU 계획 끄기")).to_have_count(0)
        accept = phone.get_by_role("button", name="GPU 계획 수락", exact=True)
        accept.evaluate("b=>{b.click();b.click()}")
        expect(phone.locator(".gpu-plan")).to_contain_text("배정 준비", timeout=12000)
        expect(pc.locator(".gpu-plan")).to_contain_text("배정 준비", timeout=12000)
        expect(pc.get_by_role("button", name="GPU 계획 수락")).to_have_count(0)
        phone.reload()
        expect(phone.locator(".gpu-plan")).to_contain_text("배정 준비")
        assert len([k for k in requests if k.endswith("/accept")]) == 1
        assert not any(k.endswith("/batches") for k in requests)
        if not pc.locator(".gpu-plan[open]").count():
            pc.locator(".gpu-plan > summary").click()
        pc.get_by_role("button", name="추가 실행 중지", exact=True).click()
        expect(phone.locator(".gpu-plan > summary")).to_contain_text(
            "추가 실행 중지", timeout=12000
        )
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM runs").fetchone()
            assert [
                r["state"]
                for r in db.execute("SELECT state FROM gpu_plan_history ORDER BY version")
            ] == ["draft", "pending", "stopped"]
        if not pc.locator(".gpu-plan[open]").count():
            pc.locator(".gpu-plan > summary").click()
        pc.get_by_role("button", name="원안으로 새 조건 작성").click()
        expect(pc.get_by_label("mb", exact=True)).to_have_value("4")
        pc.get_by_text("GPU 설정 검토", exact=True).click()
        pc.get_by_role("combobox", name="실행 방식", exact=True).select_option("reproduce")
        pc.get_by_role("button", name="계획 미리보기").click()
        pc.get_by_role("button", name="GPU 계획 초안 만들기").click()
        expect(pc.locator(".gpu-plan")).to_have_count(2)
        with lab.store.tx() as db:
            first, next_plan = db.execute("SELECT * FROM gpu_plans ORDER BY rowid").fetchall()
            assert (
                next_plan["prior_plan_id"] == first["gpu_plan_id"] and next_plan["state"] == "draft"
            )
            assert (
                next_plan["policy"]["max_probes"] == 0
                and next_plan["policy"]["mode"] == "reproduce"
            )
            assert not db.execute("SELECT 1 FROM runs").fetchone()
        assert not errors


def test_t11_t13_t22_probe_evidence_and_cost(lab, services, browser, monkeypatch):
    rig = Rig(lab, monkeypatch)
    p = rig.run()
    assert p["state"] == "completed"
    pid = p["project_id"]
    for width in (1280, 390, 375, 320):
        with browser.new_context(
            viewport={"width": width, "height": 820},
            has_touch=width < 600,
            is_mobile=width < 600,
            service_workers="block",
        ) as context:
            page = context.new_page()
            errors = []
            comparisons = []
            page.on("pageerror", lambda e, items=errors: items.append(str(e)))
            page.on(
                "request",
                lambda r, items=comparisons: items.append(r.url) if "/compare?" in r.url else None,
            )
            enter(
                page,
                services,
                lab.admin_secret if width > 600 else lab.mobile_secret,
                pid,
            )
            expect(page.get_by_label("비교 기준").locator("option")).to_have_count(2)
            expect(page.locator(".run-row")).to_have_count(4)
            expect(page.locator(".run-row").filter(has_text="비교 제외")).to_have_count(3)
            page.locator(".gpu-plan > summary").click()
            plan = page.locator(".gpu-plan")
            expect(plan).to_contain_text("시험 4.8초")
            expect(plan).to_contain_text("실행 본문 1.6초")
            expect(plan).to_contain_text("첫 갱신 제외")
            expect(plan).not_to_contain_text("계획 전체 처리량")
            selected = plan.locator(".gpu-candidate").last
            selected.get_by_text("배정 근거와 예측 오차").click()
            expect(selected.get_by_text("시험 처리량으로 예상한", exact=False)).to_be_visible()
            expect(selected).to_contain_text("첫 갱신의 추가 비용")
            selected.get_by_text("배정 근거와 예측 오차").click()
            expect(plan).to_contain_text("성공한 본 실행 1.6초")
            expect(plan).to_contain_text("시험 통과 최대 배치 4")
            plan.get_by_role("button", name="상태 이력 조회").click()
            expect(plan.locator("ol li")).to_have_count(len(p["history"]))
            within_viewport(page)
            plan.screenshot(path=lab.path / f"cost-{width}.png")
            plan.get_by_role("button", name="실행 상세").first.click()
            expect(page.get_by_text("시험 통과", exact=True)).to_be_visible()
            expect(
                page.get_by_text("사전 시험은 성능 비교와 가설 판정에서 제외됩니다.")
            ).to_be_visible()
            expect(page.get_by_role("button", name="새 ID로 재실행")).to_have_count(0)
            within_viewport(page)
            assert not comparisons and not errors


def test_t22_offline_and_hidden_drafts_are_read_again(lab, services, browser, monkeypatch):
    from tests.test_gpu_plans import decision, draft, enable

    p, row, profile = example(lab, monkeypatch)
    pid = p["project_id"]
    enable(lab)
    for width in (390, 320):
        d = draft(lab, p, row, profile)
        with browser.new_context(
            viewport={"width": width, "height": 720},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as context:
            page = context.new_page()
            writes = []

            def no_decision(route, requests=writes):
                requests.append(route.request.method)
                route.abort()

            page.route("**/gpu-plans/*/accept", no_decision)
            page.route("**/gpu-plans/*/stop", no_decision)
            enter(page, services, lab.mobile_secret, pid)
            plan = page.locator(".gpu-plan").first
            plan.locator("> summary").click()
            accept = plan.get_by_role("button", name="GPU 계획 수락", exact=True)
            stop = plan.get_by_role("button", name="추가 실행 중지", exact=True)
            for button in (accept, stop):
                visible_center(button)
            within_viewport(page)
            page.screenshot(path=lab.path / f"decision-{width}.png")
            if width == 390:
                context.set_offline(True)
                expect(accept).to_have_count(0)
            else:
                accept.evaluate("""b=>{
                    Object.defineProperty(document,"hidden",{value:true,configurable:true});
                    b.click(); document.dispatchEvent(new Event("visibilitychange"));
                }""")
                expect(accept).to_have_count(0)
            decision(lab.pc, d, "stop", code=200)
            if width == 390:
                context.set_offline(False)
            else:
                page.evaluate(
                    """()=>{delete document.hidden;document.dispatchEvent(new Event("visibilitychange"))}"""
                )
            expect(plan.locator("> summary")).to_contain_text("추가 실행 중지")
            expect(accept).to_have_count(0)
            assert not writes
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs").fetchone()


def test_t22_late_preview_cannot_change_edited_condition(lab, services, browser, monkeypatch):
    from tests.test_gpu_plans import enable

    p, _, _ = example(lab, monkeypatch)
    pid = p["project_id"]
    enable(lab)
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 390, "height": 780},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as context,
    ):
        page = context.new_page()
        requests = []
        intercept_gpu(page, services.origin, api, pid, requests)
        enter(page, services, lab.mobile_secret, pid)
        page.get_by_role("button", name="새 묶음").click()
        page.get_by_label("mb", exact=True).select_option("4")
        page.get_by_label("ga", exact=True).select_option("4")
        page.get_by_text("GPU 설정 검토", exact=True).click()
        # Hold a real completed response in the browser, after request processing.
        page.evaluate("""()=>{
          const original=window.fetch.bind(window)
          window.fetch=async(...args)=>{
            const response=await original(...args);
            if(String(args[0]).endsWith("/gpu-preview")){
              const body=await response.text();
              await new Promise(resolve=>{
                window.releasePreview=resolve;
                document.body.dataset.previewReady='true';
              });
              return new Response(body,{status:response.status,headers:response.headers});
            }
            return response;
          }
        }""")
        page.get_by_role("button", name="추천 계산", exact=True).click()
        expect(page.locator("body")).to_have_attribute("data-preview-ready", "true")
        page.get_by_label("시드", exact=True).fill("888")
        expect(page.get_by_role("button", name="추천 계산", exact=True)).to_be_enabled()
        page.evaluate("()=>window.releasePreview()")
        page.evaluate(
            "()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done())))"
        )
        expect(page.get_by_label("GPU 후보와 예산")).to_have_count(0)
        assert len(requests) == 1 and requests[0].endswith("/gpu-preview")
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM runs").fetchone()
            assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()


def test_t10_cancel_queued_attempt_stops_parent(lab, services, browser, monkeypatch):
    rig = Rig(lab, monkeypatch)
    for _ in range(3):
        rig.s.gpu.advance()
    assert rig.view()["attempts"][0]["state"] == "queued"
    with browser.new_context(
        viewport={"width": 320, "height": 740},
        is_mobile=True,
        has_touch=True,
        service_workers="block",
    ) as context:
        page = context.new_page()
        enter(page, services, lab.mobile_secret, rig.p["project_id"])
        page.locator(".run-row").first.click()
        messages = []

        def consent(dialog):
            messages.append(dialog.message)
            dialog.accept()

        page.once("dialog", consent)
        button = page.get_by_role("button", name="실행 취소 및 GPU 계획 중지")
        button.tap()
        expect(button).to_have_count(0)
        assert len(messages) == 1 and "남은 시험과 본 실행도 중지" in messages[0]
    rig.s.tick()
    p = rig.view()
    assert p["state"] == "stopped" and p["attempts"][0]["state"] == "cancelled" and not rig.starts


def test_t09_receipt_commits_after_first_snapshot(lab, services, browser, monkeypatch):
    from tests.support import API
    from tests.test_gpu_plans import draft, enable

    p, row, profile = example(lab, monkeypatch)
    pid = p["project_id"]
    enable(lab)
    d = draft(lab, p, row, profile)
    pending = []
    order = []
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 375, "height": 780},
            has_touch=True,
            is_mobile=True,
            service_workers="block",
        ) as context,
    ):
        page = context.new_page()

        def delay(route):
            r = route.request
            headers = {
                k: v
                for k, v in r.all_headers().items()
                if k in ("origin", "cookie", "x-csrf-token", "content-type")
            }
            pending.append((r.url.removeprefix(services.origin), headers, r.post_data_buffer))
            order.append("accept")
            route.abort("failed")

        def receipt(route):
            assert order[-1] == "snapshot"
            path, headers, body = pending.pop()
            assert api.post(path, content=body, headers=headers).status_code == 202
            order.append("lookup")
            route.continue_()

        page.route(services.origin + API + "/gpu-plans/" + d["gpu_plan_id"] + "/accept", delay)
        page.route(services.origin + API + "/operations/*", receipt)
        enter(page, services, lab.mobile_secret, pid)
        page.on(
            "request",
            lambda r: order.append("snapshot") if "/snapshot?" in r.url else None,
        )
        page.locator(".gpu-plan > summary").click()
        page.get_by_role("button", name="GPU 계획 수락", exact=True).tap()
        expect(page.locator(".gpu-plan")).to_contain_text("배정 준비", timeout=12000)
        assert order[order.index("accept") :][:4] == [
            "accept",
            "snapshot",
            "lookup",
            "snapshot",
        ]
        assert not pending and order.count("accept") == 1
        assert not page.evaluate("sessionStorage.getItem('airm.pending')")
        assert lab.pc.get("/gpu-plans/" + d["gpu_plan_id"])["issued"] == 0


def test_t22_registration_elsewhere_never_swaps_an_open_policy(lab, services, browser, monkeypatch):
    from airm.common import decode
    from tests.test_gpu_planner import register_profile
    from tests.test_gpu_plans import ROOT, enable

    p, row, profile = example(lab, monkeypatch)
    pid = p["project_id"]
    enable(lab)
    with browser.new_context(
        viewport={"width": 375, "height": 780},
        has_touch=True,
        is_mobile=True,
        service_workers="block",
    ) as context:
        page = context.new_page()
        enter(page, services, lab.mobile_secret, pid)
        page.get_by_role("button", name="새 묶음").click()
        page.get_by_text("GPU 설정 검토", exact=True).click()
        mode = page.get_by_role("combobox", name="실행 방식", exact=True)
        mode.select_option("auto")
        limit = page.get_by_label("시험 횟수 상한")
        opt = page.get_by_label("미측정 후보 시험 허용")
        pair = page.get_by_label("16×1", exact=True)
        pair.uncheck()
        limit.fill("3")
        opt.check()
        selector = page.get_by_role("combobox", name="프로필", exact=True)
        expect(selector).to_have_value(profile)
        spec = decode((ROOT / "profile.example.json").read_bytes())
        extra = register_profile(lab, p, row, spec | {"ram_b": spec["ram_b"] + 1024})
        # Keep this editor open while the ordinary cross-device poll reads the new version.
        expect(selector.locator("option")).to_have_count(2, timeout=12000)
        expect(selector).to_have_value(profile)
        expect(pair).not_to_be_checked()
        expect(mode).to_have_value("auto")
        expect(limit).to_have_value("3")
        expect(opt).to_be_checked()
        info = next(
            x for x in lab.pc.view(pid)["project"]["gpu_profiles"] if x["profile_id"] == profile
        )
        lab.pc.post("/gpu-profiles/" + profile + "/retire", info["version"])
        expect(page.get_by_text("선택한 프로필이 폐기됐습니다.", exact=False)).to_be_visible(
            timeout=12000
        )
        expect(selector).to_have_value("")
        selector.select_option(extra["profile_id"])
        expect(mode).to_have_value("recommend")
        mode.select_option("auto")
        expect(limit).to_have_value("0")
        expect(opt).not_to_be_checked()
        expect(pair).to_be_checked()
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()


def test_t14_t22_from_start_requires_selection_and_review(lab, services, browser, monkeypatch):
    from tests.test_gpu_plans import enable

    p, _, _ = example(lab, monkeypatch)
    pid = p["project_id"]
    enable(lab)
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 320, "height": 740},
            is_mobile=True,
            has_touch=True,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        writes = []
        intercept_gpu(page, services.origin, api, pid, writes)
        enter(page, services, lab.mobile_secret, pid)
        page.get_by_role("button", name="새 묶음").click()
        page.get_by_label("mb", exact=True).select_option("4")
        page.get_by_label("ga", exact=True).select_option("4")
        page.get_by_role("combobox", name="비교 기준", exact=True).select_option("")
        page.get_by_text("GPU 설정 검토", exact=True).click()
        mode = page.get_by_role("combobox", name="실행 방식", exact=True)
        mode.select_option("auto")
        repeat = page.get_by_label("CUDA 메모리 부족 시 처음부터 1회 재시도")
        expect(repeat).not_to_be_checked()
        repeat.check()
        mode.select_option("reproduce")
        expect(repeat).to_have_count(0)
        mode.select_option("auto")
        expect(repeat).not_to_be_checked()
        repeat.check()
        for pair in ("1×16", "2×8", "8×2", "16×1"):
            page.get_by_label(pair, exact=True).uncheck()
        expect(repeat).not_to_be_checked()
        expect(repeat).to_be_disabled()
        page.get_by_label("2×8", exact=True).check()
        page.get_by_label("시험 횟수 상한").fill("2")
        page.get_by_label("미측정 후보 시험 허용").check()
        repeat.check()
        page.get_by_role("button", name="계획 미리보기", exact=True).click()
        page.get_by_role("button", name="GPU 계획 초안 만들기").click()
        plan = page.locator(".gpu-plan")
        plan.locator("summary").first.click()
        expect(plan).to_contain_text("처음부터 재시도 최대 1건")
        expect(plan).to_contain_text("발급 0 / 4건")
        plan.screenshot(path=lab.path / "retry-consent-320.png")
        within_viewport(page)
        button = plan.get_by_role("button", name="GPU 계획 수락")
        visible_center(button)
        button.tap()
        expect(plan).to_contain_text("배정 준비")
        with lab.store.tx() as db:
            planrow = db.execute("SELECT policy_json, grant_json FROM gpu_plans").fetchone()
            assert (
                planrow["policy"]["max_extra_runs"] == 1
                and planrow["policy"]["reuse"] == "from_start"
            )
            assert planrow["grant"]["max_starts"] == 4
            assert not db.execute("SELECT 1 FROM runs").fetchone()
        assert sum(w.endswith("/accept") for w in writes) == 1


def test_t14_t16_t22_both_attempts_remain_visible(lab, services, browser, monkeypatch):
    from tests.test_gpu_recovery import advance_clock, exercised, stop_on_cooling

    rig = exercised(lab, monkeypatch, jump=True)
    rig.run(until=stop_on_cooling)
    with monkeypatch.context() as clock:
        advance_clock(clock, 31)
        p = rig.run()
    assert p["state"] == "completed"
    for width in (1280, 390, 375, 320):
        with browser.new_context(
            viewport={"width": width, "height": 820},
            has_touch=width < 600,
            is_mobile=width < 600,
            service_workers="block",
        ) as ctx:
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            enter(
                page,
                services,
                lab.mobile_secret if width < 600 else lab.admin_secret,
                p["project_id"],
            )
            page.locator(".gpu-plan > summary").click()
            plan = page.locator(".gpu-plan")
            expect(plan).to_contain_text("발급 4 / 4건")
            expect(plan).to_contain_text("CUDA 메모리 부족 확인 · 역전파")
            expect(plan).to_contain_text("외부 점유 증가 최대")
            expect(plan).to_contain_text("4. 재시도 · 2 × 8")
            expect(plan).to_contain_text("이전 실패 실행 " + rig.starts[2])
            expect(plan).to_contain_text("성공한 본 실행 1.6초")
            expect(plan).to_contain_text("시험 3.2초")
            expect(plan.get_by_role("button", name="실행 상세")).to_have_count(4)
            plan.screenshot(path=lab.path / f"retried-{width}.png")
            within_viewport(page)
            plan.get_by_role("button", name="실행 상세").nth(2).click()
            summary = page.get_by_label("전체 실행 GPU 요약")
            expect(summary).to_contain_text("역전파")
            expect(summary).to_contain_text("512.0 MiB")
            expect(summary).to_contain_text("모의")
            expect(page.get_by_role("button", name="새 ID로 재실행")).to_have_count(0)
            within_viewport(page)
            assert not errors


def test_t21_t22_damaged_measurement_is_local_to_one_attempt(lab, services, browser, monkeypatch):
    rig = Rig(lab, monkeypatch)
    p = rig.run()
    assert p["state"] == "completed"
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_observations SET details_json=json_set(details_json,'$.report.throughput','broken') WHERE run_id=?",
            (rig.starts[0],),
        )
    with browser.new_context(
        viewport={"width": 320, "height": 820},
        is_mobile=True,
        has_touch=True,
        service_workers="block",
    ) as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        enter(page, services, lab.mobile_secret, p["project_id"])
        page.locator(".gpu-plan > summary").click()
        plan = page.locator(".gpu-plan")
        expect(plan).to_contain_text("관측 기록을 확인할 수 없어 측정값을 제외했습니다.")
        expect(plan).to_contain_text("성공한 본 실행 1.6초")
        expect(plan.get_by_role("button", name="실행 상세")).to_have_count(4)
        plan.get_by_role("button", name="실행 상세").first.click()
        expect(page.get_by_label("전체 실행 GPU 요약")).to_contain_text(
            "종료 시점의 관측과 달라 측정값을 제외했습니다."
        )
        within_viewport(page)
        assert not errors


def test_t17_t22_checkpoint_consent_is_separate_from_restart(lab, services, browser, monkeypatch):
    from tests.test_gpu_plans import enable
    from tests.test_gpu_resume import L3

    p, _, _ = example(lab, monkeypatch, props=L3)
    pid = p["project_id"]
    enable(lab)
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 320, "height": 740},
            is_mobile=True,
            has_touch=True,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        writes = []
        intercept_gpu(page, services.origin, api, pid, writes)
        enter(page, services, lab.mobile_secret, pid)
        page.get_by_role("button", name="새 묶음").click()
        page.get_by_label("mb", exact=True).select_option("4")
        page.get_by_label("ga", exact=True).select_option("4")
        page.get_by_role("combobox", name="비교 기준", exact=True).select_option("")
        page.get_by_text("GPU 설정 검토", exact=True).click()
        mode = page.get_by_role("combobox", name="실행 방식", exact=True)
        mode.select_option("auto")
        choice = page.get_by_label("4회 갱신 후 저장하고 한 번 재개")
        expect(page.get_by_label("CUDA 메모리 부족 시 처음부터 1회 재시도")).to_have_count(0)
        expect(choice).not_to_be_checked()
        choice.check()
        mode.select_option("reproduce")
        expect(choice).to_have_count(0)
        mode.select_option("auto")
        expect(choice).not_to_be_checked()
        page.get_by_label("시험 횟수 상한").fill("2")
        page.get_by_label("미측정 후보 시험 허용").check()
        choice.check()
        page.get_by_role("button", name="계획 미리보기", exact=True).click()
        page.get_by_role("button", name="GPU 계획 초안 만들기").click()
        plan = page.locator(".gpu-plan")
        plan.locator("summary").first.click()
        expect(plan).to_contain_text("저장 후 재개 최대 1건")
        expect(plan).to_contain_text("추가 VRAM 256.0 MiB")
        expect(plan).to_contain_text("발급 0 / 4건")
        plan.screenshot(path=lab.path / "checkpoint-320.png")
        within_viewport(page)
        accept = plan.get_by_role("button", name="GPU 계획 수락")
        visible_center(accept)
        accept.tap()
        expect(plan).to_contain_text("배정 준비")
        with lab.store.tx() as db:
            saved = db.execute("SELECT policy_json,grant_json FROM gpu_plans").fetchone()
            assert saved["grant"]["checkpoint"]["pause_at"] == 4
            assert (
                saved["policy"]["reuse"] == "checkpoint" and saved["policy"]["max_extra_runs"] == 1
            )
            assert not db.execute("SELECT 1 FROM runs").fetchone()
        assert sum(w.endswith("/accept") for w in writes) == 1


def test_t17_t22_resumed_attempts_remain_separate(lab, services, browser, monkeypatch):
    from tests.test_gpu_resume import prepared

    rig = prepared(lab, monkeypatch)
    p = rig.run()
    assert p["state"] == "completed"
    old, latest = p["attempts"][-2:]
    for width in (1280, 390, 375, 320):
        with browser.new_context(
            viewport={"width": width, "height": 820},
            is_mobile=width < 600,
            has_touch=width < 600,
            service_workers="block",
        ) as ctx:
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            enter(
                page,
                services,
                lab.mobile_secret if width < 600 else lab.admin_secret,
                p["project_id"],
            )
            page.locator(".gpu-plan > summary").click()
            plan = page.locator(".gpu-plan")
            expect(plan).to_contain_text("협력 저장 후 종료")
            expect(plan).to_contain_text("갱신 5~10회")
            expect(plan).to_contain_text("연속 10회 갱신")
            expect(plan).to_contain_text("재개 직후 첫 갱신 시간도 포함합니다.")
            expect(plan).to_contain_text("저장 후 종료 1.6초")
            expect(plan).to_contain_text("재개 구간 첫 갱신 포함")
            expect(plan).to_contain_text("150 ms")
            expect(plan).to_contain_text("실행 본문 1.6초")
            expect(plan).not_to_contain_text("이전 실패 실행")
            plan.get_by_text("복원 원본", exact=False).first.click()
            expect(plan.get_by_text(old["run_id"], exact=True)).to_be_visible()
            expect(plan.get_by_text(latest["manifest_hash"], exact=True)).to_be_visible()
            within_viewport(page)
            plan.screenshot(path=lab.path / f"resumed-{width}.png")
            plan.get_by_role("button", name="실행 상세").last.click()
            summary = page.get_by_label("전체 실행 GPU 요약")
            summary.get_by_text("저장 세대", exact=False).click()
            expect(summary).to_contain_text("이 실행의 갱신 5~10회")
            expect(summary).to_contain_text(latest["measurement"]["checkpoint"]["manifest_hash"])
            within_viewport(page)
            assert not errors


def test_t17_t21_t22_skip_unconfirmed_combined_speed(lab, services, browser, monkeypatch):
    from tests.test_gpu_resume import prepared

    rig = prepared(lab, monkeypatch)
    p = rig.run()
    assert p["attempts"][-1]["measurement"]["combined"]
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_plan_history SET detail_json=json_remove(detail_json,'$.consent_hash') WHERE gpu_plan_id=? AND version=2",
            (rig.key,),
        )
    with browser.new_context(
        viewport={"width": 320, "height": 780},
        is_mobile=True,
        has_touch=True,
        service_workers="block",
    ) as ctx:
        page = ctx.new_page()
        enter(page, services, lab.mobile_secret, p["project_id"])
        page.locator(".gpu-plan > summary").click()
        plan = page.locator(".gpu-plan")
        expect(plan).to_contain_text("합산 처리량을 제외했습니다.")
        expect(plan).not_to_contain_text("연속 10회 갱신")
        expect(plan).to_contain_text("갱신 5~10회")
        expect(plan.get_by_role("button", name="실행 상세")).to_have_count(4)
        within_viewport(page)


@pytest.mark.parametrize(
    "case,cap", [("fixed", 1), ("automatic", 3), ("checkpoint", 3), ("save", 3), ("shrink", 3)]
)
def test_t17_t18_t22_t23_pc_grant_and_stop_without_worker(
    lab, services, browser, monkeypatch, case, cap
):
    """Exercise the manual PC flow with a device double. Never issue a CUDA job."""
    import shutil

    import manual_cuda_plan as pc

    from airm import devices, gpu_plans, research, units
    from airm.catalog import register_root
    from tests.test_gpu_planner import register_profile
    from tests.test_gpu_plans import enable
    from tests.test_gpu_transformer import DEVICE, UUID

    root = lab.path / "masked"
    root.mkdir()
    shutil.copyfile(pc.EXAMPLE / "adapter.py", root / "adapter.py")
    config, profile = pc.recipe(root, lab.path / "unused", UUID)
    assert config.research is not None
    config.research.venv = None
    if case in {"checkpoint", "save", "shrink"}:
        profile.update(level="L3", restart="checkpoint")
        if case != "shrink":
            profile.update(pairs=[[1, 16]])

    environment = research.environment
    monkeypatch.setattr(
        research,
        "environment",
        lambda spec: environment(spec) | {"versions": {"torch": "2.16.0+cu132", "numpy": "2.5.5"}},
    )
    monkeypatch.setattr(units, "units", set)
    monkeypatch.setattr(units, "start", lambda *a: pytest.fail("no services"))
    monkeypatch.setattr(devices, "probe", lambda *a, **kw: DEVICE.copy())
    pid = lab.pc.register(register_root(lab.store, config))
    rid = lab.pc.revision(pid)
    project = lab.pc.view(pid)["project"]
    profile_id = register_profile(lab, project, {"revision_id": rid}, profile)["profile_id"]
    enable(lab)
    with TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api:
        page = pc.pc_session(browser, lab, services)
        posts = []
        intercept_gpu(page, services.origin, api, pid, posts)
        key, card = pc.proposal(page, lab, (pid, rid, profile_id), case, None, cap, UUID)
        assert posts.count(pc.API + f"/gpu-plans/{key}/accept") == 1
        page.reload()
        page.get_by_label("프로젝트 선택").select_option(pid)
        pc.button(page, "실험").click()
        card.locator(":scope > summary").click()
        expect(card).to_contain_text("배정 준비")
        expect(pc.button(card, "GPU 계획 수락")).to_have_count(0)
        for width in (1280, 390, 375, 320):
            page.set_viewport_size({"width": width, "height": 840})
            visible_center(pc.button(card, "추가 실행 중지"))
            within_viewport(page)
        pc.button(card, "추가 실행 중지").click()
        expect(card.locator(":scope > summary")).to_contain_text("추가 실행 중지")
        assert posts.count(pc.API + f"/gpu-plans/{key}/accept") == 1
        plan = lab.pc.get(f"/gpu-plans/{key}")
        assert plan["state"] == "stopped" and plan["reason"] == "gpu_user_stop"
        assert plan["issued"] == 0 and not plan["attempts"]
        with lab.store.tx() as db:
            assert not db.execute("select 1 from runs").fetchone()
            assert not db.execute("select 1 from gpu_attempts").fetchone()
            gpu_plans.check_records(db)
        page.close()


def test_t18_t22_separate_simulated_consent(lab, services, browser, monkeypatch):
    from tests.test_gpu_plans import enable
    from tests.test_gpu_resume import L3

    p, _, _ = example(lab, monkeypatch, props=L3)
    pid = p["project_id"]
    enable(lab)
    with (
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
        browser.new_context(
            viewport={"width": 320, "height": 800},
            is_mobile=True,
            has_touch=True,
            service_workers="block",
        ) as ctx,
    ):
        page = ctx.new_page()
        writes = []
        intercept_gpu(page, services.origin, api, pid, writes)
        enter(page, services, lab.mobile_secret, pid)
        page.get_by_role("button", name="새 묶음").click()
        page.get_by_label("mb", exact=True).select_option("4")
        page.get_by_label("ga", exact=True).select_option("4")
        page.get_by_role("combobox", name="비교 기준", exact=True).select_option("")
        page.get_by_text("GPU 설정 검토", exact=True).click()
        mode = page.get_by_role("combobox", name="실행 방식", exact=True)
        mode.select_option("auto")
        page.get_by_label("시험 횟수 상한").fill("2")
        page.get_by_label("미측정 후보 시험 허용").check()
        control = page.get_by_role("combobox", name="모의 실행 중 조절")
        expect(control).to_have_count(0)
        preview = page.get_by_role("button", name="계획 미리보기", exact=True)
        draft = page.get_by_role("button", name="GPU 계획 초안 만들기")
        preview.click()
        expect(control).to_have_value("off")
        control.select_option("shrink_next")
        expect(draft).to_have_count(0)
        from airm import devices, gpu_profiles

        for choice in ("save_and_exit", "shrink_next"):
            expect(control.locator(f'option[value="{choice}"]')).to_be_disabled()
        inspect = gpu_profiles.inspect_context
        with monkeypatch.context() as local:
            local.setattr(
                gpu_profiles,
                "inspect_context",
                lambda *a, **kw: inspect(*a, **kw) | {"level": "L0"},
            )
            preview.click()
            expect(page.get_by_role("alert")).to_be_visible()
            for choice in ("save_and_exit", "shrink_next"):
                expect(control.locator(f'option[value="{choice}"]')).to_be_disabled()
            expect(draft).to_have_count(0)
            control.select_option("off")
            expect(control).to_have_count(0)
        preview.click()
        expect(control).to_have_value("off")
        control.select_option("shrink_next")
        device = devices.probe
        with monkeypatch.context() as local:
            local.setattr(
                devices, "probe", lambda *a, **kw: device(*a, **kw) | {"source": "measured"}
            )
            preview.click()
            expect(
                page.get_by_role("alert").filter(has_text="도중 조절은 모의 장치")
            ).to_be_visible()
            expect(control.locator('option[value="save_and_exit"]')).to_be_disabled()
            expect(control.locator('option[value="shrink_next"]')).to_be_disabled()
            expect(draft).to_have_count(0)
        checkbox = page.get_by_label("4회 갱신 후 저장하고 한 번 재개")
        expect(checkbox).to_be_disabled()
        control.select_option("off")
        expect(control).to_have_count(0)
        expect(checkbox).to_be_enabled()
        preview.click()
        control.select_option("shrink_next")
        mode.select_option("reproduce")
        expect(control).to_have_count(0)
        mode.select_option("auto")
        page.get_by_label("시험 횟수 상한").fill("2")
        page.get_by_label("미측정 후보 시험 허용").check()
        preview.click()
        expect(control).to_have_value("off")
        control.select_option("save_and_exit")
        expect(draft).to_have_count(0)
        preview.click()
        draft.click()
        plan = page.locator(".gpu-plan")
        plan.locator("summary").first.click()
        expect(plan).to_contain_text("모의 도중 조절 최대 1회")
        expect(plan).to_contain_text("요청 없이 계속되면 추가 실행은 없습니다.")
        expect(plan).not_to_contain_text("본 실행은 4회 갱신 후 종료합니다.")
        expect(plan).to_contain_text("저장 후 재개 최대 1건")
        within_viewport(page)
        plan.screenshot(path=lab.path / "online-consent-320.png")
        with lab.store.tx() as db:
            saved = db.execute("SELECT policy_json,state,grant_json FROM gpu_plans").fetchone()
            assert saved["state"] == "draft" and saved["policy"]["online_change"]
            assert saved["grant"]["online"]["action"] == "save_and_exit"
            assert not db.execute("SELECT 1 FROM runs").fetchone()


def test_t18_t22_segments_are_visible_in_plan_and_run(lab, services, browser, monkeypatch):
    from tests.test_gpu_online import SHRINK, pressure_plan

    p = pressure_plan(lab, monkeypatch, SHRINK).run()
    assert p["state"] == "completed"
    for width in (1280, 390, 375, 320):
        with browser.new_context(
            viewport={"width": width, "height": 850},
            is_mobile=width < 600,
            has_touch=width < 600,
            service_workers="block",
        ) as ctx:
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            enter(
                page,
                services,
                lab.mobile_secret if width < 600 else lab.admin_secret,
                p["project_id"],
            )
            page.locator(".gpu-plan > summary").click()
            plan = page.locator(".gpu-plan")
            expect(plan).to_contain_text("모의 도중 조절 최대 1회")
            expect(plan).to_contain_text("3회차부터 축소")
            expect(plan).to_contain_text("1~2회 · 4 × 4 · 32개 샘플")
            expect(plan).to_contain_text("3~10회 · 2 × 8 · 128개 샘플")
            within_viewport(page)
            plan.locator(".gpu-candidate").last.screenshot(path=lab.path / f"segments-{width}.png")
            plan.get_by_role("button", name="실행 상세").last.click()
            summary = page.get_by_label("전체 실행 GPU 요약")
            expect(summary).to_contain_text("3회차부터 축소")
            expect(summary).to_contain_text("3~10회 · 2 × 8 · 128개 샘플")
            within_viewport(page)
            assert not errors


def test_t18_t22_unknown_response_has_no_applied_label(lab, services, browser, monkeypatch):
    from tests.test_gpu_online import SHRINK, pressure_plan

    p = pressure_plan(lab, monkeypatch, SHRINK, acknowledge=False).run()
    assert p["state"] == "review"
    with browser.new_context(
        viewport={"width": 320, "height": 850},
        is_mobile=True,
        has_touch=True,
        service_workers="block",
    ) as ctx:
        page = ctx.new_page()
        enter(page, services, lab.mobile_secret, p["project_id"])
        page.locator(".gpu-plan > summary").click()
        plan = page.locator(".gpu-plan")
        evidence = plan.get_by_label("모의 도중 조절")
        expect(evidence).to_contain_text("적용 여부와 처리량을 확정하지 않았습니다.")
        expect(evidence).not_to_contain_text("회차부터 축소")
        expect(plan.locator(".gpu-candidate").last).to_contain_text("처리량 미확정")
        within_viewport(page)


@pytest.mark.parametrize("save", [False, True])
def test_t18_t22_save_is_conditional_on_pressure(lab, services, browser, monkeypatch, save):
    from tests.test_gpu_online import SAVE, pressure_plan
    from tests.test_gpu_resume import L3

    rig = (
        pressure_plan(lab, monkeypatch, SAVE)
        if save
        else Rig(lab, monkeypatch, policy=SAVE, profile=L3)
    )
    p = rig.run()
    assert p["state"] == "completed" and len(rig.starts) == (4 if save else 3)
    with browser.new_context(
        viewport={"width": 320, "height": 850},
        is_mobile=True,
        has_touch=True,
        service_workers="block",
    ) as ctx:
        page = ctx.new_page()
        enter(page, services, lab.mobile_secret, p["project_id"])
        page.locator(".gpu-plan > summary").click()
        plan = page.locator(".gpu-plan")
        if save:
            assert p["attempts"][-1]["measurement"]["combined"]["updates"] == 10
            expect(plan).to_contain_text("4회 갱신 직후 저장")
            expect(plan).to_contain_text("갱신 5~10회")
            expect(plan).to_contain_text("연속 10회 갱신")
            expect(plan).to_contain_text("재개 직후 첫 갱신 시간도 포함합니다.")
        else:
            expect(plan).to_contain_text("요청이 없어 처음 조합을 유지했습니다.")
            expect(plan).to_contain_text("갱신 1~10회")
            expect(plan).not_to_contain_text("연속 10회 갱신")
        within_viewport(page)
        plan.locator(".gpu-candidate").last.screenshot(path=lab.path / f"save-{save}-320.png")


def test_t13_t17_t22_compare_the_whole_resumed_run(lab, services, browser, monkeypatch):
    from tests.test_gpu_resume import comparison_pair

    fixed, split = comparison_pair(lab, monkeypatch)
    baseline = fixed["attempts"][0]["run_id"]
    with browser.new_context(
        viewport={"width": 1280, "height": 890}, service_workers="block"
    ) as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        enter(page, services, lab.admin_secret, split["project_id"])
        card = page.locator(".gpu-plan").filter(has_text="split").first
        card.locator(":scope > summary").click()
        card.get_by_role("button", name="실행 상세").last.click()
        expect(page.get_by_role("combobox", name="기준 실행")).to_have_value(baseline)
        panel = page.locator(".gpu-panel").filter(has_text="통제 차이와 적용 근거")
        expect(panel).to_contain_text("실행 본문 +1.6 초")
        expect(panel).to_contain_text("첫 갱신 제외 처리량 차이 0 tokens/s")
        expect(panel).to_contain_text("저장 전 구간과 재개 직후 첫 갱신")
        expect(panel).to_contain_text("대상 계획 전체 · 시험·대기 포함")
        expect(panel).to_contain_text("모의 본문 시간은 계획의 실제 경과 시간과 다를 수 있습니다.")
        expect(panel).not_to_contain_text("토큰/초")
        for width in (1280, 390, 375, 320):
            page.set_viewport_size({"width": width, "height": 840})
            expect(panel).to_be_visible()
            within_viewport(page)
            panel.screenshot(path=lab.path / f"compare-resume-{width}.png")
        assert not errors
