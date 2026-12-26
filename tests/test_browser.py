from playwright.sync_api import expect


def sign_in(page, origin, secret):
    page.goto(origin)
    page.get_by_label("로그인 비밀", exact=True).fill(secret)
    page.get_by_role("button", name="로그인", exact=True).click()
    expect(page.get_by_role("heading", name="작업실", exact=True)).to_be_visible()


def test_project_registration(lab, services, browser):
    lab.candidate()
    with browser.new_context(viewport={"width": 1280, "height": 820}) as context:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        sign_in(page, services.origin, lab.admin_secret)
        page.get_by_role("button", name="PC 관리 열기").click()
        page.get_by_role("button", name="지침과 범위 확인 후 등록").click()
        page.get_by_role("button", name="코드 버전 0개").click()
        page.get_by_role("button", name="현재 코드 등록").click()
        expect(page.get_by_text("로컬 사본", exact=True)).to_be_visible()
        page.reload()
        expect(page.get_by_text("로컬 사본", exact=True)).to_be_visible()
        (snapshot,) = (lab.store.root / "snapshots").iterdir()
        held = snapshot.rename(lab.path / "held")
        register = page.get_by_role("button", name="현재 코드 등록")
        with page.expect_response(lambda r: r.url.endswith("/revisions")) as response:
            register.click()
        assert response.value.status == 409
        expect(page.get_by_role("alert")).to_contain_text("사본과 백업을 확인하세요")
        assert not snapshot.exists()
        held.rename(snapshot)
        with page.expect_response(lambda r: r.url.endswith("/revisions")) as retry:
            register.click()
        assert retry.value.status == 201 and retry.value.json()["revision_id"] == snapshot.name
        expect(page.get_by_role("alert")).to_have_count(0)
        assert not errors
        assert not page.evaluate(
            "Object.keys(localStorage).length+Object.keys(sessionStorage).length"
        )


def test_two_views_review_and_reload(lab, services, browser):
    project = lab.project()
    lab.pc.revision(project)
    services.start("worker")
    with (
        browser.new_context(viewport={"width": 1280, "height": 840}) as desktop,
        browser.new_context(
            viewport={"width": 375, "height": 740}, has_touch=True, is_mobile=True
        ) as mobile,
    ):
        pc = desktop.new_page()
        phone = mobile.new_page()
        errors = []
        for page, secret in [(pc, lab.admin_secret), (phone, lab.mobile_secret)]:
            page.set_default_timeout(12000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            sign_in(page, services.origin, secret)
            page.get_by_label("프로젝트 선택").select_option(project)
            page.get_by_role("button", name="작업", exact=True).click()
        phone.get_by_label("대화 제목").fill("변경 검토")
        phone.get_by_role("button", name="모의 대화 열기").tap()
        for page in (phone, pc):
            expect(page.get_by_label("작업 지시")).to_be_visible(timeout=8500)
        phone.get_by_label("작업 지시").fill("한 줄 추가")
        phone.get_by_role("button", name="작업 시작").tap()
        for page in (pc, phone):
            page.get_by_role("button", name="파일 변경", exact=False).first.click(timeout=10000)
            expect(page.get_by_role("heading", name="파일 변경 검토")).to_be_visible()
        expect(pc.locator('[data-side="before"]')).to_be_visible()
        expect(pc.locator('[data-side="after"]')).to_contain_text("AIRM checked")
        expect(phone.locator('[data-side="before"]')).to_be_visible()
        phone.get_by_role("button", name="변경 후", exact=True).tap()
        expect(phone.locator('[data-side="after"]')).to_be_visible()
        assert phone.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        for page in (pc, phone):
            expect(page.get_by_role("button", name="거절", exact=True)).to_be_enabled()
            expect(page.get_by_role("button", name="한 번 허용", exact=True)).to_be_enabled()
        posts = []
        phone.on("request", lambda req: posts.append(req.url) if req.method == "POST" else None)
        phone.get_by_role("button", name="한 번 허용", exact=True).evaluate(
            "(b)=>{b.click();b.click()}"
        )
        for page in (phone, pc):
            expect(page.get_by_text("일치", exact=True)).to_be_visible(timeout=9000)
        assert len(posts) == 1 and posts[0].endswith("/decisions")
        pc.reload()
        expect(pc.get_by_text("송신 완료", exact=True)).to_be_visible()
        assert not errors
        pc.get_by_role("button", name="작업 보기").click()
        pc.get_by_role("button", name="대화 닫기").click()
        expect(pc.get_by_role("button", name="모의 대화 열기")).to_be_visible(timeout=8000)


def test_task_history_belongs_to_selected_conversation(lab, services, browser):
    from tests.test_conversations import Demo

    d = Demo(lab)
    try:
        d.begin()
        d.waiting()
        d.choose("decline")
        d.until(lambda: d.t()["state"] == "completed")
        first = d.cid
        lab.phone.post("/conversations/" + first + "/close", d.c()["version"], project_id=d.p)
        d.actor.tick()
        d.cid = d.open()
        d.actor.tick()
        assert d.c()["state"] == "idle" and first != d.cid
        with browser.new_context() as context:
            p = context.new_page()
            sign_in(p, services.origin, lab.mobile_secret)
            p.locator(".activity-link").first.click()
            history = p.get_by_role("combobox", name="대화 이력")
            expect(history).to_have_value(first)
            expect(p.get_by_label("작업 지시")).to_have_count(0)
            expect(p.get_by_role("combobox", name="작업 이력")).to_have_value(d.tid)
            history.select_option(d.cid)
            expect(p.get_by_label("작업 지시")).to_be_visible()
            expect(p.get_by_role("combobox", name="작업 이력")).to_have_count(0)
            p.reload()
            expect(history).to_have_value(d.cid)
            history.select_option(first)
            expect(p.get_by_role("combobox", name="작업 이력")).to_have_value(d.tid)
    finally:
        d.stop()


def test_opening_failure_reaches_both_screens_before_first_turn(lab, services, browser):
    project = lab.project()
    revision = lab.pc.revision(project)
    with (
        browser.new_context() as desktop,
        browser.new_context(
            viewport={"width": 375, "height": 740}, has_touch=True, is_mobile=True
        ) as mobile,
    ):
        pc, phone = desktop.new_page(), mobile.new_page()
        for page, secret in [(pc, lab.admin_secret), (phone, lab.mobile_secret)]:
            sign_in(page, services.origin, secret)
            page.get_by_label("프로젝트 선택").select_option(project)
            page.get_by_role("button", name="작업", exact=True).click()
        phone.get_by_label("대화 제목").fill("사본 확인")
        phone.get_by_role("button", name="모의 대화 열기").tap()
        for page in (pc, phone):
            expect(page.locator(".badge.opening")).to_be_visible(timeout=9000)
        snapshot = lab.store.root / "snapshots" / revision / "code/line.txt"
        snapshot.write_text("unexpected contents\n")
        services.start("worker")
        for page in (phone, pc):
            expect(page.locator(".badge.blocked")).to_be_visible(timeout=9000)
            expect(page.get_by_label("작업 지시")).to_have_count(0)
            expect(page.locator(".alert")).to_contain_text("snapshot_changed")
        assert not lab.phone.view(project)["tasks"]
        expect(phone.get_by_role("button", name="종료 확인 후 봉인")).to_have_count(0)
        pc.get_by_role("button", name="종료 확인 후 봉인").click()
        for page in (phone, pc):
            expect(page.locator(".badge.closed")).to_be_visible(timeout=9000)
        assert (lab.path / "P/line.txt").read_text() == "first\n"
