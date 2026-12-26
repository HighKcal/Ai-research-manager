"""A3 and D. Real browser and API. Push service, display mode and connectivity are simulated."""

import re
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import expect
from test_queue import batch_body, example, sign

from airm import notices
from airm.access import create_device
from airm.db import one, seq
from tests.support import Client
from tests.test_conversations import Demo, scope
from tests.test_notices import Phone


def controlled(page):
    page.evaluate("""async()=>{if(!navigator.serviceWorker.controller)
        await Promise.race([new Promise(r=>navigator.serviceWorker.addEventListener('controllerchange',r,{once:true})),
          new Promise((_,fail)=>setTimeout(()=>fail(new Error('no active worker')),9000))])}""")
    assert page.evaluate("!!navigator.serviceWorker.controller")


def traffic(page):
    requests = []

    def log(req):
        path = urlsplit(req.url).path
        if path.startswith("/api/v1/"):
            requests.append((req.method, path.removeprefix("/api/v1")))

    page.on("request", log)
    return requests


def button(page, name):
    return page.get_by_role("button", name=name, exact=True)


def submitted(rows):
    return [p for method, p in rows if method == "POST"]


@pytest.fixture
def ticket(lab):
    f = Phone(lab)
    f.subscribe()
    d = Demo(lab)
    try:
        d.begin()
        d.waiting()
        references = []

        def prepare(data, key):
            references.append(key)
            return lambda ttl: 201

        assert notices.dispatch(f.boundary, prepare)
        assert len(references) == 1
        yield d, references[0]
    finally:
        d.stop()


def test_notification_entry_uses_only_three_read_endpoints(lab, services, browser, ticket):
    d, ref = ticket
    with browser.new_context(
        viewport={"width": 360, "height": 700}, has_touch=True, is_mobile=True
    ) as mobile:
        page = mobile.new_page()
        page.set_default_timeout(9000)
        sign(page, services.origin, lab.mobile_secret)
        controlled(page)
        calls = traffic(page)
        allowed = {"/me", "/notices/" + ref, "/requests/" + d.rid}
        with lab.store.tx() as db:
            before = seq(db)
        page.goto(services.origin + "/#notice//" + ref)
        expect(page.get_by_text("알림에서 연 요청")).to_be_visible()
        expect(button(page, "받은함에서 검토")).to_be_visible()
        expect(button(page, "거절")).to_have_count(0)
        expect(button(page, "한 번 허용")).to_have_count(0)
        assert {p for _, p in calls} == allowed and not submitted(calls)
        assert d.marker() == "first\n" and d.req()["state"] == "pending"
        with lab.store.tx() as db:
            assert seq(db) == before
        mobile.set_offline(True)
        expect(page.get_by_text("화면이 잠겼습니다")).to_be_visible()
        expect(page.get_by_text("파일 변경 검토")).to_have_count(0)
        d.choose("decline")
        d.until(lambda: d.t()["state"] == "completed")
        mobile.set_offline(False)
        expect(page.get_by_text("송신 완료", exact=True)).to_be_visible()
        for _ in range(2):
            calls.clear()
            page.reload()
            expect(page.get_by_text("송신 완료", exact=True)).to_be_visible()
            assert {p for _, p in calls} == allowed and not submitted(calls)
        assert d.marker() == "first\n"
        assert lab.pc.get("/requests?all_states=true")["requests"][0]["state"] == "declined"
        lab.pc.get("/notices/" + ref, 404)
        button(page, "받은함").click()
        expect(page.get_by_role("heading", name="받은함", exact=True)).to_be_visible()
        calls.clear()
        page.evaluate(
            "ref=>navigator.serviceWorker.dispatchEvent(new MessageEvent('message',{source:navigator.serviceWorker.controller,data:{type:'airm.notice',ref}}))",
            ref,
        )
        expect(page.get_by_text("송신 완료", exact=True)).to_be_visible()
        assert {p for _, p in calls} == allowed and not submitted(calls)
        page.goto(services.origin + "/#notice")
        expect(page.get_by_role("heading", name="받은함", exact=True)).to_be_visible()
        assert not submitted(calls)


@pytest.mark.parametrize("first", ["pc", "mobile", "competing"])
def test_opposing_browser_decisions_and_processed_notice(lab, services, browser, ticket, first):
    d, ref = ticket
    request = d.req()
    path = f"/requests/{d.rid}/decisions"
    with (
        browser.new_context(viewport={"width": 1280, "height": 800}) as desktop,
        browser.new_context(
            viewport={"width": 360, "height": 740}, has_touch=True, is_mobile=True
        ) as mobile,
    ):
        pages = pc, phone = desktop.new_page(), mobile.new_page()
        calls = []
        for page, secret in zip(pages, [lab.admin_secret, lab.mobile_secret], strict=True):
            sign(page, services.origin, secret)
            controlled(page)
            calls.append(traffic(page))
            if page is pc:
                page.goto(f"{services.origin}/#inbox/{d.p}/{d.rid}")
            else:
                page.goto(services.origin + "/#notice//" + ref)
                expect(button(page, "거절")).to_have_count(0)
                button(page, "받은함에서 검토").tap()
            expect(button(page, "한 번 허용")).to_be_enabled()
            expect(button(page, "거절")).to_be_enabled()
            # Real requests reach the API. Hold the HTTP results at the browser
            # until both clicks are outstanding, then lose the winning response.
            page.evaluate(
                """path => {
                    const send = window.fetch;
                    const gate = new Promise(resolve => {window.finish = resolve});
                    window.fetch = async (url, options) => {
                        if (url !== path || options?.method !== "POST") return send(url, options);
                        const response = await send(url, options);
                        await gate;
                        if (response.ok) throw new TypeError("response lost");
                        return response;
                    };
                }""",
                "/api/v1" + path,
            )

        def click(page):
            with page.expect_request("**/api/v1" + path) as sent:
                if page is pc:
                    button(pc, "한 번 허용").click()
                else:
                    button(phone, "거절").tap()
            return sent.value

        if first == "competing":
            with lab.store.tx(True):
                sent = [click(page) for page in pages]
        else:
            order = pages if first == "pc" else pages[::-1]
            winner = click(order[0])
            assert winner.response().status == 200
            other = click(order[1])
            sent = [winner, other] if first == "pc" else [other, winner]
        statuses = [req.response().status for req in sent]
        bodies = [req.post_data_json for req in sent]
        assert sorted(statuses) == [200, 409]
        won = statuses.index(200)
        if first != "competing":
            assert won == int(first == "mobile")
        for idx, body in enumerate(bodies):
            assert body == {
                **scope(request),
                "op_id": body["op_id"],
                "decision": ("accept", "decline")[idx],
            }
        assert bodies[0]["op_id"] != bodies[1]["op_id"]
        assert d.marker() == "first\n"
        assert d.req()["delivery"] == "none"
        stages = []
        d.actor.hook = stages.append
        d.until(lambda: d.c()["state"] == "idle")
        assert stages.count("attempted") == stages.count("after_write") == 1
        final = d.req()
        assert final["decision_by"] == (lab.pc, lab.phone)[won].auth["device_id"]
        assert final["item_state"] == ("completed", "declined")[won]
        assert (
            final["decided_at"]
            <= final["attempted_at"]
            <= final["written_at"]
            <= final["closed_at"]
        )
        with lab.store.tx() as db:
            (receipt,) = db.execute(
                "SELECT op_id FROM operations WHERE op_id IN (?,?)", [b["op_id"] for b in bodies]
            ).fetchall()
            assert receipt["op_id"] == bodies[won]["op_id"]
            before = seq(db)
        for idx, page in enumerate(pages):
            page.evaluate("window.finish()")
            expect(page.locator(".outcome")).to_contain_text(("결정 · 허용", "결정 · 거절")[won])
            expect(page.locator(".outcome")).to_contain_text("사본 · 일치")
            expect(button(page, "거절")).to_have_count(0)
            assert not page.evaluate("sessionStorage.getItem('airm.pending')")
            if idx == won:
                assert ("GET", "/operations/" + receipt["op_id"]) in calls[idx]
        mobile.set_offline(True)
        expect(phone.get_by_text("화면이 잠겼습니다")).to_be_visible()
        services.stop("api")
        services.start("api")
        mobile.set_offline(False)
        pc.reload()
        for page in pages:
            expect(page.locator(".outcome")).to_contain_text("전송 · 송신 완료")
        phone.goto(services.origin + "/#notice//" + ref)
        expect(phone.locator(".outcome")).to_contain_text(("결정 · 허용", "결정 · 거절")[won])
        assert [submitted(c) for c in calls] == [[path], [path]]
        assert (
            d.req()["version"] == lab.phone.get("/requests/" + d.rid)["version"] == final["version"]
        )
        assert d.marker() == "first\n" + ("AIRM checked\n" if won == 0 else "")
        assert (lab.path / "P" / "line.txt").read_text() == "first\n"
        with lab.store.tx() as db:
            assert seq(db) == before


def test_processed_notice_after_project_archive_returns_to_read_only_inbox(
    lab, services, browser, ticket
):
    d, ref = ticket
    d.choose("decline")
    d.until(lambda: d.c()["state"] == "idle")
    lab.pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
    d.actor.tick()
    lab.pc.post(f"/projects/{d.p}/archive", lab.pc.view(d.p)["project"]["version"])
    (lab.path / "P").rename(lab.path / "retired")
    with browser.new_context(
        viewport={"width": 375, "height": 750}, has_touch=True, is_mobile=True
    ) as mobile:
        page = mobile.new_page()
        sign(page, services.origin, lab.mobile_secret)
        calls = traffic(page)
        with lab.store.tx() as db:
            before = seq(db)
        page.goto(services.origin + "/#notice//" + ref)
        for opening in range(2):
            if opening:
                calls.clear()
                page.reload()
            expect(page.locator(".outcome")).to_contain_text("결정 · 거절")
            assert {p for _, p in calls} == {"/me", "/notices/" + ref, "/requests/" + d.rid}
            assert not submitted(calls)
        button(page, "받은함에서 검토").click()
        expect(button(page, "작업 보기")).to_be_visible()
        page.locator(".review").get_by_role("button", name="받은함", exact=True).click()
        link = page.locator("#open-" + d.rid)
        expect(link).to_be_visible()
        expect(link).to_contain_text("보관")
        link.tap()
        expect(page.locator(".outcome")).to_contain_text("결정 · 거절")
        expect(page.locator(".decisions")).to_have_count(0)
        assert not submitted(calls)
        with lab.store.tx() as db:
            assert seq(db) == before
        assert d.marker() == "first\n"


def test_moved_registration_recovers_a_lost_receipt_and_can_be_retired(lab, services, browser):
    pid, revision = example(lab)
    url = f"/projects/{pid}/batches"
    body = batch_body(lab, pid, revision, [1])
    (run,) = lab.pc.post(url, **body)["run_ids"]
    with browser.new_context() as context:
        page = context.new_page()
        sign(page, services.origin, lab.admin_secret)
        page.locator("#project-" + pid).click()
        expect(button(page, "보관")).to_be_visible()
        with lab.store.tx() as db:
            before = seq(db)
        original = (lab.path / "night").rename(lab.path / "moved")
        # External changes do not touch the SQLite change sequence.
        expect(page.get_by_role("alert")).to_contain_text("화면이 잠겼습니다", timeout=9000)
        page.evaluate("key => sessionStorage.setItem('airm.pending',key)", body["op_id"])
        calls = traffic(page)
        button(page, "작업실로").click()
        expect(page.get_by_text("접수 기록은 있으나", exact=False)).to_be_visible()
        assert not page.evaluate("sessionStorage.getItem('airm.pending')")
        page.locator("#project-" + pid).click()
        panel = page.locator("#recovery-" + pid)
        expect(panel).to_contain_text("night")
        expect(button(panel, "보관")).to_be_disabled()
        expect(button(page, "실행 확인")).to_have_count(0)
        with lab.store.tx() as db:
            assert seq(db) == before
        assert not submitted(calls)
        page.on("dialog", lambda dialog: dialog.accept())
        button(panel, "미예약 실행 취소").click()
        expect(button(panel, "보관")).to_be_enabled()
        button(panel, "보관").click()
        expect(page.locator("#project-" + pid)).to_contain_text("보관")
        assert submitted(calls) == [f"/runs/{run}/cancel", f"/projects/{pid}/archive"]
        assert lab.pc.get(f"/runs/{run}?history=true")["state"] == "cancelled"
        assert (original / "line.txt").read_text() == "first\n"


def test_registration_recheck_and_local_close_never_send_an_approval(
    lab, services, browser, ticket
):
    d, _ = ticket
    root = lab.path / "P"
    with browser.new_context() as context:
        page = context.new_page()
        sign(page, services.origin, lab.admin_secret)
        calls = traffic(page)
        moved = root.rename(lab.path / "moved")
        button(page, "PC 관리").click()
        panel = page.locator("#recovery-" + d.p)
        expect(button(panel, "작업 중단")).to_be_visible()
        expect(button(panel, "보관")).to_be_disabled()
        moved.rename(root)
        button(panel, "등록 상태 다시 확인").click()
        expect(page.get_by_role("heading", name="등록 후보", exact=True)).to_be_visible()
        expect(panel).to_have_count(0)
        assert not submitted(calls)
        assert d.req()["state"] == "pending"
        root.rename(moved)
        page.reload()
        page.on("dialog", lambda dialog: dialog.accept())
        button(panel, "작업 중단").click()
        expect(button(panel, "작업 중단")).to_have_count(0)
        d.until(
            lambda: (
                lab.pc.get("/snapshot?view=admin")["recovery"][0]["conversation"]["state"]
                == "blocked"
            )
        )
        expect(button(panel, "대화 닫기")).to_be_visible(timeout=9000)
        button(panel, "대화 닫기").click()
        expect(button(panel, "대화 닫기")).to_have_count(0)
        d.actor.tick()
        expect(button(panel, "보관")).to_be_enabled(timeout=9000)
        button(panel, "보관").click()
        expect(page.locator("#project-" + d.p)).to_contain_text("보관")
        assert submitted(calls) == [
            f"/tasks/{d.tid}/interrupt",
            f"/conversations/{d.cid}/close",
            f"/projects/{d.p}/archive",
        ]
        assert d.marker() == (moved / "line.txt").read_text() == "first\n"


def test_standalone_session_and_hashed_cache_only(lab, services, browser):
    with browser.new_context() as context:
        p = context.new_page()
        sign(p, services.origin, lab.mobile_secret)
        controlled(p)
        files = p.evaluate(
            """async()=>{const names=await caches.keys();return Promise.all((await(await caches.open(names[0])).keys()).map(r=>new URL(r.url).pathname))}"""
        )
        assert all(
            re.fullmatch(r"/assets/[^/]+-[A-Za-z0-9_-]{8,}\.(js|css|png|woff2)", x) for x in files
        )
        assert any(x.endswith(".js") for x in files) and any(x.endswith(".css") for x in files)
        manifest = p.request.get(services.origin + "/manifest.webmanifest").json()
        assert (
            manifest["id"] == "/"
            and manifest["display"] == "standalone"
            and manifest["start_url"] == "/#inbox"
        )
        assert {entry["sizes"] for entry in manifest["icons"]} == {"180x180", "192x192", "512x512"}
        for entry in manifest["icons"]:
            icon = p.request.get(services.origin + entry["src"])
            assert icon.ok and icon.body()[:8] == b"\x89PNG\r\n\x1a\n"
            assert int.from_bytes(icon.body()[16:20], "big") == int(entry["sizes"].split("x")[0])
        previous = p.request.get(services.origin + "/api/v1/me").json()["session_id"]
        p.add_init_script("""const original=window.matchMedia.bind(window);
            window.matchMedia=query=>query==='(display-mode: standalone)'?{matches:true}:original(query);""")
        rows = traffic(p)
        p.reload()
        expect(p.get_by_text("홈 앱 첫 실행을 위해 다시 로그인하세요.")).to_be_visible()
        assert set(rows) == {("GET", "/me")}
        p.get_by_label("로그인 비밀", exact=True).fill(lab.mobile_secret)
        button(p, "로그인").click()
        button(p, "설정").click()
        expect(p.get_by_text("홈 화면에서 실행 중입니다.")).to_be_visible()
        expect(button(p, "알림 허용 및 구독")).to_be_disabled()
        with lab.store.tx() as db:
            assert one(db, "SELECT revoked_at FROM sessions WHERE session_id=?", previous)[
                "revoked_at"
            ]
        p.reload()
        expect(p.get_by_text("홈 화면에서 실행 중입니다.")).to_be_visible()
        assert submitted(rows) == ["/sessions"]
        context.set_offline(True)
        expect(p.get_by_text("화면이 잠겼습니다")).to_be_visible()
        p.reload(wait_until="domcontentloaded")
        expect(p.locator("body")).to_contain_text("사설망 연결 후")
        assert not p.evaluate("document.querySelector('form')!==null")
        context.set_offline(False)
        expect(p.get_by_text("홈 화면에서 실행 중입니다.")).to_be_visible()
        assert submitted(rows) == ["/sessions"]
        p.reload()
        expect(p.get_by_text("홈 화면에서 실행 중입니다.")).to_be_visible()
        assert submitted(rows) == ["/sessions"]


def route_context(browser):
    # WebKit only exposes the page's requests to Playwright routing before worker control.
    # The independent fetch fault below requires an active service worker on both engines.
    return {"service_workers": "block"} if browser.browser_type.name == "webkit" else {}


@pytest.mark.parametrize("layer", ["route", "controlled"])
@pytest.mark.parametrize("reached", [True, False])
def test_response_loss_no_replay(lab, services, browser, reached, layer):
    project = lab.project()
    rev = lab.pc.revision(project)
    options = route_context(browser) if layer == "route" else {}
    with browser.new_context(**options) as context:
        page = context.new_page()
        sign(page, services.origin, lab.mobile_secret)
        page.get_by_label("프로젝트 선택").select_option(project)
        button(page, "작업").click()
        page.get_by_label("대화 제목").fill("ambiguous")
        rows = traffic(page)
        original = []
        path = f"/projects/{project}/conversations"

        def drop(route):
            original.append(route.request.post_data_json)
            if reached:
                assert route.fetch().status == 202
            route.abort()

        if layer == "route":
            page.route("**/api/v1" + path, drop)
        else:
            controlled(page)
            page.evaluate(
                """([target, reached]) => {
                    const send = window.fetch;
                    window.attempts = [];
                    window.receipts = [];
                    window.fetch = async (url, options) => {
                        if (url !== target || options?.method !== "POST")
                            return send(url, options);
                        window.attempts.push(JSON.parse(options.body));
                        if (reached) {
                            const response = await send(url, options);
                            const receipt = await response.json();
                            window.receipts.push([response.status, receipt.op_id]);
                        }
                        throw new TypeError("connection lost");
                    };
                }""",
                ["/api/v1" + path, reached],
            )
        button(page, "모의 대화 열기").click()
        text = "기존 요청이 처리되었습니다" if reached else "전송 결과 확인 필요"
        expect(page.get_by_text(text, exact=False)).to_be_visible()
        if layer == "controlled":
            original = page.evaluate("window.attempts")
            assert len(original) == 1
            receipts = [[202, original[0]["op_id"]]] if reached else []
            assert page.evaluate("window.receipts") == receipts
        assert len(original) == 1 and original[0]["revision_id"] == rev
        assert not page.evaluate("Object.keys(localStorage).length")
        values = page.evaluate("Object.values(sessionStorage)")
        assert values == ([] if reached else [original[0]["op_id"]])
        for _ in range(2):
            page.reload()
            expect(page.get_by_role("heading", name="작업", exact=True)).to_be_visible()
        # The pre-send fetch fault rejects once before any HTTP traffic. A routed
        # request always appears exactly once to the browser, even if intercepted.
        if layer == "controlled" and not reached:
            assert not submitted(rows)
        else:
            assert submitted(rows) == [path]
        if not reached:
            expect(button(page, "모의 대화 열기")).to_be_disabled()
            expect(page.get_by_label("대화 제목")).to_be_disabled()
            button(page, "미접수로 종결").click()
            expect(page.get_by_label("대화 제목")).to_be_enabled()
            expect(page.get_by_label("대화 제목")).to_have_value("")
            page.get_by_label("대화 제목").fill("new explicit intent")
            expect(button(page, "모의 대화 열기")).to_be_enabled()
            assert len(original) == 1
            assert lab.phone.post(path, **original[0], code=410)["code"] == "operation_closed"
        assert len(lab.pc.view(project)["conversations"]) == int(reached)


def test_decision_http_loss_and_stdio_loss_are_distinct(lab, services, browser):
    d = Demo(lab)
    try:
        d.begin("/disconnect")
        request = d.waiting()
        with browser.new_context(
            viewport={"width": 360, "height": 740},
            is_mobile=True,
            has_touch=True,
            **route_context(browser),
        ) as m:
            page = m.new_page()
            sign(page, services.origin, lab.mobile_secret)
            calls = traffic(page)
            page.goto(f"{services.origin}/#inbox/{d.p}/{d.rid}")
            path = f"/requests/{d.rid}/decisions"
            receipts = []

            def lose(route):
                result = route.fetch()
                assert result.status == 200
                receipts.append(result.json()["op_id"])
                d.until(lambda: d.c()["state"] == "blocked")
                route.abort()

            page.route("**/api/v1" + path, lose)
            button(page, "한 번 허용").tap()
            expect(page.get_by_role("alert")).to_contain_text(
                "결정 기록 · 허용 / 전송 · 미확정 / 사본 · 미검증"
            )
            assert len(receipts) == 1
            assert ("GET", "/operations/" + receipts[0]) in calls
            for _ in range(2):
                page.reload()
                expect(page.get_by_text("응답이 도달했는지", exact=False)).to_be_visible()
                expect(button(page, "한 번 허용")).to_have_count(0)
            assert submitted(calls) == [path]
            after = d.req()
            assert after["request_id"] == request["request_id"] and after["attempted_at"]
            assert after["delivery"] == "unknown" and not after["closed_at"]
            assert d.marker() == "first\n"
            d.lab.pc.post(f"/conversations/{d.cid}/close", d.c()["version"], project_id=d.p)
            d.actor.tick()
            page.reload()
            page.get_by_text("대화 봉인 시점의 사본 대조").click()
            expect(page.get_by_text("변경 전과 일치", exact=True)).to_be_visible()
            expect(page.get_by_text("응답이 도달했는지", exact=False)).to_be_visible()
            assert submitted(calls) == [path]
    finally:
        d.stop()


def test_revocation_while_hidden_and_new_device(lab, services, browser, ticket):
    d, ref = ticket
    other = Client(lab.app, lab.mobile_secret)
    with browser.new_context(viewport={"width": 375, "height": 800}, is_mobile=True) as m:
        p = m.new_page()
        sign(p, services.origin, lab.mobile_secret)
        p.goto(services.origin + f"/#inbox/{d.p}/{d.rid}")
        expect(button(p, "한 번 허용")).to_be_enabled()
        rows = traffic(p)
        p.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide'))")
        expect(button(p, "한 번 허용")).to_have_count(0)
        did = lab.phone.auth["device_id"]
        lab.pc.post("/devices/" + did + "/revoke")
        for old in (lab.phone, other):
            old.get("/me", 401)
            old.get("/notices/" + ref, 401)
            old.post("/logout", code=401)
        p.evaluate("window.dispatchEvent(new PageTransitionEvent('pageshow'))")
        expect(p.get_by_label("로그인 비밀", exact=True)).to_be_visible()
        assert not submitted(rows)
        p.get_by_label("로그인 비밀", exact=True).fill(lab.mobile_secret)
        button(p, "로그인").click()
        expect(p.get_by_text("로그인 비밀을 확인하세요.")).to_be_visible()
        with lab.store.tx(True) as db:
            assert one(db, "SELECT secret FROM subscriptions")["secret"] is None
            replacement = create_device(db, "mobile", "replacement")[1]
        d.choose("decline")
        d.until(lambda: d.t()["state"] == "completed")
        p.get_by_label("로그인 비밀", exact=True).fill(replacement)
        button(p, "로그인").click()
        expect(p.get_by_text("송신 완료", exact=True)).to_be_visible()
        assert submitted(rows) == ["/sessions", "/sessions"]
        assert d.marker() == "first\n"
        p.goto(services.origin + "/#notice//" + ref)
        expect(p.get_by_text("화면이 잠겼습니다")).to_be_visible()
        assert d.req()["state"] == "declined"


def test_mobile_command_path_and_reject(lab, services, browser):
    d = Demo(lab)
    try:
        d.begin("/command")
        r = d.waiting()
        with browser.new_context(
            viewport={"width": 320, "height": 650}, is_mobile=True, has_touch=True
        ) as m:
            page = m.new_page()
            sign(page, services.origin, lab.mobile_secret)
            page.goto(services.origin + f"/#inbox/{d.p}/{d.rid}")
            target = page.locator("pre").first
            expect(target).to_have_text(r["target"]["command"])
            assert (
                "first-end.txt" in target.inner_text() and "second-end.txt" in target.inner_text()
            )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            button(page, "가로 스크롤").tap()
            assert target.evaluate(
                "e=>{e.scrollLeft=e.scrollWidth;return e.scrollLeft>0&&e.scrollLeft+e.clientWidth>=e.scrollWidth-1}"
            )
            button(page, "줄바꿈").tap()
            expect(button(page, "한 번 허용")).to_be_disabled()
            expect(button(page, "거절")).to_be_enabled()
            calls = traffic(page)
            button(page, "거절").tap()
            d.until(lambda: d.t()["state"] == "completed")
            expect(page.get_by_text("송신 완료", exact=True)).to_be_visible(timeout=9000)
            assert d.req()["state"] == "declined"
            assert submitted(calls) == [f"/requests/{d.rid}/decisions"]
            assert d.marker() == "first\n"
    finally:
        d.stop()


def test_out_of_order_response_then_expiry(lab, services, browser):
    project = lab.project()
    with browser.new_context() as context:
        page = context.new_page()
        sign(page, services.origin, lab.mobile_secret)
        events = traffic(page)
        page.evaluate("""()=>{
          const fetchNow=window.fetch
          let wait=true
          window.fetch=async (...args)=>{
            if(wait&&String(args[0]).includes('/snapshot?')){
              wait=false
              const answer=await fetchNow(...args)
              const data=await answer.json()
              await new Promise(resolve=>{window.returnOld=resolve;document.body.dataset.response="ready"})
              document.body.dataset.response="finished"
              return new Response(JSON.stringify(data))
            }
            return fetchNow(...args)
          }
          window.dispatchEvent(new PageTransitionEvent('pageshow'))
        }""")
        expect(page.locator("body")).to_have_attribute("data-response", "ready")
        second = lab.project("other")
        page.evaluate("window.dispatchEvent(new PageTransitionEvent('pageshow'))")
        expect(page.locator(".project-tile")).to_have_count(2)
        page.evaluate("window.returnOld()")
        expect(page.locator("body")).to_have_attribute("data-response", "finished")
        expect(page.locator(".project-tile")).to_have_count(2)
        assert not submitted(events)
        session = page.request.get(services.origin + "/api/v1/me").json()["session_id"]
        with lab.store.tx(True) as db:
            db.execute("UPDATE sessions SET expires_at=1 WHERE session_id=?", (session,))
        page.evaluate("window.dispatchEvent(new Event('online'))")
        expect(page.get_by_label("로그인 비밀", exact=True)).to_be_visible()
        assert not submitted(events)
        page.get_by_label("로그인 비밀", exact=True).fill(lab.mobile_secret)
        button(page, "로그인").click()
        expect(page.locator(".project-tile")).to_have_count(2)
        assert {project, second} == set(
            page.get_by_label("프로젝트 선택").evaluate(
                "e=>[...e.options].map(o=>o.value).filter(x=>x)"
            )
        )
        assert submitted(events) == ["/sessions"]


@pytest.mark.parametrize("permission", ["granted", "denied"])
def test_push_gesture_and_unsubscribe_in_mobile_mock(lab, services, browser, permission):
    f = Phone(lab)
    with browser.new_context(
        viewport={"width": 375, "height": 760}, has_touch=True, is_mobile=True
    ) as mobile:
        p = mobile.new_page()
        p.set_default_timeout(9000)
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("dialog", lambda d: d.accept())
        sign(p, services.origin, lab.mobile_secret)
        controlled(p)
        # No permission dialog or push manager on the host is used. Route only to local fixtures.
        p.evaluate(
            """({permission,subscription})=>{
           const original=window.matchMedia.bind(window)
           window.matchMedia=query=>query==='(display-mode: standalone)'?{matches:true}:original(query)
           window.requested=0;window.subscribed=0;window.unsubscribed=0
           Object.defineProperty(window,'Notification',{value:{permission:'default',
               requestPermission:async()=>{window.requested++;return permission}}})
           const pushManager={
             subscribe:async opts=>{window.subscribed++;return {toJSON:()=>subscription}},
             getSubscription:async()=>({unsubscribe:async()=>{window.unsubscribed++;return true}})
           }
           Object.defineProperty(navigator.serviceWorker,'ready',{value:Promise.resolve({pushManager})})
        }""",
            {"permission": permission, "subscription": f.body},
        )
        page_settings = []
        lookups = []

        def respond(url, method, standalone, data):
            assert url.startswith(services.origin + "/api/v1/")
            target = urlsplit(url)
            name = target.path.removeprefix("/api/v1")
            if method == "GET":
                lookups.append(name)
                return f.client.get(name + "?" + target.query)
            assert method == "POST" and standalone == "standalone"
            page_settings.append(name)
            return f.client.post(name, **data)

        def api_mock(route):
            req = route.request
            body = respond(
                req.url, req.method, req.headers.get("x-airm-display"), req.post_data_json
            )
            route.fulfill(json=body)

        if browser.browser_type.name == "webkit":
            # A controlled WebKit page bypasses Playwright routing. Attach the same
            # private TestClient at fetch, leaving the page under worker control.
            p.expose_function("privateFixture", respond)
            p.evaluate("""() => {
                const send = window.fetch;
                window.fetch = async (url, opts) => {
                    const dest = new URL(url, location.href);
                    if (dest.origin !== location.origin || !dest.pathname.startsWith('/api/v1/'))
                        return send(url, opts);
                    const result = await privateFixture(dest.href, opts.method,
                        opts.headers.get('X-AIRM-Display'), opts.body ? JSON.parse(opts.body) : null);
                    return Response.json(result);
                };
            }""")
        else:
            p.route("**/api/v1/**", api_mock)
        button(p, "설정").click()
        ask = button(p, "알림 허용 및 구독")
        expect(ask).to_be_disabled()
        assert p.evaluate("window.requested") == 0
        p.get_by_role("checkbox", name="이 서버에").check()
        ask.tap()
        if permission == "granted":
            expect(button(p, "구독 해제")).to_be_visible()
            assert p.evaluate("window.subscribed") == 1
            assert page_settings == ["/subscriptions"]
            button(p, "구독 해제").tap()
            expect(ask).to_be_visible()
            assert p.evaluate("window.unsubscribed") == 1
            assert len(page_settings) == 2 and page_settings[1].endswith("/revoke")
        else:
            expect(p.get_by_text("기기에서 알림 권한을 거절했습니다.")).to_be_visible()
            assert p.evaluate("window.subscribed") == 0 and not page_settings
            button(p, "받은함 열기").click()
            expect(p.get_by_text("대기 중인 요청이 없습니다")).to_be_visible()
        assert p.evaluate("window.requested") == 1
        assert "/me" in lookups and p.evaluate("!!navigator.serviceWorker.controller")
        assert not f.client.get("/me")["subscription"] and not errors
