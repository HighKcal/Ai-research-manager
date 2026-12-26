"""PC and mobile browser profiles with a real virtual WebAuthn platform authenticator."""

import time

from playwright.sync_api import expect
from remote_phone import button, heading, mobile
from test_queue import clean_exit, example, observations, wait_for

from airm.db import all_rows, one
from tests.test_evidence import DRAFT, confirm, initial, proof


def ready(page):
    page.locator('.phone-desk[aria-busy="false"]').wait_for(timeout=16000)


def narrow(page):
    ready(page)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.evaluate("""[...document.querySelectorAll('.phone-facts dd')].filter(e=>e.offsetHeight)
        .every(e=>e.getBoundingClientRect().width>=Math.min(innerWidth*.4,240))""")
    assert page.evaluate("""[...document.querySelectorAll('button')].filter(e=>e.offsetHeight&&
      !e.matches('.id,.copy')).every(e=>e.getBoundingClientRect().height>=44)""")


def row(page, text):
    return page.locator("button.phone-row").filter(has_text=text).first


def accept(page):
    expect(heading(page, "한 번 더 확인")).to_be_visible()
    ready(page)
    button(page, "패스키로 확인").evaluate("(b)=>{b.click(); b.click()}")
    expect(heading(page, "한 번 더 확인")).to_have_count(0, timeout=14000)
    ready(page)
    assert not page.get_by_role("alert").count()


def storage(page):
    return page.evaluate("""async()=>{
     const db=await new Promise(r=>{const q=indexedDB.open('airm-remote');q.onsuccess=()=>r(q.result)});
     const result=await new Promise(r=>{const q=db.transaction('install').objectStore('install').getAllKeys();q.onsuccess=()=>r(q.result)});
     db.close();return result;
    }""")


def test_read_then_grant_personal_note_and_return_from_code(tmp_path, browser, lab, services):
    visible, revision = example(lab, "Selected")
    other = lab.project("Unlisted project")
    shared = initial(lab, visible)
    edition, key = shared["edition_id"], shared["citation_id"]
    lab.pc.post("/editions/" + edition + "/verify", **proof(lab))
    confirm(lab, key)
    lab.pc.post(
        "/citations/" + key + "/applications",
        lab.pc.get("/citations/" + key)["version"],
        edition_version=2,
        revision_id=revision,
        path="line.txt",
        symbol="main",
    )
    hidden = lab.pc.post(
        "/projects/" + other + "/citations",
        1,
        edition_id=edition,
        edition_version=2,
        citation={**DRAFT, "notes": [{"kind": "personal", "body": "Unlisted note"}]},
    )
    with mobile(tmp_path, browser, lab, services) as home:
        page = home.page
        home.connect("Selected")
        page.set_viewport_size({"width": 320, "height": 650})
        narrow(page)
        page.screenshot(path=tmp_path / "inbox.png")
        assert "Unlisted" not in page.locator("body").inner_text()
        row(page, "Selected").click()
        expect(heading(page, "Selected")).to_be_visible()
        assert not page.get_by_text("대화 시작", exact=True).count()
        assert not page.get_by_text("실험 묶음 만들기", exact=True).count()
        row(page, "The same title").click()
        expect(heading(page, "The same title")).to_be_visible()
        assert not page.get_by_label("개인 메모", exact=True).count()
        for private in ("Unlisted", other, hidden["citation_id"], "첫 번역", "one.txt"):
            assert private not in page.locator("body").inner_text()
        narrow(page)
        row(page, "line.txt").click()
        expect(heading(page, "코드의 논문 근거")).to_be_visible()
        row(page, "line.txt").click()
        expect(heading(page, "The same title")).to_be_visible()
        home.pc.get_by_role("checkbox", name="연구 메모", exact=True).check()
        button(home.pc, "권한 저장").click()
        expect(button(page, "패스키로 로그인")).to_be_visible(timeout=16000)
        button(page, "패스키로 로그인").click()
        page.get_by_label("개인 메모", exact=True).fill("Mobile scoped observation")
        button(page, "이 프로젝트에 메모 저장").click()
        expect(page.get_by_text("Mobile scoped observation", exact=True)).to_be_visible()
        assert (
            sum(
                n["body"] == "Mobile scoped observation"
                for n in lab.pc.get("/citations/" + key)["notes"]
            )
            == 1
        )
        assert all(
            n["body"] != "Mobile scoped observation"
            for n in lab.pc.get("/citations/" + hidden["citation_id"])["notes"]
        )
        assert storage(page) == ["pc"]
        assert not home.errors


def test_mobile_form_to_real_cpu_comparison(tmp_path, browser, lab, services):
    p, _ = example(lab, "Night")
    services.start("worker")
    with mobile(tmp_path, browser, lab, services) as home:
        page = home.page
        home.connect("Night", ("실험 실행", "상세 로그"))
        row(page, "Night").click()
        page.get_by_text("실험 묶음 만들기", exact=True).click()
        page.get_by_label("묶음 이름").fill("Two losses")
        button(page, "조건 추가").click()
        assert page.get_by_label("조건 1 case").input_value() == "0"
        assert page.get_by_label("조건 2 case").input_value() == "1"
        button(page, "실행 2건 검토").click()
        expect(page.get_by_text("실험 묶음 · 예상 2회", exact=True)).to_be_visible()
        narrow(page)
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM runs").fetchone()
        accept(page)
        with lab.store.tx() as db:
            rows = all_rows(db, "SELECT run_id FROM runs WHERE project_id=? ORDER BY position", p)
            a, b = [r["run_id"] for r in rows]
            assert one(db, "SELECT COUNT(*) n FROM batches")["n"] == 1
            assert (
                one(db, "SELECT COUNT(*) n FROM remote_receipts WHERE action='batch.create'")["n"]
                == 1
            )
        page.goto("about:blank")
        for key in (a, b):
            wait_for(lab, key, {"succeeded"}, seconds=40)
        clean_exit(lab, [a, b])
        assert observations(lab, [a, b]) == 1
        start = time.perf_counter()
        page.goto(home.site.origin + "/")
        expect(heading(page, "받은함")).to_be_visible(timeout=14000)
        print(f"home-to-inbox-ms={round((time.perf_counter() - start) * 1000)}")
        row(page, "Night").click()
        row(page, "조건 2").click()
        button(page, "기준과 비교").click()
        expect(heading(page, "조건별 비교")).to_be_visible()
        summary = page.locator(".phone-pair")
        expect(summary).to_contain_text("0.40")
        expect(summary).to_contain_text("0.35")
        expect(page.locator(".measure")).to_contain_text("−0.05")
        expect(page.locator(".measure")).to_contain_text("개선")
        narrow(page)
        page.screenshot(path=tmp_path / "compare.png")
        summary.get_by_role("button").first.click()
        button(page, "비교할 기준 선택").click()
        row(page, "조건 2").click()
        expect(page.locator(".measure")).to_contain_text("+0.05")
        expect(page.locator(".measure")).to_contain_text("악화")
        summary.get_by_role("button").first.click()
        button(page, "상세 로그").click()
        expect(page.locator("pre.console")).to_contain_text("[가림]")
        assert a not in page.locator("pre.console").inner_text()
        assert b not in page.locator("pre.console").inner_text()
        assert storage(page) == ["pc"] and not home.errors


def test_mobile_simulation_with_additional_instruction_and_approval(
    tmp_path, browser, lab, services
):
    p = lab.project()
    lab.pc.revision(p)
    services.start("worker")
    with mobile(tmp_path, browser, lab, services) as home:
        page = home.page
        home.connect("P", ("Codex 대화·승인",))
        row(page, "P").click()
        page.get_by_text("대화 시작", exact=True).click()
        page.get_by_label("대화 제목", exact=True).fill("Approval check")
        button(page, "대화 시작 검토").click()
        accept(page)
        page.get_by_label("작업 지시", exact=True).fill("/wait")
        button(page, "작업 지시 검토").click()
        accept(page)
        page.get_by_label("추가 지시", exact=True).fill("첫 줄은 유지하고 한 줄 추가")
        button(page, "추가 지시 검토").click()
        accept(page)
        row(page, "파일 변경 검토").click()
        expect(heading(page, "파일 변경 검토")).to_be_visible()
        expect(page.locator('[data-side="before"]')).to_contain_text("first")
        button(page, "변경 후").click()
        expect(page.locator('[data-side="after"]')).to_contain_text("AIRM checked")
        expect(button(page, "거절")).to_be_enabled()
        narrow(page)
        page.screenshot(path=tmp_path / "review.png", full_page=True)
        button(page, "수락 검토").click()
        expect(heading(page, "한 번 더 확인")).to_be_visible()
        with lab.store.tx() as db:
            assert one(db, "SELECT state FROM requests")["state"] == "pending"
        accept(page)
        expect(page.get_by_text("일치", exact=True)).to_be_visible(timeout=14000)
        with lab.store.tx() as db:
            request = one(db, "SELECT * FROM requests")
            assert request["decision_by"] == home.device and request["state"] == "accepted"
            assert request["delivery"] == "written" and request["closed_at"]
            assert one(db, "SELECT COUNT(*) n FROM tasks")["n"] == 1
            assert one(db, "SELECT COUNT(*) n FROM intents WHERE action='steer'")["n"] == 1
            assert (
                one(db, "SELECT COUNT(*) n FROM remote_receipts WHERE action='review.decide'")["n"]
                == 1
            )
            cid = one(db, "SELECT conversation_id FROM conversations")["conversation_id"]
        assert (lab.store.root / "work" / cid / "line.txt").read_text().count("AIRM checked") == 1
        assert (lab.path / "P/line.txt").read_text() == "first\n"
        assert storage(page) == ["pc"] and not home.errors
        button(page, "내 기기").click()
        button(page, "로그아웃").click()
        expect(button(page, "패스키로 로그인")).to_be_visible(timeout=12000)
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM remote_sessions").fetchone()
