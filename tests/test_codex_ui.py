"""Two independent PC sessions, live-mode controls and an offline, schema-checked stdio peer."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import pytest
from playwright.sync_api import expect
from test_queue import sign
from test_reconnect import button

from airm import actor, codex_account, codex_isolation, live, worker
from airm.common import decode, digest, now
from airm.db import one
from airm.isolate import simulator_command
from airm.model_relay import Relay
from airm.user_service import paired
from tests.test_codex_account import synthetic
from tests.test_live import ProfilePeer, exercise_trial, trial


def test_isolation_denial_only_in_admin_settings(lab, services, browser):
    codex_isolation.report(lab.store, "codex_namespace_denied")
    services.start("worker")
    with (
        browser.new_context() as desktop,
        browser.new_context(viewport={"width": 375, "height": 740}) as mobile,
    ):
        pc, phone = desktop.new_page(), mobile.new_page()
        for page, secret in [(pc, lab.admin_secret), (phone, lab.mobile_secret)]:
            sign(page, services.origin, secret)
            button(page, "설정").click()
            expect(page.get_by_text("프로세스 확인", exact=True)).to_be_visible()
        expect(pc.get_by_text("현재 실행 환경에서 사용자 격리가 거부됐습니다.")).to_be_visible()
        pc.get_by_text("진단 코드", exact=True).click()
        expect(pc.get_by_text("codex_namespace_denied", exact=True)).to_be_visible()
        expect(phone.get_by_text("꺼짐 · PC 전용 설정 필요", exact=True)).to_be_visible()
        assert "codex_namespace_denied" not in phone.content()
        # Even a subsequent successful offline probe never starts a live worker.
        codex_isolation.report(lab.store, "ok")
        pc.reload()
        expect(pc.get_by_text("꺼짐 · PC 전용 설정 필요", exact=True)).to_be_visible()
        assert not lab.pc.get("/me")["codex_worker"]
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM conversations").fetchone()


def simulated_project_grant(lab, monkeypatch):
    synthetic(lab)
    proposal = trial(lab, limit=5)
    with monkeypatch.context() as patch:
        for case in ("accept", "decline", "expired", "interrupt", "deliberate"):
            exercise_trial(lab, patch, case, proposal, seal=True)
    pid = lab.project("Simulated")
    revision = lab.pc.revision(pid)
    codex_account.disable(lab.store)
    codex_account.project_draft(
        lab.store,
        scope=codex_account.preview(lab.store)["scope"],
        project_id=pid,
        revision_id=revision,
        expires_at=now() + 600000,
        max_tasks=4,
        max_requests=10,
    )
    codex_account.enable(lab.store, codex_account.preview(lab.store)["scope"])
    return live.load_permit(lab.store)


@pytest.fixture(params=["inline", "paired"])
def offline_worker(lab, monkeypatch, request):
    grant = simulated_project_grant(lab, monkeypatch) if request.param == "project" else trial(lab)

    def command(active, work, scope, folder, relay, lease):
        assert active.permit == grant and relay.is_socket()
        return [*simulator_command(work, scope.cwd, lease), "--profile-fixture"]

    def no_network():
        raise AssertionError("No model transport in UI tests")

    def relay(path, permit, reserve, *, routing):
        return Relay(path, permit, reserve, connect=no_network, routing=routing)

    monkeypatch.setattr(codex_isolation, "command", command)
    monkeypatch.setattr(actor, "Relay", relay)
    monkeypatch.setattr(actor, "Stdio", ProfilePeer)
    engine = actor.Actor(lab.store, live=live.Active(lab.store, grant))
    stop = threading.Event()

    def run():
        try:
            while not stop.is_set():
                engine.tick()
                stop.wait(0.035)
        finally:
            engine.detach()

    with (
        lab.store.lock("worker") as lock,
        paired(lab.store, lock) if request.param != "inline" else nullcontext() as queue,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        if queue:
            queue.start(grant.key)
            assert queue.is_alive()
        os.write(lock, f"{os.getpid()} {lock} {grant.key}\n".encode())
        assert worker.worker_status(lab.store) == ("present", grant.key)
        thread = pool.submit(run)
        try:
            yield grant
        finally:
            stop.set()
            thread.result(timeout=15)
            if queue:
                assert queue.is_alive()


def test_trial_choice_and_race_in_two_desktop_profiles(lab, services, browser, offline_worker):
    grant = offline_worker
    with browser.new_context() as first, browser.new_context() as second:
        a, b = first.new_page(), second.new_page()
        pages = (a, b)
        replies = []
        errors = []

        def observe(response):
            if response.url.endswith("/decisions"):
                replies.append(response.status)

        for p in pages:
            p.on("response", observe)
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.set_default_timeout(12000)
            sign(p, services.origin, lab.admin_secret)
            p.get_by_label("프로젝트 선택").select_option(grant.project_id)
            button(p, "작업").click()
        a.get_by_label("대화 제목").fill("오프라인 계약 검사")
        button(a, "실제 Codex 대화 열기").click()
        instruction = a.get_by_label("작업 지시")
        expect(instruction).to_have_value(live.TRIAL_REQUEST, timeout=10000)
        assert not instruction.is_editable()
        button(a, "작업 시작").click()
        steer = a.get_by_role("textbox", name="추가 지시", exact=True)
        expect(steer).to_have_value(live.TRIAL_STEER, timeout=7000)
        button(a, "추가 지시 보내기").click()
        for p in pages:
            p.get_by_role("button", name="파일 변경").first.click()
            expect(p.locator('[data-side="before"]')).to_have_text("first")
            expect(p.locator('[data-side="after"]')).to_have_text("first\nAIRM checked")
            expect(p.get_by_role("checkbox", name="단절 시험")).not_to_be_checked()
            # Defer browser networking until both users have clicked on the same version.
            p.evaluate("""()=>{
                const send=window.fetch;
                window.fetch=async (...args)=>{
                   if(String(args[0]).endsWith('/decisions')){
                     await new Promise(resolve=>window.releaseDecision=resolve);
                   }
                   return send(...args);
                };
            }""")
        with lab.store.tx() as db:
            request = one(db, "SELECT * FROM requests")
            cid = one(db, "SELECT conversation_id FROM conversations")["conversation_id"]
            assert (
                one(db, "SELECT count(*) n FROM intents WHERE action='steer' AND state='written'")[
                    "n"
                ]
                == 1
            )
        marker = lab.store.root / "work" / cid / "line.txt"
        assert request["state"] == "pending" and marker.read_text() == "first\n"
        button(a, "한 번 허용").click()
        button(b, "거절").click()
        at = int(time.time() * 1000) + 300
        for p in pages:
            p.evaluate("at=>{setTimeout(window.releaseDecision,Math.max(0,at-Date.now()))}", at)
        for p in pages:
            expect(p.get_by_text("송신 완료", exact=True)).to_be_visible(timeout=11000)
            expect(p.get_by_text("일치", exact=True)).to_be_visible()
        assert sorted(replies) == [200, 409] and not errors
        with lab.store.tx() as db:
            final = one(db, "SELECT * FROM requests")
            assert one(db, "SELECT count(*) n FROM model_requests")["n"] == 0
            assert one(db, "SELECT count(*) n FROM requests")["n"] == 1
            assert final["decision_by"] == lab.pc.auth["device_id"]
        assert final["request_id"] == request["request_id"] and final["epoch"] == request["epoch"]
        assert final["state"] in ("accepted", "declined")
        assert (
            final["decided_at"]
            <= final["attempted_at"]
            <= final["written_at"]
            <= final["closed_at"]
        )
        assert marker.read_text() == "first\n" + (
            "AIRM checked\n" if final["state"] == "accepted" else ""
        )
        assert (lab.path / "fixture/line.txt").read_text() == "first\n"
        for p in pages:
            expect(p.locator(".badge." + final["state"]).first).to_be_visible()
        button(a, "작업 보기").click()
        button(a, "대화 닫기").click()
        expect(button(a, "실제 Codex 대화 열기")).to_be_visible(timeout=9000)
        with lab.store.tx() as db:
            assert not live.verified(db, grant.key)
        print(
            "desktop profiles (simulated)",
            request["epoch"][:8],
            request["request_id"][:8],
            sorted(replies),
            final["state"],
            final["item_state"],
            final["effect"],
        )


@pytest.mark.parametrize("offline_worker", ["project"], indirect=True)
def test_project_mode_editable_mobile_instructions_and_pc_review(
    lab, services, browser, offline_worker, monkeypatch
):
    grant = offline_worker
    assert not grant.trial
    turns = []
    send = ProfilePeer.send

    def observe(peer, frame):
        send(peer, frame)
        if frame.get("method") == "turn/start":
            turns.append(frame["params"]["input"])

    monkeypatch.setattr(ProfilePeer, "send", observe)
    with (
        browser.new_context() as desktop,
        browser.new_context(viewport={"width": 375, "height": 740}, has_touch=True) as mobile,
    ):
        pc, phone = desktop.new_page(), mobile.new_page()
        for p, secret in ((pc, lab.admin_secret), (phone, lab.mobile_secret)):
            p.set_default_timeout(12000)
            sign(p, services.origin, secret)
            p.get_by_label("프로젝트 선택").select_option(grant.project_id)
            button(p, "작업").click()
        phone.get_by_label("대화 제목").fill("일반 프로젝트 모의 연동")
        button(phone, "실제 Codex 대화 열기").click()
        message = "선택한 사본에 한 줄을 제안해 주세요."
        field = phone.get_by_label("작업 지시")
        expect(field).to_be_editable(timeout=9000)
        phone.get_by_text("코드 첨부 · 0개 선택", exact=True).click()
        attachment = phone.get_by_role("checkbox", name="코드 첨부 line.txt")
        expect(attachment).not_to_be_checked()
        expect(phone.get_by_role("checkbox", name="코드 첨부 AGENTS.md")).to_have_count(0)
        c = lab.phone.view(grant.project_id)["conversations"][0]
        sha = digest(b"first\n")
        assert c["source_files"]["line.txt"] == sha
        for files, code in [({"AGENTS.md": sha}, 403), ({"line.txt": "0" * 64}, 409)]:
            lab.phone.post(
                "/conversations/" + c["conversation_id"] + "/tasks",
                c["version"],
                text=message,
                source_files=files,
                project_id=grant.project_id,
                code=code,
            )
        attachment.check()
        expect(phone.get_by_text("코드 첨부 · 1개 선택", exact=True)).to_be_visible()
        assert phone.evaluate("document.documentElement.scrollWidth <= innerWidth")
        field.fill(message)
        button(phone, "작업 시작").click()
        extra = phone.get_by_role("textbox", name="추가 지시", exact=True)
        expect(extra).to_be_editable(timeout=7000)
        extra.fill("첫 줄은 유지합니다.")
        button(phone, "추가 지시 보내기").click()
        for p in (phone, pc):
            p.get_by_role("button", name="파일 변경").first.click()
            expect(p.locator('[data-side="before"]')).to_have_text("first")
            expect(p.locator('[data-side="after"]')).to_have_text("first\nAIRM checked")
            expect(p.get_by_role("checkbox", name="단절 시험")).to_have_count(0)
        with lab.store.tx() as db:
            t = one(db, "SELECT * FROM tasks WHERE project_id=?", grant.project_id)
            r = one(db, "SELECT * FROM requests WHERE task_id=?", t["task_id"])
            assert t["instruction"] == message and r["state"] == "pending"
            sent = one(
                db,
                "SELECT text,state FROM intents WHERE task_id=? AND action='begin'",
                t["task_id"],
            )
            assert sent["state"] == "written" and sent["text"].startswith(message + "\n")
            assert decode(sent["text"].splitlines()[-1]) == [
                {"content": "first\n", "sha256": sha, "path": "/work/line.txt"}
            ]
        copy = lab.store.root / "work" / t["conversation_id"] / "line.txt"
        assert copy.read_bytes() == b"first\n"
        button(pc, "한 번 허용").click()
        for p in (pc, phone):
            expect(p.get_by_text("송신 완료", exact=True)).to_be_visible(timeout=11000)
            expect(p.get_by_text("일치", exact=True)).to_be_visible()
            button(p, "작업 보기").click()
            expect(p.get_by_text("최종 메시지", exact=True)).to_be_visible(timeout=9000)
            p.get_by_text("지시와 선택한 사본 내용", exact=True).click()
            expect(p.locator("details pre").filter(has_text=sha)).to_be_visible()
            expect(p.get_by_text("코드 첨부 · 0개 선택", exact=True)).to_be_visible()
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
        updated = lab.phone.view(grant.project_id)["conversations"][0]
        assert updated["source_files"]["line.txt"] == digest(b"first\nAIRM checked\n")
        assert (
            lab.phone.post(
                "/conversations/" + c["conversation_id"] + "/tasks",
                updated["version"],
                text=message,
                source_files={"line.txt": sha},
                project_id=grant.project_id,
                code=409,
            )["code"]
            == "source_changed"
        )
        button(pc, "대화 닫기").click()
        expect(button(phone, "실제 Codex 대화 열기")).to_be_visible(timeout=10000)
        with lab.store.tx() as db:
            final = one(db, "SELECT * FROM requests WHERE project_id=?", grant.project_id)
            c = one(db, "SELECT * FROM conversations WHERE project_id=?", grant.project_id)
            assert c["sealed_at"] and c["account"] == grant.key
            assert final["request_id"] == r["request_id"] and final["epoch"] == c["epoch"]
            assert final["state"] == "accepted" and final["item_state"] == "completed"
            assert final["decision_by"] == lab.pc.auth["device_id"]
            assert grant.status(db)["remaining"] == 3 and grant.status(db)["requests_left"] == 10
        assert copy.read_bytes() == b"first\nAIRM checked\n"
        assert turns == [[{"type": "text", "text": sent["text"]}]]
        assert (lab.path / "Simulated/line.txt").read_bytes() == b"first\n"
