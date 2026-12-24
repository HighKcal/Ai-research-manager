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

from airm import actor, codex_isolation, live, worker
from airm.db import one
from airm.isolate import simulator_command
from airm.model_relay import Relay
from airm.user_service import paired
from tests.test_live import ProfilePeer, trial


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


@pytest.fixture(params=["inline", "paired"])
def offline_worker(lab, monkeypatch, request):
    grant = trial(lab)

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
        paired(lab.store, lock) if request.param == "paired" else nullcontext() as queue,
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
