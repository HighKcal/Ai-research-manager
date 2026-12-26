"""Injected network/provider faults. Real loopback sites, PC DB, Chrome and WebAuthn."""

import time

import pytest
from playwright.sync_api import expect
from remote_phone import await_state, button, heading, mobile
from test_queue import batch_body, clean_exit, example, observations, wait_for
from test_reconnect import controlled
from test_remote_race import finish_actor, hold_phone, reviewing
from test_remote_work import ready, row, storage

from airm.common import now, uid
from airm.db import one


def original(lab):
    with lab.store.tx() as db:
        return one(db, "SELECT op_id FROM remote_challenges WHERE purpose='confirm'")["op_id"]


def count(lab, action):
    with lab.store.tx() as db:
        return one(db, "SELECT COUNT(*) n FROM remote_receipts WHERE action=?", action)["n"]


@pytest.mark.parametrize("fault", ["discard", "lose"])
def test_disconnect_before_commit_or_after_response(tmp_path, browser, lab, services, fault):
    with reviewing(tmp_path, browser, lab, services) as (d, home):
        page = home.page
        hold_phone(page, True)
        key = original(lab)
        page.evaluate("mode=>transmit(mode)", fault)
        if fault == "lose":
            expect(page.locator(".phone-feedback")).to_contain_text("PC 기록 확인", timeout=19000)
            assert count(lab, "review.decide") == 1
            assert d.req()["decision_by"] == home.device
            finish_actor(d, True)
        else:
            expect(heading(page, "접수 여부 확인")).to_be_visible(timeout=19000)
            assert d.req()["state"] == "pending" and len(storage(page)) == 2
            assert not button(page, "수락 검토").count()
            # Force an app exit. The original ID must survive. Drop the close reply too.
            page.goto("about:blank")
            page.goto(home.site.origin)
            expect(heading(page, "접수 여부 확인")).to_be_visible(timeout=14000)
            page.evaluate("""()=>{
                const send=WebSocket.prototype.send;
                WebSocket.prototype.send=function(packet){
                    WebSocket.prototype.send=send;
                    this.onmessage=()=>this.close();
                    send.call(this,packet);
                };
            }""")
            button(page, "미접수 작업 닫기").click()
            expect(page.locator(".phone-feedback")).to_contain_text(
                "미접수 작업을 닫았습니다", timeout=19000
            )
            assert count(lab, "operation.close") == 1
            assert count(lab, "review.decide") == 0
            assert d.req()["state"] == "pending" and d.marker() == "first\n"
        ready(page)
        assert storage(page) == ["pc"]
        with lab.store.tx() as db:
            op = one(db, "SELECT state, device_id FROM operations WHERE op_id=?", key)
            assert op["state"] == ("closed" if fault == "discard" else "recorded")
            assert op["device_id"] == home.device
        page.reload()
        expect(heading(page, "받은함")).to_be_visible(timeout=14000)
        assert count(lab, "review.decide") == int(fault == "lose")
        assert not home.errors


@pytest.mark.parametrize("response", ["changed", "over_quota", "unreadable"])
def test_old_worker_cannot_write_after_update(tmp_path, browser, lab, services, response):
    with reviewing(tmp_path, browser, lab, services) as (d, home):
        page = home.page
        controlled(page)
        button(page, "수락 검토").click()
        expect(button(page, "패스키로 확인")).to_be_enabled()
        if response == "over_quota":
            home.site.release_status = 429
        else:
            home.site.files["/release.json"] = b"{}" if response == "changed" else b"unavailable"
        button(page, "패스키로 확인").click()
        if response == "over_quota":
            expect(heading(page, "원격 연결 불가")).to_be_visible()
            expect(page.locator("body")).to_contain_text("연결 한도")
            assert "연결만 다시 시도" not in page.locator("body").inner_text()
        else:
            expect(heading(page, "앱 업데이트 필요")).to_be_visible()
        assert d.req()["state"] == "pending" and d.marker() == "first\n"
        assert storage(page) == ["pc"] and not count(lab, "review.decide")
        assert page.evaluate("""async()=>{
          const urls=(await Promise.all((await caches.keys()).map(async n=>(await caches.open(n)).keys()))).flat();
          return urls.length>0 && urls.every(q=>new URL(q.url).pathname.startsWith('/assets/'));
        }""")
        assert not home.errors


def set_visible(page, visible):
    page.evaluate(
        """v=>{
        Object.defineProperty(document,'hidden',{configurable:true, value:!v});
        document.dispatchEvent(new Event('visibilitychange'));
    }""",
        visible,
    )


def test_suspend_and_offline_do_not_restore_confirmation(tmp_path, browser, lab, services):
    with reviewing(tmp_path, browser, lab, services) as (d, home):
        page = home.page
        controlled(page)
        button(page, "수락 검토").click()
        expect(button(page, "패스키로 확인")).to_be_enabled()
        set_visible(page, False)
        expect(page.locator("#root")).to_be_hidden()
        assert not page.locator(".phone-desk").count()
        d.choose("decline")
        finish_actor(d, False)
        set_visible(page, True)
        expect(page.get_by_text("일치", exact=True)).to_be_visible(timeout=14000)
        assert not button(page, "패스키로 확인").count()
        home.context.set_offline(True)
        expect(heading(page, "원격 연결 불가")).to_be_visible()
        page.reload()
        expect(heading(page, "연결이 끊겼습니다")).to_be_visible()
        assert "AIRM checked" not in page.locator("body").inner_text()
        home.context.set_offline(False)
        expect(heading(page, "받은함")).to_be_visible(timeout=16000)
        assert d.req()["state"] == "declined" and d.marker() == "first\n"
        assert not count(lab, "review.decide") and not home.errors


def mock_delivery(lab, home, request):
    # Simulate the stored result of an Apple acceptance. No live endpoint,
    # VAPID key or delivery transport is installed in rehearsal mode.
    ref, sub, stamp = uid(), uid(), now()
    with lab.store.tx(True) as db:
        db.execute("UPDATE remote_control SET send_push=1")
        db.execute(
            "INSERT INTO subscriptions(subscription_id,device_id,origin,key_hash,endpoint_hash,secret,created_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (sub, home.device, home.site.origin, "mock", "mock", b"mock", stamp),
        )
        db.execute(
            "INSERT INTO notices(notice_id,device_id,subscription_id,request_id,created_at,attempted_at,finished_at,state) "
            "VALUES(?,?,?,?,?,?,?,'accepted')",
            (ref, home.device, sub, request, stamp, stamp, stamp),
        )
    return ref


def test_reopen_processed_push_is_a_scoped_read(tmp_path, browser, lab, services):
    with reviewing(tmp_path, browser, lab, services) as (d, home):
        page = home.page
        controlled(page)
        ref = mock_delivery(lab, home, d.rid)
        for label in ["응답 대기", "거절"]:
            page.goto("about:blank")
            if label == "거절":
                d.choose("decline")
                finish_actor(d, False)
            page.goto(home.site.origin + "/#notice//" + ref)
            expect(heading(page, "알림에서 연 요청")).to_be_visible(timeout=12000)
            expect(page.locator(".badge")).to_contain_text(label)
            assert page.url == home.site.origin + "/" and not any(
                ref in url for url in home.site.requests
            )
            assert not button(page, "거절").count() and not button(page, "수락 검토").count()
            assert not count(lab, "review.decide") and d.marker() == "first\n"
        button(page, "받은함에서 검토").click()
        expect(page.get_by_text("일치", exact=True)).to_be_visible()
        assert not button(page, "거절").count() and not home.errors


def test_relay_down_and_remote_restart_during_cpu_queue(tmp_path, browser, lab, services):
    p, rev = example(lab, "Night")
    services.start("worker")
    with mobile(tmp_path, browser, lab, services) as home:
        first = home.connect("Night")
        page, site = home.page, home.site
        body = batch_body(lab, p, rev, [1, 2, 4])
        keys = lab.pc.post(f"/projects/{p}/batches", **body)["run_ids"]
        wait_for(lab, keys[0], {"running"})
        site.stop()
        expect(heading(page, "원격 연결 불가")).to_be_visible(timeout=11000)
        assert lab.pc.get("/me")["worker"] == "present"
        for key in keys:
            wait_for(lab, key, {"succeeded"}, seconds=40)
        clean_exit(lab, keys)
        assert observations(lab, keys) == 1
        assert not page.locator(".phone-desk").count()
        site.start()
        await_state(lab, services.active["remote"], {"online", "joined"})
        start = time.monotonic()
        if button(page, "다시 연결").is_visible():
            button(page, "다시 연결").click()
        expect(heading(page, "받은함")).to_be_visible(timeout=20000)
        print("relay-rejoin-ms", round((time.monotonic() - start) * 1000))
        row(page, "Night").click()
        row(page, "case 4").click()
        expect(page.locator(".measure strong")).to_have_text("0")
        assert "결측" not in page.locator(".measure").inner_text()
        services.stop("remote", abrupt=True)
        home.start()
        page.reload()
        expect(button(page, "패스키로 로그인")).to_be_visible(timeout=17000)
        assert home.login()["session_id"] != first["session_id"]
        assert observations(lab, keys) == 1 and not home.errors
        with lab.store.tx() as db:
            assert one(db, "SELECT count(*) n FROM batches")["n"] == 1
