"""PC HTTP vs phone Noise. Delay encrypted sends without decoding or recording them."""

import os
from contextlib import contextmanager

import pytest
from playwright.sync_api import expect
from remote_phone import button, heading, mobile
from test_remote_work import narrow, ready, row, storage

from airm.db import one
from airm.worker import exclusive_worker
from tests.test_conversations import Demo


@contextmanager
def reviewing(tmp_path, browser, lab, services):
    # Same worker lock and real simulation actor. Tick manually so that we can count
    # the hand-off after the two browser writes have reached the common ledger.
    with lab.store.lock("worker") as lock, exclusive_worker():
        os.write(lock, f"{os.getpid()} {lock}\n".encode())
        d = Demo(lab)
        try:
            d.begin()
            d.waiting()
            with mobile(tmp_path, browser, lab, services) as home:
                home.connect("P", ("Codex 대화·승인",))
                home.pc.goto(f"{services.origin}/#inbox/{d.p}/{d.rid}")
                expect(button(home.pc, "한 번 허용")).to_be_enabled()
                row(home.page, "파일 변경 검토").click()
                expect(button(home.page, "수락 검토")).to_be_enabled()
                ready(home.page)
                yield d, home
        finally:
            d.stop()


def hold_phone(page, accept=False):
    if accept:
        button(page, "수락 검토").click()
        expect(heading(page, "한 번 더 확인")).to_be_visible()
        narrow(page)
    # A passkey assertion first sends confirm.finish. Hold the next small
    # single-frame RPC (the actual decision) until the test releases it.
    page.evaluate(
        """skip=>{
        const send=WebSocket.prototype.send;
        WebSocket.prototype.send=function(packet){
            if(skip-- > 0) return send.call(this,packet);
            WebSocket.prototype.send=send;
            document.body.dataset.holding = "true";
            window.transmit=mode=>{
                delete window.transmit;
                if (mode==='discard') {this.close();return;}
                if (mode==='lose') this.onmessage=()=>this.close();
                send.call(this, packet);
            };
        };
    }""",
        int(accept),
    )
    button(page, "패스키로 확인" if accept else "거절").evaluate("(b)=>{b.click(); b.click()}")
    page.locator('body[data-holding="true"]').wait_for()
    keys = storage(page)
    assert len(keys) == 2 and keys[0].startswith("op:") and keys[1] == "pc"


def hold_pc(page, rid, accept):
    page.evaluate(
        """path=>{
        const fetch=window.fetch;
        window.fetch=async(url,init)=>{
            if(url!==path || init?.method!=='POST') return fetch(url,init);
            document.body.dataset.holding = "true";
            await new Promise(r=>window.releaseDecision=r);
            return fetch(url,init);
        };
    }""",
        "/api/v1/requests/" + rid + "/decisions",
    )
    button(page, "한 번 허용" if accept else "거절").click()
    page.locator('body[data-holding="true"]').wait_for(timeout=8000)


def finish_actor(d, allowed):
    assert d.marker() == "first\n" and d.req()["delivery"] == "none"
    log = []
    d.actor.hook = log.append
    d.until(lambda: d.c()["state"] == "idle")
    assert log.count("attempted") == log.count("after_write") == 1
    final = d.req()
    assert final["state"] == ("accepted" if allowed else "declined")
    assert final["item_state"] == ("completed" if allowed else "declined")
    assert final["decided_at"] <= final["attempted_at"] <= final["written_at"] <= final["closed_at"]
    assert d.marker() == "first\n" + ("AIRM checked\n" if allowed else "")
    return final


@pytest.mark.parametrize("first", ["pc", "phone"])
@pytest.mark.parametrize("phone_allows", [True, False])
def test_pc_and_phone_decide_in_both_orders(tmp_path, browser, lab, services, first, phone_allows):
    with reviewing(tmp_path, browser, lab, services) as (d, home):
        page, pc = home.page, home.pc
        hold_pc(pc, d.rid, not phone_allows)
        hold_phone(page, phone_allows)
        assert d.req()["state"] == "pending"
        with lab.store.tx() as db:
            before = one(db, "SELECT count(*) n FROM operations WHERE project_id=?", d.p)["n"]

        def desktop():
            with pc.expect_response("**/requests/" + d.rid + "/decisions") as response:
                pc.evaluate("releaseDecision()")
            assert response.value.status == (200 if first == "pc" else 409)

        def phone():
            page.evaluate("transmit()")
            ready(page)
            if first == "phone":
                expect(page.locator(".phone-feedback")).to_contain_text("PC 기록 확인")
            else:
                expect(page.get_by_role("alert")).to_contain_text("최신")
            assert storage(page) == ["pc"]

        if first == "pc":
            desktop()
            phone()
        else:
            phone()
            desktop()
        allowed = phone_allows == (first == "phone")
        final = finish_actor(d, allowed)
        assert final["decision_by"] == (
            home.device if first == "phone" else lab.pc.auth["device_id"]
        )
        with lab.store.tx() as db:
            assert (
                one(db, "SELECT count(*) n FROM operations WHERE project_id=?", d.p)["n"]
                == before + 1
            )
            assert one(db, "SELECT count(*) n FROM remote_receipts WHERE action='review.decide'")[
                "n"
            ] == int(first == "phone")
            assert one(
                db, "SELECT count(*) n FROM remote_confirmations WHERE consumed_at IS NOT NULL"
            )["n"] == int(first == "phone" and phone_allows)

        for view in (pc, page):
            view.reload()
        button(page, "전체 기록").click()
        row(page, "파일 변경 검토").click()
        label = "허용" if allowed else "거절"
        expect(pc.locator(".outcome")).to_contain_text("결정 · " + label)
        expect(page.locator(".badge").first).to_contain_text(label)
        for view in (pc, page):
            expect(button(view, "거절")).to_have_count(0)
        assert not home.errors
