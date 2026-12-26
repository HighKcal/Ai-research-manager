"""Real QR, Chrome virtual platform authenticator, WebCrypto key storage and PC consent."""

import secrets

import pytest
from playwright.sync_api import expect
from remote_lab import LocalSite
from remote_phone import button, heading, mobile, virtual_authenticator

from airm.archive import offline, verify
from airm.common import Problem
from airm.db import one
from airm.remote import proofs


@pytest.mark.parametrize("handoff", [True, False])
def test_real_qr_and_webauthn(tmp_path, browser, lab, services, handoff):
    lab.project()
    with mobile(tmp_path, browser, lab, services) as home:
        with pytest.raises(Problem, match="already_running"), lab.store.lock("private"):
            pytest.fail("a second mobile service must not own the same DB")
        home.invite("P")
        home.register(handoff)
        if handoff:
            home.confirm()
        else:
            # Disconnect after alias persistence but before the PC consumes the candidate.
            home.page.goto("about:blank")
            button(home.pc, "이 iPhone 연결").click()
            expect(button(home.pc, "권한 저장")).to_be_visible(timeout=8000)
            with lab.store.tx() as db:
                home.device = one(db, "SELECT device_id FROM remote_installations")["device_id"]
            home.page.goto(home.site.origin + "/")
            expect(button(home.page, "패스키로 로그인")).to_be_visible(timeout=12000)
        session = home.login()
        home.page.reload()
        expect(heading(home.page, "받은함")).to_be_visible(timeout=12000)
        assert home.page.evaluate("localStorage.length+sessionStorage.length") == 0
        assert all("#" not in path and "/api/" not in path for path in home.site.requests)
        with lab.store.tx() as db:
            assert one(db, "SELECT count(*) AS n FROM remote_installations")["n"] == 1
            assert (
                one(db, "SELECT count(*) AS n FROM sessions WHERE device_id=?", home.device)["n"]
                == 1
            )
            assert (
                one(
                    db, "SELECT last_active FROM sessions WHERE session_id=?", session["session_id"]
                )["last_active"]
                == session["last_active"]
            )
        if handoff:
            services.stop("remote")
            home.start()
            home.page.reload()
            expect(button(home.page, "패스키로 로그인")).to_be_visible(timeout=14000)
            assert home.login()["session_id"] != session["session_id"]
            lab.pc.post("/devices/" + home.device + "/revoke", 1)
            expect(heading(home.page, "등록 상태 확인 필요")).to_be_visible(timeout=16000)
            assert heading(home.page, "받은함").count() == 0
        else:
            services.stop("remote")
            services.stop("api")
            path = tmp_path / "backup"
            offline(lab.store, path)
            assert verify(path)["read_only"]


def test_authenticator_origin_handle_counter_and_rp(tmp_path, browser):
    with LocalSite(tmp_path, browser).running() as site, site.browser.new_context() as ctx:
        page = ctx.new_page()
        _cdp, _auth = virtual_authenticator(ctx, page)
        page.goto(site.origin + "/")
        app = site.app
        alternate = app.model_copy(update={"origin": "https://localhost:443"})
        other_rp = app.model_copy(update={"origin": "https://other-example.web.app"})
        user, challenge, other = [secrets.token_urlsafe(32) for _ in range(3)]
        reg = page.evaluate(
            """async options=>(await navigator.credentials.create({
          publicKey:PublicKeyCredential.parseCreationOptionsFromJSON(options)
        })).toJSON()""",
            proofs.registration(app, user, challenge),
        )
        for origin, value in ((alternate, challenge), (other_rp, challenge), (app, other)):
            with pytest.raises(Problem, match="passkey"):
                proofs.verify_registration(origin, value, reg)
        key = proofs.verify_registration(app, challenge, reg)
        row = {
            "credential_id": key["id"],
            "public_key": bytes.fromhex(key["key"]),
            "sign_count": key["counter"],
            "user_handle": user,
        }
        auth = page.evaluate(
            """async options=>(await navigator.credentials.get({
          publicKey:PublicKeyCredential.parseRequestOptionsFromJSON(options)
        })).toJSON()""",
            proofs.login(app, row, other),
        )
        count = proofs.verify_login(app, other, row, auth)
        assert count > key["counter"]
        for origin, value, stored in (
            (alternate, other, row),
            (other_rp, other, row),
            (app, challenge, row),
            (app, other, {**row, "user_handle": challenge}),
            (app, other, {**row, "sign_count": count}),
        ):
            with pytest.raises(Problem, match="passkey"):
                proofs.verify_login(origin, value, stored, auth)
