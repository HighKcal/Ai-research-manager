"""QR handoff, standalone storage and cancellation before a passkey on two browser engines."""

import pytest
from playwright.sync_api import expect
from remote_lab import LocalSite, serving
from remote_phone import Enrollment, button

from airm.db import one


@pytest.mark.parametrize("standalone", [False, True])
def test_same_files_on_a_second_origin_cannot_start_pairing(tmp_path, browser, standalone):
    # Hosting has two default domains. Serve identical bytes on another loopback origin.
    with LocalSite(tmp_path, browser).running() as site, serving(site.static()) as copy:
        alias = f"https://localhost:{copy.server_port}"
        assert alias != site.origin
        with site.browser.new_context(viewport={"width": 320, "height": 568}) as context:
            if standalone:
                context.add_init_script(
                    "Object.defineProperty(navigator,'standalone',{value:true});"
                )
            page = context.new_page()
            errors, sockets = [], []
            page.on("pageerror", lambda _: errors.append(True))
            page.on("websocket", lambda _: sockets.append(True))
            page.goto(alias + "/#pair/2/" + "a" * 32 + "/" + site.settings.pin)
            expect(
                page.get_by_role("heading", name="연결 주소를 확인할 수 없습니다")
            ).to_be_visible()
            assert page.url == alias + "/" and not context.cookies()
            assert not page.locator("button, input, a").count()
            assert page.evaluate("""async()=>{
                const workers=await navigator.serviceWorker.getRegistrations();
                const stores=await indexedDB.databases();
                return !workers.length && !stores.some(db=>db.name==="airm-remote")
                    && document.documentElement.scrollWidth<=innerWidth;
            }""")
            assert not errors and not sockets
            assert "/release.json" not in site.requests and "/sw.js" not in site.requests
            assert not any("?" in path or "#" in path for path in site.requests)


@pytest.mark.parametrize("handoff", [True, False])
def test_install_preview_before_the_passkey(tmp_path, lab, browser, services, handoff):
    lab.project()
    with LocalSite(tmp_path, browser).running() as site:
        site.install(lab.store)
        entry = Enrollment(site, lab, services)
        try:
            entry.start()
            entry.invite("P")
            page = entry.page
            page.set_viewport_size({"width": 320, "height": 568})
            entry.preview(handoff)
            assert page.evaluate("""async()=>{
                const db=await new Promise((ok,bad)=>{
                    const q=indexedDB.open('airm-remote');
                    q.onsuccess=()=>ok(q.result);q.onerror=bad;
                });
                const item=await new Promise((ok,bad)=>{
                    const q=db.transaction('install').objectStore('install').get('pc');
                    q.onsuccess=()=>ok(q.result);q.onerror=bad;
                });
                db.close();
                return item.key instanceof CryptoKey && item.key.type==='private'
                  && !item.key.extractable && !item.active && !item.next
                  && document.documentElement.scrollWidth<=innerWidth;
            }""")
            control = button(page, "패스키 만들기")
            hit = control.bounding_box()
            assert hit and hit["height"] >= 44 and hit["x"] >= 0 and hit["x"] + hit["width"] <= 320
            assert not page.locator(".phone-desk").count()
            with lab.store.tx() as db:
                assert not db.execute("SELECT 1 FROM remote_installations").fetchone()
                assert not db.execute("SELECT 1 FROM remote_sessions").fetchone()
                assert one(db, "SELECT count(*) n FROM remote_pairs")["n"] == 1
            button(entry.pc, "초대 취소").click()
            expect(entry.pc.locator(".phone-pair")).to_have_count(0)
            expect(control).to_have_count(0, timeout=12000)
            assert not entry.errors
            assert not any("?" in value or "#" in value for value in site.requests)
            with lab.store.tx() as db:
                for table in (
                    "remote_installations",
                    "remote_pairs",
                    "remote_sessions",
                    "remote_grants",
                ):
                    assert not db.execute("SELECT 1 FROM " + table).fetchone()
        finally:
            entry.context.close()
            entry.admin.close()
            services.stop("remote")
