"""Two independent browser profiles. Copy only the short-lived public hint, never IDB."""

import io
import time
from contextlib import contextmanager
from urllib.parse import urlsplit

import zxingcpp
from PIL import Image
from playwright.sync_api import expect
from remote_lab import LocalSite
from test_queue import sign
from test_remote_link import listeners

from airm.db import one
from airm.remote.config import configured


def button(page, name):
    return page.get_by_role("button", name=name, exact=True)


def heading(page, name):
    return page.get_by_role("heading", name=name, exact=True)


def await_state(lab, proc, states):
    end = time.monotonic() + 14
    while time.monotonic() < end:
        assert proc.poll() is None
        with lab.store.tx() as db:
            row = db.execute("SELECT state FROM remote_control").fetchone()
            if row and row["state"] in states:
                return
        time.sleep(0.05)
    raise AssertionError("connection state not reached")


def virtual_authenticator(context, page):
    cdp = context.new_cdp_session(page)
    cdp.send("WebAuthn.enable")
    auth = cdp.send(
        "WebAuthn.addVirtualAuthenticator",
        {
            "options": {
                "protocol": "ctap2",
                "transport": "internal",
                "hasResidentKey": True,
                "hasUserVerification": True,
                "isUserVerified": True,
                "automaticPresenceSimulation": True,
            },
        },
    )["authenticatorId"]
    return cdp, auth


class Enrollment:
    def __init__(self, site, lab, services, *, rehearsal=True):
        self.site, self.lab, self.services = site, lab, services
        self.rehearsal = rehearsal
        self.admin = site.browser.new_context(viewport={"width": 1280, "height": 900})
        self.pc = self.admin.new_page()
        self.context = site.browser.new_context(viewport={"width": 390, "height": 844})
        self.context.add_init_script("Object.defineProperty(navigator,'standalone',{value:true});")
        self.page = self.context.new_page()
        self.page.set_default_timeout(12000)
        self.errors = []
        self.page.on("pageerror", lambda exc: self.errors.append(type(exc).__name__))

    def start(self):
        proc = self.services.spawn("remote", "--rehearsal")
        self.services.active["remote"] = proc
        await_state(self.lab, proc, {"online", "joined"})
        assert not listeners(proc.pid)
        return proc

    def invite(self, name, *, flags=()):
        pc = self.pc
        sign(pc, self.services.origin, self.lab.admin_secret)
        button(pc, "PC 관리").click()
        pc.get_by_role("checkbox", name=f"{name} 읽기", exact=True).check()
        for flag in flags:
            pc.get_by_role("checkbox", name=flag, exact=True).check()
        button(pc, "내 iPhone 연결").click()
        qr = pc.locator(".phone-pair svg")
        qr.wait_for(timeout=12000)
        self.png = qr.screenshot()
        qr_value = zxingcpp.read_barcode(Image.open(io.BytesIO(self.png)).convert("RGB"))
        assert qr_value and qr_value.format == zxingcpp.BarcodeFormat.QRCode
        self.url = qr_value.text
        assert self.url.startswith(self.site.origin + "/#pair/2/")
        with self.lab.store.tx() as db:
            row = one(db, "SELECT * FROM remote_pairs")
            cfg = configured(self.lab.store, self.rehearsal)
            assert cfg.app.origin == self.site.origin
            assert self.url == self.site.origin + "/#pair/2/" + row["alias"] + "/" + cfg.options.pin
            assert not any(field in self.url for field in (cfg.credential, row["pair_id"]))

    def safari(self, copy):
        with self.site.browser.new_context(viewport={"width": 390, "height": 844}) as safari:
            page = safari.new_page()
            page.goto(self.url)
            expect(heading(page, "홈 화면에 추가")).to_be_visible()
            assert page.url == self.site.origin + "/"
            assert page.evaluate("async()=> (await indexedDB.databases()).length") == 0
            cookies = safari.cookies()
            assert len(cookies) == 1 and cookies[0]["name"] == "__Host-airm_pair"
            assert cookies[0]["secure"] and cookies[0]["sameSite"] == "Strict"
            assert (
                cookies[0]["path"] == "/"
                and cookies[0]["domain"] == urlsplit(self.site.origin).hostname
            )
            assert 0 < cookies[0]["expires"] - time.time() <= 181
            if copy:
                self.context.add_cookies(cookies)
            with self.lab.store.tx() as db:
                assert one(db, "SELECT state FROM remote_pairs")["state"] == "open"

    def preview(self, copy=True):
        self.safari(copy)
        page = self.page
        page.goto(self.site.origin + "/#inbox")
        if not copy:
            expect(heading(page, "QR로 연결")).to_be_visible()
            page.locator('input[type="file"]').set_input_files(
                {"name": "test.png", "mimeType": "image/png", "buffer": self.png}
            )
        expect(heading(page, "PC 보안 연결 확인")).to_be_visible(timeout=12000)
        assert not self.context.cookies()
        number = page.locator(".pair-code").inner_text()
        assert len(number) == 6
        assert self.pc.locator(".phone-digits").inner_text(timeout=10000) == number
        assert button(self.pc, "이 iPhone 연결").count() == 0
        expect(button(page, "패스키 만들기")).to_be_visible()


class Home(Enrollment):
    def __init__(self, site, lab, services, *, rehearsal=True):
        super().__init__(site, lab, services, rehearsal=rehearsal)
        self.cdp, self.auth = virtual_authenticator(self.context, self.page)

    def register(self, copy=True):
        self.preview(copy)
        page = self.page
        button(page, "패스키 만들기").click()
        expect(heading(page, "PC에서 연결을 확정하세요")).to_be_visible(timeout=12000)
        expect(button(self.pc, "이 iPhone 연결")).to_be_visible(timeout=10000)
        assert page.evaluate("""async()=>{
         const db=await new Promise(r=>{const q=indexedDB.open('airm-remote');q.onsuccess=()=>r(q.result)});
         const item=await new Promise(r=>{const q=db.transaction('install').objectStore('install').get('pc');q.onsuccess=()=>r(q.result)});
         db.close();return item.key instanceof CryptoKey&&!item.key.extractable&&item.key.type==='private'&&!!item.next&&!item.active;
        }""")
        with self.lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM remote_installations").fetchone()
            assert one(db, "SELECT state,ready_at FROM remote_pairs")["state"] == "pending_pc"

    def confirm(self):
        button(self.pc, "이 iPhone 연결").click()
        expect(button(self.page, "패스키로 로그인")).to_be_visible(timeout=16000)
        with self.lab.store.tx() as db:
            self.device = one(db, "SELECT device_id FROM remote_installations")["device_id"]
            assert not db.execute(
                "SELECT 1 FROM sessions WHERE device_id=?", (self.device,)
            ).fetchone()

    def login(self):
        button(self.page, "패스키로 로그인").click()
        expect(heading(self.page, "받은함")).to_be_visible(timeout=12000)
        with self.lab.store.tx() as db:
            info = one(
                db, "SELECT * FROM sessions WHERE device_id=? AND revoked_at IS NULL", self.device
            )
            assert info["token_hash"] is None and info["audience"] == self.site.origin
        assert not self.errors
        return info

    def connect(self, name="P", flags=()):
        self.invite(name, flags=flags)
        self.register()
        self.confirm()
        return self.login()


@contextmanager
def mobile(tmp_path, browser, lab, services):
    with LocalSite(tmp_path, browser).running() as site:
        site.install(lab.store)
        home = Home(site, lab, services)
        try:
            home.start()
            yield home
        finally:
            home.admin.close()
            home.context.close()
            if "remote" in services.active:
                services.stop("remote")
