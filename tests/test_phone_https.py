"""TLS + Unix socket + real Chrome worker. No external DNS, OS notification or phone."""

import os
import socket
import ssl
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import parse_headers
from types import SimpleNamespace

import http_ece
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from playwright.sync_api import expect
from private_tls import HOST, private_browser, temporary_identity
from test_queue import sign
from test_reconnect import button, controlled, submitted, traffic

from airm import push
from airm.common import PLATFORM, decode, encode, uid
from airm.db import one, seq
from tests.private_service import TEST_ORIGINS
from tests.test_notices import b64, point
from tests.test_private_options import configure


def test_pinned_tls_without_dns_or_redirect(tmp_path, monkeypatch):
    """Use the outbound TLS client against only a loopback sink and a disposable trust root."""
    temporary_identity(tmp_path)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(tmp_path / "test.pem", tmp_path / "test.key")
    client = ssl.create_default_context(cafile=str(tmp_path / "test.pem"))
    names = []
    tls.set_servername_callback(lambda _, name, __: names.append(name))
    address = ("192.0.2.8", 443)
    connections = []

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network lookup or connection")

    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.listen(2)
        listener.settimeout(5)

        class LocalSocket(socket.socket):
            def connect(self, dest):
                assert dest == address
                connections.append(dest)
                super().connect(listener.getsockname())

        def receive():
            raw, _ = listener.accept()
            raw.settimeout(5)
            with raw, tls.wrap_socket(raw, server_side=True) as conn, conn.makefile("rb") as f:
                assert f.readline() == b"POST /hint HTTP/1.1\r\n"
                headers = parse_headers(f)
                assert headers.get_all("Host") == [HOST]
                assert headers["Content-Encoding"] == "aes128gcm"
                assert headers["TTL"] == "57"
                assert f.read(int(headers["Content-Length"])) == payload
                conn.sendall(
                    b"HTTP/1.1 307 Temporary Redirect\r\nLocation: https://other.invalid/\r\n"
                    b"Content-Length: 0\r\nConnection: close\r\n\r\n"
                )

        monkeypatch.setattr(socket, "getaddrinfo", forbidden)
        monkeypatch.setattr(socket, "create_connection", forbidden)
        monkeypatch.setattr(
            push,
            "socket",
            SimpleNamespace(
                socket=LocalSocket, AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM
            ),
        )
        monkeypatch.setattr(push, "ssl", SimpleNamespace(create_default_context=lambda: client))
        payload = os.urandom(96)
        headers = {"Content-Encoding": "aes128gcm", "TTL": "57"}
        sent = pool.submit(receive)
        assert push.post(HOST, address[0], "/hint", payload, headers) == 307
        sent.result(timeout=6)
        assert names == [HOST] and connections == [address]

        refused = pool.submit(receive)
        with pytest.raises(ssl.SSLCertVerificationError):
            push.post("other.invalid", address[0], "/hint", payload, headers)
        with pytest.raises(ssl.SSLError):
            refused.result(timeout=6)
        assert names == [HOST, "other.invalid"] and connections == [address, address]


def fake_phone(recipient, auth):
    # Replace these APIs before any page script. Never call the native permission or PushManager.
    sub = {
        "endpoint": "https://web.push.apple.com/mock-" + uid(),
        "keys": {"auth": b64(auth), "p256dh": point(recipient.public_key())},
    }
    return (
        """(() => {
        const data = """
        + encode(sub)
        + """;
        const test = window.phoneTest = {installed:false, permission:"default", prompts:0,
            subscriptions:0, lookups:0, revoked:0, answer:"granted", keys:[]};
        const original=window.matchMedia.bind(window);
        window.matchMedia=q=>q==='(display-mode: standalone)'?{matches:test.installed}:original(q);
        Object.defineProperty(window,"Notification",{value:{
            get permission(){return test.permission;},
            async requestPermission(){
                test.prompts++;
                if(test.answer==="pending") await new Promise(r=>test.resume=r);
                return test.permission=test.answer;
            }
        }});
        let current;
        const manager = {
           async subscribe(opts){
               if(!opts.userVisibleOnly || test.permission!=="granted") throw new Error("permission");
               test.keys.push(opts.applicationServerKey);
               const id=++test.subscriptions;
               return current={toJSON:()=>({...data,endpoint:data.endpoint+"-"+id}),
                   async unsubscribe(){if(test.refuseRemoval) return false;current=null;test.revoked++;return true;}};
           },
           async getSubscription(){test.lookups++;return current;}
        };
        Object.defineProperty(ServiceWorkerRegistration.prototype,"pushManager",{get:()=>manager});
    })();"""
    )


def wait_for_socket(proc, path):
    end = time.monotonic() + 10
    while not path.exists():
        assert proc.poll() is None and time.monotonic() < end
        time.sleep(0.04)


@pytest.fixture(params=TEST_ORIGINS, ids=["default", "high-port"])
def phone(lab, services, browser, request):
    with authenticated_phone(
        lab, services, browser, request.param, private_browser, chrome_tap
    ) as session:
        yield session


@contextmanager
def authenticated_phone(lab, services, browser, origin, connect, notification):
    configure(lab, origin=origin)
    assert services.spawn("vapid-init").wait(6) == 0
    # Even fully configured test addresses must never send over the real transport.
    assert services.spawn("private", "--send-push").wait(6) == 2
    proc = subprocess.Popen(
        [sys.executable, "-m", "tests.private_service"],
        cwd=PLATFORM / "server",
        env=services.env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )
    services.active["private"] = proc
    wait_for_socket(proc, lab.store.root / "mobile.sock")
    recipient = ec.generate_private_key(ec.SECP256R1())
    auth = os.urandom(16)
    with connect(browser, lab, origin) as mobile:
        mobile.add_init_script(script=fake_phone(recipient, auth))
        page = mobile.new_page()
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("dialog", lambda dialog: dialog.accept())
        sign(page, origin, lab.mobile_secret)
        assert page.evaluate("window.isSecureContext && location.origin") == origin
        controlled(page)
        me = page.evaluate("async()=> (await fetch('/api/v1/me')).json()")
        assert me["private"] and me["role"] == "mobile" and me["push_key"]
        (cookie,) = mobile.cookies()
        assert cookie["name"] == "__Host-airm" and cookie["secure"] and cookie["httpOnly"]
        assert cookie["sameSite"] == "Strict" and "airm" not in page.evaluate("document.cookie")
        assert page.evaluate("async()=> (await fetch('/api/v1/snapshot?view=admin')).status") == 403
        calls = traffic(page)
        button(page, "설정").tap()
        expect(button(page, "알림 허용 및 구독")).to_be_disabled()
        assert page.evaluate("phoneTest.prompts") == 0
        # Simulate a browser cookie copied into the home app. A second login is mandatory.
        page.evaluate(
            "phoneTest.installed=true;window.dispatchEvent(new PageTransitionEvent('pageshow'))"
        )
        login = page.get_by_label("로그인 비밀", exact=True)
        expect(login).to_be_visible()
        assert not submitted(calls)
        login.fill(lab.mobile_secret)
        button(page, "로그인").tap()
        expect(page.get_by_role("checkbox", name="이 서버에")).to_be_visible()
        assert submitted(calls) == ["/sessions"]
        assert (
            me["session_id"]
            != page.evaluate("async()=> (await fetch('/api/v1/me')).json()")["session_id"]
        )
        calls.clear()
        yield SimpleNamespace(
            origin=origin,
            page=page,
            context=mobile,
            calls=calls,
            recipient=recipient,
            auth=auth,
            public=me["push_key"],
            tap_notice=notification(page, origin),
        )
        assert not errors


def double_tap(button):
    button.evaluate("(b)=>{b.click();b.click()}")


def opt_in(phone):
    p = phone.page
    ask = button(p, "알림 허용 및 구독")
    expect(ask).to_be_disabled()
    p.get_by_role("checkbox", name="이 서버에").check()
    expect(ask).to_be_enabled()
    phone.calls.clear()
    double_tap(ask)
    expect(button(p, "구독 해제")).to_be_visible()
    assert submitted(phone.calls) == ["/subscriptions"]
    assert p.evaluate("phoneTest.keys.at(-1)") == phone.public


def subscribe_from_other_session(phone, lab, origin):
    from airm.access import Boundary
    from airm.api import build
    from tests.support import Client

    old = Client(
        build(Boundary(lab.store, origin, True, phone.public)), lab.mobile_secret, standalone=True
    )
    receipt = old.post(
        "/subscriptions",
        0,
        code=201,
        consent=True,
        endpoint="https://web.push.apple.com/mock-" + uid(),
        keys={"auth": b64(phone.auth), "p256dh": point(phone.recipient.public_key())},
        application_key=phone.public,
    )
    return old, receipt


def test_prior_origin_requires_explicit_server_revocation(phone, lab):
    previous = next(o for o in TEST_ORIGINS if o != phone.origin)
    old, receipt = subscribe_from_other_session(phone, lab, previous)
    p = phone.page
    button(p, "받은함 열기").tap()
    expect(p.get_by_text("대기 중인 요청이 없습니다")).to_be_visible()
    button(p, "설정").tap()
    expect(p.get_by_text("이전 주소의 구독", exact=False)).to_be_visible()
    assert not submitted(phone.calls) and p.evaluate("phoneTest.prompts") == 0
    button(p, "구독 해제").tap()
    expect(button(p, "알림 허용 및 구독")).to_be_disabled()
    assert submitted(phone.calls) == ["/subscriptions/" + receipt["subscription_id"] + "/revoke"]
    assert p.evaluate("phoneTest.lookups===0 && phoneTest.revoked===0 && phoneTest.prompts===0")
    assert not old.get("/me")["subscription"]
    opt_in(phone)
    with lab.store.tx() as db:
        sub = one(db, "SELECT * FROM subscriptions WHERE state='active'")
        assert (
            sub["origin"] == phone.origin and sub["subscription_id"] != receipt["subscription_id"]
        )


def test_denial_offline_and_local_unsubscribe(phone, lab):
    p = phone.page
    p.evaluate("phoneTest.answer='denied'")
    p.get_by_role("checkbox", name="이 서버에").check()
    button(p, "알림 허용 및 구독").tap()
    expect(p.get_by_text("기기에서 알림 권한을 거절했습니다.")).to_be_visible()
    assert not submitted(phone.calls) and p.evaluate("phoneTest.subscriptions") == 0
    button(p, "받은함 열기").tap()
    expect(p.get_by_text("대기 중인 요청이 없습니다")).to_be_visible()
    p.evaluate("phoneTest.permission='default';phoneTest.answer='pending'")
    button(p, "설정").tap()
    p.get_by_role("checkbox", name="이 서버에").check()
    button(p, "알림 허용 및 구독").tap()
    p.wait_for_function("!!phoneTest.resume")
    phone.context.set_offline(True)
    expect(p.get_by_text("화면이 잠겼습니다")).to_be_visible()
    phone.context.set_offline(False)
    expect(button(p, "알림 허용 및 구독")).to_be_visible()
    p.evaluate("phoneTest.answer='granted';phoneTest.resume()")
    assert not submitted(phone.calls) and p.evaluate("phoneTest.subscriptions") == 0
    opt_in(phone)
    button(p, "구독 해제").tap()
    expect(button(p, "알림 허용 및 구독")).to_be_disabled()
    p.wait_for_function("phoneTest.revoked===1")
    assert submitted(phone.calls)[-1].endswith("/revoke") and len(submitted(phone.calls)) == 2
    with lab.store.tx() as db:
        sub = one(db, "SELECT * FROM subscriptions")
        assert sub["reason"] == "user" and sub["secret"] is None
        assert sub["endpoint_hash"] is None


def submit(phone, project):
    p = phone.page
    p.get_by_label("프로젝트 선택").select_option(project)
    button(p, "작업").tap()
    p.get_by_label("대화 제목").fill("HTTPS 시험")
    double_tap(button(p, "모의 대화 열기"))
    instruction = p.get_by_label("작업 지시")
    expect(instruction).to_be_visible(timeout=10000)
    instruction.fill("한 줄 추가")
    phone.calls.clear()
    double_tap(button(p, "작업 시작"))
    expect(p.get_by_role("button", name="파일 변경").first).to_be_visible(timeout=11000)
    assert len(submitted(phone.calls)) == 1 and submitted(phone.calls)[0].endswith("/tasks")


def delivery(phone, lab, state):
    end = time.monotonic() + 10
    while True:
        with lab.store.tx() as db:
            row = one(db, "SELECT * FROM notices")
        if row["state"] == state:
            break
        assert time.monotonic() < end, row["state"]
        time.sleep(0.05)
    encrypted = (lab.store.root / "delivery-1").read_bytes()
    assert row["notice_id"].encode() not in encrypted
    assert decode(
        http_ece.decrypt(
            encrypted, private_key=phone.recipient, auth_secret=phone.auth, version="aes128gcm"
        )
    ) == {"ref": row["notice_id"]}
    assert not (lab.store.root / "delivery-2").exists()
    return row["notice_id"], row["request_id"]


def click_hint(worker, ref, origin, *, cold=False):
    # Use the installed application's worker. Stub only presentation and window activation
    # (which need a hardware gesture) and supply a synthetic lifetime event.
    result = worker.evaluate(
        """async ref=>{
        const fire=async(type,fields)=>{
            let waiting;
            const ev=Object.assign(new Event(type), fields, {waitUntil:x=>{waiting=x}});
            self.dispatchEvent(ev);
            if (!waiting) throw Error('missing lifetime');
            return await waiting;
        };
        let shown;
        self.registration.showNotification=async(title,opts)=>{shown={title,...opts}};
        await fire("push",{data:{json:()=>({ref})}});
        WindowClient.prototype.focus=async function(){return this};
        let closed=false;
        const opened=[];
        self.clients.openWindow=async url=>{opened.push(url);return null;};
        await fire("notificationclick",{notification:{data:shown.data,close:()=>{closed=true}}});
        return {display:{...shown,closed},opened};
    }""",
        ref,
    )
    assert result["display"] == {
        "title": "AIRM",
        "body": "확인할 요청이 있습니다. 앱에서 확인하세요.",
        "data": {"ref": ref},
        "closed": True,
    }
    assert result["opened"] == ([origin + "/#notice//" + ref] if cold else [])
    return result["opened"]


def chrome_tap(page, origin):
    (worker,) = page.context.service_workers
    return lambda ref, cold=False: click_hint(worker, ref, origin, cold=cold)


def open_hint(phone, lab, ref, rid, done=False):
    p = phone.page
    with lab.store.tx() as db:
        before = seq(db)
    phone.calls.clear()
    phone.tap_notice(ref)
    expect(p.get_by_text("알림에서 연 요청")).to_be_visible()
    expect(button(p, "받은함에서 검토")).to_be_visible()
    for action in ("한 번 허용", "거절"):
        expect(button(p, action)).to_have_count(0)
    if done:
        expect(p.get_by_text("송신 완료", exact=True)).to_be_visible()
    allowed = {"/me", "/notices/" + ref, "/requests/" + rid}
    assert set(phone.calls) == {("GET", name) for name in allowed} and not submitted(phone.calls)
    with lab.store.tx() as db:
        assert seq(db) == before
        assert one(db, "SELECT count(*) n FROM tasks")["n"] == 1


@pytest.mark.parametrize("accept", [True, False])
def test_private_review_from_encrypted_hint(lab, services, browser, phone, accept):
    project = lab.project()
    lab.pc.revision(project)
    services.start("worker")
    p = phone.page
    opt_in(phone)
    submit(phone, project)
    ref, rid = delivery(phone, lab, "accepted")
    with lab.store.tx() as db:
        cid = one(db, "SELECT conversation_id FROM tasks")["conversation_id"]
    work = lab.store.root / "work" / cid / "line.txt"
    assert work.read_text() == "first\n"
    with browser.new_context() as desktop:
        pc = desktop.new_page()
        sign(pc, services.origin, lab.admin_secret)
        pc.goto(services.origin + f"/#inbox/{project}/{rid}")
        expect(button(pc, "한 번 허용")).to_be_enabled()
        open_hint(phone, lab, ref, rid)
        assert (
            lab.pc.get("/requests/" + rid)["delivery"] == "none" and work.read_text() == "first\n"
        )
        button(p, "받은함에서 검토").tap()
        expect(button(p, "거절")).to_be_enabled()
        phone.calls.clear()
        p.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide'))")
        expect(button(p, "한 번 허용")).to_have_count(0)
        p.evaluate("window.dispatchEvent(new PageTransitionEvent('pageshow'))")
        expect(button(p, "한 번 허용")).to_be_enabled()
        phone.context.set_offline(True)
        expect(p.get_by_text("화면이 잠겼습니다")).to_be_visible()
        phone.context.set_offline(False)
        expect(button(p, "거절")).to_be_enabled()
        assert not submitted(phone.calls)
        expect(p.locator('[data-side="before"]')).to_have_text("first")
        button(p, "변경 후").tap()
        expect(p.locator('[data-side="after"]')).to_contain_text("AIRM checked")
        assert p.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        double_tap(button(p, "한 번 허용" if accept else "거절"))
        for page in (p, pc):
            expect(page.get_by_text("일치", exact=True)).to_be_visible(timeout=9500)
            expect(page.get_by_text("송신 완료", exact=True)).to_be_visible()
        assert submitted(phone.calls) == ["/requests/" + rid + "/decisions"]
        r = lab.pc.get("/requests/" + rid)
        assert r["decision_by"] == lab.phone.auth["device_id"]
        assert r["state"] == ("accepted" if accept else "declined") and r["effect"] == "matched"
        assert r["item_state"] == ("completed" if accept else "declined")
        assert r["decided_at"] <= r["attempted_at"] <= r["written_at"] <= r["closed_at"]
        assert lab.pc.get("/tasks/" + r["task_id"])["state"] == "completed"
        open_hint(phone, lab, ref, rid, True)
        assert work.read_text() == "first\n" + ("AIRM checked\n" if accept else "")
        assert (lab.path / "P/line.txt").read_text() == "first\n"
        assert not (lab.store.root / "delivery-2").exists()
        button(pc, "작업 보기").click()
        button(pc, "대화 닫기").click()
        expect(button(pc, "모의 대화 열기")).to_be_visible(timeout=9000)


def test_gone_then_reopt_in_and_lost_device(lab, services, phone):
    project = lab.project()
    lab.pc.revision(project)
    services.start("worker")
    opt_in(phone)
    (lab.store.root / "gone").touch()
    submit(phone, project)
    ref, rid = delivery(phone, lab, "failed")
    p = phone.page
    assert lab.pc.get("/requests/" + rid)["state"] == "pending"
    assert p.evaluate("async ref=>(await fetch('/api/v1/notices/'+ref)).status", ref) == 410
    button(p, "설정").tap()
    expect(p.get_by_text("푸시 서비스에서 구독이 만료됐습니다.", exact=False)).to_be_visible()
    with lab.store.tx() as db:
        old = one(db, "SELECT * FROM subscriptions")
        assert old["reason"] == "gone" and old["secret"] is None
    p.evaluate("phoneTest.refuseRemoval=true")
    p.get_by_role("checkbox", name="이 서버에").check()
    phone.calls.clear()
    double_tap(button(p, "알림 허용 및 구독"))
    expect(p.get_by_text("이 기기에서 알림을 설정할 수 없습니다.", exact=False)).to_be_visible()
    assert not submitted(phone.calls) and p.evaluate("phoneTest.subscriptions") == 1
    p.evaluate("phoneTest.refuseRemoval=false")
    p.get_by_role("checkbox", name="이 서버에").uncheck()
    opt_in(phone)
    assert p.evaluate("[phoneTest.subscriptions,phoneTest.revoked]") == [2, 1]
    button(p, "받은함 열기").tap()
    expect(p.get_by_role("button", name="파일 변경").first).to_be_visible()
    phone.calls.clear()
    lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
    p.evaluate("window.dispatchEvent(new PageTransitionEvent('pageshow'))")
    expect(p.get_by_label("로그인 비밀", exact=True)).to_be_visible()
    assert not submitted(phone.calls) and not (lab.store.root / "delivery-2").exists()
    with lab.store.tx() as db:
        assert one(db, "SELECT count(*) n FROM subscriptions WHERE secret IS NOT NULL")["n"] == 0
    assert lab.pc.get("/requests/" + rid)["delivery"] == "none"


def test_cold_notification_offline_and_expired_session(phone, lab, services):
    project = lab.project()
    lab.pc.revision(project)
    services.start("worker")
    opt_in(phone)
    submit(phone, project)
    ref, rid = delivery(phone, lab, "accepted")
    phone.page.close()
    with lab.store.tx(True) as db:
        assert (
            db.execute(
                "UPDATE sessions SET expires_at=created_at WHERE standalone=1 AND audience=?",
                (phone.origin,),
            ).rowcount
            == 1
        )
        before = seq(db)
    (url,) = phone.tap_notice(ref, cold=True)
    p = phone.context.new_page()
    p.add_init_script("Object.defineProperty(navigator,'standalone',{value:true})")
    errors = []
    p.on("pageerror", lambda error: errors.append(str(error)))
    calls = traffic(p)
    phone.context.set_offline(True)
    opened = p.goto(url, wait_until="domcontentloaded")
    assert opened and opened.status == 503 and opened.headers["cache-control"] == "no-store"
    expect(p.get_by_text("연결이 끊겼습니다")).to_be_visible()
    assert not calls and not p.locator("form").count()
    phone.context.set_offline(False)
    login = p.get_by_label("로그인 비밀", exact=True)
    expect(login).to_be_visible()
    assert set(calls) == {("GET", "/me")}
    assert not p.get_by_text("파일 변경 검토").count()
    login.fill(lab.mobile_secret)
    button(p, "로그인").tap()
    expect(p.get_by_text("알림에서 연 요청")).to_be_visible()
    assert submitted(calls) == ["/sessions"]
    allowed = {("GET", "/me"), ("GET", "/notices/" + ref), ("GET", "/requests/" + rid)}
    assert set(calls) == allowed | {("POST", "/sessions")}
    for action in ("한 번 허용", "거절"):
        expect(button(p, action)).to_have_count(0)
    calls.clear()
    p.reload()
    expect(p.get_by_text("알림에서 연 요청")).to_be_visible()
    assert set(calls) == allowed
    with lab.store.tx() as db:
        assert seq(db) == before
        row = one(db, "SELECT * FROM requests")
        assert row["request_id"] == rid and row["state"] == "pending"
        assert not row["decided_at"] and not row["attempted_at"]
        assert one(db, "SELECT count(*) n FROM tasks")["n"] == 1
    assert not errors and not (lab.store.root / "delivery-2").exists()


def test_cold_reconnect_before_private_route_is_ready(phone, lab):
    """The one online event can arrive before the private route is usable."""
    phone.page.close()
    with lab.store.tx(True) as db:
        assert (
            db.execute(
                "UPDATE sessions SET expires_at=created_at WHERE standalone=1 AND audience=?",
                (phone.origin,),
            ).rowcount
            == 1
        )
        before = seq(db)
    page = phone.context.new_page()
    page.add_init_script(
        """Object.defineProperty(navigator,'standalone',{value:true});
        Object.defineProperty(navigator,'onLine',{value:true});
        window.addEventListener('online', event => {
          if (event.isTrusted) event.stopImmediatePropagation();
        }, true);"""
    )
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    calls = traffic(page)
    navigations = []

    def observe(response):
        if response.request.is_navigation_request():
            navigations.append((response.request.method, response.status))

    page.on("response", observe)
    url = phone.origin + "/#notice//" + uid()
    phone.context.set_offline(True)
    first = page.goto(url, wait_until="domcontentloaded")
    assert first and first.status == 503
    expect(page.get_by_text("연결이 끊겼습니다")).to_be_visible()
    with page.expect_response(lambda r: r.request.is_navigation_request()) as reload:
        page.evaluate("() => { window.firstPage=true; window.dispatchEvent(new Event('online')) }")
    assert reload.value.status == 503
    page.wait_for_function("window.firstPage !== true")
    expect(page.get_by_text("연결이 끊겼습니다")).to_be_visible()
    assert not calls and not page.locator("form").count()
    # The network is restored, but the browser already announced it above.
    phone.context.set_offline(False)
    expect(page.get_by_label("로그인 비밀", exact=True)).to_be_visible()
    assert navigations == [("GET", 503), ("GET", 503), ("GET", 200)]
    assert page.url == url and not errors
    assert set(calls) == {("GET", "/me")}
    with lab.store.tx() as db:
        assert seq(db) == before
        assert not db.execute("SELECT 1 FROM requests").fetchone()


def test_subscription_survives_unrelated_project_refresh(phone, lab):
    page = phone.page
    page.evaluate("phoneTest.answer='pending'")
    page.get_by_role("checkbox", name="이 서버에").check()
    double_tap(button(page, "알림 허용 및 구독"))
    page.wait_for_function("!!phoneTest.resume")
    assert not submitted(phone.calls)
    project = lab.project("new-while-prompting")
    expect(
        page.locator('select[aria-label="프로젝트 선택"] option[value="' + project + '"]')
    ).to_have_count(1, timeout=9500)
    assert not submitted(phone.calls)
    page.evaluate("phoneTest.answer='granted';phoneTest.resume()")
    expect(button(page, "구독 해제")).to_be_visible()
    assert submitted(phone.calls) == ["/subscriptions"]
    assert page.evaluate("[phoneTest.prompts,phoneTest.subscriptions]") == [1, 1]
    with lab.store.tx() as db:
        assert one(db, "SELECT count(*) n FROM subscriptions WHERE state='active'")["n"] == 1


def test_subscription_change_cancels_an_older_prompt(phone, lab):
    page = phone.page
    page.evaluate("phoneTest.answer='pending'")
    page.get_by_role("checkbox", name="이 서버에").check()
    double_tap(button(page, "알림 허용 및 구독"))
    page.wait_for_function("!!phoneTest.resume")
    _, receipt = subscribe_from_other_session(phone, lab, phone.origin)
    expect(button(page, "구독 해제")).to_be_visible(timeout=9500)
    page.evaluate("phoneTest.answer='granted';phoneTest.resume()")
    expect(button(page, "구독 해제")).to_be_enabled()
    assert not submitted(phone.calls)
    assert page.evaluate("[phoneTest.prompts,phoneTest.subscriptions,phoneTest.revoked]") == [
        1,
        0,
        0,
    ]
    with lab.store.tx() as db:
        assert (
            one(db, "SELECT subscription_id FROM subscriptions WHERE state='active'")[
                "subscription_id"
            ]
            == receipt["subscription_id"]
        )
