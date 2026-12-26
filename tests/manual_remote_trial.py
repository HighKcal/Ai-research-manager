"""Attended trial only. Neither normal pytest collection nor the PC package launches OAuth."""

import argparse
import os
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright
from remote_phone import Home, button, heading
from test_remote_link import listeners
from test_remote_recovery import set_visible
from test_remote_work import ready, row

from airm.common import Problem, require
from airm.db import Store, one
from airm.remote import desktop, operator, trial
from airm.remote.config import Trial, configured
from airm.remote.deployment import Journal
from airm.remote.provider import ProviderFailure

PROJECT = "AIRM 연결 시험"


def verify_absence(store):
    with store.tx() as db:
        assert not one(db, "SELECT enabled FROM remote_control")["enabled"]
        for table in (
            "remote_installations",
            "remote_sessions",
            "remote_pairs",
            "remote_grants",
            "remote_challenges",
            "remote_receipts",
            "subscriptions",
        ):
            assert not db.execute("SELECT 1 FROM " + table).fetchone()


def observed_read(home, app, scope):
    # Only aggregate lengths. No screenshots on disk, network traces or console messages.
    page = home.page
    stats = Counter()

    def observe(ws):
        stats["sockets"] += 1
        if ws.url != f"{app.relay}/v2/{app.release}":
            stats["unexpected"] += 1

        def count(direction, frame):
            data = frame if isinstance(frame, bytes) else frame.encode()
            stats[direction] += 1
            stats["bytes"] += len(data)
            if PROJECT.encode() in data or scope.project_id.encode() in data:
                stats["plaintext"] += 1

        ws.on("framesent", lambda f: count("sent", f))
        ws.on("framereceived", lambda f: count("received", f))

    def static_sample():
        # Resource Timing transferSize is a browser estimate, with cache hits often at zero.
        # Keep only aggregate counts. Navigation URLs may include a pairing hint.
        count, amount = page.evaluate("""() => {
          const all = ['navigation', 'resource'].flatMap(k => performance.getEntriesByType(k));
          const served = all.filter(e => e.name.startsWith(location.origin + '/') && e.transferSize);
          return [served.length, served.reduce((sum, e) => sum + e.transferSize, 0)];
        }""")
        stats["http_responses"] += count
        stats["http_estimate"] += amount

    page.on("websocket", observe)
    first = home.connect(PROJECT)
    ready(page)
    expect(home.pc.get_by_text("시험 연결", exact=False).first).to_be_visible()
    expect(home.pc.get_by_role("checkbox")).to_have_count(1)
    row(page, PROJECT).click()
    ready(page)
    expect(heading(page, PROJECT)).to_be_visible()
    for action in ("실험 묶음 만들기", "대화 시작"):
        expect(page.get_by_text(action, exact=True)).to_have_count(0)
    set_visible(page, False)
    expect(page.locator("#root")).to_be_hidden()
    set_visible(page, True)
    ready(page)
    expect(heading(page, PROJECT)).to_be_visible()
    static_sample()
    page.goto("about:blank")
    start = time.monotonic()
    page.goto(app.origin + "/#inbox")
    expect(heading(page, "받은함")).to_be_visible(timeout=16000)
    ready(page)
    stats["reopen_ms"] = round((time.monotonic() - start) * 1000)
    static_sample()
    home.context.set_offline(True)
    expect(heading(page, "원격 연결 불가")).to_be_visible()
    page.reload()
    expect(heading(page, "연결이 끊겼습니다")).to_be_visible()
    assert PROJECT not in page.locator("body").inner_text()
    start = time.monotonic()
    home.context.set_offline(False)
    expect(heading(page, "받은함")).to_be_visible(timeout=16000)
    ready(page)
    stats["network_ms"] = round((time.monotonic() - start) * 1000)
    expect(row(page, PROJECT)).to_be_visible()
    static_sample()
    store = home.lab.store
    with store.tx() as db:
        assert (
            one(db, "SELECT session_id FROM remote_sessions")["session_id"] == first["session_id"]
        )
        assert one(db, "SELECT count(*) n FROM sessions WHERE device_id=?", home.device)["n"] == 1
        assert not db.execute("SELECT 1 FROM remote_receipts").fetchone()
        assert one(db, "SELECT count(*) n FROM remote_grants")["n"] == 1
        grant = one(db, "SELECT * FROM remote_grants WHERE device_id=?", home.device)
        assert grant["project_id"] == scope.project_id
        assert not any(grant[k] for k in ("notes", "logs", "experiments", "codex"))
    assert stats["http_responses"] > 0 and stats["http_estimate"] > 0
    assert stats["sockets"] >= 4 and stats["sent"] > 0 and stats["received"] > 0
    assert not stats["unexpected"] and not stats["plaintext"] and not home.errors
    home.pc.once("dialog", lambda d: d.accept())
    button(home.pc, "원격 긴급 차단").click()
    expect(page.locator(".phone-desk")).to_have_count(0, timeout=16000)
    verify_absence(store)
    return stats


def check(store: Store, scope: Trial, password: str, site, *, rehearsal: bool):
    cfg = configured(store, rehearsal)
    scope.check()
    require(
        cfg.options.trial == scope
        and not cfg.options.allow_apple_push
        and cfg.app.origin == site.origin
        and cfg.app.relay == site.relay,
        "trial_only",
        403,
    )
    with store.tx() as db:
        assert one(db, "SELECT count(*) n FROM projects")["n"] == 1
        assert (
            one(db, "SELECT name FROM projects WHERE project_id=?", scope.project_id)["name"]
            == PROJECT
        )
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert not desktop.running(store)
        pc = pool.submit(
            desktop.start, store, rehearsal=rehearsal, browse=False, until=scope.until, port=0
        )
        try:
            until = time.monotonic() + 45
            while True:
                if pc.done():
                    pc.result()
                    raise RuntimeError("Trial endpoint stopped")
                live = desktop.running(store)
                if live and desktop.status(store)["relay"] == "online":
                    break
                assert time.monotonic() < until
                time.sleep(0.1)
            assert live.pid == os.getpid() and live.url == f"http://127.0.0.1:{live.port}"
            lab = SimpleNamespace(store=store, admin_secret=password)
            home = Home(site, lab, SimpleNamespace(origin=live.url), rehearsal=rehearsal)
            try:
                stats = observed_read(home, cfg.app, scope)
                pc.result(timeout=20)
                assert not desktop.running(store)
                return stats
            finally:
                home.context.close()
                home.admin.close()
        finally:
            if not pc.done():
                desktop.stop_pc(store)
            pc.result(timeout=25)


def online(store: Store, scope: Trial, password: str):
    app = configured(store).app
    relay = urlsplit(app.relay).hostname
    # Fresh user data and real public trust. No operator environment in the test browser.
    hosts = f"EXCLUDE 127.0.0.1, EXCLUDE {app.rp}, EXCLUDE {relay}, MAP * ~NOTFOUND"
    with (
        tempfile.TemporaryDirectory(prefix="airm-test-web-") as home,
        sync_playwright() as tool,
        tool.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            chromium_sandbox=True,
            headless=True,
            env={"PATH": "/usr/bin:/bin", "HOME": home, "LANG": "C.UTF-8"},
            args=[
                "--disable-background-networking",
                "--disable-gpu",
                "--no-first-run",
                "--disable-sync",
                "--no-proxy-server",
                "--host-resolver-rules=" + hosts,
            ],
        ) as browser,
    ):
        assert not listeners(os.getpid())
        site = SimpleNamespace(browser=browser, origin=app.origin, relay=app.relay)
        result = check(store, scope, password, site, rehearsal=False)
        assert not listeners(os.getpid())
        print("Chrome", browser.version, "합성 프로젝트 1개 조회 · 추가 로그인·업무 쓰기 0건")
        print("홈 앱 재진입·모의 망 복구 시간(ms), HTTP 전송 추정 및 WSS 집계", dict(result))


def main():
    parser = argparse.ArgumentParser(
        description="허용된 전용 무료 계정에서 합성 조회 시험 후 즉시 회수"
    )
    parser.add_argument("--trial", action="store_true", required=True)
    parser.parse_args()
    os.umask(0o077)
    if not (__debug__ and sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("개인 운영자 터미널과 활성화된 검사가 필요합니다.")
    with Journal(operator.journal_path(True)).lock() as journal:
        operator.operate(journal, "trial", trial_check=online)
        plan = journal.read()
        assert plan and plan.trial and plan.phase == "retired"
        store = trial.existing(journal.folder, plan.trial)
        verify_absence(store)
        assert not list((store.root / "secrets").glob("remote*"))
        assert not (journal.folder / "secrets" / "publisher.key").exists()
        with store.tx() as db:
            assert not db.execute(
                "SELECT 1 FROM devices WHERE revoked_at IS NULL OR secret_hash IS NOT NULL"
            ).fetchone()
            assert not db.execute("SELECT 1 FROM sessions WHERE revoked_at IS NULL").fetchone()
        print("시험 로그인·기기·키와 두 사업자 배포 회수 확인")


def error_type(kind, _exception, _traceback):
    # Browser errors can contain the complete invitation URL. Never echo exception text.
    print(f"시험 중단 ({kind.__name__}) · status에서 회수 상태를 확인하세요.", file=sys.stderr)


if __name__ == "__main__":
    sys.excepthook = error_type
    try:
        main()
    except Problem as exc:
        if isinstance(exc, ProviderFailure):
            print(exc.endpoint, file=sys.stderr)
        sys.exit(
            operator.GUIDANCE.get(exc.code, "운영자 상태를 확인하세요.") + " (" + exc.code + ")"
        )
