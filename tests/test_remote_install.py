"""Install a signed app and a separate Worker, both served only on loopback."""

import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from manual_remote_trial import PROJECT, check, verify_absence
from playwright.sync_api import expect
from remote_lab import LocalSite
from remote_phone import Home, button, heading
from test_reconnect import controlled
from test_remote_recovery import set_visible
from test_remote_work import row, storage
from websockets.exceptions import InvalidStatus

from airm.common import Problem, now, uid
from airm.db import one
from airm.remote import probe
from airm.remote import provision as pc
from airm.remote.bundle import build
from airm.remote.config import Trial, configured


def publish(site, store, signer, *, trial=None, rotate=False, reactivate=False):
    bundle = build(site.origin, site.relay, uid(), local=True)
    path = site.root / bundle.app.release
    bundle.save(path, signer)
    src = pc.Source(path, signer.public_key(), True)
    verifier = pc.issue(
        store,
        src,
        trial=trial,
        rotate=rotate,
        reactivate=reactivate,
        ca=(site.root / "test.pem").read_text(),
    )
    site.mount(src.verified(), verifier, trial.until if trial else None)
    return src


def test_first_install_wrong_headers_retry_qr_and_full_stop(tmp_path, lab, services, browser):
    store = lab.store
    project = lab.project("Fixture")
    lab.project("NotShared")
    signer = Ed25519PrivateKey.generate()
    stamp = now()
    trial = Trial(project_id=project, start=stamp, until=stamp + 180000)
    site = LocalSite(tmp_path, browser)
    src = publish(site, store, signer, trial=trial)
    with site.running():
        site.omit_header = "Content-Security-Policy"
        with pytest.raises(Problem, match="hosting_headers"):
            pc.activate(store, src)
        assert pc.active(store) is None and pc.pending(store)
        site.omit_header = None
        original = site.files["/sw.js"]
        site.files["/sw.js"] += b" "
        with pytest.raises(Problem, match="release_changed"):
            pc.activate(store, src)
        site.files["/sw.js"] = original
        result = pc.activate(store, src)
        assert result["verified_bytes"] == src.verified().inventory()["public_bytes"]
        assert not pc.pending(store)
        assert pc.activate(store, src)["state"] == "installed"
        assert not any("?" in name or "#" in name for name in site.requests)
        home = Home(site, lab, services)
        try:
            proc = home.start()
            page = home.page
            first = home.connect("Fixture")
            expect(home.pc.get_by_text("시험 연결", exact=False).first).to_be_visible()
            assert not home.pc.get_by_role("checkbox", name="NotShared 읽기").count()
            assert not home.pc.get_by_role("checkbox", name="상세 로그", exact=True).count()
            assert "NotShared" not in page.locator("body").inner_text()
            row(page, "Fixture").click()
            expect(page.get_by_text("실험 묶음 만들기", exact=True)).to_have_count(0)
            set_visible(page, False)
            expect(page.locator("#root")).to_be_hidden()
            set_visible(page, True)
            expect(page.locator(".phone-desk")).to_be_visible(timeout=14000)
            page.goto("about:blank")
            start = time.monotonic()
            page.goto(site.origin + "/#inbox")
            expect(heading(page, "받은함")).to_be_visible(timeout=14000)
            print("installed-home-ms", round((time.monotonic() - start) * 1000))
            assert not button(page, "패스키로 로그인").count()
            with store.tx() as db:
                assert (
                    one(db, "SELECT session_id FROM remote_sessions")["session_id"]
                    == first["session_id"]
                )
                assert not db.execute("SELECT 1 FROM remote_receipts").fetchone()
                assert not db.execute(
                    "SELECT 1 FROM remote_grants WHERE notes OR experiments OR codex OR logs"
                ).fetchone()
            pc.block(store)
            assert proc.wait(timeout=12) == 0
            expect(page.locator(".phone-desk")).to_have_count(0, timeout=12000)
            assert not home.errors
            pc.remove(store)
            assert not list((store.root / "secrets").glob("remote*"))
            assert lab.pc.get("/remote/status")["state"] == "disabled"
            assert lab.pc.get("/me")["role"] == "admin"
            with store.tx() as db:
                assert one(db, "SELECT count(*) n FROM projects")["n"] == 2
                for table in (
                    "remote_grants",
                    "remote_installations",
                    "remote_sessions",
                    "remote_pairs",
                ):
                    assert not db.execute("SELECT 1 FROM " + table).fetchone()
        finally:
            home.context.close()
            home.admin.close()
            services.stop("remote")


def test_trial_browser_uses_only_its_synthetic_project(tmp_path, lab, browser):
    site = LocalSite(tmp_path, browser)
    stamp = now()
    scope = Trial(project_id=lab.project(PROJECT), start=stamp, until=stamp + 180000)
    source = publish(site, lab.store, Ed25519PrivateKey.generate(), trial=scope)
    with site.running():
        pc.activate(lab.store, source)
        wrong = scope.model_copy(update={"project_id": uid()})
        with pytest.raises(Problem, match="trial_only"):
            check(lab.store, wrong, lab.admin_secret, site, rehearsal=True)
        stats = check(lab.store, scope, lab.admin_secret, site, rehearsal=True)
        assert stats["bytes"] and stats["reopen_ms"] and stats["network_ms"]
        print("synthetic-read-only", dict(stats))
        verify_absence(lab.store)
        pc.remove(lab.store)
        assert not list((lab.store.root / "secrets").glob("remote*"))


def test_same_home_after_trial_withdrawal_needs_new_pc_confirmation(
    tmp_path, lab, services, browser
):
    """Retain the phone profile and OS authenticator across 404 and a fresh publication."""
    store = lab.store
    old = lab.project("One-time fixture")
    replacement = lab.project("Next project")
    site = LocalSite(tmp_path, browser)
    stamp = now()
    scope = Trial(project_id=old, start=stamp, until=stamp + 180000)
    source = publish(site, store, Ed25519PrivateKey.generate(), trial=scope)
    with site.running():
        pc.activate(store, source)
        home = Home(site, lab, services)
        page = home.page
        try:
            home.start()
            first = home.connect("One-time fixture")
            controlled(page)
            expect(row(page, "One-time fixture")).to_be_visible()
            peer = home.device
            previous = configured(store, True).options
            pc.block(store)
            expect(page.locator(".phone-desk")).to_have_count(0, timeout=12000)
            services.stop("remote")
            pc.remove(store)
            verify_absence(store)
            site.stop()
            site.files.clear()
            response = page.reload()
            assert response and response.status == 404
            assert "One-time fixture" not in page.locator("body").inner_text()

            new = publish(site, store, Ed25519PrivateKey.generate(), reactivate=True)
            site.start()
            pc.activate(store, new)
            current = configured(store, True).options
            assert current.app.origin == previous.app.origin and current.pin != previous.pin
            assert current.app.release != previous.app.release
            home.start()
            page.reload()
            expect(heading(page, "등록 상태 확인 필요")).to_be_visible(timeout=14000)
            assert storage(page) == ["pc"]
            assert not page.locator(".phone-desk").count()
            assert not button(page, "패스키로 로그인").count()
            with store.tx() as db:
                assert not db.execute("SELECT 1 FROM remote_installations").fetchone()
                assert not db.execute("SELECT 1 FROM remote_sessions").fetchone()
                assert not db.execute("SELECT 1 FROM remote_grants").fetchone()

            clear = button(page, "이 앱의 등록 정보 지우기")
            with page.expect_event("dialog") as warning:
                page.once("dialog", lambda d: d.dismiss())
                clear.click()
            assert "PC에서 이전 등록을 철회했나요?" in warning.value.message
            assert storage(page) == ["pc"]
            page.once("dialog", lambda d: d.accept())
            clear.click()
            expect(heading(page, "QR로 연결")).to_be_visible()
            assert storage(page) == []
            home.admin.clear_cookies()
            home.invite("Next project")
            home.register(copy=False)
            home.confirm()
            second = home.login()
            assert peer != home.device and first["session_id"] != second["session_id"]
            expect(row(page, "Next project")).to_be_visible()
            assert "One-time fixture" not in page.locator("body").inner_text()
            with store.tx() as db:
                assert one(db, "SELECT COUNT(*) AS n FROM remote_sessions")["n"] == 1
                grant = one(db, "SELECT * FROM remote_grants")
                assert grant["device_id"] == home.device
                assert grant["project_id"] == replacement and replacement != old
                assert not any(grant[k] for k in ("notes", "logs", "experiments", "codex"))
                assert not db.execute("SELECT 1 FROM remote_receipts").fetchone()
            assert not home.errors
        finally:
            home.context.close()
            home.admin.close()
            if "remote" in services.active:
                services.stop("remote")
        pc.block(store)
        pc.remove(store)
        verify_absence(store)


def test_rotating_the_pc_changes_the_live_room(tmp_path, lab, browser):
    s = lab.store
    site = LocalSite(tmp_path, browser)
    key = Ed25519PrivateKey.generate()
    src = publish(site, s, key)
    with site.running():
        pc.activate(s, src)
        old = configured(s, True)
        site.stop()
        other = publish(site, s, key, rotate=True)
        site.start()
        with pytest.raises(InvalidStatus) as stale:
            probe.relay(old)
        assert stale.value.response.status_code in (403, 404)
        pc.activate(s, other)
        new = configured(s, True)
        assert old.credential != new.credential and new.secret == old.secret
        assert new.app.release != old.app.release and not old.current()
        assert not Path(s.root / "secrets" / old.options.keyfile).exists()
        pc.block(s)
        pc.remove(s)
