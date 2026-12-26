"""A local-only AIRM desktop survives loss of its outbound Worker link."""

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from playwright.sync_api import expect
from remote_lab import LocalSite
from remote_phone import Home, await_state, button
from test_queue import sign
from test_remote_install import publish
from test_remote_link import listeners

from airm.common import PLATFORM
from airm.remote import desktop
from airm.remote import provision as pc


@contextmanager
def launch(lab, command=None):
    args = command or [sys.executable, "-B", "-m", "airm.remote.desktop"]
    env = dict(os.environ, AIRM_HOME=str(lab.store.root), HOME=str(lab.path))
    proc = subprocess.Popen(
        [*args, "start", "--background", "--rehearsal"],
        cwd=PLATFORM / "server",
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        entry = None
        while time.monotonic() < deadline:
            assert proc.poll() is None
            entry = desktop.running(lab.store)
            if entry:
                break
            time.sleep(0.05)
        assert entry and entry.pid == proc.pid
        inodes = listeners(proc.pid)
        assert len(inodes) == 1
        local = [
            line.split()[1]
            for line in Path(f"/proc/{proc.pid}/net/tcp").read_text().splitlines()[1:]
            if line.split()[9] in inodes
        ]
        assert local == [f"0100007F:{entry.port:04X}"]
        yield proc, SimpleNamespace(origin=entry.url)
        desktop.stop_pc(lab.store)
        assert proc.wait(timeout=8) == 0 and not desktop.running(lab.store)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def test_local_pc_unpublished_and_stale_commands(lab, browser):
    store = lab.store
    lab.project()
    (store.root / "desktop.stop").write_bytes(b"0" * 32)
    with launch(lab) as (proc, services), browser.new_page() as page:
        sign(page, services.origin, lab.admin_secret)
        button(page, "PC 관리").click()
        expect(page.get_by_text("원격 서비스 준비 필요", exact=True)).to_be_visible()
        assert desktop.status(store) == {
            "pc": services.origin,
            "relay": "missing",
            "worker": "stopped",
            "phone_paired": False,
        }
        desktop.start(store, browse=False)
        assert proc.poll() is None and desktop.signal_pc(store, "retry")
    assert not desktop.signal_pc(store, "retry")
    assert desktop.status(store)["pc"] is None


def exercise(lab, browser, site, source, command=None):
    store = lab.store
    with site.running():
        pc.activate(store, source)
        site.stop()
        with launch(lab, command) as (proc, services):
            await_state(lab, proc, {"offline"})
            site.start()
            await_state(lab, proc, {"online"})
            assert desktop.signal_pc(store, "pause")
            await_state(lab, proc, {"offline"})
            assert proc.poll() is None
            assert desktop.signal_pc(store, "retry")
            await_state(lab, proc, {"online"})
            home = Home(site, lab, services)
            try:
                home.connect()
                assert desktop.status(store)["phone_paired"]
                assert not home.errors
            finally:
                home.admin.close()
                home.context.close()
        with launch(lab, command) as (proc, services):
            await_state(lab, proc, {"online"})
            assert desktop.status(store)["phone_paired"]
            pc.block(store)
            await_state(lab, proc, {"disabled"})
            assert desktop.signal_pc(store, "retry")
            with browser.new_page() as admin:
                sign(admin, services.origin, lab.admin_secret)
                button(admin, "PC 관리").click()
                expect(admin.get_by_text("원격 차단됨", exact=True)).to_be_visible()
                assert not desktop.status(store)["phone_paired"] and proc.poll() is None
        with launch(lab, command) as (proc, services):
            with browser.new_page() as admin:
                sign(admin, services.origin, lab.admin_secret)
                button(admin, "PC 관리").click()
                expect(admin.get_by_text("원격 차단됨", exact=True)).to_be_visible()
            assert desktop.status(store)["relay"] == "disabled" and proc.poll() is None
        pc.remove(store)
        assert not list((store.root / "secrets").glob("remote*"))


def test_desktop_recovers_connection_until_disabled(tmp_path, lab, browser):
    lab.project()
    site = LocalSite(tmp_path, browser)
    source = publish(site, lab.store, Ed25519PrivateKey.generate())
    exercise(lab, browser, site, source)
