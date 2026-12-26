"""Exercise a delivered PC archive on two unconnected Linux links, including a frozen tab."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import playwright
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from manual_remote_package import checked_copy
from manual_remote_trial import PROJECT, verify_absence
from playwright.sync_api import expect
from private_tls import require_delivery_network
from remote_lab import LocalSite, offline_checks
from remote_phone import Home, await_state, button, heading
from test_remote_desktop import launch
from test_remote_install import publish
from test_remote_package import installed
from test_remote_work import ready, row

from airm.common import now
from airm.db import one
from airm.remote import provision
from airm.remote.config import Trial


def prepare(root: Path):
    archive = root / "AIRM-PC.pyz"
    checked_copy(sys.argv[1:], archive)
    archive.chmod(0o700)

    # Playwright 1.66.1 forces every tab to stay focused. Turn off that one
    # emulation in a disposable driver, never in the environment or the app.
    driver = root / "playwright"
    shutil.copytree(
        Path(playwright.__file__).parent, driver, ignore=shutil.ignore_patterns("__pycache__")
    )
    bundle = driver / "driver/package/lib/coreBundle.js"
    source = bundle.read_text()
    focus = 'this._client.send("Emulation.setFocusEmulationEnabled", { enabled: true })'
    if source.count(focus) != 1:
        sys.exit("Check the locked driver before testing background visibility.")
    bundle.write_text(source.replace(focus, focus.replace("true", "false")))


def ip(*args: str):
    subprocess.run(["/usr/sbin/ip", *args], check=True, timeout=3)


def check_back(home, project, session):
    page = home.page
    expect(heading(page, PROJECT)).to_be_visible(timeout=18000)
    ready(page)
    assert not home.errors and page.evaluate("!document.hidden && navigator.onLine")
    with home.lab.store.tx() as db:
        assert one(db, "SELECT session_id FROM remote_sessions")["session_id"] == session
        assert one(db, "SELECT count(*) n FROM sessions WHERE device_id=?", home.device)["n"] == 1
        for table in ("remote_receipts", "tasks", "runs", "subscriptions"):
            assert not db.execute("SELECT 1 FROM " + table).fetchone()
        grant = one(db, "SELECT * FROM remote_grants")
        assert grant["project_id"] == project
        assert not any(grant[k] for k in ("notes", "logs", "experiments", "codex"))


def exercise(home, project):
    page = home.page
    links = []
    page.on("websocket", links.append)
    session = home.connect(PROJECT)["session_id"]
    ready(page)
    row(page, PROJECT).click()
    check_back(home, project, session)
    # The standalone launch is simulated. Observe native visibility and network events.
    page.evaluate("""() => {
      window.airmEvents = [];
      for (const name of ["offline", "online", "visibilitychange", "freeze", "resume"]) {
        const target = ["offline","online"].includes(name) ? window : document;
        target.addEventListener(name, () => window.airmEvents.push(name));
      }
    }""")
    current = links[-1]
    ip("link", "set", "airm-test", "down")
    expect(heading(page, "원격 연결 불가")).to_be_visible(timeout=12000)
    assert (
        not page.evaluate("navigator.onLine") and PROJECT not in page.locator("body").inner_text()
    )
    start = time.monotonic()
    ip("link", "set", "airm-back", "up")
    check_back(home, project, session)
    assert current.is_closed() and links[-1] is not current
    foreground = round(1000 * (time.monotonic() - start))

    cdp = home.context.new_cdp_session(page)
    cdp.send("Page.enable")

    def freeze(*, watch_desk=False):
        sibling = home.context.new_page()
        sibling.bring_to_front()
        page.wait_for_function("document.hidden")
        expect(page.locator("#root")).to_be_hidden()
        assert PROJECT not in page.locator("body").inner_text()
        if watch_desk:
            page.evaluate("""() => {
              window.airmDeskShown = false;
              new MutationObserver(() => {
                if (document.querySelector(".phone-desk")) window.airmDeskShown = true;
              }).observe(document.body, { childList: true, subtree: true });
            }""")
        cdp.send("Page.setWebLifecycleState", {"state": "frozen"})
        return sibling

    def resume(sibling):
        cdp.send("Page.setWebLifecycleState", {"state": "active"})
        page.bring_to_front()
        sibling.close()

    current = links[-1]
    sibling = freeze()
    ip("link", "set", "airm-back", "down")
    # Let the network service process each change while the renderer is frozen.
    time.sleep(1.5)
    ip("link", "set", "airm-test", "up")
    time.sleep(1.5)
    start = time.monotonic()
    resume(sibling)
    check_back(home, project, session)
    assert current.is_closed() and links[-1] is not current
    background = round(1000 * (time.monotonic() - start))
    events = page.evaluate("window.airmEvents")
    assert events[:2] == ["offline", "online"]
    assert events.index("visibilitychange") < events.index("freeze") < events.index("resume")
    assert events.count("visibilitychange") >= 2

    sibling = freeze(watch_desk=True)
    home.pc.once("dialog", lambda d: d.accept())
    button(home.pc, "원격 긴급 차단").click()
    expect(home.pc.get_by_text("원격 차단됨", exact=True)).to_be_visible(timeout=12000)
    verify_absence(home.lab.store)
    resume(sibling)
    expect(heading(page, "원격 연결 불가")).to_be_visible(timeout=18000)
    assert page.evaluate("!document.hidden && window.airmDeskShown === false")
    expect(page.locator(".phone-desk")).to_have_count(0)
    assert PROJECT not in page.locator("body").inner_text()
    assert page.evaluate("window.airmEvents.filter(e => e === 'resume').length") == 2
    assert not home.errors
    verify_absence(home.lab.store)
    print("Return ms, foreground / resume", foreground, background, "blocked while frozen")


def test_installed_pc_link_switch_and_block_while_frozen(tmp_path, browser):
    require_delivery_network()
    home = Path(os.environ["HOME"])
    assert Path(playwright.__file__).resolve().is_relative_to(home / "playwright")
    ip("link", "add", "airm-back", "type", "dummy")
    ip("address", "add", "198.51.100.1/32", "dev", "airm-back")
    with installed(tmp_path, home / "AIRM-PC.pyz", PROJECT) as (lab, launcher, project):
        site = LocalSite(tmp_path, browser)
        stamp = now()
        scope = Trial(project_id=project, start=stamp, until=stamp + 240000)
        source = publish(site, lab.store, Ed25519PrivateKey.generate(), trial=scope)
        with site.running():
            provision.activate(lab.store, source)
            with launch(lab, [launcher]) as (proc, services):
                await_state(lab, proc, {"online"})
                view = Home(site, lab, services)
                try:
                    exercise(view, project)
                finally:
                    view.context.close()
                    view.admin.close()
        provision.remove(lab.store)
        assert not list((lab.store.root / "secrets").glob("remote*"))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Provide the local AIRM-PC.pyz and its expected SHA-256.")
    offline_checks(__file__, prepare)
