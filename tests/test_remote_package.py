"""From a fresh offline PC install through the real QR to removal, in an isolated profile."""

import os
import pty
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from remote_lab import LocalSite
from test_remote_desktop import exercise
from test_remote_install import publish

from airm.api import Boundary, build
from airm.catalog import Specification, register_root
from airm.db import Store, one
from airm.remote import installer, package
from tests.support import ORIGIN, Client


def initialize(archive: Path, env: dict[str, str]):
    # The PC secret must only appear at a local terminal. Never copy its output to a log.
    read_end, terminal = pty.openpty()
    try:
        result = subprocess.run(
            [archive, "install", "--init"],
            stdin=subprocess.DEVNULL,
            stdout=terminal,
            stderr=subprocess.PIPE,
            env=env,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0
        message = os.read(read_end, 4096).decode()
        found = re.search(r"PC 로그인 비밀 \(이번 한 번만 표시\) ([A-Za-z0-9_-]{43})", message)
        if not found:
            raise AssertionError("no initial PC account")
        return found[1]
    finally:
        os.close(terminal)
        os.close(read_end)


@contextmanager
def installed(tmp_path: Path, archive: Path, name: str):
    home = tmp_path / "개인 PC"
    store = Store(home / "연구 DB")
    env = {
        "HOME": str(home),
        "AIRM_HOME": str(store.root),
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
    }
    password = initialize(archive, env)
    launcher = home / ".local/share" / installer.APP / installer.APP
    assert launcher.is_file() and not (home / ".config/autostart" / installer.NAME).exists()

    def run(*args):
        subprocess.run([launcher, *args], check=True, env=env, timeout=20, capture_output=True)

    run("autostart", "on")
    for path in [home / ".config/autostart", home / ".local/share/applications"]:
        assert (path / installer.NAME).exists()
        subprocess.run(
            ["desktop-file-validate", path / installer.NAME], capture_output=True, check=True
        )
    run("autostart", "off")
    assert not (home / ".config/autostart" / installer.NAME).exists()
    run("status")
    app = build(Boundary(store, ORIGIN))
    admin = Client(app, password)
    folder = tmp_path / "study"
    folder.mkdir()
    original = folder / "line.txt"
    original.write_bytes(b"only a test\n")
    project = admin.register(
        register_root(
            store, Specification(name=name, root=str(folder), files=["line.txt"], simulation=True)
        )
    )
    lab = SimpleNamespace(store=store, path=home, admin_secret=password)
    try:
        yield lab, launcher, project
    finally:
        run("uninstall")
    assert not launcher.parent.exists()
    assert not (home / ".local/share/applications" / installer.NAME).exists()
    assert original.read_bytes() == b"only a test\n" and admin.get("/me")["role"] == "admin"
    with store.tx() as db:
        assert one(db, "SELECT project_id FROM projects")["project_id"] == project
        assert not db.execute("SELECT 1 FROM remote_sessions").fetchone()


def test_packaged_pc_setup_qr_restart_and_removal(tmp_path, browser):
    archive = tmp_path / "AIRM-PC.pyz"
    package.pack(archive, {**package.sources(), **package.dependencies()})
    with installed(tmp_path, archive, "P") as (lab, launcher, _):
        site = LocalSite(tmp_path, browser)
        source = publish(site, lab.store, Ed25519PrivateKey.generate())
        exercise(lab, browser, site, source, command=[launcher])
