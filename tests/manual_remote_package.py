"""Check the actual download with stock Python inside a fresh loopback-only namespace."""

import argparse
import hashlib
import http.client
import json
import os
import pty
import re
import select
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path


def terminal(fd, proc):
    """Read only into memory. Never put initial credentials in the test log."""
    message = b""
    until = time.monotonic() + 25
    while time.monotonic() < until and proc.poll() is None:
        if select.select([fd], [], [], 0.2)[0]:
            message += os.read(fd, 4096)
            match = re.search(
                "PC 로그인 비밀 \\(이번 한 번만 표시\\) ([A-Za-z0-9_-]{43})".encode(), message
            )
            if match:
                return match[1].decode()
    raise AssertionError("initial PC setup did not complete")


def opened(file, count):
    until = time.monotonic() + 15
    while time.monotonic() < until:
        if file.exists():
            rows = file.read_text().splitlines()
            if len(rows) == count:
                assert len(set(rows)) == 1 and re.fullmatch(r"http://127\.0\.0\.1:\d+", rows[0])
                return rows[0]
        time.sleep(0.05)
    raise AssertionError("the PC did not request a browser window")


def authenticate(origin, password):
    client = http.client.HTTPConnection(origin.removeprefix("http://"), timeout=5)
    try:
        client.request("GET", "/")
        page = client.getresponse()
        assert page.status == 200 and b"<html" in page.read()
        client.request(
            "POST",
            "/api/v1/sessions",
            json.dumps({"secret": password, "standalone": False}),
            {"Content-Type": "application/json", "Origin": origin},
        )
        reply = client.getresponse()
        assert reply.status == 201 and json.loads(reply.read())["role"] == "admin"
        cookie = str(reply.getheader("Set-Cookie")).split(";", 1)[0]
        client.request("GET", "/api/v1/remote/status", headers={"Cookie": cookie, "Origin": origin})
        status = client.getresponse()
        assert status.status == 200 and json.loads(status.read())["state"] == "missing"
    finally:
        client.close()


def checked_copy(source: list[str], destination: Path):
    path, expected = source
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    destination.write_bytes(raw)
    with zipfile.ZipFile(destination) as package:
        return hashlib.sha256(package.read("manifest.json")).hexdigest()


def check(root, current, previous):
    copy = root / "AIRM-PC.pyz"
    new = checked_copy(current, copy)
    first, old = copy, None
    if previous:
        first = root / "prior.pyz"
        old = checked_copy(previous, first)
        assert old != new
    opener = root / "browser"
    opener.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$HOME/opened"\n')
    opener.chmod(0o700)
    env = {"HOME": str(root), "BROWSER": str(opener), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    installed = root / ".local/share/airm-pc/airm-pc"
    data = root / ".local/share/airm"
    marker = root / "opened"
    command = ["/usr/bin/python3.14", "-IB"]

    def run(*args):
        return subprocess.run(
            args,
            env=env,
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=25,
        ).stdout

    run(*command, copy, "verify")
    if previous:
        run(*command, first, "verify")
    db = data / "airm.sqlite3"
    state = installed.parent / "state.json"

    def launch(args, password=None):
        reader, writer = pty.openpty()
        try:
            with subprocess.Popen(
                args,
                env=env,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=writer,
                stderr=subprocess.DEVNULL,
            ) as pc:
                try:
                    if password is None:
                        password = terminal(reader, pc)
                    url = opened(marker, 1)
                    assert not url.endswith(":8741")
                    authenticate(url, password)
                    run(installed)
                    assert opened(marker, 2) == url and url.encode() in run(installed, "status")
                    assert not (root / ".config/autostart/airm-personal-pc.desktop").exists()
                    assert not list((data / "secrets").glob("remote*"))
                    run(installed, "stop")
                    assert pc.wait(timeout=15) == 0
                    return password
                finally:
                    if pc.poll() is None:
                        pc.terminate()
        finally:
            os.close(reader)
            os.close(writer)

    password = launch([*command, first, "install", "--init", "--open"])
    if old is not None:
        assert json.loads(state.read_bytes())["active"] == old
        for change, expected in (
            ([*command, copy, "install"], new),
            ([installed, "rollback"], old),
            ([installed, "rollback"], new),
        ):
            before = hashlib.sha256(db.read_bytes()).digest()
            run(*change)
            assert hashlib.sha256(db.read_bytes()).digest() == before
            assert json.loads(state.read_bytes())["active"] == expected
            marker.unlink()
            launch([installed, "start"], password)
    assert json.loads(state.read_bytes())["active"] == new
    before = hashlib.sha256(db.read_bytes()).digest()
    run(installed, "uninstall")
    assert not installed.parent.exists() and hashlib.sha256(db.read_bytes()).digest() == before


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", metavar="PACKAGE")
    parser.add_argument("digest", metavar="SHA256")
    parser.add_argument("--previous", nargs=2, metavar=("OLD_PACKAGE", "OLD_SHA256"))
    args = parser.parse_args()
    for digest in [args.digest] + ([args.previous[1]] if args.previous else []):
        if not re.fullmatch("[0-9a-f]{64}", digest):
            parser.error("Use independently verified SHA-256 digests.")
    if not __debug__ or socket.if_nameindex() != [(1, "lo")]:
        sys.exit("Run with checks enabled inside a new loopback-only network namespace.")
    os.umask(0o077)
    with (
        tempfile.TemporaryDirectory(prefix="airm-offline-", dir="/tmp") as home,
        socket.socket() as busy,
    ):
        busy.bind(("127.0.0.1", 8741))
        busy.listen()
        check(Path(home), [args.archive, args.digest], args.previous)
    print("Verified offline setup, alternate port, PC login, reuse, stop and DB retention.")
    if args.previous:
        print("Verified update, rollback and restore with the original PC login and database.")
