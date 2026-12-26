"""Only temporary data, fresh browser profiles and services started by this test."""

import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))


@pytest.fixture(scope="session", autouse=True)
def integration_session():
    from tests.support import integration_turn

    with integration_turn():
        yield


@pytest.fixture
def lab(tmp_path):
    from tests.support import make_lab

    return make_lab(tmp_path)


class Services:
    def __init__(self, root: Path):
        self.env = dict(os.environ, AIRM_HOME=str(root), PYTHONDONTWRITEBYTECODE="1")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = listener.getsockname()[1]
        self.origin = f"http://127.0.0.1:{self.port}"
        self.active: dict[str, subprocess.Popen] = {}

    def spawn(self, *argv: str):
        return subprocess.Popen(
            [sys.executable, "-m", "airm", *argv],
            cwd=SERVER,
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
        )

    def start(self, name: str, *options: str):
        assert name not in self.active
        if name == "api":
            proc = self.spawn("serve", "--port", str(self.port))
            self.active[name] = proc
            until = time.monotonic() + 10
            while time.monotonic() < until:
                assert proc.poll() is None
                with socket.socket() as client:
                    if client.connect_ex(("127.0.0.1", self.port)) == 0:
                        return proc
                time.sleep(0.04)
            raise AssertionError("no loopback server")
        from airm.db import Store
        from airm.worker import worker_status

        assert name == "worker"
        proc = self.spawn(name, *options)
        self.active[name] = proc
        store = Store(Path(self.env["AIRM_HOME"]))
        until = time.monotonic() + 10
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise AssertionError(f"worker exited ({proc.returncode}), check other AIRM workers")
            if worker_status(store)[0] == "present":
                assert (store.root / "worker.lock").read_bytes().split()[0] == str(
                    proc.pid
                ).encode()
                return proc
            time.sleep(0.04)
        raise AssertionError("worker failed to become ready")

    def stop(self, name: str, abrupt: bool = False):
        proc = self.active.pop(name)
        if proc.poll() is None:
            if abrupt:
                proc.kill()
            else:
                proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise


def reconcile_test_services(store, timeout: float) -> bool:
    """After the worker exits, finish only known services. Never dispatch from teardown."""
    from airm.common import require
    from airm.jobs import run_row, slot
    from airm.scheduler import Scheduler

    with store.lock("worker"):
        scheduler = Scheduler(store)
        deadline = time.monotonic() + timeout
        while True:
            with store.tx() as db:
                current = slot(db)["run_id"]
                if not current:
                    break
                row = run_row(db, current)
            require(time.monotonic() < deadline, "slot_not_released")
            scheduler.recover(row)
            time.sleep(0.2)
        return scheduler.clear_services()


@pytest.fixture
def services(lab):
    resources = Services(lab.store.root)
    try:
        resources.start("api")
        yield resources
    finally:
        for name in list(resources.active):
            resources.stop(name)
        with lab.store.tx() as db:
            unfinished = db.execute(
                "SELECT 1 FROM runs WHERE unit IS NOT NULL AND cleaned_at IS NULL LIMIT 1"
            ).fetchone()
        if unfinished:
            reconcile_test_services(lab.store, 30)


@pytest.fixture
def simulated_api(lab, monkeypatch):
    """Serve the app with this test's runtime doubles and the browser's own HTTP session."""
    import uvicorn

    from airm.api import Boundary, build

    # Keep the doubles installed until shutdown. In WebKit a Playwright route
    # cannot reproduce the browser's Cookie header for a separate TestClient.
    with (
        lab.store.lock("maintenance", shared=True),
        lab.store.lock("api"),
        socket.socket() as listener,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        listener.bind(("127.0.0.1", 0))
        boundary = Boundary(lab.store, f"http://127.0.0.1:{listener.getsockname()[1]}")
        server = uvicorn.Server(
            uvicorn.Config(
                build(boundary),
                proxy_headers=False,
                access_log=False,
                server_header=False,
                log_config=None,
                timeout_graceful_shutdown=5,
            )
        )
        task = pool.submit(server.run, sockets=[listener])
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                assert not task.done() and time.monotonic() < deadline
                time.sleep(0.04)
            yield boundary
        finally:
            server.should_exit = True
            task.result(timeout=10)


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as tool:
        if os.environ.get("AIRM_TEST_WEBKIT") == "1":
            # Additional Linux engine check only. Keep the Chrome suite as the default.
            with tool.webkit.launch(
                headless=True,
                env=dict(os.environ, LIBGL_ALWAYS_SOFTWARE="1", WEBKIT_DISABLE_DMABUF_RENDERER="1"),
            ) as webkit:
                yield webkit
            return
        browser = tool.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            chromium_sandbox=True,
            args=[
                "--disable-background-networking",
                "--disable-gpu",
                "--no-first-run",
                "--disable-sync",
            ],
        )
        yield browser
        browser.close()
