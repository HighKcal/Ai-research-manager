import errno
import os
import socket
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from airm.access import create_device
from airm.api import Boundary, build
from airm.catalog import Specification, register_root
from airm.common import uid
from airm.db import Store

ORIGIN = "http://127.0.0.1:8741"
API = "/api/v1"
TEST_WAIT_SECONDS = 600


@contextmanager
def integration_turn(timeout: float = TEST_WAIT_SECONDS):
    """Serialize AIRM test suites across copies, including gaps between two worker tests.

    This is a separate test-only socket. It never reserves the production worker
    or the execution slot. An actual worker collision must still fail the test.
    """
    with socket.socket(socket.AF_UNIX) as ticket:
        deadline = time.monotonic() + timeout
        while True:
            try:
                ticket.bind("\0airm-integration-" + str(os.getuid()))
                break
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("another AIRM integration suite is running") from exc
                time.sleep(min(remaining, 0.5))
        yield


class Client:
    def __init__(self, app: FastAPI, secret: str, *, standalone: bool = False):
        self.origin = app.state.boundary.origin
        self.client = TestClient(app, base_url=self.origin, headers={"origin": self.origin})
        if standalone:
            self.client.headers["x-airm-display"] = "standalone"
        self.auth = self.login(secret)
        self.client.headers["x-csrf-token"] = self.auth["csrf"]

    def login(self, secret: str):
        result = self.client.post(
            API + "/sessions",
            json={"secret": secret, "standalone": "x-airm-display" in self.client.headers},
        )
        assert result.status_code == 201, result.text
        return result.json()

    def get(self, path: str, code: int = 200):
        result = self.client.get(API + path)
        assert result.status_code == code, (path, result.text)
        return result.json()

    def post(self, url: str, version: int = 1, *, code: int | None = None, **values: Any):
        result = self.client.post(API + url, json={"op_id": uid(), "version": version, **values})
        if code is None:
            assert result.is_success, (url, result.status_code, result.text)
        else:
            assert result.status_code == code, (url, result.status_code, result.text)
        return result.json()

    def view(self, key: str):
        return self.get("/snapshot?view=project&project_id=" + key)

    def register(self, root_id: str) -> str:
        snapshot = self.get("/snapshot?view=admin")
        root = next(row for row in snapshot["roots"] if row["root_id"] == root_id)
        return self.post(
            "/projects",
            snapshot["projects_version"],
            root_id=root_id,
            scope_hash=root["scope_hash"],
            code=201,
        )["project_id"]

    def revision(self, key: str) -> str:
        return self.post(f"/projects/{key}/revisions", self.view(key)["project"]["version"])[
            "revision_id"
        ]


@dataclass
class Lab:
    path: Path
    store: Store
    app: FastAPI
    pc: Client
    phone: Client
    admin_secret: str
    mobile_secret: str

    def candidate(self, name: str = "P", **kw: Any) -> str:
        root = self.path / name
        root.mkdir()
        (root / "line.txt").write_text("first\n")
        (root / "AGENTS.md").write_text("Local fixture only.\n")
        return register_root(
            self.store,
            Specification(
                **{"name": name, "root": str(root), "simulation": True, "files": ["line.txt"], **kw}
            ),
        )

    def project(self, name: str = "P") -> str:
        return self.pc.register(self.candidate(name))


def make_lab(path: Path) -> Lab:
    store = Store(path / "database")
    store.initialize()
    with store.tx(True) as db:
        pc = create_device(db, "admin", "PC")[1]
        mobile = create_device(db, "mobile", "Phone")[1]
    app = build(Boundary(store, ORIGIN))
    return Lab(path, store, app, Client(app, pc), Client(app, mobile), pc, mobile)
