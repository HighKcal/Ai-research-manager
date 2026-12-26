"""Upgrade a pending V1 CPU queue in an isolated combined copy. Run explicitly under V1."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


def test_pending_upgrade(lab):
    import research_flow as flow
    from test_queue import batch_body, example

    from airm.common import uid
    from airm.db import MIGRATIONS

    assert len(MIGRATIONS) == 10
    target = Path(os.environ["AIRM_TEST_GPU_COPY"])
    assert target.is_absolute() and target.resolve(strict=True) == target
    assert target.name == "source" and (target.parent / "heads.txt").is_file()
    project, revision = flow.project(lab)
    path = f"/projects/{project}/batches"
    current = lab.pc.view(project)["project"]
    body = {
        "op_id": uid(),
        "title": "waiting before upgrade",
        "version": current["version"],
        "scope_hash": current["scope_hash"],
        "conditions": [flow.condition(revision, i) for i in [1, 2]],
    }
    # Omitted and explicitly empty research overrides must keep their original signatures.
    del body["conditions"][0]["research"]
    keys = lab.pc.post(path, **body, code=201)["run_ids"]
    second, other = example(lab)
    (cancelled,) = lab.phone.post(
        f"/projects/{second}/batches", **batch_body(lab, second, other, [4]), code=201
    )["run_ids"]
    lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
    assert lab.pc.get("/runs/" + cancelled)["state"] == "cancelled"
    assert lab.pc.get("/operations/" + body["op_id"])["counts"] == {"queued": 2}
    # Only this disposable test session crosses the anonymous pipe. Do not log its input.
    packet = [str(lab.path), lab.admin_secret, path, revision, body, keys, cancelled]
    subprocess.run(
        [target / "server/.venv/bin/python", "-B", Path(__file__).resolve()],
        cwd=target / "server",
        input=json.dumps(packet).encode(),
        check=True,
    )


def upgraded():
    import research_flow as flow
    from conftest import Services, reconcile_test_services
    from manual_gpu_migration import command
    from test_queue import clean_exit, wait_for

    from airm.api import Boundary, build
    from airm.db import MIGRATIONS, Store
    from tests.support import ORIGIN, Client

    directory, secret, endpoint, revision, body, keys, cancelled = json.load(sys.stdin)
    base = Path(directory)
    store = Store(base / "database")
    assert len(MIGRATIONS) > 10
    backup = base / "pre-queue"
    result = command(store, "migrate", "--backup-to", backup)
    assert result["schema"] == len(MIGRATIONS) and result["backup"]["schema"] == 10
    assert command(store, "verify-backup", backup) == result["backup"]
    pc = Client(build(Boundary(store, ORIGIN)), secret)
    lab = SimpleNamespace(store=store, pc=pc)

    def receipts(counts):
        receipt = pc.get("/operations/" + body["op_id"])
        replay = pc.post(endpoint, **body)
        for value in [receipt, replay]:
            assert value["run_ids"] == keys and value["counts"] == counts
        assert (
            pc.post(endpoint, **(body | {"title": "different"}), code=409)["code"] == "key_reused"
        )
        with store.tx() as db:
            assert db.execute("SELECT count(*) AS n FROM runs").fetchone()["n"] == 3
            assert db.execute("SELECT count(*) AS n FROM batches").fetchone()["n"] == 2
            assert not db.execute("SELECT 1 FROM gpu_attempts").fetchone()
            row = db.execute(
                "SELECT state, token, unit FROM runs WHERE run_id=?", (cancelled,)
            ).fetchone()
            assert row == {"state": "cancelled", "token": None, "unit": None}
        assert not (store.root / "runs" / cancelled / "start.json").exists()

    receipts({"queued": 2})
    services = Services(store.root)
    try:
        services.start("worker")
        wait_for(lab, keys[-1], {"succeeded"}, 60)
        clean_exit(lab, keys)
        receipts({"succeeded": 2})
        assert len(flow.validate(lab, keys, revision, "cpu", [1, 2])) == 2
    finally:
        if "worker" in services.active:
            services.stop("worker")
        assert reconcile_test_services(store, 30)
    assert command(store, "verify-backup", backup) == result["backup"]


if __name__ == "__main__":
    # The parent pytest process owns the integration lock across both interpreters.
    sys.path[:0] = [str(Path.cwd()), str(Path.cwd().parent / "tests")]
    upgraded()
