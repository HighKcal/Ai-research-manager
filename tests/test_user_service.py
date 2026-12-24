"""Exercise the real systemd transport. Never attach a login or invoke Codex."""

import os
import time
from threading import Event

import pytest
from test_queue import batch_body, clean_exit, example, observations, wait_for

from airm import units, worker
from airm.common import Problem
from airm.jobs import run_row, slot
from airm.scheduler import Scheduler
from airm.user_service import paired


def wait_absent(store):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            with worker.exclusive_worker():
                if worker.presence(store) == "stopped":
                    return
        except Problem as error:
            assert error.code == "already_running"
        time.sleep(0.075)
    raise AssertionError("orphaned queue or owner")


def test_stopping_during_input_inspection_cannot_claim_another_slot(lab, monkeypatch):
    project, revision = example(lab)
    key = lab.pc.post(f"/projects/{project}/batches", **batch_body(lab, project, revision, [1]))[
        "run_ids"
    ][0]
    stopped = Event()
    scheduler = Scheduler(lab.store, stopping=stopped.is_set)

    def readiness(row, blocked):
        stopped.set()

    monkeypatch.setattr(scheduler, "readiness", readiness)
    monkeypatch.setattr(units, "start", lambda *_: pytest.fail("launched after stop"))
    scheduler.tick()
    with lab.store.tx() as db:
        assert stopped.is_set() and not slot(db)["run_id"]
        assert run_row(db, key)["state"] == "queued" and not run_row(db, key)["token"]


def test_paired_worker_owns_one_slot_and_loses_owner(lab, services):
    project, revision = example(lab)
    keys = lab.pc.post(
        f"/projects/{project}/batches", **batch_body(lab, project, revision, [1, 2])
    )["run_ids"]
    proc = services.start("worker", "--user-service")
    assert worker.worker_status(lab.store) == ("present", None)
    assert not lab.pc.get("/me")["codex_worker"]
    with pytest.raises(Problem, match="already_running"), worker.exclusive_worker():
        pytest.fail("double dispatch")
    wait_for(lab, keys[0], {"running"})
    duplicate = services.spawn("worker", "--user-service")
    assert duplicate.wait(timeout=8) == 2 and proc.poll() is None
    services.stop("worker", abrupt=True)
    wait_absent(lab.store)
    with lab.store.tx() as db:
        assert not run_row(db, keys[1])["token"]
    services.start("worker", "--user-service")
    for key in keys:
        wait_for(lab, key, {"succeeded"}, 30)
    clean_exit(lab, keys)
    observations(lab, keys)
    services.stop("worker")
    wait_absent(lab.store)
    assert not units.units()


def test_service_rejects_unlocked_peer_and_wrong_permit(lab):
    with lab.store.lock("worker") as lock:
        fd = os.open(lab.store.root / "worker.lock", os.O_RDONLY)
        try:
            with pytest.raises(Problem, match="worker_service"), paired(lab.store, fd):
                pytest.fail("unlocked owner")
        finally:
            os.close(fd)
        with pytest.raises(Problem, match="worker_service"), paired(lab.store, lock) as service:
            service.start("trial-not-configured")
        with (
            worker.exclusive_worker(),
            pytest.raises(Problem, match="already_running"),
            paired(lab.store, lock),
        ):
            pytest.fail("another scheduler")
    wait_absent(lab.store)
