"""No device access. Inject all NVML readings before any scheduler tick."""

import json
import shutil
import socket
import subprocess
import sys

import pytest

from airm import archive, devices, training, units
from airm.catalog import Specification, register_root
from airm.common import Problem, decode, uid
from airm.db import one
from airm.jobs import reserve, run_row, slot, verify_inputs
from airm.scheduler import Scheduler
from airm.supervisor import bind, consume

from .test_experiments import props

UUID = "GPU-" + "1" * 36
ENV = {"backend": "cuda", "torch": "2.16.0+cu132", "site_hash": "mock"}
IDLE = {
    "state": "idle",
    "uuid": UUID,
    "name": training.GPU_NAME,
    "driver": "620.73.04",
    "compute": {},
    "total_bytes": 8151 * 1024**2,
    "free_bytes": 6200 * 1024**2,
    "minor": 0,
}


@pytest.fixture
def pair(lab, monkeypatch):
    def stop(*a):
        raise AssertionError("no GPU or subprocess permitted")

    monkeypatch.setattr(devices, "probe", stop)
    monkeypatch.setattr(units, "units", set)
    monkeypatch.setattr(units, "start", stop)
    monkeypatch.setattr(training, "runtime", lambda mode: ENV)
    root = lab.path / "synthetic"
    root.mkdir()
    cfg = decode((training.ROOT / "project.example.json").read_bytes())
    cfg.update(training="cuda", gpu_uuid=UUID, root=str(root))
    for name in ("train.py", "synthetic.json"):
        shutil.copyfile(training.ROOT / name, root / name)
    pid = lab.pc.register(register_root(lab.store, Specification.model_validate(cfg)))
    revision = lab.pc.revision(pid)
    p = lab.pc.view(pid)["project"]

    def submit(code=201, **extra):
        return lab.pc.post(
            f"/projects/{pid}/batches",
            p["version"],
            title="training",
            scope_hash=p["scope_hash"],
            code=code,
            conditions=[
                {
                    "revision_id": revision,
                    "device": "gpu",
                    "baseline": 1,
                    "seed": 17,
                    "form_version": 1,
                    "parameters": {"lr": lr},
                    "name": lr,
                    **extra,
                }
                for lr in training.LEARNING_RATES
            ],
        )

    return submit


def test_backup_drops_cuda_permissions_and_checks_the_copy(lab, pair, monkeypatch):
    batch = pair()
    training.grant_pair(lab.store, batch["batch_id"])
    destination = lab.path / "backup"
    assert archive.offline(lab.store, destination)["read_only"]
    with archive.readonly(destination) as copy:
        assert not copy.execute("SELECT 1 FROM training_permits").fetchone()
        rows = copy.execute("SELECT * FROM runs ORDER BY position").fetchall()
        assert [row["run_id"] for row in rows] == batch["run_ids"]
        assert all(not row["consumed_at"] and not row["token"] for row in rows)
    with lab.store.tx() as db:
        assert one(db, "SELECT count(*) n FROM training_permits")["n"] == 2
        assert slot(db)["run_id"] is None

    # Inject a broken export before inventory creation. Hashes and foreign keys
    # are consistent, but verify-backup must independently reject launch grants.
    sanitize = archive.sanitize

    def incomplete_export(db):
        db.execute("CREATE TEMP TABLE retained AS SELECT * FROM training_permits")
        sanitize(db)
        db.execute("INSERT INTO training_permits SELECT * FROM retained")
        db.commit()

    monkeypatch.setattr(archive, "sanitize", incomplete_export)
    with pytest.raises(Problem, match="archive_credentials"):
        archive.offline(lab.store, lab.path / "incomplete")


def test_training_scopes_distinct_from_diagnostic_and_cpu(lab, pair, monkeypatch):
    for change in [
        {"device": "cpu"},
        {"seed": 3},
        {"baseline": None},
        {"parameters": {"lr": "0.05"}},
    ]:
        pair(code=409, **change)
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs").fetchone()
    b = pair()
    key = b["run_ids"][0]
    q = Scheduler(lab.store)
    q.tick()
    assert all(lab.pc.get("/runs/" + k)["reason"] == "training_held" for k in b["run_ids"])
    (lab.store.root / "secrets/gpu-test").write_text(
        json.dumps({"gpu_uuid": UUID, "run_ids": b["run_ids"]})
    )
    with lab.store.tx() as db:
        r = run_row(db, key)
    manifest = verify_inputs(lab.store, r)
    with pytest.raises(Problem, match="training_held"):
        devices.require_gpu_scope(lab.store, r, manifest)
    training.grant_pair(lab.store, b["batch_id"])
    devices.require_gpu_scope(lab.store, r, manifest)
    with pytest.raises(Problem, match="training_pair"):
        devices.require_gpu_scope(lab.store, {**r, "run_id": uid()}, manifest)
    with pytest.raises(Problem, match="training_form"):
        devices.require_gpu_scope(lab.store, r, {"files": {}})
    q.next_device = 0
    q.tick()
    with lab.store.tx() as db:
        assert (
            not slot(db)["run_id"]
            and not db.execute("SELECT 1 FROM runs WHERE token IS NOT NULL").fetchone()
        )


def test_busy_diagnostic_cannot_hide_an_unarmed_cuda_batch(lab, pair, monkeypatch):
    from tests.live_gpu import create_pair

    diagnostic = create_pair(lab, UUID)
    cuda = pair()["run_ids"]
    reading = IDLE | {"state": "busy", "compute": {"45": 2**20}, "utilization_percent": 0}
    monkeypatch.setattr(devices, "probe", lambda _: reading)
    Scheduler(lab.store).tick()
    with lab.store.tx() as db:
        assert not slot(db)["run_id"]
        assert not db.execute(
            "SELECT 1 FROM runs WHERE token IS NOT NULL OR consumed_at IS NOT NULL"
        ).fetchone()
        assert [run_row(db, k)["reason"] for k in diagnostic] == ["busy"] * 2
        assert [run_row(db, k)["reason"] for k in cuda] == ["training_held"] * 2


def test_low_usage_wait_rechecks_occupancy_before_expensive_runtime(lab, pair, monkeypatch):
    batch = pair()
    training.grant_pair(lab.store, batch["batch_id"])
    q = Scheduler(lab.store, cuda_batch=batch["batch_id"])
    reads, starts, scans = [], [], []
    reading = IDLE | {"state": "busy", "compute": {"45": 2**20}, "utilization_percent": 4}

    def probe(plan):
        reads.append(plan["gpu_uuid"])
        return reading.copy()

    def runtime(backend):
        scans.append(backend)
        return ENV

    monkeypatch.setattr(training, "runtime", runtime)
    monkeypatch.setattr(devices, "probe", probe)
    monkeypatch.setattr(units, "start", lambda store, r: starts.append(r["run_id"]))
    for util in (4, 0, 10):
        reading["utilization_percent"] = util
        q.next_device = 0
        q.tick()
        with lab.store.tx() as db:
            assert not slot(db)["run_id"] and not starts
            for key in batch["run_ids"]:
                r = run_row(db, key)
                assert (r["state"], r["reason"], r["token"], r["consumed_at"]) == (
                    "held",
                    "busy",
                    None,
                    None,
                )
    assert reads == [UUID] * 3
    assert not scans
    reading = IDLE.copy()
    q.next_device = 0
    q.tick()
    assert starts == batch["run_ids"][:1] and scans == ["cuda"]


def test_cuda_occupancy_changes_during_package_check(lab, pair, monkeypatch):
    batch = pair()
    training.grant_pair(lab.store, batch["batch_id"])
    q = Scheduler(lab.store, cuda_batch=batch["batch_id"])
    reading = IDLE.copy()
    calls = []

    def runtime(backend):
        calls.append("packages")
        reading.update(state="busy", compute={"123": 2**20}, utilization_percent=0)
        return ENV

    def probe(plan):
        calls.append(reading["state"])
        return reading.copy()

    monkeypatch.setattr(training, "runtime", runtime)
    monkeypatch.setattr(devices, "probe", probe)
    q.tick()
    assert calls == ["idle", "packages", "busy"]
    with lab.store.tx() as db:
        assert slot(db)["run_id"] is None
        for key in batch["run_ids"]:
            r = run_row(db, key)
            assert r["reason"] == "busy" and not r["token"] and not r["consumed_at"]


@pytest.mark.parametrize(
    "fault",
    [
        "busy",
        "probe_error",
        "absent",
        "insufficient_memory",
        "driver",
        "expired",
        "input",
        "runtime",
    ],
)
def test_device_and_inputs_block_before_service(lab, pair, monkeypatch, fault):
    b = pair()
    training.grant_pair(lab.store, b["batch_id"])
    expected = fault
    device = IDLE.copy()
    if fault == "driver":
        device["driver"] = "570.1"
        expected = "training_device"
    elif fault == "input":
        (lab.path / "synthetic/synthetic.json").write_text("{}")
        expected = "input_drift"
    elif fault == "runtime":
        monkeypatch.setattr(training, "runtime", lambda _: {**ENV, "site_hash": "changed"})
        expected = "training_drift"
    elif fault == "expired":
        with lab.store.tx(True) as db:
            db.execute("UPDATE training_permits SET expires_at=0")
        expected = "training_expired"
    else:
        device["state"] = fault
    monkeypatch.setattr(devices, "probe", lambda _: device)
    q = Scheduler(lab.store, cuda_batch=b["batch_id"])
    q.tick()
    for key in b["run_ids"]:
        r = lab.pc.get("/runs/" + key)
        assert r["state"] == "held" and r["reason"] == expected and not r["consumed_at"]
    with lab.store.tx() as db:
        assert not slot(db)["run_id"]


def test_only_armed_worker_can_claim_and_only_once(lab, pair, monkeypatch):
    b = pair()
    key = b["run_ids"][0]
    training.grant_pair(lab.store, b["batch_id"])
    with lab.store.tx(True) as db, pytest.raises(Problem, match="training_held"):
        reserve(db, run_row(db, key))
    monkeypatch.setattr(devices, "probe", lambda _: IDLE)
    attempts = []
    monkeypatch.setattr(units, "start", lambda store, row: attempts.append(row["run_id"]))
    Scheduler(lab.store, cuda_batch=b["batch_id"]).tick()
    assert attempts == [key]
    with lab.store.tx(True) as db:
        r = run_row(db, key)
        bound = bind(db, key, r["token"], props(r))
        actual = {"run_id": key, "plan_hash": r["plan_hash"], "device": IDLE}
        claim = consume(db, key, bound["token"], props(bound), actual)
        assert claim["consumed_at"]
        with pytest.raises(Problem):
            consume(db, key, bound["token"], props(bound), actual)
    training.grant_pair(lab.store, b["batch_id"])
    with lab.store.tx() as db:
        assert one(db, "SELECT count(*) n FROM training_permits")["n"] == 2
        assert slot(db)["run_id"] == key


@pytest.mark.parametrize(
    ("reading", "reason"),
    [
        (
            {"gpu": {"state": "busy", "run_vram_bytes": {"7": 2**30 + 1}}, "errors": []},
            "vram_limit",
        ),
        ({"gpu": {"state": "busy", "run_vram_bytes": {"7": None}}, "errors": []}, "monitor_lost"),
        (
            {"gpu": {"state": "busy", "run_vram_bytes": {}}, "errors": ["external_compute"]},
            "external_compute",
        ),
        ({"gpu": {"state": "probe_error"}, "errors": ["probe_error"]}, "monitor_lost"),
        ({"gpu": {"state": "busy", "run_vram_bytes": {"7": 33554432}}, "errors": []}, None),
    ],
)
def test_vram_and_other_owners(reading, reason):
    assert training.limit(reading) == reason


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"M", "vram_limit"),
        (b"P", "monitor_lost"),
        (b"E", "external_compute"),
        (b"", "supervisor_lost"),
        (None, "time_limit"),
    ],
)
def test_guard_stops_only_its_own_synthetic_child(data, reason):
    script = """
import os,time
from airm.runner import wait_training
pid=os.fork()
if pid==0:
    time.sleep(2)
    os._exit(1)
status,reason=wait_training(pid,.15)
print(os.waitstatus_to_exitcode(status),reason)
"""
    parent, child = socket.socketpair()
    with (
        parent,
        child,
        subprocess.Popen(
            [sys.executable, "-c", script], stdin=child.fileno(), stdout=subprocess.PIPE
        ) as proc,
    ):
        child.close()
        if data is not None:
            parent.sendall(data)
            parent.shutdown(socket.SHUT_WR)
        result = proc.communicate(timeout=4)[0].decode().strip()
        assert proc.returncode == 0 and result == "-9 " + reason


def test_expired_permit_needs_new_pc_grant_and_same_device(lab, pair, monkeypatch):
    b = pair()
    starts = []
    monkeypatch.setattr(units, "start", lambda _store, r: starts.append(r["run_id"]))
    monkeypatch.setattr(devices, "probe", lambda _: IDLE)
    training.grant_pair(lab.store, b["batch_id"])
    with lab.store.tx(True) as db:
        db.execute("UPDATE training_permits SET expires_at=0")
    Scheduler(lab.store, cuda_batch=b["batch_id"]).tick()
    key = b["run_ids"][0]
    assert lab.pc.get("/runs/" + key)["reason"] == "training_expired" and not starts
    training.grant_pair(lab.store, b["batch_id"])
    Scheduler(lab.store, cuda_batch=b["batch_id"]).tick()
    assert starts == [key]
    with lab.store.tx(True) as db:
        row = run_row(db, key)
        bound = bind(db, key, row["token"], props(row))
        actual = {"run_id": key, "plan_hash": row["plan_hash"], "device": IDLE | {"uuid": "other"}}
        with pytest.raises(Problem, match="training_device"):
            consume(db, key, bound["token"], props(bound), actual)
        assert not run_row(db, key)["consumed_at"]
