"""Synthetic observations only. Neither CUDA nor the live NVML entry point is reached."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from airm import desktop, devices, runner, supervisor, training, units
from airm.common import Problem, Record, boot_id, encode, now
from airm.jobs import run_row, slot, update
from airm.scheduler import Scheduler, finalize, read_evidence
from airm.secrets import create_secret
from tests import desktop_trial, live_gpu
from tests.test_experiments import claim, props, reserve_one
from tests.test_training import IDLE, UUID

PINS = {
    str(400 + i): {"exe": path, "start": 2393 + i, "ino": 130 + i, "dev": 1}
    for i, path in enumerate(sorted(desktop.BINARIES))
}
GPU = IDLE | {
    "compute": {key: n << 20 for key, n in zip(PINS, [95, 135, 13], strict=True)},
    "graphics": [*PINS, "987"],
    "state": "busy",
    "device_count": 1,
    "temperature_c": 38,
    "utilization_percent": 4,
}


@pytest.fixture
def source(lab, monkeypatch):
    observation = GPU.copy()
    monkeypatch.setattr(devices, "probe", lambda *args, **kw: observation.copy())
    monkeypatch.setattr(desktop, "identity", lambda pid: PINS[pid].copy())
    monkeypatch.setattr(units, "units", set)
    monkeypatch.setattr(units, "start", lambda *args: pytest.fail("real services forbidden"))
    root = lab.path / "approval"
    root.mkdir(mode=0o700)
    consent = {
        "scope": ["b4", "b4", "cuda", "cuda"],
        "directory": str(root),
        "uid": os.getuid(),
        "boot": boot_id(),
        "at": time.time(),
        "gpu_uuid": UUID,
        "desktop": PINS,
    }
    create_secret(root / "desktop.json", encode(consent).encode())
    return root, observation


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"utilization_percent": 21}, "busy"),
        ({"utilization_percent": None}, "probe_error"),
        ({"temperature_c": None}, "probe_error"),
        ({"device_count": 2}, "probe_error"),
        ({"source": "simulated"}, "probe_error"),
        ({"free_bytes": (4096 << 20) - 1}, "insufficient_memory"),
        ({"compute": GPU["compute"] | {"400": 512 << 20}}, "insufficient_memory"),
        ({"compute": GPU["compute"] | {"400": None}}, "probe_error"),
        ({"compute": GPU["compute"] | {"889": 0}, "utilization_percent": 0}, "busy"),
        ({"compute": {}, "state": "idle"}, "probe_error"),
        ({"graphics": ["400", "401"]}, "busy"),
    ],
)
def test_busy_unknown_or_changed_scope_never_starts(lab, source, change, reason):
    directory, reading = source
    reading.update(change)
    with pytest.raises(Problem, match=reason):
        desktop_trial.preflight(directory, "b4", UUID)
    with lab.store.tx() as db:
        assert not slot(db)["run_id"] and not db.execute("SELECT 1 FROM runs").fetchone()


def test_identity_is_pinned_to_verified_instance(source, monkeypatch):
    directory, reading = source
    reviewed = desktop_trial.preflight(directory, "b4", UUID)
    assert reviewed["desktop"] == PINS
    for field in ("start", "ino", "dev", "exe"):
        monkeypatch.setattr(
            desktop, "identity", lambda pid, field=field: PINS[pid] | {field: "other"}
        )
        with pytest.raises(Problem, match="external_compute"):
            desktop.check_background(reviewed, reading, running=True)


def test_one_pair_requires_an_open_issuer_and_first_run_evidence(lab, source, monkeypatch):
    directory, _ = source
    with pytest.raises(Problem):
        desktop_trial.load(directory, "cuda", UUID)
    consent = desktop_trial.preflight(directory, "b4", UUID)
    keys = live_gpu.create_pair(lab, UUID)
    q = Scheduler(lab.store)
    monkeypatch.setattr(
        units, "inspect", lambda name: {"ActiveState": "active", "SubState": "running"}
    )
    starts = []
    monkeypatch.setattr(units, "start", lambda _, row: starts.append(row["run_id"]))
    with lab.store.tx() as db:
        first, second = [run_row(db, key) for key in keys]
    assert desktop.for_run(lab.store, first) is None
    with desktop_trial.issue(lab.store, keys, consent, "b4"):
        for row in (
            second,
            first | {"plan_hash": "wrong"},
            first | {"retry_of": "old"},
            first | {"batch_id": "other"},
        ):
            with pytest.raises(Problem, match="gpu_unverified"):
                desktop.for_run(lab.store, row)
        trial = desktop.for_run(lab.store, first)
        assert trial
        with pytest.raises(Problem, match="gpu_unverified"):
            desktop_trial.load(directory, "b4", UUID)
        approved = devices.desktop_reading(first["plan"], trial)
        assert approved["state"] == "busy" and approved["desktop_count"] == 3
        assert "compute" not in approved and "graphics" not in approved
        with pytest.raises(Problem, match="training_device"):
            training.verify_device(approved)
        q.tick()
        q.tick()
        assert starts == [keys[0]]
        with lab.store.tx(True) as db:
            r = run_row(db, keys[0])
            supervisor.bind(db, keys[0], r["token"], props(r))
            actual = {"run_id": keys[0], "plan_hash": r["plan_hash"], "device": approved}
            with pytest.raises(Problem, match="wrong_manifest"):
                supervisor.consume(db, keys[0], r["token"], props(r), actual)
            window = {
                "duration_ms": 10000,
                "samples": 21,
                "peak_percent": 8,
                "min_free_bytes": 5000 << 20,
                "ended_ns": time.monotonic_ns(),
            }
            for change in (
                {"samples": 7},
                {"duration_ms": 9999},
                {"peak_percent": 21},
                {"ended_ns": 0},
                {"min_free_bytes": 0},
            ):
                approved["window"] = window | change
                with pytest.raises(Problem, match="gpu_unverified"):
                    supervisor.consume(db, keys[0], r["token"], props(r), actual, trial)
            approved["window"] = window
            assert supervisor.consume(db, keys[0], r["token"], props(r), actual, trial)[
                "consumed_at"
            ]
            with pytest.raises(Problem):
                supervisor.consume(db, keys[0], r["token"], props(r), actual, trial)
        path = lab.store.root / "secrets/desktop-trial"
        receipt = path.read_bytes()
    assert not path.exists()
    create_secret(path, receipt)
    with pytest.raises(Problem, match="gpu_unverified"):
        desktop.for_run(lab.store, first)
    with pytest.raises(Problem):
        desktop_trial.load(directory, "cuda", UUID)


@pytest.mark.parametrize("fault", ["none", "gap", "extra", "lost"])
def test_window_and_inflight_observation(lab, source, monkeypatch, fault):
    directory, reading = source
    consent = desktop_trial.preflight(directory, "b4", UUID)
    keys = live_gpu.create_pair(lab, UUID)
    with lab.store.tx() as db:
        row = run_row(db, keys[0])

    class Clock:
        t = 50.0

        @classmethod
        def monotonic(cls):
            return cls.t

        @classmethod
        def sleep(cls, duration):
            cls.t += duration
            if cls.t >= 58:
                if fault == "gap":
                    cls.t += 2
                elif fault == "extra":
                    reading["compute"] = GPU["compute"] | {"500": 0}
                elif fault == "lost":
                    reading["state"] = "probe_error"

        monotonic_ns = staticmethod(time.monotonic_ns)

    monkeypatch.setattr(devices, "time", Clock)
    with desktop_trial.issue(lab.store, keys, consent, "b4"):
        trial = desktop.for_run(lab.store, row)
        assert trial
        if fault != "none":
            with pytest.raises(Problem):
                devices.desktop_window(row["plan"], trial)
            return
        observed = devices.desktop_window(row["plan"], trial)
        assert 10000 <= observed["window"]["duration_ms"] < 10500
        assert observed["window"]["samples"] >= 25
        group = lab.path / "cgroup"
        group.mkdir()
        (group / "cpu.stat").write_text("usage_usec 123\n")
        (group / "memory.current").write_text("65536")
        (group / "cgroup.procs").write_text("699\n")
        monkeypatch.setattr(devices, "Path", lambda _: group)

        def sample():
            return devices.sample(keys[0], "", row["plan"], trial)

        assert not training.limit(sample(), desktop_trial=True)
        reading["compute"] = GPU["compute"] | {"699": 256 << 20}
        both = sample()
        assert both["gpu"]["run_vram_bytes"] == {"699": 256 << 20}
        assert both["gpu"]["desktop_vram_bytes"] == 243 << 20 and not training.limit(
            both, desktop_trial=True
        )
        assert (
            training.limit(both) == "monitor_lost"
        )  # An aggregate alone never grants an exception.
        assert "graphics" not in both["gpu"] and "compute" not in both["gpu"]
        reading["compute"] = GPU["compute"] | {"699": (1024 << 20) + 1}
        assert training.limit(sample(), desktop_trial=True) == "vram_limit"
        reading["compute"] = GPU["compute"] | {"699": 256 << 20, "611": 0}
        assert training.limit(sample(), desktop_trial=True) == "external_compute"
        reading["compute"] = GPU["compute"]
        reading["utilization_percent"] = None
        assert training.limit(sample(), desktop_trial=True) == "monitor_lost"
        reading["utilization_percent"] = 3
    assert training.limit(sample(), desktop_trial=True) == "monitor_lost"


@pytest.mark.parametrize("mode", ["diagnostic", "cuda"])
def test_supervisor_stops_only_the_synthetic_child_on_new_occupancy(
    tmp_path: Path, monkeypatch, mode
):
    row = {"device": "gpu", "plan": {"training": "cuda"} if mode == "cuda" else {}}
    bad = {"gpu": {"state": "busy", "run_vram_bytes": {}}, "errors": ["external_compute"]}
    monkeypatch.setattr(supervisor, "sample_to", lambda *args: bad)
    parent, child = socket.socketpair()
    with parent, child:
        supervisor.monitor(parent, tmp_path, row)
        assert child.recv(1) == b"E"


def test_live_but_stalled_monitor_stops_trial():
    script = """
from airm.runner import wait_training
import os,time
pid=os.fork()
if not pid:
    time.sleep(3)
    os._exit(1)
status,reason=wait_training(pid,1.0,heartbeat=.15)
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
        parent.sendall(b"H")
        assert proc.communicate(timeout=3)[0].strip() == b"-9 monitor_lost"


@pytest.mark.parametrize(
    ("reason", "termination"),
    [
        ("vram_limit", 9),
        ("monitor_lost", 9),
        ("external_compute", 9),
        ("time_limit", 9),
        ("supervisor_lost", 9),
        ("external_compute", 15),
        ("not_a_guard", 9),
    ],
)
def test_diagnostic_guard_survives_recovery(lab, source, reason, termination):
    key, other = live_gpu.create_pair(lab, UUID)
    row = reserve_one(lab, key)
    with lab.store.tx(True) as db:
        bound = supervisor.bind(db, key, row["token"], props(row))
        claimed = claim(db, bound)
    # File-before-DB crash. Only a consistent signal and known guard may release the slot.
    folder = lab.store.root / "runs" / key
    (folder / "out").mkdir(parents=True)
    ids = {name: claimed[name] for name in ("run_id", "boot", "invocation")}
    start = {"pid": 213, "pid_ticks": 101, "ns_pid": 2, "started_at": now(), "started_ns": 100}
    end = {
        "ended_at": now(),
        "ended_ns": 200,
        "exit_code": None,
        "signal": termination,
        "guard": reason,
    }
    evidence = props(claimed) | {"SubState": "exited", "MainPID": "0", "populated": 0}
    supervisor.save(folder, "start.json", ids | start)
    supervisor.save(folder, "end.json", ids | end)
    if termination != 9 or reason == "not_a_guard":
        with pytest.raises(Problem, match="evidence_conflict"):
            finalize(lab.store, claimed, evidence)
        with lab.store.tx() as db:
            assert slot(db)["run_id"] == key
            assert not run_row(db, other)["token"]
        return
    if reason == "external_compute":
        with pytest.raises(Problem, match="evidence_conflict"):
            finalize(lab.store, claimed | {"reason": "vram_limit"}, evidence)
    finalize(lab.store, claimed, evidence)
    with lab.store.tx() as db:
        result = run_row(db, key)
        assert result["state"] == "failed" and result["reason"] == reason
        assert result["signal"] == 9 and result["released_at"] and not slot(db)["run_id"]
        assert not run_row(db, other)["token"]


@pytest.mark.parametrize(
    ("recorded", "conflicting"),
    [
        ("external_compute", "vram_limit"),
        ("monitor_lost", None),
        (None, "supervisor_lost"),
    ],
)
def test_guard_conflict_stays_held_across_recovery(lab, source, monkeypatch, recorded, conflicting):
    # An unknown/service_query transition must not erase the original exit evidence.
    key, other = live_gpu.create_pair(lab, UUID)
    row = reserve_one(lab, key)
    start: Record = {
        "pid": 213,
        "pid_ticks": 101,
        "ns_pid": 2,
        "started_at": now(),
        "started_ns": 100,
    }
    end: Record = {"ended_at": now(), "ended_ns": 200, "exit_code": None, "signal": 9}
    with lab.store.tx(True) as db:
        bound = supervisor.bind(db, key, row["token"], props(row))
        running = update(db, claim(db, bound), "running", **start)
        update(db, running, "finalizing", **end, reason=recorded or "signal_9")
    folder = lab.store.root / "runs" / key
    (folder / "out").mkdir(parents=True)
    ids = {name: running[name] for name in ("run_id", "boot", "invocation")}
    supervisor.save(folder, "start.json", ids | start)
    supervisor.save(folder, "end.json", ids | end | {"guard": conflicting})
    finished = props(running) | {
        "SubState": "exited",
        "MainPID": "0",
        "populated": 0,
        "ExecMainExitTimestampMonotonic": "300",
    }
    monkeypatch.setattr(units, "inspect", lambda _: finished)
    for _ in range(3):
        Scheduler(lab.store).tick()
        with lab.store.tx() as db:
            current = run_row(db, key)
            assert (current["state"], current["reason"]) == ("unknown", "evidence_conflict")
            assert not current["released_at"] and slot(db)["run_id"] == key
            assert not run_row(db, other)["token"]
    # Only reconciliation with matching evidence can release the same reservation.
    supervisor.save(folder, "end.json", ids | end | {"guard": recorded})
    Scheduler(lab.store).tick()
    with lab.store.tx() as db:
        final = run_row(db, key)
        assert final["state"] == "failed" and final["reason"] == (recorded or "signal_9")
        assert final["released_at"] and not slot(db)["run_id"]
        assert not run_row(db, other)["token"]


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("start", {"pid": 0}),
        ("start", {"ns_pid": True}),
        ("start", {"pid_ticks": -2}),
        ("start", {"started_ns": 1.5}),
        ("end", {"ended_at": None}),
        ("end", {"ended_ns": 2**64}),
        ("end", {"exit_code": False}),
        ("end", {"exit_code": 256}),
        ("end", {"exit_code": None, "signal": 0}),
        ("end", {"exit_code": None, "signal": 99}),
        ("supervisor", {"run_id": "other"}),
        ("supervisor", {"invocation": "other"}),
        ("supervisor", {"launcher_exit": None}),
    ],
)
def test_inconsistent_exit_files_cannot_release_a_reservation(lab, source, name, change):
    key, other = live_gpu.create_pair(lab, UUID)
    row = reserve_one(lab, key)
    with lab.store.tx(True) as db:
        claimed = claim(db, supervisor.bind(db, key, row["token"], props(row)))
    folder = lab.store.root / "runs" / key
    (folder / "out").mkdir(parents=True)
    ids = {k: claimed[k] for k in ("run_id", "invocation")}
    files = {
        "start": dict(
            ids,
            boot=claimed["boot"],
            pid=213,
            pid_ticks=101,
            ns_pid=2,
            started_at=now(),
            started_ns=100,
        ),
        "end": dict(
            ids,
            boot=claimed["boot"],
            ended_at=now(),
            ended_ns=200,
            exit_code=3,
            signal=None,
            guard=None,
        ),
        "supervisor": dict(ids, launcher_exit=0, at=now()),
    }
    for kind, original in files.items():
        supervisor.save(folder, kind + ".json", original)
    assert read_evidence(folder, claimed)["exit_code"] == 3
    supervisor.save(folder, name + ".json", files[name] | change)
    with pytest.raises(Problem, match="evidence_conflict"):
        finalize(lab.store, claimed, {"confirmed": "fixture"})
    with lab.store.tx() as db:
        assert slot(db)["run_id"] == key and not run_row(db, key)["released_at"]
        assert not run_row(db, other)["token"]


@pytest.mark.parametrize("damage", ["denied", "run_link", "output_link"])
def test_inaccessible_run_directories_do_not_count_as_missing_exits(lab, source, damage):
    key, other = live_gpu.create_pair(lab, UUID)
    row = reserve_one(lab, key)
    with lab.store.tx(True) as db:
        claimed = claim(db, supervisor.bind(db, key, row["token"], props(row)))
    parent = lab.store.root / "runs"
    folder = parent / key
    if damage == "run_link":
        folder.symlink_to(lab.path / "missing")
    else:
        folder.mkdir()
        if damage == "output_link":
            (folder / "out").symlink_to(lab.path / "missing")
    previous = parent.stat().st_mode & 0o777
    try:
        if damage == "denied":
            parent.chmod(0o000)
        with pytest.raises(Problem, match="evidence_unavailable|evidence_conflict"):
            finalize(lab.store, claimed, {"confirmed": "fixture"})
    finally:
        if damage == "denied":
            parent.chmod(previous)
    with lab.store.tx() as db:
        assert slot(db)["run_id"] == key and not run_row(db, key)["released_at"]
        assert not run_row(db, other)["token"]


@pytest.mark.parametrize("status", [0, 3 << 8, 15])
def test_guard_does_not_claim_a_child_that_exited_before_its_signal(monkeypatch, status):
    # Exit between WNOHANG and kill(2). No host PID is ever signalled by this test.
    outcomes = iter([(0, 0), (17, status)])
    sent = []
    monkeypatch.setattr(
        runner,
        "os",
        SimpleNamespace(
            WNOHANG=os.WNOHANG,
            waitpid=lambda *args: next(outcomes),
            kill=lambda pid, sig: sent.append((pid, sig)),
            waitstatus_to_exitcode=os.waitstatus_to_exitcode,
        ),
    )
    assert runner.wait_training(17, limit=0) == (status, None)
    assert sent == [(17, 9)]


def test_explain_cannot_launch_or_reveal_pids(source, monkeypatch, capsys, tmp_path):
    _, device = source
    monkeypatch.setattr(live_gpu, "target", lambda: UUID)
    monkeypatch.setattr(
        live_gpu, "exclusive_worker", lambda: pytest.fail("must not start a worker")
    )
    device["compute"] = device["compute"] | {"77771111": 4096}
    assert live_gpu.check(None, explain=True) == 0
    result = capsys.readouterr().out
    assert "양쪽에 표시된 프로세스 3개" in result
    assert "계산에만 표시된 프로세스 1개" in result and "compute 4 busy" in result
    assert "일반 연구 기본값 · 장치 조건 충족" in result and "다른 앱 사용 중" in result
    assert UUID not in result and "77771111" not in result
    with pytest.raises(Problem, match="read_only"):
        live_gpu.check(tmp_path / "blocked", explain=True)
    assert not (tmp_path / "blocked").exists()


@pytest.mark.parametrize(
    ("free", "expected"),
    [
        (511, "장치 조건 충족 · 경고 · 다른 앱 사용 중, 여유 VRAM 적음, 사용률 높음"),
        (0, "보류 · insufficient_memory"),
    ],
)
def test_explain_separates_advisory_from_b4(source, monkeypatch, capsys, free, expected):
    _, device = source
    monkeypatch.setattr(live_gpu, "target", lambda: UUID)
    monkeypatch.setattr(live_gpu, "exclusive_worker", lambda: pytest.fail("read only"))
    device.update(free_bytes=free << 20, utilization_percent=98)
    assert live_gpu.check(None, explain=True) == 0
    result = capsys.readouterr().out
    assert "compute 3 busy" in result
    assert "일반 연구 기본값 · " + expected in result
    assert "기본 진단과 고정 합성 시험" in result
    device.update(state="probe_error")
    assert live_gpu.check(None, explain=True) == 2
    assert "장치 조건 충족" not in capsys.readouterr().out
