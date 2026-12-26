"""CPU-only checks of the optional manual trial observer."""

from unittest.mock import Mock

import pytest
import t23_observer as observer
from t23_workloads import MIB

from airm.common import Problem


def fake_gpu():
    return {
        "state": "busy",
        "device_count": 1,
        "uuid": "fixture",
        "name": "NVIDIA GeForce RTX 5060 Ti",
        "minor": 0,
        "driver": "test",
        "free_bytes": 5120 * MIB,
        "total_bytes": 8192 * MIB,
        "used_bytes": 3072 * MIB,
        "graphics": ["3"],
        "compute": {"1": 103, "2": 204, "3": 601},
        "temperature_c": 69,
        "utilization_percent": 20,
    }


def test_observer_intersects_membership_and_masks_foreign_ids(tmp_path, monkeypatch):
    procs = tmp_path / "cgroup.procs"
    procs.write_text("1\n2\n")
    (tmp_path / "memory.current").write_text("300\n")
    gpu = fake_gpu()

    def read(*_, **kwargs):
        assert kwargs["graphics"]
        procs.write_text("1\n")
        return gpu

    monkeypatch.setattr(observer.devices, "nvml_snapshot", read)
    report = observer.read_gpu("fixture", tmp_path)
    assert (report["members"], report["pid_sum_b"], report["external_b"]) == (1, 103, 601)
    assert report["compute_only"] == 0 and report["ram_b"] == 300
    assert report["unresolved_b"] == 204 and report["unresolved_count"] == 1
    assert "compute" not in report and "graphics" not in report
    assert observer.ready(report) and observer.safe(report)
    no_owners = observer.read_gpu("fixture")
    assert no_owners["pid_sum_b"] is None and not observer.ready(no_owners)
    gpu["compute"]["1"] = None
    with pytest.raises(Problem, match="unknown_memory"):
        observer.read_gpu("fixture", tmp_path)


@pytest.mark.parametrize(
    ("pressure", "ram", "disk", "blocked"),
    [
        ({}, 8192, 1024, []),
        ({"free_b": 5120 * MIB - 1}, 8192, 1024, ["vram"]),
        ({"compute_only": 1}, 8192, 1024, ["external_compute"]),
        ({"load": 21}, 8192, 1024, ["utilization"]),
        ({"temperature": 70}, 8192, 1024, ["temperature"]),
        ({}, 8191, 1024, ["ram"]),
        ({}, 8192, 1023, ["disk"]),
        (
            {"load": 21, "compute_only": 1},
            8191,
            1023,
            ["disk", "external_compute", "ram", "utilization"],
        ),
    ],
)
def test_t23_preflight_reports_only_failed_checks(
    tmp_path, monkeypatch, capsys, pressure, ram, disk, blocked
):
    import json
    from types import SimpleNamespace

    base = {
        "temperature": 69,
        "free_b": 5120 * MIB,
        "load": 20,
        "compute_only": 0,
        "unrelated": "private",
    }
    readings = [base, base | pressure, base, base | pressure, base]
    sample = Mock(side_effect=readings)
    monkeypatch.setattr(observer, "read_gpu", sample)
    monkeypatch.setattr(observer, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(
        observer, "shutil", SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=disk * MIB))
    )
    monkeypatch.setattr(
        observer,
        "Path",
        lambda _: SimpleNamespace(read_text=lambda: f"MemAvailable: {ram * 1024} kB"),
    )
    if blocked:
        with pytest.raises(Problem, match="preflight_load") as error:
            observer.preflight(tmp_path, "private")
        assert error.value.status == 422
    else:
        assert observer.preflight(tmp_path, "private") == {
            "ram_b": ram * MIB,
            "disk_b": disk * MIB,
            "samples": readings,
        }
    assert sample.call_count == 5 and not list(tmp_path.iterdir())
    text = capsys.readouterr()
    assert not text.out
    if blocked:
        assert json.loads(text.err) == {"preflight_load": blocked}
    else:
        assert not text.err


@pytest.mark.parametrize(
    "fault", [{"temperature": 70}, {"free_b": 5120 * MIB - 1}, {"load": 21}, {"compute_only": 1}]
)
def test_preflight_rejects_pressure(fault):
    ok = {"temperature": 69, "free_b": 5120 * MIB, "load": 20, "compute_only": 0}
    assert observer.ready(ok)
    assert not observer.ready(ok | fault)


@pytest.mark.parametrize(
    "fault",
    [
        {"temperature": 80},
        {"free_b": 1024 * MIB - 1},
        {"pid_sum_b": 3072 * MIB + 1},
        {"ram_b": 6144 * MIB + 1},
    ],
)
def test_cooperative_stop_is_limited_to_current_fixture(lab, tmp_path, monkeypatch, fault):
    key = "a" * 32
    folder = lab.store.root / "runs" / key / "out"
    folder.mkdir(parents=True)
    row = {
        "state": "running",
        "started_ns": 2,
        "ended_ns": None,
        "unit": "ours.service",
        "cgroup": "/ours.service",
        "actual": {"device": {"uuid": "fixture"}},
    }
    monkeypatch.setattr(observer, "run_row", Mock(return_value=row))
    monkeypatch.setattr(observer, "slot", Mock(return_value={"run_id": key}))
    ok = {
        "temperature": 79,
        "free_b": 1024 * MIB,
        "pid_sum_b": 3072 * MIB,
        "ram_b": 6144 * MIB,
        "unresolved_b": 0,
    }
    assert observer.safe(ok)
    monkeypatch.setattr(observer, "read_gpu", Mock(return_value=ok | fault))
    services = fake_services(monkeypatch)
    with pytest.raises(Problem, match="trial_stop"):
        observer.capture(lab, key, "fixture", "fixture", services, {})
    services.stop.assert_called_once_with("worker")
    assert (folder / "stop_requested").is_file()
    assert not (tmp_path / "stop_requested").exists()


def fake_services(monkeypatch):
    monkeypatch.setattr(observer, "pynvml", Mock())
    monkeypatch.setattr(observer, "preflight", Mock(return_value={}))
    return Mock(active={"worker": "fixture"})


@pytest.mark.parametrize("ended", [False, True])
def test_observer_error_requests_stop_only_for_unfinished_job(lab, monkeypatch, ended):
    key = "b" * 32
    folder = lab.store.root / "runs" / key
    (folder / "out").mkdir(parents=True)
    if ended:
        (folder / "end.json").touch()
    services = fake_services(monkeypatch)
    monkeypatch.setattr(observer, "observe", Mock(side_effect=OSError("observation failed")))
    with pytest.raises(OSError, match="observation failed"):
        observer.capture(lab, key, "fixture", "fixture", services, {})
    assert (folder / "out/stop_requested").exists() is not ended
    services.stop.assert_called_once_with("worker")


def test_observer_waits_through_uncertain_launch_without_dispatch(lab, monkeypatch):
    key = "c" * 32
    states = [
        {"state": "unknown", "started_ns": None, "ended_ns": None},
        {
            "state": "unknown",
            "started_ns": 2,
            "ended_ns": None,
            "unit": "ours.service",
            "cgroup": "/ours.service",
            "actual": {"device": {"uuid": "fixture"}},
        },
        {"state": "succeeded", "unit": "ours.service", "cleaned_at": 7},
    ]
    rows = Mock(side_effect=states)
    monkeypatch.setattr(observer, "run_row", rows)
    monkeypatch.setattr(observer, "slot", Mock(return_value={"run_id": key}))
    folder = lab.store.root / "runs" / key
    folder.mkdir()

    def latest(*_):
        (folder / "end.json").touch()
        return {
            "temperature": 60,
            "free_b": 4096 * MIB,
            "pid_sum_b": None,
            "ram_b": 128 * MIB,
            "unresolved_b": 0,
        }

    monkeypatch.setattr(observer, "read_gpu", latest)
    services = fake_services(monkeypatch)
    observer.capture(lab, key, "fixture", "fixture", services, {})
    services.start.assert_called_once_with("worker")
    services.stop.assert_called_once_with("worker")
    assert rows.call_count == 3 and not (folder / "out/stop_requested").exists()


def test_late_nvml_release_is_unresolved_not_a_new_external_load(tmp_path, monkeypatch):
    gpu = fake_gpu()
    # During teardown the cgroup can lose the process before NVML drops it.
    group = tmp_path / "cgroup.procs"
    group.write_text("1\n2\n")
    (tmp_path / "memory.current").write_text("300\n")
    monkeypatch.setattr(observer.devices, "nvml_snapshot", Mock(return_value=gpu))
    seen: set[str] = set()
    before = observer.read_gpu("fixture", tmp_path, seen)
    assert before["pid_sum_b"] == 307 and before["unresolved_b"] == 0
    group.write_text("2\n")
    after = observer.read_gpu("fixture", tmp_path, seen)
    assert after["pid_sum_b"] == 204
    assert after["unresolved_b"] == 103 and after["unresolved_count"] == 1
    assert after["external_b"] == before["external_b"] == 601
    assert after["compute_only"] == 0
    assert not observer.safe(after | {"unresolved_b": 3072 * MIB})
    # A newly observed, unrelated PID must remain in the external total.
    gpu["compute"] = {"2": 204, "3": 601, "4": 103}
    later = observer.read_gpu("fixture", tmp_path, seen)
    assert later["external_b"] == 704 and later["compute_only"] == 1
    assert later["unresolved_b"] == 0
