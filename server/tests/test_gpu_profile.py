"""Full-run resource accounting uses synthetic, attributed PID readings only."""

from pathlib import Path

from airm.common import Record, encode, fingerprint
from airm.experiments import recent_samples
from airm.files import root_handle
from tests.test_training import UUID

MIB = 1 << 20
TICK = 400_000_000
KEY = "a" * 32


def trace_row(i, *, key=KEY, amounts=None):
    a, b = {10: (900, 300), 11: (200, 800)}.get(i, (500, 200))
    return {
        "run_id": key,
        "scope": "service_cgroup",
        "mono_ns": i * TICK,
        "at": 10_000 + i * 400,
        "errors": [],
        "cpu_usec": i * 12,
        "memory_bytes": i * MIB,
        "gpu": {
            "scope": "whole_device",
            "uuid": UUID,
            "state": "busy",
            "total_bytes": 8192 * MIB,
            "free_bytes": (6192 - a - b) * MIB,
            "external_count": 1,
            "external_vram_bytes": 2000 * MIB,
            "run_vram_bytes": {"101": a * MIB, "102": b * MIB} if amounts is None else amounts,
        },
    }


def trace(count=1200, **kw):
    for i in range(1, count + 1):
        yield (encode(trace_row(i, **kw)) + "\n").encode()


def test_t01_peak_is_simultaneous_across_the_full_trace(tmp_path):
    path = tmp_path / "resources.jsonl"
    with path.open("wb") as dest:
        dest.writelines(trace())
    with root_handle(tmp_path) as root:
        recent = recent_samples(root, KEY)
    assert len(recent) == 500
    assert max(sum(s["gpu"]["run_vram_bytes"].values()) for s in recent) == 700 * MIB
    from airm.gpu_profile import summarize

    with path.open("rb") as source:
        result = summarize(source, KEY, 1, 1201 * TICK, UUID)
    assert result["quality"] == "complete"
    assert result["sample_count"] == 1200 and result["missing_count"] == 0
    assert result["run_peak_b"] == 1200 * MIB
    assert result["free_min_b"] == 4992 * MIB
    assert result["ram_peak_b"] == 1200 * MIB
    assert result["details"]["peak_offset_ms"] == (10 * TICK - 1) / 1e6
    assert "101" not in result["details"]


def aggregate(items, start=1, end=6 * TICK):
    import io

    from airm.gpu_profile import summarize

    return summarize(
        io.BytesIO(b"".join((encode(item) + "\n").encode() for item in items)),
        KEY,
        start,
        end,
        UUID,
    )


def test_t02_missing_interval_and_zero_are_distinct():
    items = [
        trace_row(1, amounts={"101": 0}),
        trace_row(2, amounts={}),
        trace_row(3, amounts={"101": None, "102": 1000}),
        trace_row(4, amounts={"101": "N/A"}),
    ]
    result = aggregate(items)
    assert (result["quality"], result["missing_count"], result["run_peak_b"]) == ("partial", 3, 0)
    assert result["max_gap_ns"] == 5 * TICK
    assert aggregate(items[1:])["run_peak_b"] is None
    delayed = aggregate([trace_row(5), trace_row(6), trace_row(7)], end=8 * TICK)
    assert delayed["max_gap_ns"] == 5 * TICK - 1 and delayed["quality"] == "partial"
    clipped = aggregate([trace_row(i) for i in range(9, 14)], start=11 * TICK, end=12 * TICK)
    assert clipped["run_peak_b"] == 1000 * MIB
    assert (clipped["details"]["before"], clipped["details"]["after"]) == (2, 1)
    with_gap = aggregate(
        [trace_row(1), trace_row(2) | {"gpu": {"state": "probe_error"}}, trace_row(3)]
    )
    assert with_gap["missing_count"] == 1 and with_gap["quality"] == "partial"


def test_t02_partial_window_excludes_clipped_rows_and_preserves_explicit_zero():
    rows = [
        trace_row(i, amounts={"101": 0} if i in (1, 4, 9) else {"101": 7} if i == 6 else {})
        for i in range(1, 10)
    ]
    report = aggregate(rows, start=2 * TICK, end=8 * TICK)
    assert report["quality"] == "partial" and report["missing_count"] == 5
    assert report["run_peak_b"] == 7 and report["max_gap_ns"] == 2 * TICK
    assert report["details"]["vram_window"] == {
        "before_first": 2,
        "between": 1,
        "after_last": 2,
        "first_ms": 800,
        "last_ms": 1600,
    }
    single = aggregate(rows, start=5 * TICK, end=7 * TICK)
    assert single["details"]["vram_window"] == {
        "before_first": 1,
        "between": 0,
        "after_last": 1,
        "first_ms": 400,
        "last_ms": 400,
    }
    missing = aggregate(rows, start=7 * TICK, end=8 * TICK)
    assert missing["run_peak_b"] is None and "vram_window" not in missing["details"]
    assert "vram_window" not in aggregate([trace_row(1)])["details"]


def test_t03_stream_rejects_contamination_without_publishing_a_peak():
    import io

    from airm.common import digest
    from airm.gpu_profile import MAX_LINE, summarize

    wrong = trace_row(2)
    wrong["gpu"]["uuid"] = "other"
    for item in (
        wrong,
        trace_row(2, key="other"),
        trace_row(1),
        trace_row(2, amounts={"1": -1}),
        trace_row(2, amounts={"1": True}),
        trace_row(2, amounts={"1": 9000 * MIB}),
    ):
        result = aggregate([trace_row(1), item, trace_row(3)])
        assert result["quality"] == "invalid" and result["run_peak_b"] is None
    for tail in (b'{"unfinished":', b" " * MAX_LINE * 4 + b"\n", b"\n", b"{bad}\n"):
        data = b"".join(trace(5)) + tail
        result = summarize(io.BytesIO(data), KEY, 1, 6 * TICK, UUID)
        assert result["quality"] == "invalid" and result["trace_hash"] == digest(data)
    assert summarize(io.BytesIO(), KEY, 1, 6 * TICK, UUID)["quality"] == "missing"


def prepare_streams(folder: Path):
    """Match supervisor.enter before the right to start is consumed."""
    (folder / "stdout").touch(exist_ok=False)
    (folder / "stderr").touch(exist_ok=False)


def assert_archived_run(backup: Path, row: Record):
    folder = backup / "runs" / row["run_id"]
    assert row["consumed_at"] and row["started_at"] and row["ended_at"]
    assert fingerprint(row["plan"]) == row["plan_hash"]
    plan = {"run_id": row["run_id"], "plan": row["plan"], "hash": row["plan_hash"]}
    assert (folder / "plan.json").read_bytes() == encode(plan).encode()
    assert (folder / "actual.json").read_bytes() == encode(row["actual"]).encode()
    # A silent payload has two zero-length streams. A missing stream is different.
    assert (folder / "stdout").read_bytes() == (folder / "stderr").read_bytes() == b""


def pending(lab, monkeypatch, *, code=0):
    from airm import devices, occupancy, supervisor, units
    from airm.common import now
    from airm.jobs import run_row, update, verify_inputs
    from airm.scheduler import Scheduler
    from tests.test_experiments import props
    from tests.test_research import GPU, register, submit

    p = register(lab)
    key = lab.pc.post(f"/projects/{p}/batches", **submit(lab, p))["run_ids"][0]
    monkeypatch.setattr(
        devices,
        "probe",
        lambda *_a, **_kw: GPU | {"source": "simulated", "total_bytes": 8192 * MIB},
    )
    monkeypatch.setattr(units, "units", set)
    monkeypatch.setattr(units, "start", lambda *_: None)
    Scheduler(lab.store).tick()
    with lab.store.tx(True) as db:
        r = run_row(db, key)
        prop = props(r)
        r = supervisor.bind(db, key, r["token"], prop)
    ids = {k: r[k] for k in ("run_id", "boot", "invocation", "cgroup")}
    root = lab.store.root / "runs" / key
    out = root / "out"
    out.mkdir(parents=True)
    plan = r["plan"]
    supervisor.save(root, "plan.json", {"run_id": key, "plan": plan, "hash": r["plan_hash"]})
    claim = occupancy.Admission(plan)
    actual = ids | {
        "device": devices.desktop_reading(plan, claim),
        "plan_hash": r["plan_hash"],
        "argv": plan["argv"],
        "cwd": plan["cwd"],
        "environment": plan["environment"],
        "revision": verify_inputs(lab.store, r),
    }
    prepare_streams(root)
    with lab.store.tx(True) as db:
        accepted = supervisor.consume(db, key, r["token"], prop, actual, claim)
        start: Record = {
            "pid": 101,
            "pid_ticks": 8,
            "ns_pid": 2,
            "started_at": now(),
            "started_ns": 1,
        }
        r = update(db, accepted, "running", **start)
    supervisor.save(root, "actual.json", actual)
    supervisor.save(root, "start.json", ids | start)
    supervisor.save(
        root,
        "end.json",
        ids | {"ended_at": now(), "ended_ns": 1201 * TICK, "exit_code": code, "signal": None},
    )
    supervisor.save(
        out,
        "metrics.json",
        {
            "schema": 1,
            "run_id": key,
            "observations": [plan["evaluation"] | {"source": "simulated", "value": 0}],
        },
    )
    with (root / "resources.jsonl").open("w") as file:
        for i in range(1, 1201):
            file.write(encode(trace_row(i) | ids) + "\n")
    return r, root


def test_t04_commit_failure_and_recovery_are_atomic(lab, monkeypatch):
    import pytest

    from airm import archive, gpu_profile, scheduler
    from airm.common import Problem
    from airm.jobs import run_row, slot

    r, root = pending(lab, monkeypatch)
    key = r["run_id"]
    summarize = gpu_profile.summarize

    def outside_lock(*args, **kw):
        with lab.store.tx(True) as db:
            assert slot(db)["run_id"] == key
        return summarize(*args, **kw)

    monkeypatch.setattr(gpu_profile, "summarize", outside_lock)
    with lab.store.tx(True) as db:
        db.execute(
            "CREATE TRIGGER crash BEFORE UPDATE ON slot BEGIN SELECT RAISE(ABORT,'injected'); END;"
        )
    with pytest.raises(Problem, match="storage_error"):
        scheduler.finalize(lab.store, r, {})
    with lab.store.tx(True) as db:
        assert slot(db)["run_id"] == key and run_row(db, key)["state"] == "running"
        assert gpu_profile.stored(db, key) is None
        assert not db.execute("SELECT 1 FROM artifacts").fetchone()
        db.execute("DROP TRIGGER crash")
    scheduler.finalize(lab.store, r, {})
    with pytest.raises(Problem):
        scheduler.finalize(lab.store, r, {})
    monkeypatch.setattr(gpu_profile, "summarize", summarize)
    for client in (lab.pc, lab.phone):
        detail = client.get(f"/runs/{key}")
        assert detail["state"] == "succeeded" and detail["collection"] == "valid"
        assert detail["metrics"]["value"] == 0
        assert len(detail["resources"]) == 500 and detail["resource_window"] == 500
        assert (
            max(sum(s["gpu"]["run_vram_bytes"].values()) for s in detail["resources"]) == 700 * MIB
        )
        summary = detail["gpu_summary"]
        assert summary["run_peak_b"] == 1200 * MIB and summary["source"] == "simulated"
        assert summary["quality"] == "complete" and summary["max_gap_ms"] == 400
        assert summary["sample_count"] == 1200
        assert "run_vram_bytes" not in encode(summary)
        client.get(f"/runs/{key}?project_id=other", 404)
    with lab.store.tx() as db:
        assert slot(db)["run_id"] is None
        assert len(db.execute("SELECT * FROM run_history WHERE state='succeeded'").fetchall()) == 1
    backup = lab.path / "archive"
    assert archive.offline(lab.store, backup)["read_only"]
    with archive.readonly(backup) as db:
        saved = run_row(db, key)
    assert_archived_run(backup, saved)
    (root / "resources.jsonl").write_bytes(b"{}\n")
    with pytest.raises(Problem, match="archive_content_changed"):
        archive.offline(lab.store, lab.path / "tampered")


def test_t04_auxiliary_calculation_failure_is_not_a_metric_failure(lab, monkeypatch):
    from airm import gpu_profile, scheduler

    r, _ = pending(lab, monkeypatch)

    def injected(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(gpu_profile, "summarize", injected)
    scheduler.finalize(lab.store, r, {})
    detail = lab.pc.get("/runs/" + r["run_id"])
    assert detail["collection"] == "valid" and detail["state"] == "succeeded"
    assert detail["gpu_summary"]["quality"] == "invalid"


def test_t03_no_positive_cuda_evidence_or_unsafe_link(lab, monkeypatch):
    from airm import gpu_profile, scheduler

    r, root = pending(lab, monkeypatch)
    path = root / "resources.jsonl"
    path.rename(root / "backup")
    path.symlink_to("backup")
    assert gpu_profile.observe(root, r)["quality"] == "invalid"
    path.unlink()
    path.write_bytes(b"".join(trace(10, key=r["run_id"], amounts={})))
    scheduler.finalize(lab.store, r, {})
    detail = lab.phone.get("/runs/" + r["run_id"])
    assert detail["state"] == "succeeded" and detail["collection"] == "invalid"
    assert detail["collection_reason"] == "cuda_evidence"
    assert detail["gpu_summary"]["run_peak_b"] is None


def test_t04_failed_runs_and_legacy_read_only(lab, monkeypatch):
    from airm import gpu_profile, scheduler

    r, _root = pending(lab, monkeypatch, code=3)
    key = r["run_id"]
    scheduler.finalize(lab.store, r, {})
    detail = lab.pc.get("/runs/" + key)
    assert detail["state"] == "failed" and detail["gpu_summary"]["run_peak_b"] == 1200 * MIB
    with lab.store.tx(True) as db:
        db.execute("DELETE FROM gpu_observations")
    assert lab.pc.get("/runs/" + key)["gpu_summary"]["legacy"]
    with lab.store.tx() as db:
        assert gpu_profile.stored(db, key) is None


def test_t03_explicit_mismatch_is_never_cuda_evidence_or_a_recent_peak(lab, monkeypatch):
    from airm import results

    r, root = pending(lab, monkeypatch)
    r["ended_ns"] = 1201 * TICK
    sample = trace_row(1, key=r["run_id"])
    for change in (
        {"boot": "alien"},
        {"invocation": "other"},
        {"cgroup": "other"},
        {"scope": "other"},
        {"mono_ns": 0.01},
        {"gpu": sample["gpu"] | {"source": "measured"}},
        {"errors": ["pid_scope"]},
        {"errors": None},
    ):
        (root / "resources.jsonl").write_text(encode(sample | change) + "\n")
        assert results.collect(r, root / "out")["collection"] == "invalid"
        detail = lab.pc.get("/runs/" + r["run_id"])
        assert detail["resource_error"] and not detail["resources"]


def test_t03_changed_between_cuda_check_and_summary(lab, monkeypatch):
    from airm import scheduler

    r, root = pending(lab, monkeypatch)
    original = scheduler.collect

    def swapped(*args, **kw):
        data = original(*args, **kw)
        path = root / "resources.jsonl"
        path.rename(root / "old")
        path.write_bytes((root / "old").read_bytes())
        return data

    monkeypatch.setattr(scheduler, "collect", swapped)
    scheduler.finalize(lab.store, r, {})
    detail = lab.pc.get("/runs/" + r["run_id"])
    assert detail["gpu_summary"]["quality"] == "invalid" and detail["collection"] == "invalid"


def test_t02_known_zero_and_missing_external_totals():
    reading = trace_row(1)
    reading["gpu"].update(external_vram_bytes=0)
    assert aggregate([reading])["details"]["external_peak_b"] == 0
    del reading["gpu"]["external_count"]
    assert aggregate([reading])["details"]["external_count_max"] is None


def test_t03_cross_boundary_service_counters_and_state():
    first = trace_row(1) | {"memory_events": {"oom": 0, "oom_kill": 0}, "memory_peak_bytes": 1}
    last = trace_row(7) | {
        "memory_events": {"oom": 1, "oom_kill": 1},
        "memory_peak_bytes": 4000 * MIB,
    }
    single = aggregate([first])["details"]
    assert single["cpu_delta_usec"] is None and single["memory_events"] is None
    result = aggregate([first, trace_row(2), trace_row(3), last])
    assert result["details"]["memory_events"] == {"oom": 1, "oom_kill": 1}
    assert result["ram_peak_b"] == 3 * MIB and result["details"]["memory_peak_b"] == 4000 * MIB
    for patch in ({"used_bytes": -1}, {"state": "idle"}):
        assert aggregate([first | {"gpu": first["gpu"] | patch}])["quality"] == "invalid"


def test_t03_single_validator_rejects_contradictory_evidence():
    import pytest

    from airm import gpu_profile
    from airm.common import Problem

    r = {"run_id": KEY, "plan": {"gpu_uuid": UUID}}
    first = trace_row(1)
    missing = first.copy()
    del missing["cpu_usec"]
    for item in [
        missing,
        first | {"at": None},
        first | {"errors": ["absent"]},
        first | {"errors": ["probe_error"]},
        first | {"gpu": first["gpu"] | {"used_bytes": -20}},
        first | {"gpu": first["gpu"] | {"free_bytes": 9000 * MIB}},
    ]:
        assert aggregate([item, trace_row(2), trace_row(3)])["quality"] == "invalid"
        with pytest.raises(Problem):
            gpu_profile.check_sample(item, r, 0)


def test_t02_incomplete_service_event_boundaries():
    zero = {"oom": 0, "oom_kill": 0}
    items = [trace_row(i) | {"memory_events": zero} for i in [1, 2, 3, 7]]
    assert not aggregate(items)["details"]["events_complete"]
    assert aggregate(items, start=TICK)["details"]["events_complete"]
    items[-1]["memory_events"] = None
    assert not aggregate(items, start=TICK)["details"]["events_complete"]


def test_t04_recent_read_failure_does_not_hide_result(lab, monkeypatch):
    from airm import experiments

    r, _root = pending(lab, monkeypatch)

    def failure(*args):
        raise OSError("mock")

    monkeypatch.setattr(experiments, "recent_samples", failure)
    d = lab.pc.get("/runs/" + r["run_id"])
    assert not d["resources"] and d["resource_error"] == "storage_error"
