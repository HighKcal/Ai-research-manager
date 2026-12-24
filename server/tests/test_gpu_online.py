"""T18. Simulated device pressure, independent guard and explicit, bounded delegation."""

import socket
from types import SimpleNamespace

import pytest

from airm import archive, devices, gpu_boundary, jobs, occupancy, research, supervisor
from airm.common import Problem, Record, decode
from tests.test_gpu_boundary import training
from tests.test_gpu_plans import AUTO, draft, enable, example
from tests.test_gpu_profile import MIB, TICK, trace_row
from tests.test_gpu_queue import Rig
from tests.test_gpu_resume import L3, RESUME

SHRINK = AUTO | {"online_change": True, "max_probes": 2, "pairs": [[2, 8], [4, 4]]}
SAVE = RESUME | {"online_change": True}


def feed(row, folder, patch, *, readings, stop=None):
    frames, when = [], []
    patch.setattr(research, "variables", lambda plan: {"AIRM_MONITOR_REQUIRED": "1"})
    patch.setattr(occupancy, "guard", lambda plan, item: stop if len(frames) == 3 else None)
    request = folder / gpu_boundary.PATH

    def sample(*args):
        if request.exists():
            when.append(len(frames))
        frames.append(readings[len(frames)])
        return frames[-1]

    patch.setattr(devices, "sample", sample)
    patch.setattr(
        supervisor,
        "select",
        SimpleNamespace(select=lambda *a: ([True] if len(frames) == len(readings) else [], [], [])),
    )
    parent, child = socket.socketpair()
    with parent, child:
        supervisor.monitor(parent, folder, row)
        parent.shutdown(socket.SHUT_WR)
        return child.makefile("rb").read(), when


def sample(row, i, low=True):
    value = trace_row(i, key=row["run_id"], amounts={"101": 1 << 30})
    value["gpu"].update(source="simulated", free_bytes=(600 if low else 2048) * MIB)
    return value


def running():
    row = training()
    row.update(device="gpu", boot="test", invocation="unit", cgroup="/mock", started_ns=TICK)
    row["actual"]["device"]["total_bytes"] = 8192 * MIB
    return row


@pytest.mark.parametrize(
    "bad", [None, "gap", "error", "missing", "scope", "clock", "device", "source", "high"]
)
def test_t18_publisher_requires_three_recent_readings(tmp_path, monkeypatch, bad):
    row = running()
    (tmp_path / "control").mkdir()
    readings = [sample(row, i + 1) for i in range(8)]
    item = readings[1]
    if bad == "gap":
        for s in readings[2:]:
            s["mono_ns"] += 2_000_000_000
    if bad == "error":
        item["errors"].append("probe_error")
    if bad == "missing":
        item["gpu"]["run_vram_bytes"] = {}
    if bad == "scope":
        item["gpu"]["scope"] = "other"
    if bad == "clock":
        item["mono_ns"] = TICK
    if bad == "device":
        item["gpu"]["uuid"] = "other"
    if bad == "source":
        item["gpu"]["source"] = "measured"
    if bad == "high":
        item["gpu"]["free_bytes"] = 768 * MIB
    signals, when = feed(row, tmp_path, monkeypatch, readings=readings)
    assert signals == b"H" * 8
    assert when == list(range(5 if bad else 3, 8))
    assert gpu_boundary.read(tmp_path) == gpu_boundary.request(row)
    assert [p.name for p in (tmp_path / "control").iterdir()] == ["request.json"]


@pytest.mark.parametrize(
    "limit,byte",
    [
        ("vram_limit", b"M"),
        ("memory_limit", b"R"),
        ("external_compute", b"E"),
        ("monitor_lost", b"P"),
    ],
)
def test_t18_first_guard_violation_wins(tmp_path, monkeypatch, limit, byte):
    row = running()
    (tmp_path / "control").mkdir()
    signals, _ = feed(
        row, tmp_path, monkeypatch, readings=[sample(row, i) for i in range(1, 7)], stop=limit
    )
    assert signals == b"HH" + byte
    assert gpu_boundary.read(tmp_path) is None


def test_t18_delegation_is_bound_to_one_simulated_train(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, policy=SHRINK, profile=L3)
    p = rig.run()
    assert p["state"] == "completed"
    assert len(rig.starts) == len(set(rig.starts)) == 3
    assert p["grant"]["online"]["action"] == "shrink_next"
    first, second, last = p["attempts"]
    assert last["purpose"] == "train" and last["selection"]["pair"] == [4, 4]
    assert last["selection"]["control_probe"] == first["run_id"]
    assert last["measurement"]["control"]["state"] == "idle"
    with lab.store.tx() as db:
        for a in (first, second):
            assert "online" not in jobs.run_row(db, a["run_id"])["plan"]["gpu"]
        run = jobs.run_row(db, last["run_id"])
        tag = run["plan"]["gpu"]["online"]
        assert tag["candidate_id"] == first["candidate_hash"]
        assert tag["pair"] == [2, 8] and tag["valid_until_update"] == 9
        assert tag["source"] == "simulated"
        assert decode(run["actual"]["env"]["AIRM_GPU_SPEC"])["online"] == tag
    assert archive.offline(lab.store, lab.path / "finished")["read_only"]


@pytest.mark.parametrize("failure", ["measured", "l2", "no_margin", "single", "no_probe"])
def test_t18_no_delegation_without_verified_environment(lab, monkeypatch, failure):
    p, row, profile = example(lab, monkeypatch, props=None if failure == "l2" else L3)
    enable(lab)
    policy = SHRINK.copy()
    if failure == "measured":
        orig = devices.probe
        monkeypatch.setattr(
            devices, "probe", lambda *a, **kw: orig(*a, **kw) | {"source": "measured"}
        )
    if failure == "no_margin":
        policy["headroom_mib"] = 0
    if failure == "single":
        policy["pairs"] = [[4, 4]]
    if failure == "no_probe":
        policy.update(max_probes=0, allow_unmeasured_probe=False)
    error = draft(lab, p, row, profile, policy=policy, code=422)
    assert error["code"] == "gpu_boundary"
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()


def test_t18_rehearsal_keeps_guard_and_never_reissues(tmp_path, monkeypatch):
    row = running()
    (tmp_path / "control").mkdir()
    frames = [sample(row, i) for i in range(1, 8)]
    first, _ = feed(row, tmp_path, monkeypatch, readings=frames)
    command = tmp_path / gpu_boundary.PATH
    before = command.stat()
    second, _ = feed(row, tmp_path, monkeypatch, readings=frames)
    after = command.stat()
    assert first == second == b"H" * 7
    assert before.st_ino == after.st_ino and before.st_ctime_ns == after.st_ctime_ns


def test_t18_control_storage_failure_does_not_break_guard(tmp_path, monkeypatch):
    row = running()
    (tmp_path / "control").write_text("not a directory")
    signals, _ = feed(row, tmp_path, monkeypatch, readings=[sample(row, i) for i in range(1, 8)])
    assert signals == b"H" * 7 and (tmp_path / "control").read_text() == "not a directory"


def pressure_plan(lab, patch, policy, *, acknowledge=True, send=True):
    from airm.gpu_online import Publisher

    rig = Rig(lab, patch, policy=policy, profile=L3)
    rig.acknowledge_pressure = acknowledge

    def pressure(row, out, end, frames):
        if "online" not in row["plan"]["gpu"]:
            return
        publisher = Publisher(row)
        for frame in frames[:3]:
            frame["gpu"]["free_bytes"] = 550 * MIB
            if send:
                publisher.offer(out.parent, frame)
        if send:
            assert gpu_boundary.read(out.parent) == gpu_boundary.request(row)

    rig.damage = pressure
    return rig


@pytest.mark.parametrize("save", [False, True])
def test_t18_verified_pressure_and_history(lab, monkeypatch, save):
    rig = pressure_plan(lab, monkeypatch, SAVE if save else SHRINK)
    plan = rig.run()
    assert plan["state"] == "completed", (plan["reason"], plan["attempts"][-1]["measurement"])
    target = plan["attempts"][2]
    record = target["measurement"]
    assert record["control"]["state"] == "applied"
    assert record["control"]["ack"]["applied_update"] == (4 if save else 3)
    assert not rig.services
    if save:
        newest = plan["attempts"][-1]
        assert len(rig.starts) == 4 and newest["resume_from_run_id"] == target["run_id"]
        assert newest["measurement"]["combined"]["updates"] == 10
        assert newest["measurement"]["control"] is None
        assert plan["cost"]["extra_left"] == 0
    else:
        assert len(rig.starts) == 3 and record["segments"] == [
            {"start": 1, "end": 2, "pair": [4, 4]},
            {"start": 3, "end": 10, "pair": [2, 8]},
        ]
    assert archive.offline(lab.store, lab.path / "verified")["read_only"]
    root = lab.store.root / "runs" / target["run_id"]
    (root / gpu_boundary.PATH).write_text("{}")
    with pytest.raises(Problem):
        archive.offline(lab.store, lab.path / "changed")


def test_t18_checkpoint_command_changes_after_cleanup(lab, monkeypatch):
    rig = pressure_plan(lab, monkeypatch, SAVE)
    p = rig.run(until=lambda p: p["state"] == "pending" and len(p["attempts"]) == 3)
    assert p["attempts"][-1]["verdict"] == "checkpoint_exit"
    (lab.store.root / "runs" / rig.starts[-1] / gpu_boundary.PATH).write_text("{}")
    result = rig.run()
    assert result["state"] == "review" and len(rig.starts) == 3


@pytest.mark.parametrize("policy", [SHRINK, SAVE])
@pytest.mark.parametrize("send,acknowledge", [(True, False), (False, True)])
def test_t18_unsolicited_or_unconfirmed_change_is_never_success(
    lab, monkeypatch, policy, send, acknowledge
):
    rig = pressure_plan(lab, monkeypatch, policy, acknowledge=acknowledge, send=send)
    p = rig.run()
    assert p["state"] == "review" and len(rig.starts) == 3
    a = p["attempts"][-1]
    assert a["measurement"]["control"]["state"] == "unknown"
    assert a["measurement"]["segments"] is None
    assert a["measurement"]["report_status"] == "unverified"
    assert a["measurement"]["combined"] is None


def test_t18_save_without_pressure_finishes_uninterrupted(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, policy=SAVE, profile=L3)
    p = rig.run()
    assert p["state"] == "completed" and len(rig.starts) == 3
    assert p["attempts"][-1]["measurement"]["updates"] == 10
    assert p["attempts"][-1]["measurement"]["control"]["state"] == "idle"
    assert p["cost"]["extra_left"] == 1


def test_t18_no_smaller_probe_preserves_fixed_recipe(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, policy=SHRINK | {"max_probes": 1}, profile=L3)
    p = rig.run()
    assert p["state"] == "completed" and len(rig.starts) == 2
    a = p["attempts"][-1]
    assert a["selection"]["fixed_reason"] == "no_smaller_probe"
    assert a["measurement"]["control"] is None
    assert not (lab.store.root / "runs" / a["run_id"] / "control").exists()


def test_t18_previous_probe_changed(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, policy=SHRINK, profile=L3)
    rig.run(until=lambda p: p["state"] == "pending" and len(p["attempts"]) == 2)
    original = lab.store.root / "runs" / rig.starts[0] / "out/airm-report.json"
    original.chmod(0o600)
    original.write_text("{}")
    p = rig.run()
    assert p["state"] == "review" and len(rig.starts) == 2


def test_t18_measured_device_after_acceptance(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, policy=SHRINK, profile=L3)
    rig.device["source"] = "measured"
    p = rig.run()
    assert p["state"] == "review" and not rig.starts


@pytest.mark.parametrize("change", ["revision", "spec", "actual_file"])
def test_t18_before_train_revalidate_probe_execution(lab, monkeypatch, change):
    rig = Rig(lab, monkeypatch, policy=SHRINK, profile=L3)
    rig.run(until=lambda p: p["state"] == "pending" and len(p["attempts"]) == 2)
    with lab.store.tx(True) as db:
        if change == "revision":
            db.execute("UPDATE runs SET actual_revision_id=NULL WHERE run_id=?", (rig.starts[0],))
        elif change == "spec":
            db.execute(
                "UPDATE runs SET actual_json=json_remove(actual_json,'$.env.AIRM_GPU_SPEC') WHERE run_id=?",
                (rig.starts[0],),
            )
        else:
            path = lab.store.root / "runs" / rig.starts[0] / "actual.json"
            path.chmod(0o600)
            path.write_text("{}")
    p = rig.run()
    assert p["state"] == "review" and len(rig.starts) == p["issued"] == 2


def test_t18_window_rechecked_after_tested_file_inspection(lab, monkeypatch):
    from airm import gpu_recovery
    from tests.test_gpu_recovery import advance_clock

    rig = Rig(lab, monkeypatch, policy=SHRINK, profile=L3)
    rig.run(until=lambda p: p["state"] == "pending" and len(p["attempts"]) == 2)
    verify = gpu_recovery.verify_stamp
    delayed = False

    def slow(db, prior, picked):
        nonlocal delayed
        verify(db, prior, picked)
        if not delayed and picked["purpose"] == "train":
            delayed = True
            advance_clock(monkeypatch, 4)

    monkeypatch.setattr(gpu_recovery, "verify_stamp", slow)
    p = rig.run(until=lambda view: delayed)
    assert p["state"] == "waiting" and p["reason"] == "gpu_sampling"
    assert p["issued"] == len(rig.starts) == 2
    advance_clock(monkeypatch, 2)
    assert rig.run()["state"] == "completed" and len(rig.starts) == 3


def test_t18_cannot_call_missing_publication_idle(lab, monkeypatch):
    from airm import gpu_online

    calls = []

    def fail(path, data):
        calls.append(path.name)
        raise OSError("synthetic")

    monkeypatch.setattr(gpu_online, "atomic", fail)
    rig = Rig(lab, monkeypatch, policy=SHRINK, profile=L3)

    def lost(row, out, end, frames):
        if "online" in row["plan"]["gpu"]:
            publisher = gpu_online.Publisher(row)
            for frame in frames:
                frame["gpu"]["free_bytes"] = 510 * MIB
                publisher.offer(out.parent, frame)

    rig.damage = lost
    p = rig.run()
    assert calls == ["request.json"]
    assert p["state"] == "review" and len(rig.starts) == 3
    m = p["attempts"][-1]["measurement"]
    assert m["report_status"] == "unverified" and m["control"]["state"] == "unknown"


@pytest.mark.parametrize("policy", [SHRINK, SAVE])
@pytest.mark.parametrize("shift", [0, -1, -300_000_000])
def test_t18_receipt_requires_time_for_the_remaining_updates(lab, monkeypatch, policy, shift):
    from airm.gpu_online import Publisher

    rig = Rig(lab, monkeypatch, policy=policy, profile=L3)
    rig.acknowledge_pressure = True

    def late(row, out, end, frames):
        if "online" in row["plan"]["gpu"]:
            publisher = Publisher(row)
            frames[4]["mono_ns"] += shift
            for frame in frames[2:5]:
                frame["gpu"]["free_bytes"] = 510 * MIB
                publisher.offer(out.parent, frame)
            assert gpu_boundary.read(out.parent) == gpu_boundary.request(row)

    rig.damage = late
    p = rig.run()
    assert p["state"] == "review" and len(rig.starts) == 3
    m = p["attempts"][-1]["measurement"]
    assert m["control"]["state"] == "unknown" and m["throughput"] is None


def test_t18_unverified_segments_must_hide_mixed_throughput(lab, monkeypatch):
    from airm.files import atomic

    rig = Rig(lab, monkeypatch, policy=SHRINK, profile=L3)
    rig.acknowledge_pressure = True

    def no_pressure(row, out, end, frames):
        if "online" in row["plan"]["gpu"]:
            atomic(out.parent / gpu_boundary.PATH, gpu_boundary.request(row))

    rig.damage = no_pressure
    p = rig.run()
    m = p["attempts"][-1]["measurement"]
    assert m["control"]["state"] == "unknown" and m["segments"] is None
    assert m["throughput"] is None and m["segment_work"] is None


@pytest.mark.parametrize(
    "location",
    [
        "$.env",
        "$.device",
        "$",
        "$.device.source",
        "missing_device",
        "missing_source",
        "wrong_source",
    ],
)
def test_t18_malformed_actual_blocks_only_one_plan(lab, monkeypatch, location):
    from tests.test_gpu_plans import decision

    rig = Rig(lab, monkeypatch, policy=SHRINK, profile=L3)
    rig.run(until=lambda p: p["state"] == "pending" and len(p["attempts"]) == 2)
    with lab.store.tx(True) as db:
        if location in ("missing_device", "missing_source"):
            key = "$.device" if location == "missing_device" else "$.device.source"
            db.execute(
                "UPDATE runs SET actual_json=json_remove(actual_json,?) WHERE run_id=?",
                (key, rig.starts[0]),
            )
        else:
            key = "$.device.source" if location == "wrong_source" else location
            db.execute(
                "UPDATE runs SET actual_json=json_set(actual_json,?,?) WHERE run_id=?",
                (key, "measured" if location == "wrong_source" else "broken", rig.starts[0]),
            )
    p = rig.run()
    assert p["state"] == "review" and len(rig.starts) == p["issued"] == 2
    view = lab.pc.view(rig.p["project_id"])
    current = view["project"]
    probe = next(r for b in view["batches"] for r in b["runs"] if r["run_id"] == rig.starts[0])
    assert probe["evaluation"]["source"] == "unknown"
    next_plan = draft(lab, current, rig.row, rig.profile, policy=SHRINK)
    decision(lab.phone, next_plan, code=202)
    rig.key = next_plan["gpu_plan_id"]
    assert rig.run()["state"] == "completed" and len(rig.starts) == 5


def test_t18_legacy_driver_evidence_requires_consistent_evaluation():
    from airm import gpu_profile
    from airm.common import encode

    evaluation = {"source": "measured", "split": "validation"}
    row: Record = {
        "plan": {"gpu": {"purpose": "train"}, "evaluation": evaluation},
        "actual": {"device": {"driver": "mock"}, "env": {"AIRM_EVALUATION": encode(evaluation)}},
    }
    assert gpu_profile.origin(row) == "measured"
    row["actual"]["env"]["AIRM_EVALUATION"] = encode(evaluation | {"source": "simulated"})
    assert gpu_profile.origin(row) == "unknown"
    row["actual"]["device"]["source"] = "simulated"
    assert gpu_profile.origin(row) == "simulated"
    row["actual"] = None
    assert gpu_profile.recorded_device(row) == {}
    row["started_at"] = "started"
    assert gpu_profile.origin(row) == "unknown"


def test_t18_simulated_preview_must_retain_effective_l3_level(lab, monkeypatch):
    from airm import gpu_profiles

    p, row, profile = example(lab, monkeypatch, props=L3)
    enable(lab)
    inspect = gpu_profiles.inspect_context
    monkeypatch.setattr(
        gpu_profiles, "inspect_context", lambda *a, **kw: inspect(*a, **kw) | {"level": "L0"}
    )
    error = draft(lab, p, row, profile, policy=SHRINK, code=422)
    assert error["code"] == "gpu_boundary"
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()


@pytest.mark.parametrize(
    "damage",
    ["device.source", "env.AIRM_EVALUATION", "device.uuid", "device.driver", "device.total_bytes"],
)
@pytest.mark.parametrize("index", [2, 3])
def test_t18_combined_rate_needs_matching_launch_origin(lab, monkeypatch, damage, index):
    rig = pressure_plan(lab, monkeypatch, SAVE)
    p = rig.run()
    assert p["attempts"][-1]["measurement"]["combined"]
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE runs SET actual_json=json_remove(actual_json,?) WHERE run_id=?",
            ("$." + damage, rig.starts[index]),
        )
    assert rig.view()["attempts"][-1]["measurement"]["combined"] is None
