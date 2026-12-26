"""The full service and the acknowledged CUDA workload have independent coverage."""

import io
import sqlite3
from contextlib import closing

import pytest

from airm import gpu_profile, gpu_queue, gpu_reports
from airm.common import Problem, Record, decode, encode
from tests.test_gpu_profile import KEY, MIB, TICK, UUID, trace_row

PHASES = ["ready", "load", "warmup", "update", "update", "validation", "save"]


def frames():
    tags = {"boot": "boot", "invocation": "call", "cgroup": "/test"}
    result = []
    for i in range(1, 15):
        active = 5 <= i <= 11
        item: Record = trace_row(i, amounts={"101": 350 * MIB} if active else {}) | tags
        item["gpu"].update(
            source="measured", driver="pinned", temperature_c=52, utilization_percent=10
        )
        item.update(memory_events={"oom": 0, "oom_kill": 0})
        item["meter"] = {"ended_ns": i * TICK + 10, "member": active, "unresolved_b": 0}
        if active:
            item["meter"]["edge"] = [i - 5, PHASES[i - 5], i * TICK - 100, i * TICK - 20]
        result.append(item)
    return result


def trial_row() -> Record:
    return {
        "run_id": KEY,
        "plan_hash": "a" * 64,
        "started_ns": 1,
        "ended_ns": 13 * TICK + 50,
        "pid": 101,
        "exit_code": 0,
        "pid_ticks": 123,
        "boot": "boot",
        "invocation": "call",
        "cgroup": "/test",
        "plan": {
            "device": "gpu",
            "min_vram_mib": 5120,
            "research": {"sharing": "available", "vram_limit_mib": 3072, "memory_limit_mib": 6144},
            "gpu_uuid": UUID,
            "gpu": {"purpose": "probe", "level": "L2", "cuda_trial": "bounded-v1"},
        },
        "actual": {"device": {"driver": "pinned"}},
    }


def evidence(items, row=None):
    from airm.gpu_meter import Trace

    row = row or trial_row()
    data = io.BytesIO(b"".join((encode(it) + "\n").encode() for it in items))
    result = gpu_profile.summarize(
        data,
        KEY,
        row["started_ns"],
        row["ended_ns"],
        UUID,
        identity={k: row[k] for k in ("boot", "invocation", "cgroup")},
        source="measured",
        initial_events={"oom": 0, "oom_kill": 0},
        meter=Trace(row),
    )
    result["source"] = "measured"
    report = {
        "status": "verified",
        "edges": [x["meter"]["edge"] for x in frames() if "edge" in x["meter"]],
    }
    gpu_reports.attach(row, result, report)
    return result


def crossing(pending=None):
    items = frames()
    for item in items:
        item["gpu"].update(
            admission="available", nvml_ns=item["mono_ns"] + 1, scope_ns=item["mono_ns"] + 2
        )
    last = items[12]
    last["errors"] = ["pid_scope"]
    last["meter"]["ended_ns"] = 13 * TICK + 60
    last["gpu"].update(
        nvml_ns=13 * TICK + 51,
        scope_ns=13 * TICK + 55,
        lost_payload={"pid": "101", "bytes": pending},
    )
    return items


@pytest.mark.parametrize("pending", [None, 0])
def test_t03_t11_only_a_proven_post_exit_read_is_outside_cuda(tmp_path, pending):
    from airm import gpu_meter, occupancy
    from airm.common import digest

    items = crossing(pending)
    row = trial_row()
    items[11]["gpu"].update(
        run_vram_bytes={"101": 427 * MIB}, nvml_ns=12 * TICK + 1, scope_ns=12 * TICK + 2
    )
    items[11]["meter"]["member"] = True
    last = items[12]
    assert occupancy.guard(row["plan"], last) == "monitor_lost" and not gpu_meter.safe(last)
    path = tmp_path / "resources.jsonl"
    path.write_bytes(b"".join((encode(it) + "\n").encode() for it in items))
    trace_hash = digest(path.read_bytes())
    assert occupancy.evidence(row, tmp_path) == gpu_profile.trace_id(path.stat())
    result = evidence(items)
    scope = result["details"]["cuda_window"]
    assert result["trace_hash"] == trace_hash == digest(path.read_bytes())
    assert result["quality"] == "partial" and result["missing_count"] == 5
    assert result["details"]["errors"] == {"pid_scope": 1}
    assert result["run_peak_b"] == 427 * MIB
    assert scope["quality"] == "complete" and scope["samples"] == 7
    assert scope["peak_b"] == 350 * MIB and scope["post_exit_ns"] == last["gpu"]["nvml_ns"]
    assert result["details"]["probe_status"] == "passed"
    row["plan"]["gpu"].pop("cuda_trial")
    with pytest.raises(Problem, match="cuda_evidence"):
        occupancy.evidence(row, tmp_path)


@pytest.mark.parametrize(
    "case",
    [
        "legacy",
        "early",
        "equal",
        "scope",
        "finish",
        "pid",
        "positive",
        "boolean",
        "malformed",
        "counter",
        "other",
        "usage",
        "edge",
        "no_save",
        "member",
        "pending",
        "temperature",
        "free",
        "stalled",
        "following",
        "exit",
        "memory",
        "device",
        "missing_time",
        "wrong_source",
    ],
)
def test_t03_t11_ambiguous_exit_never_authorizes_cuda(tmp_path, case):
    from airm import occupancy

    items = crossing()
    row = trial_row()
    last = items[12]
    g, m = last["gpu"], last["meter"]
    match case:
        case "legacy":
            for k in ("nvml_ns", "scope_ns", "lost_payload"):
                del g[k]
        case "early":
            g["nvml_ns"] = row["ended_ns"] - 1
        case "equal":
            g["nvml_ns"] = row["ended_ns"]
        case "scope":
            g["scope_ns"] = g["nvml_ns"] - 1
        case "finish":
            g["scope_ns"] = m["ended_ns"] + 1
        case "pid":
            g["lost_payload"]["pid"] = "102"
        case "positive":
            g["lost_payload"]["bytes"] = 1
        case "boolean":
            g["lost_payload"]["bytes"] = False
        case "malformed":
            del g["lost_payload"]["bytes"]
        case "counter":
            last["memory_events"]["oom"] = items[13]["memory_events"]["oom"] = 1
        case "other":
            last["errors"].append("external_compute")
        case "usage":
            g["run_vram_bytes"]["102"] = 7
        case "edge":
            m["edge"] = items[10]["meter"]["edge"]
        case "no_save":
            del items[10]["meter"]["edge"]
        case "member":
            m["member"] = True
        case "pending":
            m["unresolved_b"] = 7
        case "temperature":
            g["temperature_c"] = 80
        case "free":
            g["free_bytes"] = 999 * MIB
        case "stalled":
            m["ended_ns"] += gpu_profile.MAX_GAP_NS
        case "following":
            after = decode(encode(items[11]))
            after["mono_ns"] = row["ended_ns"]
            after["meter"]["ended_ns"] = after["mono_ns"] + 10
            items.insert(13, after)
        case "exit":
            row["exit_code"] = 3
        case "memory":
            last["memory_bytes"] = 6145 * MIB
        case "device":
            g["driver"] = "other"
        case "missing_time":
            del g["nvml_ns"]
        case "wrong_source":
            g["source"] = "simulated"
        case _:
            raise AssertionError(case)
    (tmp_path / "resources.jsonl").write_text("".join(encode(it) + "\n" for it in items))
    with pytest.raises(Problem, match="cuda_evidence"):
        occupancy.evidence(row, tmp_path)
    details = evidence(items, row)["details"]
    assert details["report"]["status"] == "unverified"
    assert details["probe_status"] == ("failed" if case == "exit" else "unverified")


@pytest.mark.parametrize(
    "case",
    ["late", "straddle", "reversed", "start", "missing", "bool", "finish", "mixed", "older_first"],
)
def test_t03_t11_mistimed_pid_cannot_inflate_the_peak(tmp_path, case):
    from airm import occupancy

    items = crossing()
    row = trial_row()
    last = items[12]
    last["errors"] = []
    last["meter"]["member"] = True
    g = last["gpu"]
    del g["lost_payload"]
    g["run_vram_bytes"] = {"101": 512 * MIB}
    # A valid reading immediately before exit is still part of the service peak.
    items[11]["meter"]["member"] = True
    items[11]["gpu"]["run_vram_bytes"] = {"101": 427 * MIB}
    if case not in ("late", "mixed"):
        g.update(nvml_ns=13 * TICK + 10, scope_ns=13 * TICK + 20)
        last["meter"]["ended_ns"] = 13 * TICK + 30
    match case:
        case "straddle":
            last["meter"]["ended_ns"] = row["ended_ns"] + 1
        case "reversed":
            g["nvml_ns"] = g["scope_ns"] + 1
        case "start":
            g["nvml_ns"] = last["mono_ns"] - 1
        case "missing":
            del g["scope_ns"]
        case "bool":
            g["scope_ns"] = True
        case "finish":
            g["scope_ns"] = last["meter"]["ended_ns"] + 1
        case "mixed" | "older_first":
            target = g if case == "mixed" else items[0]["gpu"]
            del target["nvml_ns"], target["scope_ns"]
    (tmp_path / "resources.jsonl").write_text("".join(encode(it) + "\n" for it in items))
    with pytest.raises(Problem, match="cuda_evidence"):
        occupancy.evidence(row, tmp_path)
    result = evidence(items)
    assert result["quality"] == "invalid" and result["run_peak_b"] is None
    assert result["details"]["report"]["status"] == "unverified"


@pytest.mark.parametrize("pending", [None, 0, 8 * MIB, -1, "unreadable"])
def test_t03_t11_measure_pid_query_separately_from_cgroup_lookup(monkeypatch, pending):
    from pathlib import Path

    from airm import devices, occupancy

    row = trial_row()
    clock = iter([10, 30])

    def read(path):
        if path.name == "cgroup.procs" and pending == "unreadable":
            raise FileNotFoundError()
        return {
            "cpu.stat": "usage_usec 1",
            "memory.current": "20",
            "memory.peak": "30",
            "memory.events": "oom 0\noom_kill 0",
            "cgroup.procs": "333\n",
        }[path.name]

    gpu = frames()[0]["gpu"] | {"nvml_ns": 20, "graphics": [], "compute": {"101": pending}}

    def read_gpu(plan, *, graphics, metered):
        assert graphics and metered and plan == row["plan"]
        return gpu

    monkeypatch.setattr(devices, "probe", read_gpu)
    monkeypatch.setattr(devices.time, "monotonic_ns", lambda: next(clock))
    monkeypatch.setattr(Path, "read_text", read)
    plan = row["plan"]
    item = devices.sample(KEY, row["cgroup"], plan, occupancy.Admission(plan), payload="101")
    assert item["mono_ns"] == 10 and gpu["nvml_ns"] == 20 and gpu["scope_ns"] == 30
    if pending == 8 * MIB:
        assert not item["errors"] and gpu["unresolved_b"] == pending
    else:
        assert item["errors"] == ["pid_scope"]
    if pending in (None, 0):
        assert gpu["lost_payload"] == {"pid": "101", "bytes": pending}
    else:
        assert "lost_payload" not in gpu


def test_t02_t11_physical_scope_keeps_the_original_missing_samples():
    result = evidence(frames())
    d = result["details"]
    assert result["quality"] == "partial"
    assert result["missing_count"] == 6 and result["max_gap_ns"] == 5 * TICK - 1
    assert d["cuda_window"]["quality"] == "complete"
    assert d["cuda_window"]["samples"] == 7 and d["cuda_window"]["max_gap_ns"] == TICK + 10
    assert d["probe_status"] == "passed" and d["report"]["status"] == "verified"
    attempt = result | {"state": "succeeded", "purpose": "probe"}
    assert (
        gpu_queue.assess(attempt, {"grant": {"level": "L2", "cuda_trial": "bounded-v1"}})
        == "passed"
    )
    assert gpu_queue.assess(attempt, {"grant": {"level": "L2"}}) == "unverified"


@pytest.mark.parametrize(
    "error",
    [
        "middle",
        "ready",
        "validation",
        "save",
        "swapped",
        "gap",
        "source",
        "membership",
        "null",
        "extra",
        "negative",
        "driver",
        "tail",
        "context",
        "reordered",
        "missing",
    ],
)
def test_t03_t11_incomplete_scope_never_qualifies(error):
    items = frames()
    if error == "middle":
        items[6]["gpu"]["run_vram_bytes"] = {}
    if error == "ready":
        del items[4]["meter"]["edge"]
    if error == "validation":
        del items[9]["meter"]["edge"]
    if error == "save":
        del items[10]["meter"]["edge"]
    if error == "swapped":
        items[8]["meter"]["edge"][1] = "save"
    if error == "gap":
        del items[:4]
    if error == "source":
        items[5]["gpu"]["source"] = "simulated"
    if error == "membership":
        items[6]["meter"]["member"] = False
    if error == "null":
        items[6]["gpu"]["run_vram_bytes"] = {"101": None}
    if error == "extra":
        items[6]["gpu"]["run_vram_bytes"]["102"] = MIB
    if error == "negative":
        items[1]["meter"]["unresolved_b"] = -1
    if error == "driver":
        items[4]["gpu"]["driver"] = "changed"
    if error == "tail":
        items[12]["errors"] = ["temperature_c_missing"]
    if error == "context":
        items[4]["meter"]["edge"][3] += 300
    if error == "reordered":
        items[8]["meter"]["edge"][2] = TICK
    if error == "missing":
        del items[4]["meter"]
    res = evidence(items)
    assert res["details"]["probe_status"] == "unverified"
    assert res["details"]["report"]["status"] == "unverified"


def test_t11_bounded_trial_is_distinct_from_simulation_and_free_execution():
    from airm.gpu_meter import grant
    from airm.gpu_planner import Profile
    from tests.test_gpu_plans import ROOT

    original = decode((ROOT / "profile.example.json").read_bytes())
    assert "cuda_trial" not in Profile.model_validate(original).model_dump()
    profile = Profile.model_validate(original | {"cuda_trial": "bounded-v1"})
    view = {
        "level": "L2",
        "budget": {"source": "measured"},
        "limits": {
            "timeout_s": 120,
            "min_vram_mib": 5120,
            "memory_limit_mib": 6144,
            "vram_limit_mib": 3072,
            "sharing": "available",
        },
    }
    assert grant(profile, view) == {"cuda_trial": "bounded-v1"}
    with pytest.raises(Problem):
        grant(profile, view | {"budget": {"source": "simulated"}})
    for key, value in [
        ("timeout_s", 121),
        ("memory_limit_mib", 6145),
        ("vram_limit_mib", 3073),
        ("min_vram_mib", 5119),
        ("timeout_s", None),
    ]:
        with pytest.raises(Problem):
            grant(profile, view | {"limits": view["limits"] | {key: value}})


@pytest.mark.parametrize("key", ["initial_hash", "input_hashes", "same", "resume", "failure"])
def test_t11_every_attempt_uses_the_same_inputs(key):
    from airm.gpu_meter import same_work

    first = {"initial_hash": "a" * 64, "input_hashes": [str(i) * 64 for i in range(3)]}
    next_run = decode(encode(first))
    next_run["input_hashes"].append("3" * 64)
    if key == "initial_hash":
        next_run[key] = "d" * 64
    if key == "input_hashes":
        next_run[key][1] = "e" * 64
    if key == "resume":
        next_run["initial_hash"] = "f" * 64
    if key == "failure":
        next_run["input_hashes"] = next_run["input_hashes"][:1]
    assert same_work(first, next_run, "resume" if key == "resume" else "train") is (
        key in {"same", "resume", "failure"}
    )


def test_t11_only_metered_frames_stop_on_foreign_compute(monkeypatch):
    from airm.gpu_meter import check_ready
    from tests.test_training import IDLE

    other = IDLE | {
        "device_count": 1,
        "name": "NVIDIA GeForce RTX 5060 Ti",
        "total_bytes": 8151 * MIB,
        "free_bytes": 6112 * MIB,
        "temperature_c": 46,
        "utilization_percent": 2,
        "compute": {"111": 222 * MIB},
        "state": "busy",
        "graphics": [],
    }
    plan = {"gpu_uuid": UUID, "min_vram_mib": 5120}
    with pytest.raises(Problem):
        check_ready(other, plan)
    check_ready(other | {"graphics": ["111"]}, plan)
    for field, value in [
        ("source", "simulated"),
        ("temperature_c", 70),
        ("free_bytes", 5119 * MIB),
        ("utilization_percent", 21),
    ]:
        with pytest.raises(Problem):
            check_ready(other | {"graphics": ["111"], field: value}, plan)


def test_t03_ambiguous_payload_is_not_permission_to_hide_any_other_pid(tmp_path, monkeypatch):
    from airm.gpu_meter import Monitor

    m = Monitor(tmp_path, {"pid": 101, "started_ns": 1})
    m.n = 7
    monkeypatch.setattr(m, "member", lambda: False)
    item = trace_row(10)
    m.mark(item, True)
    assert "pid_scope" in item["errors"] and "102" in item["gpu"]["run_vram_bytes"]
    one = trace_row(10, amounts={"101": 350 * MIB})
    m.mark(one, True)
    assert not one["errors"] and one["gpu"]["unresolved_b"] == 350 * MIB
    assert not one["gpu"]["run_vram_bytes"]


def test_t11_physical_preparation_does_not_spend_the_entire_probe_budget():
    from airm.gpu_selection import probe_timeout

    policy = {"probe_total_s": 120, "probe_timeout_s": 120}
    assert 0 < probe_timeout(policy, [], 120, physical=True) <= 100
    assert probe_timeout(policy, [], 120) == 119
    assert probe_timeout(policy, [], 40, physical=True) == 40
    assert probe_timeout(policy | {"probe_total_s": 12}, [], 120, physical=True) == 0


def test_t11_veto_after_issue_ends_grant_without_payload(lab, monkeypatch):
    from tests.test_gpu_queue import Rig

    rig = Rig(lab, monkeypatch)
    for _ in range(3):
        rig.s.gpu.advance()
    assert rig.view()["issued"] == 1
    monkeypatch.setattr(rig.s, "readiness", lambda *args: Problem(409, "gpu_meter"))
    for _ in range(3):
        rig.s.tick()
    plan = rig.view()
    assert plan["issued"] == 1 and not rig.starts
    assert plan["state"] == "review" and plan["reason"] == "gpu_meter"
    assert plan["attempts"][0]["state"] == "cancelled"


@pytest.mark.parametrize("purpose", ["probe", "train", "retry"])
def test_t11_rejects_changed_attempt_before_sealing(monkeypatch, purpose):
    first = {"initial_hash": "a" * 64, "input_hashes": ["b" * 64]}
    second = first | {"status": "verified", "input_hashes": ["c" * 64]}
    details = {"report": second, "failure": {"reducible": True}, "probe_status": "passed"}
    tag = {"cuda_trial": "bounded-v1", "gpu_plan_id": KEY, "ordinal": 2, "purpose": purpose}

    def stored(db, key):
        assert key == "prior"
        return {"details": {"report": first}}

    monkeypatch.setattr(gpu_profile, "stored", stored)
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE gpu_attempts(run_id, gpu_plan_id, ordinal, verdict)")
        db.executemany(
            "INSERT INTO gpu_attempts VALUES(?,?,?,?)",
            [
                ("other", "other", 1, "passed"),
                ("prior", KEY, 1, "passed"),
                ("later", KEY, 2, "passed"),
                ("failed", KEY, 1, "failed"),
            ],
        )
        gpu_queue.match_probes(db, {"plan": {"gpu": tag}}, {"details": details})
    assert second["status"] == "unverified" and second["reason"] == "gpu_work_changed"
    assert not details["failure"]["reducible"]
    if purpose == "probe":
        assert details["probe_status"] == "unverified"


def test_t03_t11_explicit_zero_during_context_setup_is_not_a_boundary(tmp_path, monkeypatch):
    from airm.gpu_meter import Monitor

    meter = Monitor(tmp_path, {"pid": 101, "started_ns": 1})
    meter.posted = {"edge": [0, "ready", 10, 20]}
    monkeypatch.setattr(meter, "member", lambda: True)
    cold = trace_row(1, amounts={"101": 0})
    meter.mark(cold, True)
    assert cold["gpu"]["run_vram_bytes"] == {"101": 0}
    assert not cold["errors"] and "edge" not in cold["meter"]
    data = frames()
    data[2]["gpu"]["run_vram_bytes"] = {"101": 0}
    data[2]["gpu"]["state"] = "busy"
    data[2]["meter"]["member"] = True
    assert evidence(data)["details"]["probe_status"] == "passed"
    data[5]["gpu"]["run_vram_bytes"] = {"101": 0}
    assert evidence(data)["details"]["probe_status"] == "unverified"


def test_t11_mark_and_durable_ack_are_bound_to_the_current_run(tmp_path, monkeypatch):
    from airm.common import fingerprint
    from airm.gpu_meter import Monitor

    (tmp_path / "meter").mkdir()
    (tmp_path / "out").mkdir()
    path = tmp_path / "out" / "airm-meter.json"
    row = {"run_id": KEY, "plan_hash": "b" * 64, "pid": 101, "started_ns": 1}
    meter = Monitor(tmp_path, row)
    monkeypatch.setattr(meter, "member", lambda: True)
    posted = {"run_id": KEY, "plan_hash": "b" * 64, "edge": [0, "ready", 10, 20]}
    for k in ("run_id", "plan_hash"):
        path.write_text(encode(posted | {k: "unknown"}))
        with pytest.raises(Problem):
            meter.poll()
    path.write_text(encode(posted))
    meter.poll()
    unknown = trace_row(2, amounts={})
    meter.mark(unknown, True)
    meter.confirm(unknown)
    assert not (tmp_path / "meter" / "ack").exists()
    good = trace_row(3, amounts={"101": 512 * MIB})
    meter.mark(good, True)
    meter.confirm(good)
    assert (tmp_path / "meter" / "ack").read_text() == fingerprint(posted)
    meter.poll()
    assert meter.n == 1 and meter.posted is None
    path.write_text(encode(posted | {"edge": [1, "load", 10, 20]}))
    with pytest.raises(Problem):
        meter.poll()
