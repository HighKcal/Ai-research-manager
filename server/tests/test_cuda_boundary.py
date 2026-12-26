"""Synthetic replay of measured control envelopes. Never opens CUDA or launches a service."""

import io
from types import SimpleNamespace

import pytest

from airm import gpu_boundary, gpu_meter, gpu_online, gpu_profile, gpu_reports, results
from airm.common import Problem, Record, decode, encode, fingerprint
from airm.gpu_planner import Policy, Profile
from tests.test_gpu_boundary import training
from tests.test_gpu_online import SAVE, SHRINK
from tests.test_gpu_plans import ROOT
from tests.test_gpu_profile import MIB, TICK, trace_row
from tests.test_gpu_reports import simulated_report


def activation(save, control="trial_reserve"):
    cfg = decode((ROOT / "profile.example.json").read_bytes())
    profile = Profile.model_validate(
        cfg | {"level": "L3", "restart": "checkpoint", "cuda_trial": "bounded-v1"}
    )
    policy = Policy.model_validate(
        (SAVE if save else SHRINK) | {"headroom_mib": 1536, "cuda_control": control}
    )
    view = {"budget": {"source": "measured"}, "level": "L3", "pairs": [[2, 8], [4, 4]]}
    return profile, policy, view


@pytest.mark.parametrize(
    "issue",
    [
        "l2",
        "source",
        "legacy",
        "missing",
        "false",
        "margin",
        "partial",
        "history",
        "fixed",
        "offline",
    ],
)
def test_t18_separate_cuda_authority(issue):
    prof, pol, view = activation(True)
    assert "cuda_control" not in Policy.model_validate(SAVE).model_dump()
    assert not gpu_online.grant(Policy(mode="reproduce"), prof, view)
    params = pol.model_dump()
    if issue == "source":
        view["budget"]["source"] = "simulated"
    if issue == "l2":
        view["level"] = "L2"
    if issue == "legacy":
        prof = prof.model_copy(update={"cuda_trial": None})
    if issue == "missing":
        del params["cuda_control"]
    if issue == "false":
        params["online_change"] = False
    if issue == "margin":
        params["headroom_mib"] = 1024
    if issue == "partial":
        params["max_probes"] = 1
    if issue == "history":
        params["allow_unmeasured_probe"] = False
    if issue == "fixed":
        params["mode"] = "reproduce"
    if issue == "offline":
        params["max_probes"] = 0
    with pytest.raises(Problem):
        gpu_online.grant(Policy.model_validate(params), prof, view)


@pytest.mark.parametrize(
    "issue",
    [None, "origin", "no_proof", "unknown", "moved", "wrong", "missing", "old_probe", "fixed"],
)
def test_t18_selected_and_smaller_probes_must_belong_to_same_plan(issue):
    prof, pol, view = activation(False)
    small = {
        "candidate_id": fingerprint("small"),
        "pair": [2, 8],
        "prediction": {"upper_b": 1, "probe_id": "low"},
    }
    main = {
        "candidate_id": fingerprint("big"),
        "pair": [4, 4],
        "prediction": {"upper_b": 2, "probe_id": "high"},
    }
    grant = gpu_online.grant(pol, prof, view) | {
        "level": "L3",
        "cuda_trial": "bounded-v1",
        "candidates": [main, small],
    }
    parent = {
        "policy": pol.model_dump(),
        "grant": grant,
        "created_mono_ns": 30,
        "expires_at": 1500000,
    }
    budget = {"source": "measured"}

    def attempt(c):
        return {
            "run_id": c["prediction"]["probe_id"],
            "candidate_hash": c["candidate_id"],
            "purpose": "probe",
            "verdict": "passed",
            "selection": {"pair": c["pair"], "budget": budget.copy()},
            "support": {"hash": "verified"},
        }

    prior = [attempt(small), attempt(main)]
    if issue == "fixed":
        assert gpu_online.selection(parent, "train", small, [small]) == {
            "boundary_check": True,
            "fixed_reason": "no_smaller_probe",
        }
        return
    picked = (
        main
        | gpu_online.selection(parent, "train", main, [main, small])
        | {"budget": budget, "purpose": "train"}
    )
    if issue == "origin":
        prior[0]["selection"]["budget"]["source"] = "simulated"
    if issue == "no_proof":
        prior[1]["support"] = None
    if issue == "unknown":
        prior[0]["verdict"] = "unverified"
    if issue == "moved":
        prior[0]["selection"]["pair"] = [1, 16]
    if issue == "wrong":
        picked["control_probe"] = "high"
    if issue == "old_probe":
        del prior[1]
    if issue == "missing":
        prior[0]["support"] = None
    if issue is not None:
        with pytest.raises(Problem):
            gpu_online.check_link(parent, prior, picked)
        return
    gpu_online.check_link(parent, prior, picked)
    spec = gpu_online.contract(parent, picked)["online"]
    assert spec["pair"] == small["pair"] and spec["deadline_ns"] == 30 + pol.valid_for_s * 10**9
    assert spec["headroom_b"] == 8192 * MIB and pol.headroom_mib == 1536


def physical(save, control="trial_reserve"):
    row = training(save)
    row.update(pid=101, boot="boot", invocation="call", cgroup="/mock", started_ns=1)
    plan = row["plan"]
    plan["gpu"]["cuda_trial"] = gpu_meter.TRIAL
    plan["research"]["vram_limit_mib"] = 3072
    spec = plan["gpu"]["online"]
    spec.update(
        cuda_control=control,
        source="measured",
        headroom_b=(8192 if control == "trial_reserve" else 1536) * MIB,
        deadline_ns=50 * TICK,
        expires_at=100000,
    )
    row["actual"]["device"].update(source="measured", driver="pinned", total_bytes=8192 * MIB)
    row["plan_hash"] = fingerprint(plan)
    return row


def payload(row, steps):
    messages = []
    for i in range(1, len(steps) + 6):
        active = 3 <= i <= len(steps) + 3
        item: Record = trace_row(i, key=row["run_id"], amounts={"101": 350 * MIB} if active else {})
        item.update({k: row[k] for k in ("boot", "invocation", "cgroup")})
        item["gpu"].update(
            source="measured", driver="pinned", temperature_c=52, utilization_percent=10
        )
        item.update(
            memory_events={"oom": 0, "oom_kill": 0},
            meter={"ended_ns": i * TICK + 10, "member": active, "unresolved_b": 0},
        )
        if active:
            phase = steps[i - 4]["phase"] if i > 3 else "ready"
            item["meter"]["edge"] = [i - 3, phase, i * TICK - 100_000_001, i * TICK - 1]
        messages.append(item)
    row["ended_ns"] = messages[-2]["mono_ns"] + 100
    return messages


def publish(monkeypatch, tmp_path, row, items, delay=1):
    (tmp_path / "control").mkdir(exist_ok=True)
    monkeypatch.setattr(
        gpu_online, "time", SimpleNamespace(monotonic_ns=lambda: item["meter"]["ended_ns"] + delay)
    )
    monkeypatch.setattr(gpu_online, "now", lambda: 90000)
    publisher = gpu_online.Publisher(row)
    command = tmp_path / gpu_boundary.PATH
    for i, item in enumerate(items):
        publisher.offer(tmp_path, item)
        if command.exists():
            return i
    return None


@pytest.mark.parametrize(
    "issue",
    [
        None,
        "bad_clock",
        "stale",
        "late",
        "expiry",
        "wrong_driver",
        "wrong_uuid",
        "missing",
        "gap",
        "simulated",
        "other_pid",
        "ignored",
        "ram",
        "hot",
        "free",
        "scope",
        "duplicate",
        "order",
        "moved",
    ],
)
def test_t18_irregular_or_interrupted_measured_samples_disable_publication(
    tmp_path, monkeypatch, issue
):
    row = physical(True)
    target = row["plan"]["gpu"]["online"]
    items = payload(
        row, [{"phase": p} for p in ["load", "warmup", "update", "update", "update", "checkpoint"]]
    )
    if issue == "expiry":
        target.update(expires_at=90000)
    if issue == "bad_clock":
        target.update(deadline_ns=7 * TICK)
    row["plan_hash"] = fingerprint(row["plan"])
    sample = items[5]
    if issue == "wrong_driver":
        sample["gpu"]["driver"] = "other"
    if issue == "wrong_uuid":
        sample["gpu"]["uuid"] = "other"
    if issue == "missing":
        sample["gpu"]["run_vram_bytes"] = {}
    if issue == "gap":
        del items[3:7]
    if issue == "simulated":
        sample["gpu"]["source"] = "simulated"
    if issue == "other_pid":
        sample["gpu"]["run_vram_bytes"] = {"111": 200 * MIB}
    if issue == "ignored":
        sample["gpu"]["free_bytes"] = 8192 * MIB
    if issue == "ram":
        sample["memory_events"]["oom"] = 1
    if issue == "hot":
        sample["gpu"]["temperature_c"] = 80
    if issue == "free":
        sample["gpu"]["free_bytes"] = 1023 * MIB
    if issue == "scope":
        sample["cgroup"] = "/unmatched"
    if issue == "duplicate":
        items.insert(6, sample)
    if issue == "order":
        sample["meter"]["edge"][0] = 8
    if issue == "moved":
        sample["meter"]["edge"][1] = "save"
    index = publish(
        monkeypatch,
        tmp_path,
        row,
        items,
        {"late": 100 * TICK, "stale": 1_600_000_000}.get(issue, 1),
    )
    if issue is None:
        assert index == 7
        assert gpu_boundary.read(tmp_path) == gpu_boundary.request(row)
    else:
        assert index is None


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize(
    "issue",
    [
        None,
        "ordinary",
        "early",
        "late",
        "wrong_effect",
        "unsupported",
        "tampered",
        "unproved",
        "wrong_scope",
        "ignored",
    ],
)
def test_t18_reconcile_one_issued_command_with_sealed_edges(tmp_path, monkeypatch, save, issue):
    adjust = issue != "ordinary"
    row = physical(save, "trial_reserve" if adjust else "margin")
    stop = save and adjust
    row["exit_code"] = 75 if stop else 0
    out = tmp_path / "out"
    out.mkdir()
    report, steps = simulated_report(
        row, out, elapsed=100, stop=stop, shrink_after=1 if adjust and not save else None
    )
    if not stop:
        (out / "metrics.json").write_text("{}")
    frames = payload(row, steps)
    events = [i["meter"]["edge"] for i in frames if i["meter"].get("edge")]
    report.update(
        initial_hash=fingerprint("initial"),
        input_hashes=[fingerprint(i) for i in range(report["updates"])],
        edges=events,
        allocator_b=2048 << 20,
    )
    (out / "airm-report.json").write_text(encode(report))
    n = 4 if save else 1
    if adjust:
        step = steps[n + 1]
        step["received_ns"] = frames[n + 3]["meter"]["ended_ns"] + 10
        (out / "airm-steps.jsonl").write_text("".join(encode(item) + "\n" for item in steps))
    sent = publish(monkeypatch, tmp_path, row, frames)
    assert sent == (n + 3 if adjust else None)
    files = results.inventory(out, large=True)[0]
    checked = gpu_reports.check(row, out, files)
    data = io.BytesIO("".join(encode(item) + "\n" for item in frames).encode())
    obs = gpu_profile.summarize(
        data,
        row["run_id"],
        row["started_ns"],
        row["ended_ns"],
        row["plan"]["gpu_uuid"],
        identity={k: row[k] for k in ("boot", "invocation", "cgroup")},
        source="measured",
        initial_events={"oom": 0, "oom_kill": 0},
        meter=gpu_meter.Trace(row),
    )
    obs["source"] = "measured"
    win = obs["details"]["cuda_window"]
    control = checked["control"]
    if issue == "early":
        control["received_ns"] = frames[n + 3]["mono_ns"]
    if issue == "late":
        control["received_ns"] = events[n + 2][2] + 1
    if issue == "wrong_effect":
        control["ack"]["applied_update"] += 1
    if issue == "unsupported":
        win["control_trigger"]["samples"].pop()
    if issue == "tampered":
        control["request_hash"] = fingerprint("elsewhere")
    if issue == "unproved":
        win["control_trigger"] = None
    if issue == "wrong_scope":
        row["actual"]["device"]["source"] = "simulated"
    if issue == "ignored":
        checked["control"] = {"state": "idle", "ack": None, "request_hash": None}
    gpu_reports.attach(row, obs, checked)
    if issue in (None, "ordinary"):
        assert checked["status"] == ("checkpoint_exit" if stop else "verified")
        assert checked["control"]["state"] == ("applied" if adjust else "idle")
        if adjust and not save:
            assert [v["updates"] for v in checked["segment_work"]] == [1, 9]
            assert sum(i["tokens"] for i in checked["segment_work"]) == checked["tokens"]
    else:
        assert checked["status"] == "unverified" and checked["control"]["state"] == "unknown"
        assert not {"throughput", "segments", "segment_work"} & checked.keys()
    assert checked["cuda_control"] == ("trial_reserve" if adjust else "margin")
