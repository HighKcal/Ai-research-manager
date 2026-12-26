"""Quota testing is local, single-use, and independent from a normal recovery grant."""

import time

import pytest

from airm import gpu_meter, gpu_quota
from airm.common import Problem, boot_id, decode, encode, now
from airm.gpu_planner import Policy, Profile
from tests.test_gpu_plans import ROOT
from tests.test_gpu_recovery import RETRY

MIB = 1 << 20
PAIRS = [[1, 16], [16, 1]]


def limits():
    return {
        "memory_limit_mib": 6144,
        "vram_limit_mib": 3072,
        "min_vram_mib": 5120,
        "timeout_s": 40,
        "sharing": "available",
    }


def test_t14_optional_allocator_capacity_needs_a_separate_grant():
    original = decode((ROOT / "profile.example.json").read_bytes())
    assert "allocator_test" not in Profile.model_validate(original).model_dump()
    updates = {"allocator_test": gpu_quota.NAME, "pairs": PAIRS}
    with pytest.raises(Problem):
        Profile.model_validate(original | updates)
    profile = Profile.model_validate(original | updates | {"cuda_trial": gpu_meter.TRIAL})
    settings = RETRY | {
        "pairs": PAIRS,
        "headroom_mib": 1536,
        "valid_for_s": 300,
        "probe_total_s": 200,
        "probe_timeout_s": 40,
    }
    view = {"level": "L2", "limits": limits(), "budget": {"source": "measured"}, "pairs": PAIRS}
    assert gpu_quota.grant(profile, Policy.model_validate(settings), view) == {
        "allocator_test": gpu_quota.NAME
    }
    for patch in (
        {"max_probes": 1},
        {"goal": "memory"},
        {"valid_for_s": 301},
        {"reuse": "none", "max_extra_runs": 0},
        {"advice": "agent"},
    ):
        with pytest.raises(Problem):
            gpu_quota.grant(profile, Policy.model_validate(settings | patch), view)
    for patch in (
        {"budget": {"source": "simulated"}},
        {"pairs": [PAIRS[1]]},
        {"limits": limits() | {"timeout_s": 41}},
    ):
        with pytest.raises(Problem):
            gpu_quota.grant(profile, Policy.model_validate(settings), view | patch)


def test_t14_local_operator_scope_before_pc_acceptance(lab):
    admin = {"role": "admin", "device_id": "pc"}
    store = lab.store
    with pytest.raises(Problem):
        gpu_quota.check(store, admin, "project", "code", "profile")
    path = store.root / "secrets" / "gpu-allocation-trial.json"
    grant = {
        "enabled": True,
        "test": gpu_quota.NAME,
        "boot": boot_id(),
        "project_id": "project",
        "revision_id": "code",
        "profile_id": "profile",
        "expires_at": now() + 240000,
        "until_ns": time.monotonic_ns() + 240 * 10**9,
    }
    path.write_text(encode(grant))
    path.chmod(0o600)
    gpu_quota.check(store, admin, "project", "code", "profile")
    for a in [admin | {"role": "mobile"}, admin | {"device_id": "other"}]:
        with pytest.raises(Problem):
            gpu_quota.check(store, a, "project", "code", "profile", plan={"created_by": "pc"})
    for patch in (
        {"project_id": "x"},
        {"revision_id": "x"},
        {"profile_id": "x"},
        {"boot": "x"},
        {"expires_at": now() - 1},
        {"expires_at": now() + 600000},
        {"until_ns": time.monotonic_ns() - 1},
        {"enabled": False},
        {},
    ):
        path.write_text(encode(grant | patch))
        if not patch:
            path.chmod(0o644)
        with pytest.raises(Problem):
            gpu_quota.check(store, admin, "project", "code", "profile")


def tag(purpose="train", ordinal=3):
    return {
        "level": "L2",
        "cuda_trial": gpu_meter.TRIAL,
        "allocator_test": gpu_quota.NAME,
        "purpose": purpose,
        "ordinal": ordinal,
    }


@pytest.mark.parametrize(
    "purpose,ordinal,pair",
    [
        ("train", 1, PAIRS[1]),
        ("probe", 2, PAIRS[0]),
        ("retry", 4, PAIRS[1]),
        ("probe", 3, PAIRS[0]),
        ("resume", 4, PAIRS[0]),
    ],
)
def test_t14_no_fault_outside_the_selected_main(purpose, ordinal, pair):
    with pytest.raises(Problem):
        gpu_quota.contract(tag(purpose, ordinal), pair)


def test_t15_only_named_request_and_oom_counter_qualify():
    fault = {
        "code": "cuda_out_of_memory",
        "requested_b": 256 * MIB,
        "free_b": 6300 * MIB,
        "reserved_b": 34 * MIB,
        "reserved_peak_b": 34 * MIB,
        "last_update": 1,
        "phase": "input",
    }
    buf = {
        "ooms_before": 0,
        "ooms_after": 1,
        "request_b": 256 * MIB,
        "limit_b": 128 * MIB,
        "update": 2,
    }
    info = {"input_buffer": buf, "reserved_peak_b": 34 * MIB}
    assert gpu_quota.check_buffer(tag(), PAIRS[1], info, fault) == {"input_buffer": buf}
    with pytest.raises(Problem):
        gpu_quota.check_buffer(tag(), PAIRS[1], info | {"reserved_peak_b": 256 * MIB}, fault)
    for patch in (
        {"ooms_before": 1},
        {"ooms_after": 0},
        {"request_b": 1},
        {"limit_b": 256 * MIB},
        {"update": 1},
    ):
        with pytest.raises(Problem):
            gpu_quota.check_buffer(tag(), PAIRS[1], {"input_buffer": buf | patch}, fault)
    for patch in (
        {"code": "host_oom"},
        {"phase": "optimizer"},
        {"last_update": 0},
        {"free_b": 900 * MIB},
        {"reserved_b": 200 * MIB},
        {"reserved_peak_b": 256 * MIB},
        {"requested_b": None},
    ):
        with pytest.raises(Problem):
            gpu_quota.check_buffer(tag(), PAIRS[1], info, fault | patch)
    for purpose, n, pair in (
        ("probe", 1, PAIRS[0]),
        ("probe", 2, PAIRS[1]),
        ("retry", 4, PAIRS[0]),
    ):
        supported = tag(purpose, n)
        expected = {
            "input_buffer": buf
            | {
                "ooms_after": 0,
                "request_b": pair[0] * 16 * MIB,
                "limit_b": (2048 if purpose == "probe" else 128) * MIB,
            }
        }
        peak = pair[0] * 16 * MIB
        valid = expected | {"allocated_peak_b": peak, "reserved_peak_b": peak}
        assert gpu_quota.check_buffer(supported, pair, valid, None) == expected
        with pytest.raises(Problem):
            gpu_quota.check_buffer(supported, pair, valid | {"allocated_peak_b": peak - 1}, None)
        with pytest.raises(Problem):
            gpu_quota.check_buffer(supported, pair, valid, fault)


def test_t15_scoped_failure_needs_every_stage_and_the_counter(tmp_path):
    from airm import gpu_reports, results
    from airm.common import fingerprint
    from tests.test_gpu_failures import failed
    from tests.test_gpu_reports import example_row, simulated_report

    row = example_row()
    plan = row["plan"]
    plan.update(gpu=tag(), parameters={"mb": 16, "ga": 1, "phase": "train"}, research=limits())
    row.update(plan_hash=fingerprint(plan), exit_code=1, signal=None)
    row["actual"]["device"]["total_bytes"] = 8 * 1024 * MIB
    out = tmp_path / "out"
    out.mkdir()
    simulated_report(row, out, peak=34 * MIB)
    r = failed(out, {}, stage="input")
    r["failure"].update(requested_b=256 * MIB, free_b=6400 * MIB)
    r.update(
        allocator_b=128 * MIB,
        initial_hash="a" * 64,
        input_hashes=["b" * 64, "c" * 64],
        edges=[
            [0, "ready", 5, 9],
            [1, "load", 20, 1000000020],
            [2, "warmup", 1000000030, 2000000030],
            [3, "failure", 2000000040, 2000250040],
        ],
        input_buffer={
            "ooms_before": 0,
            "ooms_after": 1,
            "request_b": 256 * MIB,
            "limit_b": 128 * MIB,
            "update": 2,
        },
    )

    def check(report):
        (out / "airm-report.json").write_text(encode(report))
        files, _ = results.inventory(out, large=True)
        return gpu_reports.check(row, out, files)

    assert check(r)["status"] == "failed"
    for patch in [
        {"input_hashes": r["input_hashes"][:1]},
        {"edges": r["edges"][:-1]},
        {"allocator_b": 2048 * MIB},
        {"input_buffer": r["input_buffer"] | {"ooms_after": 0}},
        {
            "failure": r["failure"]
            | {"code": "runtime", "exception": "RuntimeError", "requested_b": None}
        },
    ]:
        with pytest.raises(Problem):
            check(r | patch)


def test_t15_only_the_intended_main_can_authorize_a_smaller_attempt():
    from airm.gpu_recovery import eligible

    parent = {
        "policy": RETRY,
        "grant": {"allocator_test": gpu_quota.NAME, "candidates": [{"pair": p} for p in PAIRS]},
    }
    attempt = {"state": "failed", "purpose": "train", "selection": {"pair": PAIRS[1]}}
    evidence = {"class": "cuda_oom_confirmed", "allocator_test": True, "reducible": True}
    assert eligible(parent, attempt, {"failure": evidence})
    for case in ({"purpose": "probe"}, {"purpose": "retry"}, {"selection": {"pair": PAIRS[0]}}):
        assert not eligible(parent, attempt | case, {"failure": evidence})
    for case in (
        {"class": "host_oom"},
        {"class": "policy_stop"},
        {"allocator_test": False},
        {"reducible": False},
    ):
        assert not eligible(parent, attempt, {"failure": evidence | case})


def test_t15_single_pc_grant_expires_even_after_accept(lab, monkeypatch):
    """Test doubles only. The PC cannot create another plan with this local file."""
    from airm import devices, gpu_plans
    from tests.test_gpu_planner import preview
    from tests.test_gpu_plans import decision, enable, example
    from tests.test_training import IDLE

    p, c, profile = example(
        lab,
        monkeypatch,
        props={"allocator_test": gpu_quota.NAME, "cuda_trial": gpu_meter.TRIAL, "pairs": PAIRS},
    )
    c.update(
        seed="123",
        parameters={"mb": 1, "ga": 16, "phase": "train"},
        research={k: v for k, v in limits().items() if k != "sharing"},
    )
    monkeypatch.setattr(devices, "probe", lambda *a, **kw: IDLE.copy())
    enable(lab)
    policy = RETRY | {
        "pairs": PAIRS,
        "headroom_mib": 1536,
        "probe_timeout_s": 40,
        "valid_for_s": 300,
        "probe_total_s": 200,
    }
    payload = {
        "scope_hash": p["scope_hash"],
        "profile_id": profile,
        "condition": c,
        "policy": policy,
        "preview_hash": preview(lab, p, c, profile, policy)["preview_hash"],
    }
    url = f"/projects/{p['project_id']}/gpu-plans"

    def submit(client, code):
        return client.post(url, p["version"], code=code, **payload)

    submit(lab.pc, 403)
    grant = {
        "enabled": True,
        "test": gpu_quota.NAME,
        "boot": boot_id(),
        "project_id": p["project_id"],
        "revision_id": c["revision_id"],
        "profile_id": profile,
        "expires_at": now() + 240000,
        "until_ns": time.monotonic_ns() + 240 * 10**9,
    }
    path = lab.store.root / "secrets" / "gpu-allocation-trial.json"
    path.write_text(encode(grant))
    path.chmod(0o600)
    submit(lab.phone, 403)
    first = submit(lab.pc, 201)
    submit(lab.pc, 403)
    decision(lab.phone, first, code=403)
    path.write_text(encode(grant | {"enabled": False}))
    decision(lab.pc, first, code=403)
    path.write_text(encode(grant))
    decision(lab.pc, first, code=202)
    with lab.store.tx() as db:
        plan = gpu_plans.get(db, first["gpu_plan_id"])
        gpu_quota.check_runtime(lab.store, db, plan)
        assert [gpu_quota.remaining_s(i) for i in range(4)] == [190, 150, 110, 40]
        path.write_text(encode(grant | {"until_ns": time.monotonic_ns() + 189 * 10**9}))
        with pytest.raises(Problem):
            gpu_quota.check_runtime(lab.store, db, plan)
        path.write_text(encode(grant | {"expires_at": now() - 1}))
        with pytest.raises(Problem):
            gpu_quota.check_runtime(lab.store, db, plan)
        assert not db.execute("select 1 from runs").fetchall()
