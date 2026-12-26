"""Bounded re-dispatch in the original scheduler. No device or system service access."""

import time

import pytest

from airm import gpu_plans, jobs, scheduler
from airm.common import Problem
from tests.test_gpu_failures import failed
from tests.test_gpu_planner import MIB, preview
from tests.test_gpu_plans import AUTO, draft, enable, example
from tests.test_gpu_queue import Rig

RETRY = AUTO | {
    "pairs": [[2, 8], [4, 4]],
    "max_probes": 2,
    "max_extra_runs": 1,
    "reuse": "from_start",
}


def advance_clock(patch, seconds, *, wall=True, mono=True):
    for clock, enabled in (("time_ns", wall), ("monotonic_ns", mono)):
        if enabled:
            original = getattr(time, clock)
            patch.setattr(time, clock, lambda fn=original: fn() + seconds * 10**9)


def stop_on_cooling(p):
    return p["state"] == "waiting" and p["reason"] == "gpu_cooling"


def exercised(lab, patch, *, policy=RETRY, again=False, stage="backward", jump=False):
    rig = Rig(lab, patch, policy)

    def inject(row, out, end, samples):
        tag = row["plan"]["gpu"]
        if tag["purpose"] == "train" or (again and tag["purpose"] == "retry"):
            failed(out, end, stage=stage)
            if jump:
                for sample in samples[1:]:
                    sample["gpu"].update(free_bytes=400 * MIB, external_vram_bytes=5700 * MIB)

    rig.damage = inject
    return rig


@pytest.mark.parametrize("again", [True, False])
def test_t14_one_smaller_restart_after_cooling_and_three_new_samples(lab, monkeypatch, again):
    rig = exercised(lab, monkeypatch, again=again)
    p = rig.run(until=stop_on_cooling)
    assert [a["purpose"] for a in p["attempts"]] == ["probe", "probe", "train"]
    bad = p["attempts"][-1]
    assert not rig.services and bad["cleaned_at"] and bad["state"] == "failed"
    assert bad["verdict"] == "failed" and bad["collection"] == "missing"
    assert bad["measurement"]["failure"]["class"] == "cuda_oom_confirmed"
    assert p["cost"]["extra_left"] == 1
    with lab.store.tx() as db:
        assert not jobs.slot(db)["run_id"]
        gpu_plans.check_records(db)
    before = rig.probes
    advance_clock(monkeypatch, 28)
    rig.s = scheduler.Scheduler(lab.store)
    for _ in range(4):
        rig.s.tick()
        assert rig.view()["issued"] == 3 and rig.probes == before
    advance_clock(monkeypatch, 4)
    for i in range(2):
        rig.s.tick()
        assert rig.view()["issued"] == 3 and rig.probes == before + i + 1
    # Worker restart discards a partially collected observation window.
    rig.s = scheduler.Scheduler(lab.store)
    for i in range(2):
        rig.s.tick()
        assert rig.view()["issued"] == 3 and rig.probes == before + i + 3
    p = rig.run(until=lambda p: p["issued"] == 4)
    assert p["attempts"][-1]["retry_of"] == bad["run_id"]
    rid = p["attempts"][-1]["run_id"]
    rig.s = scheduler.Scheduler(lab.store)
    p = rig.run()
    assert p["state"] == ("review" if again else "completed")
    assert p["cost"]["extra_left"] == 0 and p["cost"]["probes_left"] == 0
    assert len(set(rig.starts)) == len(rig.starts) == 4 and rig.starts[-1] == rid
    assert [a["selection"]["pair"] for a in p["attempts"]] == [[2, 8], [4, 4], [4, 4], [2, 8]]
    assert [a["purpose"] for a in p["attempts"]] == ["probe", "probe", "train", "retry"]
    assert len({a["batch_id"] for a in p["attempts"]}) == 4
    old, new = [lab.pc.get("/runs/" + key) for key in (bad["run_id"], rid)]
    assert old["state"] == "failed" and old["reason"] == "exit_1"
    assert new["retry_of"] == old["run_id"]
    for k in (
        "seed",
        "revision_id",
        "evaluation",
        "environment",
        "research",
        "gpu_uuid",
        "min_vram_mib",
    ):
        assert new["plan"][k] == old["plan"][k]
    assert new["plan"]["parameters"] == {"phase": "train", "mb": 2, "ga": 8}
    assert p["cost"]["observed_ms"]["failed_main"] > 0
    with lab.store.tx() as db:
        gpu_plans.check_records(db)
    advance_clock(monkeypatch, 40)
    for _ in range(6):
        rig.s.tick()
    assert rig.view()["issued"] == 4 and len(rig.starts) == 4


@pytest.mark.parametrize("stage", ["optimizer", "validation", "save", "load"])
def test_t15_even_explicit_permission_does_not_repair_non_batch_failures(lab, monkeypatch, stage):
    rig = exercised(lab, monkeypatch, stage=stage)
    p = rig.run()
    assert p["state"] == "review" and p["issued"] == 3 and p["cost"]["extra_left"] == 1


@pytest.mark.parametrize("which", ["wall", "mono"])
def test_t14_a_single_advanced_clock_does_not_shorten_cooldown(lab, monkeypatch, which):
    rig = exercised(lab, monkeypatch)
    rig.run(until=stop_on_cooling)
    before = rig.probes
    advance_clock(monkeypatch, 35, wall=which == "wall", mono=which == "mono")
    for _ in range(5):
        rig.s.tick()
    assert len(rig.starts) == 3 and rig.probes == before


def test_t16_external_spike_requires_recovery_without_repeating_failure(lab, monkeypatch):
    rig = exercised(lab, monkeypatch, jump=True)
    rig.run(until=stop_on_cooling)
    advance_clock(monkeypatch, 31)
    rig.device["free_bytes"] = 5000 * MIB
    p = rig.run(until=lambda p: p["reason"] == "gpu_external_wait")
    assert p["state"] == "waiting" and len(rig.starts) == 3
    rig.device["free_bytes"] = 7000 * MIB
    advance_clock(monkeypatch, 2)
    p = rig.run()
    assert p["state"] == "completed" and len(rig.starts) == 4
    assert p["attempts"][-1]["selection"]["pair"] == [2, 8]


@pytest.mark.parametrize(
    "change",
    [
        {"reuse": "none"},
        {"max_extra_runs": 0},
        {"reuse": "checkpoint"},
        {"max_extra_runs": 2},
        {"pairs": [[4, 4]]},
        {"online_change": True},
    ],
)
def test_t14_grant_rejects_incomplete_or_unsupported_allowances(lab, monkeypatch, change):
    p, c, pid = example(lab, monkeypatch)
    enable(lab)
    if change in ({"reuse": "none"}, {"max_extra_runs": 0}):
        assert preview(lab, p, c, pid, RETRY | change, code=422)["code"] == "gpu_reuse"
        good = preview(lab, p, c, pid, RETRY)
        rejection = lab.phone.post(
            f"/projects/{p['project_id']}/gpu-plans",
            p["version"],
            code=422,
            scope_hash=p["scope_hash"],
            profile_id=pid,
            preview_hash=good["preview_hash"],
            condition=c,
            policy=RETRY | change,
        )
        assert rejection["code"] == "gpu_reuse"
    else:
        assert draft(lab, p, c, pid, RETRY | change, code=422)["code"] in ("gpu_reuse", "gpu_mode")
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()


def test_t14_profile_must_support_from_start(lab, monkeypatch):
    p, c, pid = example(lab, monkeypatch, props={"restart": "none"})
    enable(lab)
    draft(lab, p, c, pid, RETRY, code=422)


def test_t14_no_permission_no_restart(lab, monkeypatch):
    rig = exercised(lab, monkeypatch, policy=AUTO)
    p = rig.run()
    assert p["state"] == "review" and p["cost"]["extra_left"] == 0
    assert [a["purpose"] for a in p["attempts"]] == ["probe"] * 3 + ["train"]


def test_t21_changed_evidence_breaks_recovery(lab, monkeypatch):
    rig = exercised(lab, monkeypatch)
    p = rig.run(until=stop_on_cooling)
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_observations SET details_json=json_set(details_json,'$.failure.phase','load') WHERE run_id=?",
            (p["attempts"][-1]["run_id"],),
        )
        with pytest.raises(Problem):
            gpu_plans.check_records(db)
    advance_clock(monkeypatch, 31)
    assert rig.run()["state"] == "review" and len(rig.starts) == 3


@pytest.mark.parametrize(
    "target",
    [
        "stderr",
        "end.json",
        "start.json",
        "resources.jsonl",
        "out/airm-steps.jsonl",
        "out/airm-report.json",
        "probe/out/model.json",
        "probe/out/airm-report.json",
        "probe/resources.jsonl",
    ],
)
def test_t14_t15_lost_predecessor_or_probe_files_prevent_reissue(lab, monkeypatch, target):
    rig = exercised(lab, monkeypatch)
    p = rig.run(until=stop_on_cooling)
    i = 0 if target.startswith("probe/") else -1
    folder = lab.store.root / "runs" / p["attempts"][i]["run_id"]
    path = folder / target.removeprefix("probe/")
    if target == "end.json":
        from airm.common import decode, encode

        data = decode(path.read_bytes())
        path.write_text(encode(data | {"exit_code": 0}))
    else:
        if path.parent.name == "out":
            path.parent.chmod(0o700)
        path.unlink()
    advance_clock(monkeypatch, 31)
    p = rig.run()
    assert p["state"] == "review" and p["reason"] == "gpu_recovery_proof"
    assert len(rig.starts) == p["issued"] == 3


def test_t14_recheck_previous_evidence_after_new_id_before_consumption(lab, monkeypatch):
    rig = exercised(lab, monkeypatch)
    rig.run(until=stop_on_cooling)
    advance_clock(monkeypatch, 31)
    rig.block_at = "reserved"
    p = rig.run(until=lambda p: p["issued"] == 4)
    assert not p["attempts"][-1]["consumed_at"]
    out = lab.store.root / "runs" / rig.starts[-1] / "out"
    out.chmod(0o700)
    (out / "airm-report.json").unlink()
    rig.supervise(rig.current())
    p = rig.run()
    assert p["state"] == "review" and p["cost"]["extra_left"] == 0
    assert not p["attempts"][-1]["consumed_at"] and len(rig.starts) == 3


@pytest.mark.parametrize("cause", ["revoked", "expired", "disabled", "stop", "changed"])
def test_t14_withdrawal_while_cooling(lab, monkeypatch, cause):
    rig = exercised(lab, monkeypatch)
    p = rig.run(until=stop_on_cooling)
    if cause == "expired":
        advance_clock(monkeypatch, 30000, wall=False)
    elif cause == "disabled":
        lab.pc.post("/gpu-control", lab.pc.get("/gpu-control")["version"], enabled=False)
    elif cause == "stop":
        lab.pc.post("/gpu-plans/" + rig.key + "/stop", p["version"], consent_hash=p["consent_hash"])
    elif cause == "changed":
        (lab.path / "masked" / "adapter.py").write_text("# changed\n")
    else:
        info = lab.pc.view(rig.p["project_id"])["project"]["gpu_profiles"][0]
        lab.pc.post("/gpu-profiles/" + rig.profile + "/retire", info["version"])
    advance_clock(monkeypatch, 35)
    p = rig.run()
    assert p["state"] in {"review", "stopped"} and len(rig.starts) == p["issued"] == 3


def test_t16_probe_oom_never_reuses_a_larger_candidate_or_spends_main_retry(lab, monkeypatch):
    rig = Rig(
        lab,
        monkeypatch,
        AUTO
        | {
            "pairs": [[1, 16], [2, 8], [4, 4], [8, 2]],
            "max_probes": 4,
            "reuse": "from_start",
            "max_extra_runs": 1,
        },
    )

    def inject(row, out, end, samples):
        if row["plan"]["parameters"] == {"mb": 4, "ga": 4, "phase": "probe"}:
            failed(out, end)

    rig.damage = inject
    p = rig.run(until=stop_on_cooling)
    assert p["cost"]["extra_left"] == 1 and p["cost"]["probes_left"] == 1
    advance_clock(monkeypatch, 31)
    p = rig.run()
    assert p["state"] == "completed" and p["cost"]["extra_left"] == 1
    assert [a["selection"]["pair"][0] for a in p["attempts"]] == [1, 2, 4, 2]
    assert [a["verdict"] for a in p["attempts"]] == ["passed", "passed", "failed", "completed"]
    assert p["attempts"][-1]["retry_of"] is None
    with lab.store.tx() as db:
        gpu_plans.check_records(db)


def test_t16_smallest_pair_oom_never_expands(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, AUTO | {"reuse": "from_start", "max_extra_runs": 1})
    rig.damage = lambda row, out, end, samples: failed(out, end)
    p = rig.run()
    assert p["state"] == "review" and len(rig.starts) == p["issued"] == 1
    assert p["attempts"][0]["selection"]["pair"] == [1, 16]
    assert not p["attempts"][0]["measurement"]["failure"]["reducible"]


@pytest.mark.parametrize(
    "damage",
    [
        "model",
        "metrics",
        "probe_metric",
        "speed",
        "while_sampling",
        "stamp",
        "after_issue",
        "late_issue",
        "wrong_total",
        "missing_proof",
        "null_proof",
    ],
)
def test_t14_t21_recovery_cannot_outlive_its_evidence(lab, monkeypatch, damage):
    rig = exercised(lab, monkeypatch)
    p = rig.run(until=stop_on_cooling)
    parent = p["attempts"][-1]
    failed_id = parent["run_id"]
    probe = p["attempts"][0]["run_id"]
    if damage in ("stamp", "speed"):
        with lab.store.tx(True) as db:
            if damage == "stamp":
                db.execute(
                    "UPDATE gpu_plan_history SET detail_json=json_set(detail_json,'$.recovery.after_ns',?) WHERE state='pending' AND reason='gpu_cooling'",
                    (parent["issued_mono_ns"],),
                )
            else:
                db.execute(
                    "UPDATE gpu_observations SET details_json=json_set(details_json,'$.report.throughput',999999) WHERE run_id=?",
                    (probe,),
                )
            with pytest.raises(Problem):
                gpu_plans.check_records(db)
    advance_clock(monkeypatch, 31)
    if damage in {"model", "metrics", "probe_metric", "while_sampling"}:
        out = lab.store.root / "runs" / (probe if damage == "probe_metric" else failed_id) / "out"
        out.chmod(0o700)
        if damage == "while_sampling":
            rig.s.tick()
            (out / "airm-report.json").unlink()
        else:
            (out / ("model.json" if damage == "model" else "metrics.json")).write_text("{}")
    if damage == "late_issue":
        assert rig.run()["state"] == "completed"
        with lab.store.tx(True) as db:
            db.execute(
                "UPDATE gpu_attempts SET issued_mono_ns=issued_mono_ns+3600000000000 WHERE ordinal=4"
            )
            with pytest.raises(Problem):
                gpu_plans.check_records(db)
        return
    if damage in {"null_proof", "missing_proof", "after_issue", "wrong_total"}:
        rig.block_at = "reserved"
        p = rig.run(until=lambda p: p["issued"] == 4)
        current = rig.current()
        assert not current["consumed_at"]
        if damage in ("after_issue", "wrong_total"):

            def alter(stage, r, actual):
                if stage == "before":
                    if damage == "wrong_total":
                        actual["device"]["total_bytes"] = 16384 * MIB
                    else:
                        out = lab.store.root / "runs" / failed_id / "out"
                        out.chmod(0o700)
                        (out / "metrics.json").write_text("{}")

            rig.hook = alter
        else:
            with lab.store.tx(True) as db:
                if damage == "null_proof":
                    db.execute(
                        "UPDATE gpu_plan_history SET detail_json=json_set(detail_json,'$.recovery',NULL) WHERE state='pending' AND reason='gpu_cooling'"
                    )
                else:
                    db.execute(
                        "UPDATE gpu_plan_history SET detail_json=json_remove(detail_json,'$.recovery') WHERE state='pending' AND reason='gpu_cooling'"
                    )
        rig.supervise(current)
        p = rig.run()
        assert not p["attempts"][-1]["consumed_at"]
        assert len(rig.starts) == 3 and p["state"] == "review"
        return
    p = rig.run()
    assert p["state"] == "review" and len(rig.starts) == p["issued"] == 3


@pytest.mark.parametrize(
    "damage",
    [
        "early_speed",
        "early_model",
        "early_jump",
        "late_malformed",
        "expired_at_issue",
        "archive_issued_at",
    ],
)
def test_t21_seal_in_terminal_transaction_and_check_actual_issue_time(lab, monkeypatch, damage):
    from airm import gpu_recovery

    rig = exercised(lab, monkeypatch, jump=True)
    if damage.startswith("early"):
        index = 3 if damage == "early_jump" else 1
        p = rig.run(
            until=lambda p: p["issued"] == index and p["attempts"][-1]["released_at"] is not None
        )
        a = p["attempts"][-1]
        assert a["processed_at"] is None
        with lab.store.tx(True) as db:
            target = {
                "early_speed": "$.report.throughput",
                "early_model": "$.report.model_hash",
                "early_jump": "$.pressure.external_jump_b",
            }[damage]
            db.execute(
                "UPDATE gpu_observations SET details_json=json_set(details_json,?,0) WHERE run_id=?",
                (target, a["run_id"]),
            )
        for _ in range(5):
            rig.s.tick()
        p = rig.view()
        assert p["state"] == "review" and p["issued"] == index
        assert p["reason"] == "gpu_recovery_proof"
        with lab.store.tx() as db, pytest.raises(Problem):
            gpu_plans.check_records(db)
        return
    p = rig.run(until=stop_on_cooling)
    advance_clock(monkeypatch, 32)
    if damage == "late_malformed":
        with lab.store.tx(True) as db:
            db.execute(
                "UPDATE gpu_observations SET details_json=json_set(details_json,'$.report','broken') WHERE run_id=?",
                (p["attempts"][0]["run_id"],),
            )
        for _ in range(5):
            rig.s.tick()
        assert rig.view()["state"] == "review" and len(rig.starts) == 3
    elif damage == "expired_at_issue":
        verify = gpu_recovery.verify_stamp

        expires = p["expires_at"] + 1

        def expire(*args):
            from airm import gpu_queue

            verify(*args)
            monkeypatch.setattr(gpu_queue, "now", lambda: expires)
            monkeypatch.setattr(gpu_plans, "now", lambda: expires)

        monkeypatch.setattr(gpu_recovery, "verify_stamp", expire)
        p = rig.run()
        assert p["state"] == "stopped" and p["issued"] == 3 and p["reason"] == "gpu_expired"
    else:
        assert rig.run()["state"] == "completed"
        with lab.store.tx(True) as db:
            db.execute(
                "UPDATE gpu_attempts SET issued_at=? WHERE ordinal=4", (p["expires_at"] + 1,)
            )
            with pytest.raises(Problem):
                gpu_plans.check_records(db)


@pytest.mark.parametrize(
    "field",
    ["report.reserved_b", "duration_ms", "report.throughput", "report", "pressure", "failure"],
)
def test_t21_a_bad_measurement_does_not_hide_other_attempts_or_grant(lab, monkeypatch, field):
    rig = exercised(lab, monkeypatch)
    p = rig.run(until=stop_on_cooling)
    rid = p["attempts"][0]["run_id"]
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_observations SET details_json=json_set(details_json,?,'broken') WHERE run_id=?",
            ("$." + field, rid),
        )
    current = rig.view()
    assert current["cost"]["extra_left"] == 1
    assert current["attempts"][1]["measurement"]["throughput"] > 0
    result = current["attempts"][0]["measurement"]
    assert result["quality"] == "invalid" and result["throughput"] is None
    assert result["duration_ms"] is None and result["peak_b"] is None
    assert result["failure"] is None and result["pressure"] is None
    assert current["cost"]["unmeasured_runs"] == 1
    summary = lab.pc.get("/runs/" + rid)["gpu_summary"]
    assert summary["quality"] == "invalid" and summary["details"]["reason"] == "gpu_integrity"
    lab.pc.post(
        "/gpu-plans/" + rig.key + "/stop", current["version"], consent_hash=current["consent_hash"]
    )
    assert rig.view()["state"] == "stopped"


@pytest.mark.parametrize("state", ["finalizing", "unknown"])
def test_t21_the_observation_is_due_at_terminal_commit(lab, monkeypatch, state):
    from airm.common import decode

    rig = Rig(lab, monkeypatch)
    rig.run(until=lambda p: bool(rig.starts))
    row = rig.current()
    rid = row["run_id"]
    end = decode((lab.store.root / "runs" / rid / "end.json").read_text())
    with lab.store.tx(True) as db:
        row = jobs.update(
            db,
            row,
            "finalizing",
            **{k: end[k] for k in ("ended_at", "ended_ns", "exit_code", "signal")},
        )
        if state == "unknown":
            jobs.update(db, row, "unknown", reason="unit_missing")
    assert rig.view()["attempts"][0]["measurement"]["quality"] is None
    assert lab.pc.get("/runs/" + rid)["gpu_summary"] is None
    rig.s.tick()
    assert rig.view()["attempts"][0]["measurement"]["quality"] == "complete"
    with lab.store.tx(True) as db:
        db.execute("UPDATE gpu_attempts SET result_hash=NULL WHERE run_id=?", (rid,))
    assert lab.pc.get("/runs/" + rid)["gpu_summary"]["quality"] == "invalid"
