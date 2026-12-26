"""An explicit cooperative pause may create exactly one read-only continuation."""

import pytest

from airm import archive, gpu_comparison, gpu_plans, gpu_profiles, gpu_resume, jobs, scheduler
from airm.common import Problem, Record, uid
from tests.test_gpu_plans import AUTO, draft, enable, example
from tests.test_gpu_queue import Rig
from tests.test_gpu_recovery import advance_clock

L3 = {"level": "L3", "restart": "checkpoint"}
RESUME = AUTO | {
    "pairs": [[2, 8], [4, 4]],
    "max_probes": 2,
    "reuse": "checkpoint",
    "max_extra_runs": 1,
}


def prepared(lab, monkeypatch):
    return Rig(lab, monkeypatch, policy=RESUME, profile=L3)


def test_t17_separate_start_same_pair_and_read_only_state(lab, monkeypatch):
    rig = prepared(lab, monkeypatch)
    p = rig.run()
    assert p["state"] == "completed", (p["reason"], rig.starts)
    assert len(rig.starts) == len(set(rig.starts)) == 4
    assert [a["purpose"] for a in p["attempts"]] == ["probe", "probe", "train", "resume"]
    old, new = p["attempts"][-2:]
    assert (
        old["state"] == "failed" and old["exit_code"] == 75 and old["verdict"] == "checkpoint_exit"
    )
    assert new["state"] == "succeeded" and new["verdict"] == "completed"
    assert old["selection"]["pair"] == new["selection"]["pair"] == [4, 4]
    assert old["run_id"] == new["retry_of"] == new["resume_from_run_id"]
    assert new["manifest_hash"] == old["measurement"]["checkpoint"]["manifest_hash"]
    assert new["selection"]["restore"]["next_update"] == 5
    assert p["cost"]["extra_left"] == 0
    with lab.store.tx() as db:
        first = jobs.run_row(db, old["run_id"])
        resumed = jobs.run_row(db, new["run_id"])
        assert first["cleaned_at"] <= new["issued_at"] <= resumed["consumed_at"]
        assert first["batch_id"] != resumed["batch_id"]
        assert first["plan"]["gpu"]["checkpoint"]["pause_at"] == 4
        assert resumed["plan"]["gpu"]["checkpoint"]["restore"] == new["selection"]["restore"]
        assert first["metrics"] is None and resumed["collection"] == "valid"
    source = lab.store.root / "runs" / old["run_id"] / "out" / "checkpoint-000004"
    target = lab.store.root / "runs" / new["run_id"] / "resume"
    for item in ("manifest.json", "state.json"):
        assert not (source / item).samefile(target / item)
        assert (source / item).read_bytes() == (target / item).read_bytes()
        assert (target / item).stat().st_mode & 0o222 == 0
    assert target.stat().st_mode & 0o222 == 0


def boundary(p):
    return bool(p["attempts"] and p["attempts"][-1]["verdict"] == "checkpoint_exit")


@pytest.mark.parametrize(
    "issue", ["l2", "different_method", "extra", "bad_output", "without_approval", "reproduction"]
)
def test_t17_explicit_delegation_only(lab, monkeypatch, issue):
    profile: Record = dict(L3)
    policy = RESUME.copy()
    if issue == "l2":
        profile = {}
    elif issue == "different_method":
        policy.update(reuse="from_start")
    elif issue == "extra":
        policy.update(max_extra_runs=2)
    elif issue == "bad_output":
        profile.update(output_b=64)
    else:
        normal = AUTO if issue == "without_approval" else {"mode": "reproduce"}
        rig = Rig(lab, monkeypatch, policy=normal, profile=profile)
        p = rig.run()
        assert p["state"] == "completed" and p["attempts"][-1]["purpose"] == "train"
        assert p["attempts"][-1]["measurement"]["updates"] == 10
        assert p["cost"]["extra_left"] == 0
        assert all(a["purpose"] != "resume" for a in p["attempts"])
        return
    p, row, profile_id = example(lab, monkeypatch, props=profile)
    enable(lab)
    draft(lab, p, row, profile_id, policy, code=422)


@pytest.mark.parametrize(
    "issue",
    [
        "exit",
        "missing",
        "partial",
        "host",
        "cleanup",
        "state",
        "link",
        "name",
        "probe",
        "artifact",
        "report",
        "obs",
        "source",
        "version",
        "trace",
        "support",
        "still_running",
    ],
)
def test_t17_never_apply_an_unverified_generation(lab, monkeypatch, issue):
    rig = prepared(lab, monkeypatch)

    def corrupt(row, out, end, samples):
        if row["plan"]["gpu"]["purpose"] != "train":
            return
        manifest = out / "checkpoint-000004" / "manifest.json"
        if issue == "exit":
            end["exit_code"] = 1
        elif issue == "missing":
            manifest.unlink()
        elif issue == "partial":
            manifest.rename(manifest.with_suffix(".tmp"))
        elif issue == "host":
            samples[-1]["memory_events"]["oom"] = 1

    rig.damage = corrupt
    if issue in ("exit", "missing", "partial", "host"):
        p = rig.run()
    else:
        p = rig.run(until=boundary)
        assert p["state"] == "pending"
        old = p["attempts"][-1]
        rid = old["run_id"]
        root = lab.store.root / "runs" / rid
        folder = root / "out" / "checkpoint-000004"
        if issue in ("state", "link", "name", "probe", "report", "trace"):
            path = folder / "state.json"
            if issue == "trace":
                path = root / "resources.jsonl"
            if issue == "probe":
                path = root.parent / rig.starts[1] / "out" / "checkpoint-000003" / "state.json"
            if issue == "report":
                path = root / "out" / "airm-report.json"
            if issue == "name":
                folder.chmod(0o700)
                (folder / "partial.tmp").write_text("0")
            elif issue == "link":
                folder.chmod(0o700)
                path.rename(root / "replaced")
                path.symlink_to(root / "replaced")
            else:
                path.chmod(0o600)
                path.write_text("{}")
        elif issue == "version":
            (lab.path / "masked" / "adapter.py").write_text("# other revision\n")
        else:
            with lab.store.tx(True) as db:
                match issue:
                    case "cleanup":
                        db.execute("UPDATE runs SET cleaned_at=cleaned_at+1 WHERE run_id=?", (rid,))
                    case "artifact":
                        db.execute(
                            "UPDATE artifacts SET artifact_id=? WHERE run_id=? AND name LIKE '%manifest.json'",
                            (uid(), rid),
                        )
                    case "support":
                        db.execute(
                            "UPDATE gpu_plan_history SET detail_json=json_remove(detail_json,'$.support_hash') WHERE gpu_plan_id=? AND version=?",
                            (rig.key, p["version"]),
                        )
                    case "obs":
                        db.execute(
                            "UPDATE gpu_observations SET details_json=json_set(details_json,'$.report.first_update',2) WHERE run_id=?",
                            (rid,),
                        )
                    case "source":
                        db.execute("UPDATE runs SET actual_revision_id=NULL WHERE run_id=?", (rid,))
                    case "still_running":
                        db.execute(
                            "UPDATE runs SET unit_result_json=json_set(unit_result_json,'$.SubState','running') WHERE run_id=?",
                            (rid,),
                        )
                    case _:
                        raise AssertionError(issue)
        rig.s = scheduler.Scheduler(lab.store)
        p = rig.run()
    assert p["state"] == "review" and len(rig.starts) == p["issued"] == 3
    assert p["cost"]["extra_left"] == 1


@pytest.mark.parametrize(
    "cause",
    [
        "stop",
        "expired",
        "disabled",
        "retired",
        "copy",
        "identity",
        "new_id",
        "restore_column",
        "oom",
        "without_metrics",
    ],
)
def test_t17_consumption_still_requires_support_and_grant(lab, monkeypatch, cause):
    rig = prepared(lab, monkeypatch)
    p = rig.run(until=boundary)
    assert p["state"] == "pending" and not rig.services
    with lab.store.tx() as db:
        gpu_plans.check_records(db)
    rig.s = scheduler.Scheduler(lab.store)
    rig.block_at = "reserved"
    p = rig.run(until=lambda view: view["issued"] == 4)
    waiting = rig.current()
    assert waiting["plan"]["gpu"]["purpose"] == "resume"
    if cause == "stop":
        lab.pc.post("/gpu-plans/" + rig.key + "/stop", p["version"], consent_hash=p["consent_hash"])
    elif cause == "expired":
        advance_clock(monkeypatch, 30000, wall=False)
    elif cause == "disabled":
        lab.pc.post("/gpu-control", lab.pc.get("/gpu-control")["version"], enabled=False)
    elif cause == "retired":
        profile = lab.pc.view(rig.p["project_id"])["project"]["gpu_profiles"][0]
        lab.pc.post("/gpu-profiles/" + rig.profile + "/retire", profile["version"])
    elif cause in ("new_id", "restore_column"):
        with lab.store.tx(True) as db:
            if cause == "new_id":
                db.execute(
                    "UPDATE gpu_attempts SET resume_from_run_id=? WHERE run_id=?",
                    (rig.starts[0], waiting["run_id"]),
                )
            else:
                db.execute(
                    "UPDATE gpu_attempts SET manifest_hash=? WHERE run_id=?",
                    ("e" * 64, waiting["run_id"]),
                )
    elif cause in ("copy", "identity"):

        def corrupt(point, row, actual):
            if point == "before":
                path = lab.store.root / "runs" / row["run_id"] / "resume" / "state.json"
                path.chmod(0o600)
                if cause == "copy":
                    path.write_text("{}")
                path.chmod(0o400)

        rig.hook = corrupt
    else:

        def fail(row, out, end, samples):
            (out / "metrics.json").unlink()
            if cause == "oom":
                end["exit_code"] = 1

        rig.damage = fail
    rig.supervise(waiting)
    for _ in range(9):
        rig.s.tick()
    p = rig.view()
    assert p["issued"] == 4 and p["state"] in {"review", "stopped"}
    assert p["cost"]["extra_left"] == 0 and not rig.services
    assert len(rig.starts) == (4 if cause in ("oom", "without_metrics") else 3)
    assert p["attempts"][-1]["measurement"].get("combined") is None


@pytest.mark.parametrize(
    "damage",
    [
        "copy",
        "original",
        "artifact_id",
        "history",
        "reference",
        "next",
        "receipt",
        "resume_file_id",
    ],
)
def test_t17_t21_archived_restore_evidence(lab, monkeypatch, damage):
    rig = prepared(lab, monkeypatch)
    p = rig.run()
    assert p["state"] == "completed"
    root = lab.path / "finished"
    assert archive.offline(lab.store, root)["read_only"]
    with archive.readonly(root) as db:
        gpu_plans.check_records(db)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        assert not gpu_plans.setting(db)["enabled"]
    first, last = rig.starts[-2:]
    if damage in ("copy", "original"):
        file = (
            lab.store.root
            / "runs"
            / (last if damage == "copy" else first)
            / ("resume" if damage == "copy" else "out/checkpoint-000004")
            / "state.json"
        )
        file.chmod(0o600)
        file.write_text("{}")
    else:
        with lab.store.tx(True) as db:
            if damage in ("artifact_id", "resume_file_id"):
                db.execute(
                    "UPDATE artifacts SET artifact_id=? WHERE run_id=? AND name LIKE '%state.json'",
                    (uid(), first if damage == "artifact_id" else last),
                )
            elif damage == "history":
                db.execute(
                    "UPDATE gpu_plan_history SET detail_json=json_remove(detail_json,'$.support_hash') WHERE gpu_plan_id=? AND json_extract(detail_json,'$.run_id')=?",
                    (rig.key, first),
                )
            elif damage == "reference":
                db.execute(
                    "UPDATE gpu_attempts SET resume_from_run_id=? WHERE run_id=?",
                    (rig.starts[0], last),
                )
            elif damage == "next":
                db.execute(
                    "UPDATE gpu_attempts SET selection_json=json_set(selection_json,'$.restore.next_update',2) WHERE run_id=?",
                    (last,),
                )
            else:
                db.execute(
                    "UPDATE gpu_plans SET grant_json=json_set(grant_json,'$.checkpoint.pause_at',3) WHERE gpu_plan_id=?",
                    (rig.key,),
                )
    with pytest.raises(Problem):
        archive.offline(lab.store, lab.path / "bad")


def test_t17_only_combines_proven_contiguous_updates(lab, monkeypatch):
    rig = prepared(lab, monkeypatch)
    p = rig.run()
    old, new = p["attempts"][-2:]
    joined = new["measurement"]["combined"]
    assert joined["updates"] == 10 and joined["samples"] == 160
    assert joined["timed_ms"] == 225 and joined["throughput"] == joined["timed_units"] * 1000 / 225
    assert joined["tokens"] > joined["timed_units"] and joined["source"] == "simulated"
    assert p["cost"]["observed_ms"]["checkpoint"] == 1600
    assert p["cost"]["observed_ms"]["failed_main"] == 0
    assert p["cost"]["observed_ms"]["successful_main"] == 1600
    with lab.store.tx() as db:
        meta = gpu_comparison.context(db, jobs.run_row(db, new["run_id"]))
        assert meta is not None and meta["verified"]
        resources = meta["resources"]
        assert resources["duration_ms"] == 3200
        assert resources["throughput"] == joined["throughput"]
        assert resources["timed_units"] == joined["timed_units"]
        assert old["run_id"] in meta["evidence_ids"]
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_observations SET details_json=json_set(details_json,'$.report.updates',3) WHERE run_id=?",
            (old["run_id"],),
        )
    assert rig.view()["attempts"][-1]["measurement"]["combined"] is None


@pytest.mark.parametrize("shortage", ["ram_b", "disk_b", "vram"])
def test_t17_reserves_extra_restore_capacity_before_issue(lab, monkeypatch, shortage):
    rig = prepared(lab, monkeypatch)
    p = rig.run(until=boundary)
    previous = p["attempts"][-1]
    rig.s = scheduler.Scheduler(lab.store)
    original = gpu_profiles.host_budget
    if shortage == "vram":
        rig.device["free_bytes"] = (
            previous["selection"]["required_b"] + (768 << 20) + gpu_resume.VRAM_B - 1
        )
    else:
        add = (
            gpu_resume.RAM_B
            if shortage == "ram_b"
            else previous["measurement"]["checkpoint"]["bytes"]
        )
        need = previous["selection"]["host"]["required_" + shortage] + add
        monkeypatch.setattr(
            gpu_profiles,
            "host_budget",
            lambda root, plan: original(root, plan) | {shortage: need - 1},
        )
    held = rig.run(until=lambda p: p["state"] == "waiting")
    assert held["reason"] in {"ram_capacity", "disk_capacity", "insufficient_memory"}
    assert len(rig.starts) == held["issued"] == 3
    rig.device["free_bytes"] = 7000 << 20
    monkeypatch.setattr(gpu_profiles, "host_budget", original)
    advance_clock(monkeypatch, 2)
    assert rig.run()["state"] == "completed"


def test_t17_remeasure_if_files_take_too_long_before_commit(lab, monkeypatch):
    from airm import gpu_recovery

    rig = prepared(lab, monkeypatch)
    rig.run(until=boundary)
    verify = gpu_recovery.verify_stamp
    delayed = False

    def slow(db, prior, picked):
        nonlocal delayed
        verify(db, prior, picked)
        if not delayed and picked["purpose"] == "resume":
            delayed = True
            advance_clock(monkeypatch, 4)

    monkeypatch.setattr(gpu_recovery, "verify_stamp", slow)
    p = rig.run(until=lambda view: delayed)
    assert p["state"] == "waiting" and p["reason"] == "gpu_sampling"
    assert p["issued"] == 3 and len(rig.starts) == 3 and p["cost"]["extra_left"] == 1
    advance_clock(monkeypatch, 2)
    assert rig.run()["state"] == "completed" and len(rig.starts) == 4


@pytest.mark.parametrize("what", ["issued_at", "issued_mono_ns"])
def test_t17_t21_resume_cannot_be_issued_before_saving(lab, monkeypatch, what):
    p = prepared(lab, monkeypatch).run()
    old, new = p["attempts"][-2:]
    with lab.store.tx(True) as db:
        db.execute(f"UPDATE gpu_attempts SET {what}=? WHERE run_id=?", (old[what], new["run_id"]))
        with pytest.raises(Problem):
            gpu_plans.check_records(db)


def test_t17_recheck_probed_checkpoint_artifact_identity(lab, monkeypatch):
    rig = prepared(lab, monkeypatch)
    rig.run(until=boundary)
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE artifacts SET artifact_id=? WHERE run_id=? AND name LIKE '%/manifest.json'",
            (uid(), rig.starts[1]),
        )
    p = rig.run()
    assert len(rig.starts) == p["issued"] == 3 and p["state"] == "review"


def test_t17_restore_copy_space_is_reserved_only_until_copied(lab, monkeypatch):
    rig = prepared(lab, monkeypatch)
    previous = rig.run(until=boundary)["attempts"][-1]
    size = previous["measurement"]["checkpoint"]["bytes"]
    output = previous["selection"]["host"]["required_disk_b"]
    original = gpu_profiles.host_budget

    def exact(root, plan):
        copied = any((root / "runs").glob("*/resume/manifest.json"))
        return original(root, plan) | {"disk_b": output + (0 if copied else size)}

    monkeypatch.setattr(gpu_profiles, "host_budget", exact)
    p = rig.run()
    assert p["state"] == "completed" and len(rig.starts) == 4


@pytest.mark.parametrize(
    "damage",
    ["reference", "shape", "copy", "issued", "prediction", "source", "artifact", "history"],
)
def test_t17_t21_never_publish_combined_speed_without_continuity(lab, monkeypatch, damage):
    rig = prepared(lab, monkeypatch)
    p = rig.run()
    old, new = p["attempts"][-2:]
    assert new["measurement"]["combined"]
    with lab.store.tx(True) as db:
        if damage in ("reference", "shape"):
            path = "$.restore" if damage == "shape" else "$.restore.plan_hash"
            db.execute(
                "UPDATE gpu_attempts SET selection_json=json_set(selection_json,?,?) WHERE run_id=?",
                (path, "e" * 64, new["run_id"]),
            )
        elif damage == "copy":
            db.execute(
                "UPDATE runs SET actual_json=json_remove(actual_json,'$.resume') WHERE run_id=?",
                (new["run_id"],),
            )
        elif damage == "issued":
            db.execute(
                "UPDATE gpu_attempts SET issued_mono_ns=? WHERE run_id=?",
                (old["issued_mono_ns"], new["run_id"]),
            )
        elif damage == "prediction":
            db.execute(
                "UPDATE gpu_attempts SET prediction_hash=? WHERE run_id=?",
                ("1" * 64, new["run_id"]),
            )
        elif damage == "source":
            db.execute("UPDATE runs SET plan_hash=? WHERE run_id=?", ("d" * 64, old["run_id"]))
        elif damage == "artifact":
            db.execute(
                "UPDATE artifacts SET artifact_id=? WHERE run_id=? AND name LIKE '%/manifest.json'",
                (uid(), old["run_id"]),
            )
        else:
            db.execute(
                "UPDATE gpu_plan_history SET detail_json=json_remove(detail_json,'$.support_hash') WHERE gpu_plan_id=? AND json_extract(detail_json,'$.run_id')=?",
                (rig.key, old["run_id"]),
            )
    refreshed = rig.view()
    assert refreshed["attempts"][-1]["measurement"]["combined"] is None
    assert refreshed["attempts"][0]["measurement"]["throughput"] > 0
    with lab.store.tx() as db:
        meta = gpu_comparison.context(db, jobs.run_row(db, new["run_id"]))
        assert meta is not None and not meta["verified"] and not meta["controls"]
        for name in ("duration_ms", "throughput", "interval", "run_peak_b"):
            assert meta["resources"][name] is None


@pytest.mark.parametrize("damage", ["future", "revision", "revoked_actual", "wrong_env"])
def test_t17_t21_requires_actual_resume_version_and_order(lab, monkeypatch, damage):
    rig = prepared(lab, monkeypatch)
    new = rig.run()["attempts"][-1]
    rid = new["run_id"]
    with lab.store.tx(True) as db:
        if damage == "future":
            db.execute(
                "UPDATE gpu_attempts SET issued_at=? WHERE run_id=?",
                (new["consumed_at"] + 1000, rid),
            )
        elif damage == "revision":
            db.execute("UPDATE runs SET actual_revision_id=NULL WHERE run_id=?", (rid,))
        elif damage == "revoked_actual":
            db.execute(
                "UPDATE runs SET actual_json=json_remove(actual_json,'$.plan_hash') WHERE run_id=?",
                (rid,),
            )
        elif damage == "wrong_env":
            db.execute(
                "UPDATE runs SET actual_json=json_remove(actual_json,'$.env.AIRM_GPU_SPEC') WHERE run_id=?",
                (rid,),
            )
        with pytest.raises(Problem):
            gpu_plans.check_records(db)
    assert rig.view()["attempts"][-1]["measurement"]["combined"] is None


def test_t17_approval_missing_after_completion_excludes_only_combined_result(lab, monkeypatch):
    rig = prepared(lab, monkeypatch)
    p = rig.run()
    assert p["attempts"][-1]["measurement"]["combined"]
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_plan_history SET detail_json=json_remove(detail_json,'$.consent_hash') WHERE gpu_plan_id=? AND version=2",
            (rig.key,),
        )
        with pytest.raises(Problem):
            gpu_plans.check_records(db)
    p = rig.view()
    assert p["attempts"][-1]["measurement"]["combined"] is None
    assert p["attempts"][-1]["measurement"]["throughput"] > 0


@pytest.mark.parametrize("point", ["before_issue", "changed_code", "after_consume", "after_exit"])
def test_t17_lost_resume_response_does_not_restart_or_duplicate(lab, monkeypatch, point):
    from airm import units
    from tests.test_gpu_plans import decision

    rig = prepared(lab, monkeypatch)
    paused = rig.run(until=boundary)
    previous = paused["attempts"][-1]
    original = (
        lab.store.root / "runs" / previous["run_id"] / "out" / "checkpoint-000004" / "state.json"
    )
    frozen = original.read_bytes()
    calls = []

    def lost(store, row):
        calls.append(row["run_id"])
        assert row["plan"]["gpu"]["purpose"] == "resume"
        rig.start(store, row)
        raise Problem(503, "creation_uncertain")

    monkeypatch.setattr(units, "start", lost)
    if point == "before_issue":
        key = uid()
        decision(lab.pc, paused, "stop", op_id=key)
        assert lab.pc.get("/operations/" + key)["state"] == "stopped"
    elif point == "changed_code":
        (lab.path / "masked" / "adapter.py").write_text("# different source")
    elif point == "after_consume":
        rig.block_at = "consumed"

    # Reopening the old acceptance must never issue a new delegation.
    decision(lab.pc, rig.d, code=409)
    rig.s = scheduler.Scheduler(lab.store)
    result = rig.run()
    for _ in range(6):
        scheduler.Scheduler(lab.store).tick()
    refreshed = rig.view()
    assert refreshed.pop("server_time") >= result.pop("server_time")
    assert result == refreshed
    assert original.read_bytes() == frozen
    assert len(set(rig.starts)) == len(rig.starts) == result["issued"]
    assert not rig.services
    with lab.store.tx() as db:
        assert jobs.slot(db)["run_id"] is None
    if point in ("before_issue", "changed_code"):
        assert rig.starts == [a["run_id"] for a in paused["attempts"]]
        assert result["state"] == ("stopped" if point == "before_issue" else "review")
        assert not calls
        return
    last = result["attempts"][-1]
    assert calls == [last["run_id"]] == rig.starts[3:]
    assert last["resume_from_run_id"] == last["retry_of"] == previous["run_id"]
    if point == "after_consume":
        assert result["state"] == "review" and last["started_at"] is None
        assert last["measurement"].get("combined") is None
    else:
        assert result["state"] == "completed" and last["measurement"]["combined"]["updates"] == 10


def comparison_pair(lab, monkeypatch):
    from tests.test_gpu_plans import decision

    rig = Rig(lab, monkeypatch, policy={"mode": "reproduce"}, profile=L3)
    fixed = rig.run()
    assert fixed["state"] == "completed" and fixed["issued"] == 1
    baseline = fixed["attempts"][0]["run_id"]
    project = lab.pc.view(rig.p["project_id"])["project"]
    rig.d = draft(
        lab, project, rig.row | {"name": "split", "baseline": baseline}, rig.profile, RESUME
    )
    rig.key = rig.d["gpu_plan_id"]
    decision(lab.pc, rig.d, code=202)
    split = rig.run()
    assert split["state"] == "completed" and split["issued"] == 4 and not rig.services
    return fixed, split


def test_t13_t17_actual_comparison_includes_both_segments_and_excludes_probes(lab, monkeypatch):
    fixed, split = comparison_pair(lab, monkeypatch)
    baseline = fixed["attempts"][0]["run_id"]
    old, new = split["attempts"][-2:]
    path = f"/compare?baseline_id={baseline}&target_id={new['run_id']}&metric=mse"
    result = lab.pc.get(path)
    assert result["resource_delta"] == {
        "unit": "tokens",
        "duration_ms": 1600,
        "throughput": 0,
        "run_peak_b": 0,
    }
    assert result["delta"] == 0 and result["hypothesis"] == "unjudged"
    assert result["excluded_cost"][1]["observed_ms"]["probe"] == 3200
    assert old["run_id"] in result["evidence_ids"]
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_observations SET details_json=json_set(details_json,'$.report.updates',3) WHERE run_id=?",
            (old["run_id"],),
        )
    held = lab.pc.get(path)
    assert all(v is None for v in held["resource_delta"].values())
    assert held["delta"] == 0 and held["hypothesis"] == "unjudged"
    assert not held["requested_vs_applied"][1]["verified"]
