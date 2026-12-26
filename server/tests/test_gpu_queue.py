"""Replay entire scheduler/supervisor transitions without systemd or device access."""

from collections.abc import Callable

import pytest

from airm import devices, gpu_plans, jobs, scheduler, supervisor, units
from airm.common import Problem, Record, decode, encode, fingerprint, now, uid
from tests.test_experiments import props
from tests.test_gpu_planner import MIB
from tests.test_gpu_plans import AUTO, decision, draft, enable, example
from tests.test_gpu_profile import TICK, assert_archived_run, prepare_streams, trace_row
from tests.test_gpu_reports import simulated_report
from tests.test_training import IDLE


class Rig:
    def __init__(
        self,
        lab,
        patch,
        policy=None,
        *,
        profile=None,
        l1=False,
        exclusive=False,
        vram_limit_mib=None,
    ):
        self.lab = lab
        self.store = lab.store
        self.device = IDLE | {
            "source": "simulated",
            "total_bytes": 8192 * MIB,
            "free_bytes": 7000 * MIB,
        }
        self.services = {}
        self.starts = []
        self.block_at: str | None = None
        self.damage: Callable | None = None
        self.hook: Callable | None = None
        self.probes = 0
        self.acknowledge_pressure = False
        self.s = scheduler.Scheduler(lab.store)
        if l1:
            from tests.test_gpu_planner import project_case, register_profile

            self.p, self.row = project_case(lab, patch)
            self.profile = register_profile(lab, self.p, self.row)["profile_id"]
            self.row["research"]["min_vram_mib"] = 3000
        else:
            self.p, self.row, self.profile = example(lab, patch, props=profile)
        if vram_limit_mib:
            self.row.setdefault("research", {})["vram_limit_mib"] = vram_limit_mib
        if exclusive:
            self.row.setdefault("research", {})["exclusive"] = True
            self.device.update(device_count=1, graphics=[], utilization_percent=0, temperature_c=42)
        enable(lab)
        self.d = draft(lab, self.p, self.row, self.profile, policy or AUTO)
        self.key = self.d["gpu_plan_id"]
        decision(lab.phone, self.d, code=202)
        patch.setattr(devices, "probe", self.read)
        patch.setattr(devices, "memory_events", lambda group: {"oom": 0, "oom_kill": 0})
        patch.setattr(units, "units", lambda: set(self.services))
        patch.setattr(units, "inspect", lambda k: self.services[k])
        patch.setattr(units, "self_unit", lambda r: self.services[r["unit"]])
        patch.setattr(units, "start", self.start)
        patch.setattr(units, "cleanup", lambda r: self.services.pop(r["unit"]))
        patch.setattr(supervisor, "enter", self.payload)

    def read(self, *a, **kw):
        self.probes += 1
        return self.device.copy()

    def view(self):
        return self.lab.pc.get("/gpu-plans/" + self.key)

    def start(self, store, row):
        assert not self.services
        self.services[row["unit"]] = props(row) | {
            "InvocationID": uid(),
            "Result": "success",
            "ExecMainStatus": "0",
        }
        if self.block_at == "reserved":
            return
        self.supervise(row)

    def supervise(self, row):
        supervisor.supervise(self.store, row["run_id"], row["token"])
        self.services[row["unit"]].update(
            SubState="exited", MainPID="0", populated=0, ExecMainExitTimestampMonotonic="1"
        )

    def payload(self, store, r, properties, folder, actual, trial):
        key = r["run_id"]
        assert key not in self.starts and len(self.services) == 1
        prepare_streams(folder)
        if self.hook:
            self.hook("before", r, actual)
        with store.tx(True) as db:
            row = supervisor.consume(db, key, r["token"], properties, actual, trial)
        self.starts.append(key)
        if self.hook:
            self.hook("after", r, actual)
        if self.block_at == "consumed":
            return
        ids = {k: row[k] for k in ("run_id", "boot", "invocation", "cgroup")}
        start: Record = {
            "pid": 101,
            "pid_ticks": 8,
            "ns_pid": 2,
            "started_at": now(),
            "started_ns": TICK,
        }
        supervisor.save(folder, "start.json", ids | start)
        with store.tx(True) as db:
            row = jobs.update(db, row, "running", **start)
        out = folder / "out"
        paused = False
        if row["plan"]["gpu"]["level"] == "L1":
            assert "AIRM_GPU_SPEC" not in actual["env"]
            m = row["plan"]["parameters"]["mb"]
        else:
            spec = decode(actual["env"]["AIRM_GPU_SPEC"])
            assert spec["plan_hash"] == r["plan_hash"] and not set(spec) & {"token", "path"}
            m = spec["pair"][0]
            action = spec.get("online", {}).get("action") if self.acknowledge_pressure else None
            report, _ = simulated_report(
                row,
                out,
                peak=m * 512 * MIB,
                elapsed=100 / m,
                stop=action == "save_and_exit",
                shrink_after=2 if action == "shrink_next" else None,
            )
            paused = report["status"] == "checkpoint_exit"
        if row["plan"]["gpu"]["purpose"] != "probe" and not paused:
            supervisor.save(
                out,
                "metrics.json",
                {
                    "schema": 1,
                    "run_id": key,
                    "observations": [
                        row["plan"]["evaluation"] | {"source": "simulated", "value": 0}
                    ],
                },
            )
        sample = []
        for i in range(1, 7):
            t = trace_row(i, key=key, amounts={"101": m * 512 * MIB}) | ids
            t["memory_events"] = {"oom": 0, "oom_kill": 0}
            t["gpu"].update(
                source="simulated", admission="available", free_bytes=(6192 - m * 512) * MIB
            )
            sample.append(t)
        end = {"ended_at": now(), "ended_ns": 5 * TICK, "exit_code": 0, "signal": None}
        if paused:
            end["exit_code"] = 75
        if self.damage:
            self.damage(row, out, end, sample)
        with (folder / "resources.jsonl").open("w") as f:
            f.writelines(encode(t) + "\n" for t in sample)
        supervisor.save(folder, "end.json", ids | end)
        if row["plan"]["gpu"]["level"] == "L3":
            from airm.results import inventory

            provisional = inventory(out, large=True)[0]
            with store.tx(True) as db:
                jobs.update(
                    db,
                    row,
                    "finalizing",
                    **end,
                    provisional_json=encode(provisional),
                    reason=None if end["exit_code"] == 0 else "exit_" + str(end["exit_code"]),
                )

    def run(self, *, until=None, limit=40):
        p = self.view()
        for _ in range(limit):
            self.s.tick()
            p = self.view()
            if until(p) if until else p["state"] not in gpu_plans.STATES:
                return p
        raise AssertionError((p["state"], p["reason"], self.probes, len(self.starts)))

    def current(self):
        with self.store.tx() as db:
            return jobs.run_row(db, jobs.slot(db)["run_id"])


def test_t11_only_complete_probes_then_one_train(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    plan = rig.run()
    assert plan["state"] == "completed"
    a = plan["attempts"]
    assert [t["purpose"] for t in a] == ["probe"] * 3 + ["train"]
    assert [t["selection"]["pair"] for t in a] == [[1, 16], [2, 8], [4, 4], [4, 4]]
    assert len({t["batch_id"] for t in a}) == len(set(rig.starts)) == 4
    assert plan["remaining"] == 0 and not rig.services
    assert plan["cost"]["effective"] is None  # Synthetic times cannot be mixed with wall time.
    for t in a:
        r = lab.pc.get("/runs/" + t["run_id"])
        assert r["state"] == "succeeded" and r["retry_of"] is None
        assert (
            r["gpu_summary"]["source"] == "simulated" and r["gpu_summary"]["quality"] == "complete"
        )
        timing = t["measurement"]
        report = r["gpu_summary"]["details"]["report"]
        assert timing["timed_units"] == report["timed_units"] < timing["tokens"]
        assert timing["timed_ms"] == report["timed_ms"]
        assert timing["throughput"] == timing["timed_units"] * 1000 / timing["timed_ms"]
        if t["purpose"] == "probe":
            assert r["collection"] is r["metrics"] is None
            assert r["probe_status"] == "passed" and not r["baseline_id"]
        else:
            assert r["collection"] == "valid" and r["metrics"]["source"] == "simulated"
    for _ in range(3):
        scheduler.Scheduler(lab.store).tick()
    assert len(rig.starts) == 4


@pytest.mark.parametrize(
    "issue", ["short", "validation", "mismatch", "partial", "no_gpu", "no_report"]
)
def test_t11_no_train_after_invalid_probe(lab, monkeypatch, issue):
    rig = Rig(lab, monkeypatch)

    def damage(row, out, end, samples):
        if issue == "short":
            path = out / "airm-steps.jsonl"
            path.write_text(path.read_text().splitlines()[0] + "\n")
        if issue == "validation":
            end["exit_code"] = 1
        if issue == "mismatch":
            path = out / "airm-report.json"
            r = decode(path.read_bytes())
            r["actual_config"]["seed"] = "other"
            path.write_text(encode(r))
        if issue == "partial":
            samples[2]["gpu"]["run_vram_bytes"] = {}
        if issue == "no_gpu":
            for t in samples:
                t["gpu"]["run_vram_bytes"] = {}
        if issue == "no_report":
            (out / "airm-report.json").unlink()

    rig.damage = damage
    plan = rig.run()
    assert plan["state"] == "review" and len(rig.starts) == 1
    assert plan["attempts"][0]["verdict"] != "passed"
    m = plan["attempts"][0]["measurement"]
    assert m["throughput"] is None
    assert not any(m.get(k) is not None for k in ("timed_units", "timed_ms", "tokens"))


def test_t11_unmeasured_opt_in_and_stopped_worker(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, AUTO | {"allow_unmeasured_probe": False})
    s = scheduler.Scheduler(lab.store, stopping=lambda: True)
    for _ in range(5):
        s.tick()
    assert not rig.probes and not rig.view()["attempts"]
    assert rig.run()["state"] == "review" and not rig.starts


def test_t12_unassigned_wait_can_yield_to_cpu(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    rig.device.update(free_bytes=0)
    plan = rig.run(until=lambda p: p["state"] == "waiting")
    assert not plan["attempts"]
    with lab.store.tx() as db:
        assert jobs.slot(db)["run_id"] is None
    p = lab.pc.view(rig.p["project_id"])["project"]
    key = lab.pc.post(
        "/projects/" + p["project_id"] + "/batches",
        p["version"],
        title="cpu",
        scope_hash=p["scope_hash"],
        conditions=[rig.row | {"device": "cpu"}],
    )["run_ids"][0]
    rig.block_at = "reserved"
    rig.s.tick()
    assert rig.current()["run_id"] == key
    assert not rig.view()["attempts"]


def test_t13_anti_bypass(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    with lab.store.tx(True) as db:
        db.execute("UPDATE control SET paused=1")
    for _ in range(3):
        rig.s.tick()
    assert not rig.probes
    with lab.store.tx(True) as db:
        db.execute("UPDATE control SET paused=0")
    rig.block_at = "reserved"
    rig.run(until=lambda p: p["state"] == "active")
    r = rig.current()
    p = lab.pc.view(rig.p["project_id"])["project"]
    for row in (
        rig.row | {"baseline": r["run_id"]},
        rig.row | {"parameters": r["plan"]["parameters"]},
    ):
        lab.pc.post(
            "/projects/" + p["project_id"] + "/batches",
            p["version"],
            code=422,
            title="probe",
            scope_hash=p["scope_hash"],
            conditions=[row],
        )
    plan = dict(r["plan"])
    del plan["gpu"]
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE runs SET plan_json=?,plan_hash=? WHERE run_id=?",
            (encode(plan), fingerprint(plan), r["run_id"]),
        )
    with pytest.raises(Problem):
        jobs.verify_inputs(lab.store, rig.current())
    rig.supervise(r)
    assert not rig.starts
    rig.s.tick()
    rig.s.tick()
    assert rig.view()["state"] == "review"


@pytest.mark.parametrize("action", ["retire", "revoke", "disable", "expired", "stop"])
@pytest.mark.parametrize("stage", ["reserved", "before", "after"])
def test_t10_reserved_and_consumed_revocation(lab, monkeypatch, action, stage):
    rig = Rig(lab, monkeypatch)

    def revoke(at, row, actual):
        if at != stage:
            return
        assert (
            rig.current()["consumed_at"] is None
            if stage != "after"
            else rig.current()["consumed_at"]
        )
        if action == "retire":
            lab.pc.post("/gpu-profiles/" + rig.profile + "/retire")
        elif action == "revoke":
            lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
        elif action == "disable":
            lab.pc.post("/gpu-control", 2, enabled=False)
        elif action == "expired":
            monkeypatch.setattr(gpu_plans, "now", lambda: rig.d["expires_at"])
            with lab.store.tx(True) as db:
                gpu_plans.expire(db)
        else:
            decision(lab.pc, rig.view(), "stop", code=200)
        assert rig.current()["run_id"] == row["run_id"]
        assert bool(rig.current()["blocked_at"]) == (stage != "after")
        assert rig.view()["state"] == "stopped"

    rig.hook = revoke
    if stage == "reserved":
        rig.block_at = "reserved"
    for _ in range(3):
        rig.s.tick()
    if stage == "reserved":
        row = rig.current()
        revoke(stage, row, {})
        rig.supervise(row)
    for _ in range(4):
        scheduler.Scheduler(lab.store).tick()
    p = rig.view()
    assert len(rig.starts) == int(stage == "after")
    assert p["state"] == "stopped" and p["issued"] == 1 and p["attempts"][0]["processed_at"]
    assert not rig.services
    with rig.store.tx() as db:
        assert not jobs.slot(db)["run_id"]
        gpu_plans.check_records(db)


def test_t10_expiry_at_idle_and_before_service(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    monkeypatch.setattr(gpu_plans, "now", lambda: rig.d["expires_at"])
    rig.s.tick()
    assert rig.view()["state"] == "stopped" and not rig.starts


def test_t12_duplicate_issue_and_finalize_recovery(lab, monkeypatch):
    from airm import gpu_queue

    rig = Rig(lab, monkeypatch)
    for _ in range(3):
        rig.s.gpu.advance()
    plan = rig.view()
    assert len(plan["attempts"]) == 1
    with lab.store.tx() as db:
        assert jobs.slot(db)["run_id"] is None
        assert db.execute("SELECT COUNT(*) AS n FROM runs").fetchone()["n"] == 1
    for _ in range(2):
        scheduler.Scheduler(lab.store).gpu.advance()
    assert len(rig.view()["attempts"]) == 1
    scheduler.Scheduler(lab.store).tick()
    r = rig.current()
    assert r["consumed_at"] and rig.starts == [r["run_id"]]
    scheduler.Scheduler(lab.store).tick()
    with lab.store.tx() as db:
        assert jobs.slot(db)["run_id"] is None
        assert jobs.run_row(db, r["run_id"])["state"] == "succeeded"
    assert rig.view()["state"] == "active"
    with lab.store.tx(True) as db:
        gpu_queue.process(db)
    assert rig.view()["state"] == "active" and rig.services
    scheduler.Scheduler(lab.store).tick()
    assert rig.view()["state"] == "pending" and not rig.services
    with lab.store.tx(True) as db:
        gpu_queue.process(db)
    assert rig.view()["state"] == "pending"
    rig.s = scheduler.Scheduler(lab.store)
    assert rig.run()["state"] == "completed"
    assert len(set(rig.starts)) == 4


def test_t12_occupied_service_and_foreign_work_hold_everything(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    rig.services["foreign"] = {}
    for _ in range(4):
        rig.s.tick()
    assert rig.view()["state"] == "pending" and not rig.starts
    rig.services.clear()
    rig.run(until=lambda p: bool(p["issued"]))
    row = rig.current()
    rig.services[row["unit"]]["populated"] = 1
    for _ in range(3):
        rig.s.tick()
    assert rig.current()["state"] == "unknown"
    p = lab.pc.view(rig.p["project_id"])["project"]
    key = lab.pc.post(
        "/projects/" + p["project_id"] + "/batches",
        p["version"],
        title="cpu",
        scope_hash=p["scope_hash"],
        conditions=[rig.row | {"device": "cpu"}],
    )["run_ids"][0]
    rig.s.tick()
    with rig.store.tx() as db:
        assert jobs.run_row(db, key)["state"] == "queued"
    assert len(rig.starts) == 1
    rig.services[row["unit"]]["populated"] = 0
    rig.block_at = "reserved"
    rig.s.tick()
    rig.s.tick()
    assert rig.current()["run_id"] == key and len(rig.starts) == 1


def test_t12_consume_then_crash_without_start_never_relaunches(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    rig.block_at = "consumed"
    p = rig.run()
    assert p["state"] == "review" and not p["attempts"][0]["started_at"]
    assert p["attempts"][0]["state"] == "interrupted"
    for _ in range(3):
        scheduler.Scheduler(lab.store).tick()
    assert len(rig.starts) == 1


@pytest.mark.parametrize("stage", ["reserve", "consume"])
def test_t11_remaining_deadline_must_hold_full_probe(lab, monkeypatch, stage):
    from airm import gpu_selection

    rig = Rig(lab, monkeypatch)
    for _ in range(3):
        rig.s.gpu.advance()
    first = rig.view()["attempts"][0]
    assert first["selection"]["timeout_s"] == 120
    if stage == "consume":
        rig.block_at = "reserved"
        rig.s.tick()
        assert rig.current()["token"]
    monkeypatch.setattr(gpu_selection, "now", lambda: first["issued_at"] + 181_000)
    if stage == "consume":
        rig.supervise(rig.current())
    assert rig.run()["state"] == "review"
    assert not rig.starts and rig.view()["remaining"] == 3


def test_t11_trial_time_can_end_before_max_count(lab, monkeypatch):
    from airm import gpu_selection

    rig = Rig(lab, monkeypatch)
    rig.run(until=lambda p: p["issued"] == 1)
    first = rig.view()["attempts"][0]
    monkeypatch.setattr(gpu_selection, "now", lambda: first["issued_at"] + 310_000)
    p = rig.run()
    assert [a["purpose"] for a in p["attempts"]] == ["probe", "train"]
    assert p["state"] == "completed" and p["remaining"] == 2


def test_t11_fastest_candidate_later_over_capacity(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    rig.run(until=lambda p: p["issued"] == 3)
    rig.device.update(free_bytes=2300 * MIB)
    p = rig.run()
    assert p["state"] == "completed" and p["attempts"][-1]["selection"]["pair"] == [2, 8]


def test_t13_retry_comparison_and_baseline_denied(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    p = rig.run()
    a, b = p["attempts"][0], p["attempts"][-1]
    project = lab.pc.view(p["project_id"])["project"]
    for child in (a, b):
        path = "/runs/" + child["run_id"]
        r = lab.pc.get(path)
        lab.pc.post(
            path + "/retry",
            r["version"],
            code=409,
            plan_hash=r["plan_hash"],
            project_version=project["version"],
        )
    compare = lab.pc.get(f"/compare?baseline_id={a['run_id']}&target_id={b['run_id']}&metric=mse")
    assert compare["reason"] == "probe" and compare["delta"] is None
    assert compare["hypothesis"] == "unjudged"
    lab.pc.post(
        "/projects/" + p["project_id"] + "/batches",
        project["version"],
        code=422,
        title="bypass",
        scope_hash=project["scope_hash"],
        conditions=[rig.row | {"baseline": a["run_id"]}],
    )


def test_t13_t20_only_main_training_can_be_linked_as_paper_evidence(lab, monkeypatch):
    from tests.test_evidence import confirm, initial, proof

    rig = Rig(lab, monkeypatch)
    plan = rig.run()
    assert plan["state"] == "completed"
    pid, rev = plan["project_id"], plan["revision_id"]
    paper = initial(lab, pid)
    eid, cid = paper["edition_id"], paper["citation_id"]
    source = proof(lab)
    lab.pc.post(f"/editions/{eid}/verify", **source)
    assert confirm(lab, cid)["state"] == "confirmed"
    app = lab.phone.post(
        f"/citations/{cid}/applications",
        2,
        edition_version=2,
        path="adapter.py",
        symbol="train",
        revision_id=rev,
    )["application_id"]
    for attempt in plan["attempts"]:
        key = attempt["run_id"]
        run = lab.pc.get("/runs/" + key)
        probe = attempt["purpose"] == "probe"
        response = lab.phone.post(
            f"/applications/{app}/runs",
            1,
            run_id=key,
            run_version=run["version"],
            edition_version=2,
            observation="synthetic fixture",
            limitations="simulation only",
            code=409 if probe else 201,
        )
        if probe:
            assert response["code"] == "gpu_probe_result"
        else:
            assert response["state"] == "linked" and response["run_id"] == key
    main = plan["attempts"][-1]["run_id"]
    for path in (f"/runs/{main}", f"/revisions/{rev}/evidence?path=adapter.py&project_id={pid}"):
        link = lab.pc.get(path)["citations"][0]
        assert link["citation_id"] == cid and link["edition"]["sha256"] == source["sha256"]
        application = link["applications"][0]
        assert application["path"] == "adapter.py" and application["symbol"] == "train"
        assert [r["run"]["run_id"] for r in application["results"]] == [main]
        assert application["results"][0]["run"]["metrics"]["source"] == "simulated"
    with lab.store.tx() as db:
        assert db.execute("SELECT run_id FROM application_runs").fetchall() == [{"run_id": main}]


def test_t13_mutating_spec_or_fresh_memory_stops_before_consume(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)

    def hook(stage, r, actual):
        if stage == "before":
            actual["env"]["AIRM_GPU_SPEC"] = "{}"

    rig.hook = hook
    p = rig.run()
    assert not rig.starts and p["state"] == "review" and p["attempts"][0]["reason"] == "gpu_spec"


def test_t13_changed_budget_after_reservation(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    rig.block_at = "reserved"
    rig.run(until=lambda p: p["state"] == "active")
    rig.device.update(free_bytes=700 * MIB)
    rig.supervise(rig.current())
    rig.block_at = None
    assert rig.run()["state"] == "review" and not rig.starts


def test_t11_history_excludes_simulation_probes_and_preserves_error(lab, monkeypatch):
    from airm import gpu_planner, gpu_profiles

    rig = Rig(lab, monkeypatch)
    result = rig.run()
    a = result["attempts"][-1]
    keys = {r["selection"]["history_key"] for r in result["attempts"]}
    with lab.store.tx() as db:
        ctx = gpu_profiles.context(
            db,
            gpu_profiles.project(db, result["project_id"]),
            jobs.Condition.model_validate(rig.row),
            rig.profile,
            gpu_planner.Policy.model_validate(AUTO),
        )
        assert not gpu_profiles.observations(db, ctx, rig.device, keys)
        assert not gpu_profiles.observations(db, ctx, IDLE, keys)
        assert result["cost"]["observed_ms"]["probe"] == 4800
        assert result["cost"]["observed_ms"]["successful_main"] == 1600
        assert result["cost"]["unmeasured_runs"] == 0
        assert a["measurement"]["peak_b"] == 2048 * MIB
        assert a["measurement"]["error_b"] == -256 * MIB

    # Separate fixture at the query boundary, never label a GPU run as real in the product.
    def item(run_id, peak, state="succeeded"):
        return {
            "run_id": run_id,
            "state": state,
            "collection": "valid",
            "verdict": "completed",
            "quality": "complete",
            "metrics": {"source": "measured"},
            "source": "measured",
            "purpose": "train",
            "run_peak_b": peak,
            "details": {"report": {"status": "verified", "reserved_b": peak, "throughput": 10}},
            "selection": {"prediction": {"upper_b": 5 * MIB}},
        }

    past = [gpu_profiles.historical(item(str(i), 4 * MIB)) for i in range(3)]
    assert gpu_planner.predict(0, past)["reusable"]
    assert not gpu_planner.predict(0, [gpu_profiles.historical(item("f", 6 * MIB)), *past])[
        "reusable"
    ]
    assert not gpu_planner.predict(
        0, [gpu_profiles.historical(item("x", 2 * MIB, "failed")), *past]
    )["reusable"]


@pytest.mark.parametrize(
    "item", ["selection", "verdict", "history", "report_hash", "steps_hash", "model_hash"]
)
def test_t21_snapshot_records_every_attempt_and_rejects_modified_basis(lab, monkeypatch, item):
    from airm import archive

    rig = Rig(lab, monkeypatch)
    p = rig.run()
    dest = lab.path / "finished"
    assert archive.offline(lab.store, dest)["read_only"]
    with archive.readonly(dest) as db:
        assert len(gpu_plans.attempts(db, rig.key)) == 4
        saved = [jobs.run_row(db, a["run_id"]) for a in p["attempts"]]
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    for row in saved:
        assert_archived_run(dest, row)
    with lab.store.tx(True) as db:
        a = p["attempts"][0]
        if item.endswith("_hash"):
            db.execute(
                "UPDATE gpu_observations SET details_json=json_remove(details_json, ?) WHERE run_id=?",
                ("$.report." + item, a["run_id"]),
            )
        elif item == "verdict":
            db.execute("UPDATE gpu_attempts SET verdict='failed' WHERE run_id=?", (a["run_id"],))
        elif item == "history":
            db.execute(
                "UPDATE gpu_plan_history SET detail_json='{}' WHERE gpu_plan_id=? AND version=4",
                (rig.key,),
            )
        else:
            db.execute(
                "UPDATE gpu_attempts SET selection_json=? WHERE run_id=?",
                (encode(a["selection"] | {"required_b": 0}), a["run_id"]),
            )
    with pytest.raises(
        Problem, match="archive_gpu_report" if item.endswith("_hash") else "archive_gpu_attempt"
    ):
        archive.offline(lab.store, lab.path / "changed")


@pytest.mark.parametrize("intact", [True, False])
def test_t12_cleanup_interrupted_after_unit_removed(lab, monkeypatch, intact):
    rig = Rig(lab, monkeypatch)
    rig.run(until=lambda p: bool(p["issued"]))
    r = rig.current()
    rig.s.tick()
    with rig.store.tx(True) as db:
        row = jobs.run_row(db, r["run_id"])
        assert (
            row["released_at"] and not row["cleaned_at"] and units.finished(row, row["unit_result"])
        )
        if not intact:
            db.execute(
                "UPDATE runs SET unit_result_json=? WHERE run_id=?",
                (encode(row["unit_result"] | {"InvocationID": uid()}), r["run_id"]),
            )
    rig.services.pop(r["unit"])
    rig.s = scheduler.Scheduler(lab.store)
    for _ in range(3):
        rig.s.tick()
        if rig.view()["attempts"][0]["processed_at"]:
            break
    assert bool(rig.view()["attempts"][0]["processed_at"]) == intact
    if intact:
        assert rig.run()["state"] == "completed" and len(set(rig.starts)) == 4
    else:
        assert rig.starts == [r["run_id"]]


@pytest.mark.parametrize("resource,requirement", [("ram_b", "ram_b"), ("disk_b", "output_b")])
def test_t12_host_pressure_after_issue_rechecks_same_run(lab, monkeypatch, resource, requirement):
    from airm import gpu_profiles

    rig = Rig(lab, monkeypatch, profile={requirement: MIB})
    for _ in range(3):
        rig.s.gpu.advance()
    first = rig.view()["attempts"][0]
    host = gpu_profiles.host_budget
    with monkeypatch.context() as patch:
        patch.setattr(gpu_profiles, "host_budget", lambda *a: host(*a) | {resource: MIB - 1})
        rig.s.tick()
        assert rig.view()["attempts"][0]["state"] == "held" and not rig.starts
    rig.s.next_device = 0
    rig.s.tick()
    assert rig.starts == [first["run_id"]] and rig.view()["issued"] == 1


def test_t11_slow_hashes_do_not_starve_sampling(lab, monkeypatch):
    import time

    from airm import gpu_queue

    rig = Rig(lab, monkeypatch)
    ns = time.monotonic_ns
    skew = 0
    original = gpu_queue.verified_context

    def slow(*args):
        nonlocal skew
        skew += 3_100_000_000
        return original(*args)

    monkeypatch.setattr(gpu_queue, "verified_context", slow)
    monkeypatch.setattr(time, "monotonic_ns", lambda: ns() + skew)
    for _ in range(4):
        rig.s.gpu.advance()
    assert rig.view()["issued"] == 1 and skew >= 3_100_000_000


def test_t11_reproduce_l1_only_original_after_recovery(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, {"mode": "reproduce"}, l1=True)
    rig.device["free_bytes"] = 2999 * MIB
    assert rig.run(until=lambda p: p["state"] == "waiting")["issued"] == 0
    rig.device["free_bytes"] = 6300 * MIB
    with rig.store.tx(True) as db:
        db.execute("UPDATE gpu_plans SET next_check_at=1")
    p = rig.run()
    assert p["state"] == "completed" and p["issued"] == 1
    a = p["attempts"][0]
    assert a["purpose"] == "train" and a["selection"]["pair"] == [4, 4]
    assert a["measurement"]["report_status"] == "unverified"
    with rig.store.tx() as db:
        gpu_plans.check_records(db)


def test_t11_use_window_minimum_when_consuming(lab, monkeypatch):
    import time

    rig = Rig(lab, monkeypatch, exclusive=True)

    def window(plan, trial):
        device = devices.desktop_reading(plan, trial)
        return device | {
            "window": {
                "samples": 100,
                "peak_percent": 0,
                "duration_ms": 120000,
                "ended_ns": time.monotonic_ns(),
                "min_free_bytes": 960 * MIB,
            }
        }

    monkeypatch.setattr(devices, "desktop_window", window)
    p = rig.run()
    assert not rig.starts and p["state"] == "review"
    assert p["attempts"][0]["reason"] == "insufficient_memory"


@pytest.mark.parametrize("legacy_driver", [False, True])
def test_t11_interrupt_without_observations_blocks_historical_reuse(
    lab, monkeypatch, legacy_driver
):
    from airm import gpu_planner, gpu_profiles

    rig = Rig(lab, monkeypatch, {"mode": "reproduce"})
    # Only the synthetic launch receipt exists. Exercise a consistent legacy
    # driver and evaluation together, then the same interrupted simulation.
    if legacy_driver:
        rig.device.pop("source")
    save = supervisor.save
    # The test service has a valid start but the exit file was never written.
    monkeypatch.setattr(
        supervisor, "save", lambda f, n, x: None if n == "end.json" else save(f, n, x)
    )
    p = rig.run()
    a = p["attempts"][0]
    assert a["state"] == "interrupted" and not a["ended_at"]
    key = a["selection"]["history_key"]
    with lab.store.tx(True) as db:
        ctx = gpu_profiles.context(
            db,
            gpu_profiles.project(db, p["project_id"]),
            jobs.Condition.model_validate(rig.row),
            rig.profile,
            gpu_planner.Policy(mode="reproduce"),
        )
        assert not db.execute("SELECT 1 FROM gpu_observations").fetchone()
        if not legacy_driver:
            assert not gpu_profiles.observations(db, ctx, IDLE, {key})
            # Removing a source label must not turn an interrupted simulation into
            # a measurement when its frozen evaluation still says simulated.
            db.execute(
                "UPDATE runs SET actual_json=json_remove(actual_json,'$.device.source') WHERE run_id=?",
                (a["run_id"],),
            )
            assert not gpu_profiles.observations(db, ctx, IDLE, {key})
            return
        rows = gpu_profiles.observations(db, ctx, IDLE, {key})
        assert key in rows and len(rows[key]) == 1
        pred = gpu_planner.predict(0, rows[key])
        assert pred["recheck"] and pred["upper_b"] is None and not pred["observation_ids"]


@pytest.mark.parametrize("extra", [["--phase=probe"], ["--phase", "probe"], ["--phase=train"]])
def test_t13_editable_duplicate_purpose_rejected_before_issuing(lab, monkeypatch, extra):
    from tests.test_gpu_planner import PROFILE, project_case, register_profile

    p, row = project_case(lab, monkeypatch)
    register_profile(lab, p, row, PROFILE | {"level": "L2", "report": "airm-training-v1"})
    collection = "/projects/" + p["project_id"] + "/batches"

    def submit(args, code):
        lab.pc.post(
            collection,
            p["version"],
            scope_hash=p["scope_hash"],
            title="user",
            conditions=[
                row | {"research": {"arguments": p["spec"]["research"]["arguments"] + args}}
            ],
            code=code,
        )

    submit(extra, 422)
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs").fetchone()
    submit(["--unrelated", "probe"], 201)


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("mode", ["recommend", "reproduce"])
def test_t07_t13_l1_cannot_offer_a_reserved_probe(lab, monkeypatch, pinned, mode):
    from tests.test_gpu_planner import POLICY, PROFILE, preview, project_case, register_profile

    if pinned:
        p, row, old = example(lab, monkeypatch)
        lab.pc.post("/gpu-profiles/" + old + "/retire")
    else:
        p, row = project_case(lab, monkeypatch)
        register_profile(lab, p, row, PROFILE | {"level": "L2", "report": "airm-training-v1"})
        row["research"]["min_vram_mib"] = 3000
    profile = register_profile(lab, p, row, PROFILE | {"bindings": {"micro": "mb", "accum": "ga"}})
    policy = POLICY if mode == "recommend" else {"mode": mode}
    enable(lab)
    assert preview(lab, p, row, profile["profile_id"], policy)["candidates"]
    probe = row | {"parameters": row["parameters"] | {"phase": "probe"}}
    response = preview(lab, p, probe, profile["profile_id"], policy, code=422)
    assert response["code"] == "gpu_probe_reserved"
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()
        assert not db.execute("SELECT 1 FROM runs").fetchone()


@pytest.mark.parametrize("at", ["draft", "accept"])
def test_t09_t13_new_reservation_invalidates_l1_before_consent(lab, monkeypatch, at):
    from tests.test_gpu_planner import PROFILE, preview, project_case, register_profile

    p, row = project_case(lab, monkeypatch)
    row["research"]["min_vram_mib"] = 3000
    row["parameters"]["phase"] = "probe"
    policy = {"mode": "reproduce"}
    profile = register_profile(lab, p, row, PROFILE | {"bindings": {"micro": "mb", "accum": "ga"}})
    enable(lab)
    key = profile["profile_id"]
    view = preview(lab, p, row, key, policy)
    assert view["draft_blocked"] is None
    existing = draft(lab, p, row, key, policy) if at == "accept" else None
    register_profile(lab, p, row, PROFILE | {"level": "L2", "report": "airm-training-v1"})
    if existing:
        response = decision(lab.phone, existing, code=422)
    else:
        response = lab.phone.post(
            f"/projects/{p['project_id']}/gpu-plans",
            p["version"],
            scope_hash=p["scope_hash"],
            condition=row,
            profile_id=key,
            policy=policy,
            preview_hash=view["preview_hash"],
            code=422,
        )
    assert response["code"] == "gpu_probe_reserved"
    with lab.store.tx() as db:
        assert [r["state"] for r in db.execute("SELECT state FROM gpu_plans")] == (
            ["draft"] if existing else []
        )
        assert not db.execute("SELECT 1 FROM runs").fetchone()


@pytest.mark.parametrize("stage", ["issue", "before", "after"])
def test_t10_t13_active_purpose_is_rechecked_until_l1_start(lab, monkeypatch, stage):
    from tests.test_gpu_planner import PROFILE, register_profile

    rig = Rig(lab, monkeypatch, {"mode": "reproduce"}, l1=True)

    def reserve(at, *_):
        if stage == at:
            project = lab.pc.view(rig.p["project_id"])["project"]
            register_profile(
                lab,
                project,
                rig.row,
                PROFILE
                | {
                    "level": "L2",
                    "report": "airm-training-v1",
                    "probe_value": "train",
                    "train_value": "probe",
                },
            )

    reserve("issue")
    rig.hook = reserve
    plan = rig.run()
    assert len(rig.starts) == int(stage == "after")
    assert plan["issued"] == int(stage != "issue")
    if stage == "issue":
        assert plan["reason"] == "gpu_probe_reserved" and plan["state"] == "review"
        assert not rig.probes
    elif stage == "after":
        assert plan["state"] == "completed"
    assert not rig.services
    with lab.store.tx() as db:
        assert not jobs.slot(db)["run_id"]
        gpu_plans.check_records(db)


def test_t13_ordinary_retry_checks_current_purpose_without_changing_the_old_run(lab, monkeypatch):
    from tests.test_gpu_planner import PROFILE, project_case, register_profile

    p, row = project_case(lab, monkeypatch)
    row["parameters"]["phase"] = "probe"
    key = lab.pc.post(
        "/projects/" + p["project_id"] + "/batches",
        p["version"],
        scope_hash=p["scope_hash"],
        title="manual",
        conditions=[row],
    )["run_ids"][0]
    lab.pc.post("/runs/" + key + "/cancel")
    original = lab.pc.get("/runs/" + key)
    p = lab.pc.view(p["project_id"])["project"]
    profile = register_profile(lab, p, row, PROFILE | {"level": "L2", "report": "airm-training-v1"})
    path = "/runs/" + key + "/retry"
    data = {"project_version": p["version"], "plan_hash": original["plan_hash"]}
    response = lab.pc.post(path, original["version"], code=422, **data)
    assert response["code"] == "gpu_probe_reserved"
    with lab.store.tx() as db:
        assert db.execute("SELECT run_id, state FROM runs").fetchall() == [
            {"run_id": key, "state": "cancelled"}
        ]
    lab.pc.post("/gpu-profiles/" + profile["profile_id"] + "/retire", profile["version"])
    new = lab.pc.post(path, original["version"], code=201, **data)["run_ids"][0]
    assert new != key and lab.pc.get("/runs/" + new)["retry_of"] == key


def test_t07_t13_retiring_a_wrong_binding_restores_ordinary_training(lab, monkeypatch):
    from tests.test_gpu_planner import PROFILE, project_case, register_profile

    p, row = project_case(lab, monkeypatch)
    config = PROFILE | {"level": "L2", "report": "airm-training-v1"}
    wrong = register_profile(lab, p, row, config | {"probe_value": "train", "train_value": "probe"})
    url = "/projects/" + p["project_id"] + "/batches"
    body = {"title": "free", "scope_hash": p["scope_hash"], "conditions": [row]}
    assert lab.pc.post(url, p["version"], **body, code=422)["code"] == "gpu_probe_reserved"
    lab.pc.post("/gpu-profiles/" + wrong["profile_id"] + "/retire", wrong["version"])
    right = register_profile(lab, p, row, config)
    probe = row | {"parameters": row["parameters"] | {"phase": "probe"}}
    assert (
        lab.pc.post(url, p["version"], **(body | {"conditions": [probe]}), code=422)["code"]
        == "gpu_probe_reserved"
    )
    receipt = lab.pc.post(url, p["version"], **body, code=201)
    with lab.store.tx() as db:
        assert db.execute(
            "SELECT profile_id FROM gpu_profiles WHERE retired_at IS NULL"
        ).fetchall() == [{"profile_id": right["profile_id"]}]
        assert db.execute("SELECT count(*) AS n FROM gpu_profiles").fetchone()["n"] == 2
        runs = db.execute("SELECT run_id,plan_json FROM runs").fetchall()
        assert [r["run_id"] for r in runs] == receipt["run_ids"] and len(runs) == 1
        assert "gpu" not in runs[0]["plan"] and runs[0]["plan"]["parameters"]["phase"] == "train"


def test_t13_fixed_adapter_reserves_real_probe_after_retirement(lab, monkeypatch):
    p, row, profile_id = example(lab, monkeypatch)
    lab.pc.post("/gpu-profiles/" + profile_id + "/retire")
    url = "/projects/" + p["project_id"] + "/batches"
    for probe, reason in (
        (row | {"parameters": row["parameters"] | {"phase": "probe"}}, "gpu_probe_reserved"),
        (
            row
            | {"research": {"arguments": p["spec"]["research"]["arguments"] + ["--phase=probe"]}},
            "argument_scope",
        ),
    ):
        result = lab.pc.post(
            url,
            p["version"],
            title="probe",
            scope_hash=p["scope_hash"],
            conditions=[probe],
            code=422,
        )
        assert result["code"] == reason
    lab.pc.post(
        url, p["version"], title="train", scope_hash=p["scope_hash"], conditions=[row], code=201
    )
    with lab.store.tx() as db:
        assert db.execute("SELECT count(*) AS n FROM runs").fetchone()["n"] == 1
        assert not db.execute("SELECT 1 FROM gpu_attempts").fetchone()


def test_t13_renamed_adapter_reserves_real_probe_before_any_profile(lab, monkeypatch):
    from tests.test_gpu_planner import project_case
    from tests.test_gpu_plans import ROOT

    p, row = project_case(lab, monkeypatch, source=(ROOT / "adapter.py").read_text())
    url = "/projects/" + p["project_id"] + "/batches"
    args = p["spec"]["research"]["arguments"] + ["--phase=probe"]
    response = lab.pc.post(
        url,
        p["version"],
        title="unregistered",
        scope_hash=p["scope_hash"],
        conditions=[row | {"research": {"arguments": args}}],
        code=422,
    )
    assert response["code"] == "gpu_probe_reserved"
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs").fetchone()


@pytest.mark.parametrize("pinned", [True, False])
def test_t13_legacy_probe_argument_depends_on_the_entry_hash(lab, pinned):
    from airm.catalog import Specification, register_root
    from tests.test_gpu_plans import ROOT

    src = lab.path / "legacy"
    src.mkdir()
    (src / "main.py").write_bytes((ROOT / "adapter.py").read_bytes() if pinned else b"print(42)\n")
    spec = Specification(
        name="legacy",
        root=str(src),
        files=["main.py"],
        entry="main.py",
        parameters={"phase": ["probe", "train"], "mb": [4], "ga": [4]},
    )
    project = lab.pc.register(register_root(lab.store, spec))
    rev = lab.pc.revision(project)
    p = lab.pc.view(project)["project"]
    row = {
        "device": "cpu",
        "name": "legacy",
        "revision_id": rev,
        "seed": 1,
        "form_version": 1,
        "parameters": {"phase": "probe", "mb": 4, "ga": 4},
    }
    receipt = lab.pc.post(
        "/projects/" + project + "/batches",
        p["version"],
        title="old form",
        scope_hash=p["scope_hash"],
        conditions=[row],
        code=422 if pinned else 201,
    )
    if pinned:
        assert receipt["code"] == "gpu_probe_reserved"
    with lab.store.tx() as db:
        assert db.execute("SELECT count(*) AS n FROM runs").fetchone()["n"] == (0 if pinned else 1)


def test_t11_expired_window_restarts_input_verification(lab, monkeypatch):
    rig = Rig(lab, monkeypatch)
    rig.s.gpu.advance()
    for entry in rig.s.gpu.windows[rig.key]:
        entry["stamp"] -= 4_000_000_000
    (lab.path / "masked" / "adapter.py").write_text("# changed after one reading")
    for _ in range(3):
        rig.s.gpu.advance()
        with rig.store.tx(True) as db:
            db.execute("UPDATE gpu_plans SET next_check_at=1 WHERE state='waiting'")
    p = rig.view()
    assert p["state"] == "review" and p["issued"] == 0 and len(rig.starts) == 0


def test_t11_input_change_and_window_expiry_during_probe(lab, monkeypatch):
    import time

    rig = Rig(lab, monkeypatch)
    ns = time.monotonic_ns
    moment = ns()
    monkeypatch.setattr(time, "monotonic_ns", lambda: moment)
    rig.s.gpu.advance()
    (lab.path / "masked" / "adapter.py").write_text("# changed")
    moment += 2_900_000_000

    def query(*args, **kw):
        nonlocal moment
        moment += 200_000_000
        return rig.read(*args, **kw)

    monkeypatch.setattr(devices, "probe", query)
    for _ in range(5):
        rig.s.gpu.advance()
        with rig.store.tx(True) as db:
            db.execute("UPDATE gpu_plans SET next_check_at=1 WHERE state='waiting'")
    assert (rig.view()["issued"], rig.view()["state"]) == (0, "review")


def test_t12_slow_device_window_yields_to_the_next_plan(lab, monkeypatch):
    import time

    rig = Rig(lab, monkeypatch)
    moment = time.monotonic_ns()
    monkeypatch.setattr(time, "monotonic_ns", lambda: moment)
    for _ in range(4):
        moment += 1_600_000_000
        rig.s.gpu.advance()
    assert rig.view()["state"] == "waiting" and not rig.view()["attempts"]
    other = draft(lab, rig.p, rig.row, rig.profile)
    decision(lab.pc, other, code=202)
    for _ in range(3):
        moment += 300_000_000
        rig.s.gpu.advance()
    assert lab.phone.get("/gpu-plans/" + other["gpu_plan_id"])["issued"] == 1
    assert rig.view()["issued"] == 0


def test_t11_sustained_recovery_uses_three_fresh_samples(lab, monkeypatch):
    import time

    rig = Rig(lab, monkeypatch)
    moment = time.monotonic_ns()
    monkeypatch.setattr(time, "monotonic_ns", lambda: moment)
    rig.device.update(free_bytes=0)
    rig.s.gpu.advance()
    assert rig.view()["state"] == "waiting"
    with rig.store.tx(True) as db:
        db.execute("UPDATE gpu_plans SET next_check_at=1")
    rig.device.update(free_bytes=6000 * MIB)
    for _ in range(3):
        moment += 1_200_000_000
        rig.s.gpu.advance()
    p = rig.view()
    assert p["issued"] == 1
    assert [h["state"] for h in p["history"]][-3:] == ["waiting", "pending", "active"]


@pytest.mark.parametrize("paused", [False, True])
def test_t10_stopped_child_cost_notifies_both_views(lab, monkeypatch, paused):
    from airm.db import seq

    rig = Rig(lab, monkeypatch)
    for _ in range(3):
        rig.s.gpu.advance()
    p = rig.view()
    decision(lab.pc, p, "stop", code=200)
    before = rig.view()
    with rig.store.tx(True) as db:
        db.execute("UPDATE control SET paused=?", (paused,))
        key = seq(db)
    assert not before["cost"]["closed"] and not rig.starts
    rig.s.tick()
    with rig.store.tx() as db:
        assert seq(db) > key
        last = seq(db)
    for view in (lab.pc, lab.phone):
        status = view.view(p["project_id"])["project"]["gpu_plans"]["plans"][0]
        assert status["cost"]["closed"] and status["attempts"][0]["verdict"] == "failed"
        assert status["version"] == before["version"]
    rig.s.tick()
    with rig.store.tx() as db:
        assert seq(db) == last
    assert not rig.starts


def _capacity_rig(lab, monkeypatch, cap):
    """Lower per-run caps against a synthetic 8-GiB device. No real allocations."""
    from tests.test_gpu_plans import ROOT

    shape = decode((ROOT / "profile.example.json").read_bytes())["shape"]
    shape["tensors"] = [{"start": 0, "end": 1, "dtype": "fp32", "elements": 410 * MIB // 4}]

    rig = Rig(lab, monkeypatch, profile={"shape": shape}, vram_limit_mib=cap)
    assert rig.device["total_bytes"] == 8192 * MIB
    return rig


def _restart_after_pressure(rig, monkeypatch, *, action=None):
    from tests.test_gpu_recovery import advance_clock

    rig.run(until=lambda p: p["issued"] == 1)
    rig.device.update(state="busy", compute={"123": 5120 * MIB}, free_bytes=1500 * MIB)
    plan = rig.run(until=lambda p: p["state"] == "waiting")
    assert plan["issued"] == len(rig.starts) == 1 and plan["reason"] == "insufficient_memory"
    assert plan["attempts"][0]["verdict"] == "passed"
    if action == "stop":
        decision(rig.lab.pc, plan, "stop", code=200)

    # Lose the in-memory admission samples as well as the competing load.
    rig.s = scheduler.Scheduler(rig.store)
    rig.device.update(state="idle", compute={}, free_bytes=7000 * MIB)
    advance_clock(monkeypatch, 2)
    if action == "expired":
        advance_clock(monkeypatch, plan["policy"]["valid_for_s"] + 1, wall=False)
    return plan


@pytest.mark.parametrize("cap,external", [(810, False), (480, False), (810, True)])
def test_t07_t11_t16_constrained_8gb_search_keeps_one_pair_or_none(lab, monkeypatch, cap, external):
    rig = _capacity_rig(lab, monkeypatch, cap)
    if cap == 480:
        plan = rig.run()
        assert plan["state"] == "review" and plan["reason"] == "gpu_limit"
        assert not plan["attempts"] and not rig.starts
        return
    if external:
        plan = _restart_after_pressure(rig, monkeypatch)
        before = rig.probes
        resumed = rig.run(until=lambda current: current["issued"] == 2)
        assert resumed["gpu_plan_id"] == plan["gpu_plan_id"] and rig.probes >= before + 3
        assert resumed["attempts"][0]["run_id"] == plan["attempts"][0]["run_id"]
    plan = rig.run()
    entries = plan["attempts"]
    assert plan["requested"]["parameters"]["mb"] == 4
    assert plan["state"] == "completed" and len(rig.starts) == 2
    assert [a["purpose"] for a in entries] == ["probe", "train"]
    for a in entries:
        selection = a["selection"]
        assert selection["pair"] == [1, 16]
        assert selection["budget"]["capacity_b"] == cap * MIB
        assert selection["budget"]["source"] == "simulated"
    assert entries[1]["selection"]["prediction"]["upper_b"] == 768 * MIB
    assert entries[1]["selection"]["prediction"]["probe_id"] == entries[0]["run_id"]
    assert [a["run_id"] for a in entries] == rig.starts and len(set(rig.starts)) == 2
    with lab.store.tx() as db:
        gpu_plans.check_records(db)
        assert not jobs.slot(db)["run_id"]


@pytest.mark.parametrize("action,reason", [("expired", "gpu_expired"), ("stop", "gpu_user_stop")])
def test_t10_t16_release_cannot_reactivate_authority(lab, monkeypatch, action, reason):
    rig = _capacity_rig(lab, monkeypatch, 810)
    waiting = _restart_after_pressure(rig, monkeypatch, action=action)
    for _ in range(5):
        rig.s.tick()
    plan = rig.view()
    assert plan["state"] == "stopped" and plan["reason"] == reason
    assert plan["gpu_plan_id"] == waiting["gpu_plan_id"] and plan["issued"] == 1
    assert (
        [a["run_id"] for a in plan["attempts"]] == rig.starts == [waiting["attempts"][0]["run_id"]]
    )
    with lab.store.tx() as db:
        gpu_plans.check_records(db)
        assert not jobs.slot(db)["run_id"]
