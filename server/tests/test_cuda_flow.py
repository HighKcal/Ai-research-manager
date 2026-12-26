"""Mock NVML, service and framework interfaces. No CUDA, network or hardware evidence."""

import time

import pytest

from airm import devices, gpu_meter, gpu_plans, jobs, results, scheduler, supervisor
from airm.common import encode, fingerprint, now
from tests import test_gpu_queue as queue
from tests.test_cuda_boundary import payload, publish
from tests.test_gpu_plans import AUTO, example
from tests.test_gpu_profile import MIB, TICK, prepare_streams
from tests.test_gpu_quota import limits
from tests.test_gpu_reports import simulated_report
from tests.test_training import IDLE


class Synthetic(queue.Rig):
    """Feed physical-format envelopes from test doubles only, through the real collector."""

    def __init__(self, lab, patch, action):
        self.patch = patch
        self.action = action
        self.clock = time.monotonic_ns()
        stop = action == "save"
        pairs = [[1, 16]] if stop else [[1, 16], [16, 1]]
        props = {
            "level": "L2" if action == "select" else "L3",
            "cuda_trial": gpu_meter.TRIAL,
            "pairs": pairs,
            "restart": "none" if action == "select" else "checkpoint",
            "ram_b": 3072 * MIB,
        }
        policy = AUTO | {
            "pairs": pairs,
            "max_probes": len(pairs),
            "headroom_mib": 1536,
            "probe_timeout_s": 40,
            "max_extra_runs": int(stop),
            "reuse": "checkpoint" if stop else "none",
            "valid_for_s": 300,
            "probe_total_s": 200,
        }
        if action != "select":
            policy.update(online_change=True, cuda_control="trial_reserve")
        fake = IDLE | {
            "device_count": 1,
            "graphics": [],
            "temperature_c": 43,
            "utilization_percent": 8,
            "total_bytes": 8192 * MIB,
            "free_bytes": 6800 * MIB,
            "source": "measured",
        }

        def registration(lab, patch, **kw):
            p, row, profile = example(lab, patch, **kw)
            row.update(
                seed="123",
                parameters={"mb": 1, "ga": 16, "phase": "train"},
                research={k: v for k, v in limits().items() if k != "sharing"},
            )
            patch.setattr(devices, "probe", lambda *args, **kw: fake.copy())
            return p, row, profile

        patch.setattr(queue, "example", registration)
        super().__init__(lab, patch, policy=policy, profile=props)
        self.device = fake
        patch.setattr(
            gpu_meter, "preflight", lambda path, p: {"readings": [fake.copy() for i in range(5)]}
        )

    def artifacts(self, row, out, online, stop):
        """Construct a test-double envelope without invoking any research interpreter."""
        tag = row["plan"]["gpu"]
        mb = row["plan"]["parameters"]["mb"]
        report, steps = simulated_report(
            row,
            out,
            peak=34 * MIB,
            elapsed=5 if mb > 1 else 20,
            stop=stop,
            shrink_after=1 if online and not stop else None,
        )
        resume = tag["purpose"] == "resume"
        report.update(
            initial_hash=fingerprint([0.0] * 4 if resume else "initial"),
            input_hashes=[fingerprint(i) for i in range(4 if resume else 0, report["updates"])],
        )
        return report, steps, 1.0

    def payload(self, store, r, properties, folder, actual, trial):
        prepare_streams(folder)
        rid = r["run_id"]
        assert rid not in self.starts
        with store.tx(True) as db:
            row = supervisor.consume(db, rid, r["token"], properties, actual, trial)
        self.starts.append(rid)
        ids = {k: row[k] for k in ("boot", "invocation", "run_id", "cgroup")}
        start = {
            "pid": 101,
            "pid_ticks": 8,
            "ns_pid": 2,
            "started_at": now(),
            "started_ns": self.clock,
        }
        supervisor.save(folder, "start.json", ids | start)
        with store.tx(True) as db:
            row = jobs.update(db, row, "running", **start)
        plan = row["plan"]
        tag = plan["gpu"]
        online = tag.get("online")
        stop = bool(online and self.action == "save")
        out = folder / "out"
        report, steps, score = self.artifacts(row, out, online, stop)
        frames = payload(row, steps)
        for i, f in enumerate(frames):
            f["gpu"].update(driver=self.device["driver"], admission="available")
            f["mono_ns"] += self.clock
            f["meter"]["ended_ns"] += self.clock
            if edge := f["meter"].get("edge"):
                edge[3] += self.clock
                edge[2] = edge[3] - (1 if i == 2 else int(steps[i - 3]["elapsed_ms"] * 1e6))
        edges = [f["meter"]["edge"] for f in frames if "edge" in f["meter"]]
        resume = tag["purpose"] == "resume"
        report.update(allocator_b=2048 * MIB, edges=edges)
        if resume:
            report["restored_state_hash"] = actual["resume"]["files"]["state.json"]
        if online:
            n = 4 if stop else 1
            with self.patch.context() as local:
                # The supervisor has already created the per-service directory.
                assert not list((folder / "control").iterdir())
                assert publish(local, folder, row, frames) == n + 3
            steps[n + 1]["received_ns"] = frames[n + 3]["meter"]["ended_ns"] + 20
            (out / "airm-steps.jsonl").write_text("".join(encode(x) + "\n" for x in steps))
        (out / "airm-report.json").write_text(encode(report))
        if tag["purpose"] != "probe" and not stop:
            supervisor.save(
                out,
                "metrics.json",
                {
                    "schema": 1,
                    "run_id": rid,
                    "observations": [plan["evaluation"] | {"value": score, "source": "measured"}],
                },
            )
        (folder / "resources.jsonl").write_text("".join(encode(x) + "\n" for x in frames))
        end = {
            "ended_ns": frames[-2]["mono_ns"] + 100,
            "ended_at": now(),
            "exit_code": 75 if stop else 0,
            "signal": None,
        }
        supervisor.save(folder, "end.json", ids | end)
        self.clock = end["ended_ns"] + TICK
        files = results.inventory(out, large=True)[0]
        with store.tx(True) as db:
            jobs.update(
                db,
                row,
                "finalizing",
                **end,
                provisional_json=encode(files),
                reason="exit_75" if stop else None,
            )


@pytest.mark.parametrize("action", ["save", "shrink", "select"])
def test_t17_t18_replay_to_collector_and_check_history(lab, monkeypatch, action):
    rig = Synthetic(lab, monkeypatch, action)
    result = rig.run()
    assert result["state"] == "completed", (
        result["reason"],
        [
            (a["purpose"], a["state"], a["reason"], a["verdict"], a["measurement"])
            for a in result["attempts"]
        ],
    )
    assert result["issued"] == len(set(rig.starts)) == len(rig.starts) == 3
    rows = result["attempts"]
    if action == "save":
        assert rows[1]["measurement"]["control"]["ack"]["after_update"] == 4
        assert rows[2]["measurement"]["combined"]["tokens"] == 1349
        assert rows[2]["measurement"]["combined"]["resume_first_ms"] == 20
        assert [r["measurement"]["tokens"] for r in rows] == [375, 496, 853]
        assert [r["measurement"]["timed_units"] for r in rows] == [290, 411, 853]
    if action == "shrink":
        assert rows[2]["measurement"]["control"]["ack"]["after_update"] == 1
        assert rows[2]["measurement"]["segments"][-1]["pair"] == [1, 16]
    for _ in range(2):
        scheduler.Scheduler(lab.store).tick()
    assert len(rig.starts) == 3 and not rig.services
    with lab.store.tx() as db:
        gpu_plans.check_records(db)
        assert not jobs.slot(db)["run_id"]


@pytest.mark.parametrize("action", ["save", "retry", "select"])
def test_t13_t17_effective_rate_counts_only_final_work_over_all_costs(action):
    def attempt(n, purpose, verdict, tokens):
        return {
            "purpose": purpose,
            "verdict": verdict,
            "issued_at": n + 100,
            "issued_mono_ns": (n + 100) * 10**6,
            "started_ns": (n + 300) * 10**6,
            "ended_ns": (n + 800) * 10**6 + 250000,
            "boot": "same",
            "consumed_at": n + 200,
            "started_at": n + 300,
            "ended_at": n + 800,
            "cleaned_at": n + 900,
            "processed_at": n + 950,
            "measurement": {
                "source": "measured",
                "duration_ms": 500.25,
                "tokens": tokens,
                "report_status": "failed"
                if verdict == "failed"
                else "checkpoint_exit"
                if verdict == "checkpoint_exit"
                else "verified",
                "failure": {"class": "cuda_oom_confirmed", "reducible": True}
                if verdict == "failed"
                else None,
            },
        }

    rows = [attempt(0, "probe", "passed", 375)]
    if action == "save":
        rows.append(attempt(1000, "train", "checkpoint_exit", 496))
        rows.append(attempt(2000, "resume", "completed", 853))
        rows[-1]["measurement"]["combined"] = {"tokens": 1349}
    elif action == "retry":
        rows.append(attempt(1000, "train", "failed", None))
        rows.append(attempt(2000, "retry", "completed", 1349))
    else:
        rows.append(attempt(1000, "probe", "passed", 375))
        rows.append(attempt(2000, "train", "completed", 1349))

    def rate(attempts, start, end):
        plan = {"accepted_at": start, "accepted_mono_ns": 50 * 10**6, "accepted_boot": "same"}
        return gpu_plans.effective_rate(attempts, plan, end)

    assert rate(rows, 50, 4050) == {"tokens": 1349, "tokens_per_second": 1349 / 4}
    assert rate(rows, 50, 2949) is None
    assert rate(rows, 50, 50) is None
    assert rate(rows, 101, 4050) is None
    assert rate(rows[:-1], 50, 4050) is None
    first = rows[0]
    assert rate([first | {"verdict": "unverified"}, *rows[1:]], 50, 4050) is None
    shifted = [first] + [
        {k: (v + 60000 if k.endswith("_at") else v) for k, v in r.items()} for r in rows[1:]
    ]
    assert rate(shifted, 50, 64050) is None
    for change in (
        {"cleaned_at": None},
        {"started_at": 199},
        {"ended_at": 805},
        {"processed_at": 1199},
        {"boot": "other"},
        {"issued_mono_ns": None},
        {"started_ns": 10**9},
        {"ended_ns": 123},
    ):
        assert rate([first | change, *rows[1:]], 50, 4050) is None
    for change in (
        {"source": "simulated"},
        {"duration_ms": None},
        {"tokens": None},
        {"report_status": "unverified"},
    ):
        invalid = first | {"measurement": first["measurement"] | change}
        assert rate([invalid, *rows[1:]], 50, 4050) is None
    if action == "save":
        rows[-1]["measurement"]["combined"] = None
    else:
        rows[-1]["measurement"]["tokens"] = None
    assert rate(rows, 50, 4050) is None
