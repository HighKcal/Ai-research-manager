"""CPU output, then a separate mock of the device and service interfaces. No CUDA."""

import math
import shutil
import struct
import subprocess
import time

import pytest
from test_gpu_adapter import ROOT, cpu_case, run_cpu

from airm import (
    gpu_meter,
    gpu_plans,
    gpu_queue,
    gpu_recovery,
    gpu_reports,
    jobs,
    results,
    scheduler,
)
from airm.common import Problem, decode, digest, encode, fingerprint
from tests import test_gpu_queue as queue
from tests.test_cuda_flow import Synthetic
from tests.test_gpu_transformer import DEVICE, MIB, POLICY, example


def transformer_case(root, micro, phase):
    out, row, env, args = cpu_case(root, phase)
    p = decode((ROOT / "transformer.project.json").read_bytes())
    profile = decode((ROOT / "transformer.profile.json").read_bytes())
    plan = row["plan"]
    ga = 32 // micro
    plan["parameters"].update(mb=micro, ga=ga)
    plan["evaluation"] = p["evaluation"] | {"dataset": p["dataset"], "split": p["split"]}
    plan["seed"] = "179"
    plan["gpu"].update(level="L2", adapter=profile["adapter"])
    row["plan_hash"] = fingerprint(plan)
    spec = decode(env["AIRM_GPU_SPEC"]) | {
        "pair": [micro, ga],
        "adapter": profile["adapter"],
        "plan_hash": row["plan_hash"],
    }
    env.update(
        AIRM_SEED="179", AIRM_EVALUATION=encode(plan["evaluation"]), AIRM_GPU_SPEC=encode(spec)
    )
    args[2] = str(ROOT / "transformer.py")
    args[4], args[6] = str(micro), str(ga)
    return out, row, env, args


def execute(root, micro, phase):
    out, row, env, args = transformer_case(root, micro, phase)
    row["started_ns"] = time.monotonic_ns()
    run_cpu(out, env, args)
    row["ended_ns"] = time.monotonic_ns()
    return out, row


@pytest.fixture(scope="module")
def cpu_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("original_t23")
    return {(m, p): execute(root, m, p) for m in (32, 8) for p in ("probe", "train")}


def test_t08_t11_t23_all_four_buckets_and_original_t23_partition(cpu_runs):
    by_count = {}
    for micro in (32, 8):
        for phase, count in (("probe", 4), ("train", 8)):
            out, row = cpu_runs[micro, phase]
            files = results.inventory(out, large=True)[0]
            checked = gpu_reports.check(row, out, files)
            assert checked["status"] == "verified"
            assert checked["timed_units"] == count // 4 * 32256 - 12288
            report = decode((out / "airm-report.json").read_bytes())
            assert report["actual_config"]["pair"] == [micro, 32 // micro]
            assert report["actual_config"]["trainable"] == 249616
            assert report["actual_config"]["backend"] == report["device"] == "cpu"
            assert report["samples"] == count * 32 and report["updates"] == count
            assert report["tokens"] == count // 4 * 32256
            assert report["allocated_peak_b"] is report["reserved_peak_b"] is None
            assert "edges" not in report and "allocator_b" not in report
            steps = [decode(line) for line in (out / "airm-steps.jsonl").read_bytes().splitlines()]
            assert [s["phase"] for s in steps] == ["load", "warmup"] + ["update"] * (count - 1) + [
                "validation",
                "save",
            ]
            work = steps[1 : count + 1]
            assert [s["shape_bucket"] for s in work] == [384, 384, 288, 192] * (count // 4)
            assert [s["valid_units"] for s in work] == [12288, 7680, 6912, 5376] * (count // 4)
            assert steps[-2]["valid_units"] == 7680
            losses = [s["loss"] / s["valid_units"] for s in work]
            weights = (out / "weights.f32").read_bytes()
            model = decode((out / "model.json").read_bytes())
            assert len(weights) == 4 * 249616 and digest(weights) == model["weights_sha256"]
            assert fingerprint(model) == report["model_hash"] and model["denominator"] == 7680
            # Frozen on the original T23 model with the same input prefix and evaluation.
            assert math.isclose(
                model["loss"], 2.90733267 if count == 4 else 2.73580659, rel_tol=1e-5, abs_tol=1e-5
            )
            assert (out / "metrics.json").exists() == (phase == "train")
            if phase == "train":
                assert (
                    decode((out / "metrics.json").read_bytes())["observations"][0]["value"]
                    == model["loss"]
                )
                old = by_count[4][0]
                assert (
                    old["initial_hash"] == report["initial_hash"]
                    and old["input_hashes"] == report["input_hashes"][:4]
                )
            if micro == 32:
                by_count[count] = (report, losses, weights)
            else:
                other, values, original = by_count[count]
                for k in ("initial_hash", "input_hashes", "tokens", "samples"):
                    assert other[k] == report[k]
                assert losses == pytest.approx(values, abs=1e-5, rel=1e-5)
                assert all(
                    math.isclose(x, y, abs_tol=1e-5, rel_tol=1e-5)
                    for (x,), (y,) in zip(
                        struct.iter_unpack("<f", original),
                        struct.iter_unpack("<f", weights),
                        strict=True,
                    )
                )


@pytest.mark.parametrize(
    "bad",
    ["manual", "phase", "checkpoint", "time", "backend", "seed", "pair", "schema", "evaluation"],
)
def test_t13_t23_deny_unmatched_or_unmonitored_transformer(tmp_path, bad):
    out, _, env, args = transformer_case(tmp_path, 32, "probe")
    spec = decode(env["AIRM_GPU_SPEC"])
    if bad == "manual":
        del env["AIRM_GPU_SPEC"]
    elif bad == "phase":
        args[-1] = "train"
    elif bad == "time":
        env.update(AIRM_BACKEND="cuda", AIRM_TIMEOUT_S="120")
        env["AIRM_GPU_SPEC"] = encode(spec | {"cuda_trial": "bounded-v1"})
    elif bad == "backend":
        env["AIRM_BACKEND"] = "cuda"
    elif bad == "seed":
        env["AIRM_SEED"] = "123"
    elif bad == "evaluation":
        env["AIRM_EVALUATION"] = "{}"
    else:
        env["AIRM_GPU_SPEC"] = encode(
            spec | {bad: {"schema": True, "pair": [32, True], "checkpoint": {}}[bad]}
        )
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    rejected = subprocess.run(args, env=env, cwd=out, timeout=4, capture_output=True, check=False)
    assert rejected.returncode == 2
    assert (b"isolated and monitored" if bad == "time" else b"T23") in rejected.stderr
    assert not list(out.iterdir())


@pytest.mark.parametrize(
    "bad",
    [
        "weights",
        "probe_weights",
        "swapped_head",
        "input",
        "profile",
        "sample",
        "length",
        "mask",
        "loss",
        "validation",
        "score",
        "nan",
        "probe_metric",
        "control",
    ],
)
def test_t11_t23_inconsistent_transformer_observation_fails_closed(tmp_path, cpu_runs, bad):
    base, row = cpu_runs[32, "probe" if bad == "probe_metric" else "train"]
    out = shutil.copytree(base, tmp_path / "copy")
    report = decode((out / "airm-report.json").read_bytes())
    steps = [decode(s) for s in (out / "airm-steps.jsonl").read_bytes().splitlines()]
    model = decode((out / "model.json").read_bytes())
    if bad == "weights":
        model["weights_sha256"] = "a" * 64
    if bad in ("probe_weights", "swapped_head"):
        probe = cpu_runs[32, "probe"][0]
        before = (probe / "weights.f32").read_bytes()
        path = out / "weights.f32"
        path.write_bytes(
            before
            if bad == "probe_weights"
            else path.read_bytes()[: -1552 * 4] + before[-1552 * 4 :]
        )
        model["weights_sha256"] = digest(path.read_bytes())
    if bad == "input":
        report["input_hashes"][-1] = "b" * 64
    if bad == "profile":
        report["actual_config"]["lr"] = 0.3
    if bad == "sample":
        steps[1]["sample_hash"], steps[2]["sample_hash"] = (
            steps[2]["sample_hash"],
            steps[1]["sample_hash"],
        )
    if bad == "length":
        steps[4]["shape_bucket"] = 384
    if bad == "mask":
        steps[4]["valid_units"] += 1
        report["tokens"] += 1
    if bad == "loss":
        steps[1]["loss"] = 100.0
    if bad == "validation":
        model["denominator"] = 1024
    if bad == "score":
        model["loss"] = 0.123
    if bad == "nan":
        blob = out / "weights.f32"
        blob.write_bytes(struct.pack("<f", math.nan) + blob.read_bytes()[4:])
        model["weights_sha256"] = digest(blob.read_bytes())
    if bad == "probe_metric":
        (out / "metrics.json").write_text("{}")
    if bad == "control":
        report["segments"] = []
    report["model_hash"] = fingerprint(model)
    (out / "model.json").write_text(encode(model))
    (out / "airm-report.json").write_text(encode(report))
    (out / "airm-steps.jsonl").write_text("".join(encode(s) + "\n" for s in steps))
    with pytest.raises(Problem):
        gpu_reports.check(row, out, results.inventory(out, large=True)[0])


class TransformerRig(Synthetic):
    """Mock the driver and worker around known CPU test vectors, never rewrite those runs."""

    def __init__(self, lab, patch, examples, damage, policy=POLICY):
        self.patch = patch
        self.action = "transformer"
        self.clock = time.monotonic_ns()
        self.examples = examples
        self.corrupt = damage
        patch.setattr(queue, "example", example)
        queue.Rig.__init__(self, lab, patch, policy=policy)
        self.device = DEVICE.copy()
        patch.setattr(
            gpu_meter,
            "preflight",
            lambda path, p: {"readings": [self.device.copy() for _ in range(5)]},
        )

    def artifacts(self, row, out, online, stop):
        assert not online and not stop
        spec = gpu_reports.spec(row)
        assert spec == decode(row["actual"]["env"]["AIRM_GPU_SPEC"])
        m = spec["pair"][0]
        src, _ = self.examples[m, spec["purpose"]]
        base = decode((src / "airm-report.json").read_bytes())
        model = decode((src / "model.json").read_bytes())
        for name in ("weights.f32", "model.json"):
            shutil.copyfile(src / name, out / name)
        identity = {"run_id": row["run_id"], "plan_hash": row["plan_hash"]}
        # The larger mock is faster but reserves more. A memory goal must choose 8x4.
        allocation = {
            "allocated_peak_b": (240 if m == 8 else 590) * MIB,
            "reserved_peak_b": (260 if m == 8 else 640) * MIB,
        }
        report = (
            base
            | identity
            | allocation
            | {
                "framework": {"name": "torch", "version": "2.16.0+cu132"},
                "actual_config": base["actual_config"] | {"backend": "cuda"},
                "device": row["plan"]["gpu_uuid"],
            }
        )
        steps = [
            decode(s) | identity | allocation | {"elapsed_ms": 25 if m == 8 else 5}
            for s in (src / "airm-steps.jsonl").read_bytes().splitlines()
        ]
        if self.corrupt and spec["ordinal"] == 2:
            report["input_hashes"][-1] = "0" * 64
        (out / "airm-steps.jsonl").write_text("".join(encode(s) + "\n" for s in steps))
        return report, steps, model["loss"]


@pytest.mark.parametrize("damaged", [False, True])
def test_t11_t12_t23_mock_selection_and_new_body(lab, monkeypatch, cpu_runs, damaged):
    rig = TransformerRig(lab, monkeypatch, cpu_runs, damaged)
    result = rig.run()
    rows = result["attempts"]
    assert result["state"] == ("review" if damaged else "completed"), (result["reason"], rows)
    assert len(set(rig.starts)) == len(rig.starts) == (2 if damaged else 3)
    assert [r["selection"]["pair"] for r in rows[:2]] == [[8, 4], [32, 1]]
    assert all(r["purpose"] == "probe" for r in rows[:2])
    if damaged:
        assert rows[1]["verdict"] == "unverified"
    else:
        assert [r["verdict"] for r in rows] == ["passed", "passed", "completed"]
        pick = rows[2]["selection"]
        assert pick["pair"] == [8, 4] and pick["reason"] == "headroom"
        assert pick["prediction"]["probe_id"] == rows[0]["run_id"]
        assert pick["estimated_s"] == pytest.approx([64512 / (19968 / 0.075) + 0.05] * 2)
    for _ in range(2):
        scheduler.Scheduler(lab.store).tick()
    assert not rig.services and len(rig.starts) == len(rows)
    with lab.store.tx() as db:
        gpu_plans.check_records(db)
        assert not jobs.slot(db)["run_id"]


@pytest.mark.parametrize(("free_mib", "winner"), [(6800, 1), (5800, 0), (5119, None)])
def test_t11_t23_speed_ranks_only_probes_that_still_fit_on_an_8gib_device(
    lab, monkeypatch, cpu_runs, free_mib, winner
):
    from cuda_evidence import verify_transformer_choice

    # Reserve extra headroom to model pressure without consuming physical memory.
    policy = POLICY | {"goal": "throughput", "headroom_mib": 5100}
    rig = TransformerRig(lab, monkeypatch, cpu_runs, False, policy)
    rig.run(until=lambda p: p["issued"] == 2 and p["attempts"][1]["processed_at"])
    assert rig.device["total_bytes"] == 8192 * MIB
    rig.device.update(free_bytes=free_mib * MIB)
    if winner is None:
        held = rig.run(until=lambda p: p["state"] == "waiting")
        assert held["reason"] == "insufficient_memory"
        assert len(rig.starts) == held["issued"] == 2 and not rig.services
        with lab.store.tx() as db:
            assert not jobs.slot(db)["run_id"]
        return
    plan = rig.run()
    assert plan["state"] == "completed"
    probes = plan["attempts"][:2]
    assert [a["purpose"] for a in probes] == ["probe", "probe"]
    assert [a["verdict"] for a in probes] == ["passed", "passed"]
    assert [a["selection"]["pair"] for a in probes] == [[8, 4], [32, 1]]
    a, b = (r["measurement"] for r in probes)
    assert b["throughput"] > a["throughput"] / 0.95
    assert b["peak_b"] > a["peak_b"]
    run = plan["attempts"][2]
    assert run["purpose"] == "train" and run["verdict"] == "completed"
    assert run["selection"]["reason"] == "throughput"
    assert run["selection"]["pair"] == probes[winner]["selection"]["pair"]
    assert run["selection"]["prediction"]["probe_id"] == probes[winner]["run_id"]
    cap = (free_mib - 5100) * MIB
    assert run["selection"]["required_b"] <= run["selection"]["budget"]["capacity_b"] == cap
    verify_transformer_choice(plan["attempts"], speed=True)
    if winner == 0:
        assert b["peak_b"] + 256 * MIB > cap
        # A larger budget would make the faster probe eligible again.
        wrong = {"capacity_b": 1700 * MIB, "free_b": 6800 * MIB}
    else:
        wrong = {"capacity_b": 700 * MIB, "free_b": 5800 * MIB}
        tied = probes[0] | {"measurement": a | {"throughput": b["throughput"] * 0.95}}
        with pytest.raises(Problem, match="trial_transformer"):
            verify_transformer_choice([tied, probes[1], run], speed=True)
    altered = run | {"selection": run["selection"] | {"budget": run["selection"]["budget"] | wrong}}
    with pytest.raises(Problem, match="trial_transformer"):
        verify_transformer_choice([*probes, altered], speed=True)
    assert len(set(rig.starts)) == len(rig.starts) == 3 and not rig.services
    with lab.store.tx() as db:
        gpu_plans.check_records(db)
        assert not jobs.slot(db)["run_id"]


def test_t11_t12_t21_changed_probe_export_blocks_further_issues(lab, monkeypatch, cpu_runs):
    rig = TransformerRig(lab, monkeypatch, cpu_runs, False)
    p = rig.run(until=lambda p: p["issued"] == 1 and p["attempts"][0]["processed_at"])
    rid = p["attempts"][0]["run_id"]
    assert p["attempts"][0]["verdict"] == "passed"
    with lab.store.tx() as db:
        previous = gpu_queue.outcomes(db, rig.key)
    weights = lab.store.root / "runs" / rid / "out" / "weights.f32"
    assert previous[0]["support"]["hashes"]["out/weights.f32"] == digest(weights.read_bytes())
    assert gpu_recovery.verify_files(lab.store, previous)
    # Keep the length, replace the first FP32 word in this disposable export.
    weights.chmod(0o600)
    raw = weights.read_bytes()
    weights.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(Problem, match="gpu_recovery_proof"):
        gpu_recovery.verify_files(lab.store, previous)
    result = rig.run()
    assert result["state"] == "review" and result["reason"] == "gpu_recovery_proof"
    assert result["issued"] == len(rig.starts) == 1 and not rig.services
    with lab.store.tx(True) as db:
        gpu_plans.check_records(db)
        assert (
            db.execute(
                "UPDATE artifacts SET sha256=? WHERE name='weights.f32' AND run_id=?",
                (digest(weights.read_bytes()), rid),
            ).rowcount
            == 1
        )
        with pytest.raises(Problem, match="archive_gpu_report"):
            gpu_plans.check_records(db)


@pytest.mark.parametrize("error", ["none", "sign", "order", "weights", "probe_weights", "correct"])
def test_t23_final_pc_readback_checks_every_export_and_the_sign_of_small_deltas(
    lab, monkeypatch, cpu_runs, error
):
    from decimal import Decimal

    from cuda_evidence import quality, transformer_export

    responses = {}
    for micro, key, purpose in [
        (32, "base", "train"),
        (8, "chosen", "train"),
        (8, "small", "probe"),
        (32, "large", "probe"),
    ]:
        root, row = cpu_runs[micro, purpose]
        out = shutil.copytree(root, lab.store.root / "runs" / key / "out")
        checked = gpu_reports.check(row, out, results.inventory(out, large=True)[0])
        model = decode((out / "model.json").read_bytes())
        if key == "large" and error == "correct":
            model["correct"] += 1
            (out / "model.json").write_text(encode(model))
            checked["model_hash"] = fingerprint(model)
        if (key == "small" and error == "probe_weights") or (
            key == "chosen" and error == "weights"
        ):
            raw = out / "weights.f32"
            data = raw.read_bytes()
            raw.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        if purpose == "probe":
            if (key, error) in {("small", "probe_weights"), ("large", "correct")}:
                with pytest.raises(Problem, match="trial_transformer"):
                    transformer_export(out, checked, 4)
                return
            transformer_export(out, checked, 4)
            continue
        if key == "chosen" and error == "order":
            checked["input_hashes"].reverse()
        responses["/runs/" + key] = {
            "started_ns": 1,
            "ended_ns": 1 + 10_000 * 10**6,
            "gpu_summary": {
                "quality": "complete",
                "run_peak_b": micro * 1024,
                "details": {"duration_ms": 10000, "report": checked},
            },
            "metrics": row["plan"]["evaluation"] | {"value": model["loss"]},
        }

    a, b = [responses["/runs/" + k]["metrics"] for k in ("base", "chosen")]
    change = float(Decimal(str(b["value"])) - Decimal(str(a["value"])))
    if error == "sign":
        change = -change if change else 1e-7
    responses["/compare?baseline_id=base&target_id=chosen&metric=cross_entropy"] = {
        "base": {"run_id": "base", "metrics": a},
        "target": {"run_id": "chosen", "baseline_id": "base", "metrics": b},
        "hypothesis": "unjudged",
        "comparability": "qualified",
        "reason": None,
        "unit": "nats",
        "delta": change,
        "direction": "worse" if change > 0 else "improved" if change < 0 else "equal",
        "resource_delta": {
            "unit": "tokens",
            "run_peak_b": -24 * 1024,
            "duration_ms": 0,
            "throughput": responses["/runs/chosen"]["gpu_summary"]["details"]["report"][
                "throughput"
            ]
            - responses["/runs/base"]["gpu_summary"]["details"]["report"]["throughput"],
        },
    }
    monkeypatch.setattr(lab.pc, "get", responses.__getitem__)
    if error == "none":
        quality(lab, "base", "chosen", transformer=True)
        record = decode((lab.path / "quality.json").read_bytes())
        assert record["maximum_weight_delta"] < 1e-5
    else:
        assert error in ("sign", "weights", "order")
        with pytest.raises(Problem):
            quality(lab, "base", "chosen", transformer=True)


def test_t08_t13_t23_fixed_and_selected_transformer_use_the_real_comparison_api(
    lab, monkeypatch, cpu_runs
):
    from cuda_evidence import quality

    policy = {"mode": "reproduce", "headroom_mib": 1536, "valid_for_s": 300}
    rig = TransformerRig(lab, monkeypatch, cpu_runs, False, policy)
    fixed = rig.run()
    assert fixed["state"] == "completed" and fixed["issued"] == 1
    baseline = fixed["attempts"][0]["run_id"]
    p = lab.pc.view(rig.p["project_id"])["project"]
    rig.d = queue.draft(
        lab, p, rig.row | {"baseline": baseline, "name": "chosen"}, rig.profile, POLICY
    )
    rig.key = rig.d["gpu_plan_id"]
    queue.decision(lab.pc, rig.d, code=202)
    selected = rig.run()
    assert selected["state"] == "completed" and selected["issued"] == 3
    assert len(set(rig.starts)) == len(rig.starts) == 4 and not rig.services
    target = selected["attempts"][-1]["run_id"]
    for trial in selected["attempts"][:2]:
        evidence = lab.pc.get(
            f"/compare?baseline_id={baseline}&target_id={trial['run_id']}&metric=cross_entropy"
        )
        assert evidence["reason"] == "probe" and evidence["delta"] is None
    quality(lab, baseline, target, transformer=True)
    result = decode((lab.path / "comparison.json").read_bytes())
    assert result["comparability"] == "qualified" and result["hypothesis"] == "unjudged"
    left, right = [
        decode((cpu_runs[m, "train"][0] / "model.json").read_bytes())["loss"] for m in (32, 8)
    ]
    assert abs(result["delta"]) < 1e-5
    assert result["direction"] == (
        "improved" if left > right else "worse" if left < right else "equal"
    )
    before, after = result["requested_vs_applied"]
    assert (
        before["applied"]
        == before["requested"]
        == after["requested"]
        == {"mb": 32, "ga": 1, "phase": "train"}
    )
    assert after["applied"] == {"mb": 8, "ga": 4, "phase": "train"}
    source = decode((cpu_runs[32, "train"][0] / "airm-report.json").read_bytes())
    for side in (before, after):
        c = side["controls"]
        assert side["verified"] and c["successful_updates"] == 8
        assert c["scheduler_steps"] == 0 and c["clip"] == "none" and c["token_count"] == 64512
        assert c["order_hash"] == fingerprint(source["input_hashes"])
        assert c["sample_hash"] == fingerprint([source["actual_config"]["training_hash"], 256])
    with lab.store.tx() as db:
        gpu_plans.check_records(db)
        assert not jobs.slot(db)["run_id"]
