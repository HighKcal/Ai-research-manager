"""Self-reports are bound to the frozen files, workload and device. No GPU used."""

from collections import Counter

import pytest

from airm import gpu_reports as reports
from airm import results
from airm.common import PLATFORM, Problem, decode, digest, encode, fingerprint, uid

from .test_training import UUID


def simulated_generation(out, key, spec, config, order, update, tokens, versions):
    folder = out / f"checkpoint-{update:06d}"
    folder.mkdir()
    # The server never decodes or executes a state file.
    raw = b'{"simulation":true}'
    (folder / "state.json").write_bytes(raw)
    sampler = {
        "epoch": 0,
        "order": [i for part in order for i in part],
        "cursor": update * 16,
        "next_sample": order[update][0] if update < 10 else None,
        "workers": 0,
        "prefetch": 0,
    }
    manifest = key | {
        "scope": spec["checkpoint"]["scope"],
        "config_hash": fingerprint(config),
        "framework": {k: versions[k] for k in ("torch", "numpy")},
        "update": update,
        "next_update": update + 1,
        "tokens": tokens,
        "sampler_hash": fingerprint(sampler),
        "files": [
            {
                "name": "state.json",
                "format": "masked-linear-state-v1",
                "size": len(raw),
                "sha256": digest(raw),
            }
        ],
    }
    if spec.get("cuda_trial"):
        manifest.update(weights_hash=fingerprint([0.0] * 4), ema_hash=fingerprint([0.0] * 4))
    (folder / "manifest.json").write_text(encode(manifest))
    return fingerprint(manifest)


def simulated_report(row, out, *, peak=1000, elapsed=1000, stop=False, shrink_after=None):
    """Emit only synthetic adapter output. Independent simulated NVML is still required."""
    spec = reports.spec(row)
    key = {"schema": 1, "run_id": row["run_id"], "plan_hash": row["plan_hash"]}
    config = reports.expected_config(row)
    order = reports.groups(config["seed"])
    cp = spec.get("checkpoint")
    pause_at = 4 if stop else cp["pause_at"] if cp else None
    count = 3 if spec["purpose"] == "probe" else pause_at or 10
    update = 4 if spec["purpose"] == "resume" else 0
    tokens = 0
    for i, samples in enumerate(order[:update]):
        width = 8 if not i else 16
        tokens += width + sum(1 + n % width for n in samples[1:])
    steps = []
    phases = ["load"] + (["warmup"] if update == 0 else []) + ["update"] * (count - max(1, update))
    if cp:
        phases.append("checkpoint")
    if not pause_at:
        phases.extend(["validation", "save"])
    for seq, phase in enumerate(phases, 1):
        width = units = 0
        sample_hash = loss = None
        applies = phase in {"warmup", "update"}
        if applies:
            samples = order[update]
            sample_hash = fingerprint(samples)
            width = 8 if update == 0 else 16
            units = width + sum(1 + i % width for i in samples[1:])
            loss = 1.5
            update += 1
            tokens += units
        if phase == "validation":
            width, units = 16, 256
        steps.append(
            key
            | {
                "seq": seq,
                "phase": phase,
                "update": update,
                "micro": spec["pair"][0],
                "accum": spec["pair"][1],
                "valid_units": units,
                "unit": "tokens",
                "elapsed_ms": elapsed,
                "allocated_peak_b": peak // 2,
                "reserved_peak_b": peak,
                "optimizer_applied": applies,
                "shape_bucket": width,
                "sample_hash": sample_hash,
                "loss": loss,
            }
        )
    model = {"weights": [0.0] * 4, "ema": [0.0] * 4, "update": update}
    manifest = (
        simulated_generation(
            out,
            key,
            spec,
            config,
            order,
            update,
            tokens,
            row["plan"]["environment"]["research"]["versions"],
        )
        if cp
        else None
    )
    report = key | {
        "model_hash": None if pause_at else fingerprint(model),
        "actual_config": config,
        "purpose": spec["purpose"],
        "framework": {"name": "torch", "version": "2.16.0+cu132"},
        "device": row["plan"]["gpu_uuid"],
        "phases": dict(Counter(phases)),
        "last_seq": len(steps),
        "samples": update * 16,
        "tokens": tokens,
        "allocated_peak_b": peak // 2,
        "reserved_peak_b": peak,
        "updates": update,
        "status": "checkpoint_exit" if pause_at else "complete",
        "failure": None,
        "checkpoint_manifest": manifest,
    }
    if stop:
        steps[-1]["control"] = {"seq": 1, "after_update": 4, "applied_update": 4, "reason": None}
    if shrink_after is not None:
        pair = spec["online"]["pair"]
        index = shrink_after + 1
        steps[index]["control"] = {
            "seq": 1,
            "after_update": shrink_after,
            "applied_update": index,
            "reason": None,
        }
        for step in steps[index:]:
            step.update(micro=pair[0], accum=pair[1])
        report["segments"] = [
            {"start": 1, "end": shrink_after, "pair": spec["pair"]},
            {"start": index, "end": 10, "pair": pair},
        ]
    if stop or shrink_after is not None:
        command = next(s for s in steps if "control" in s)
        command["received_ns"] = row["started_ns"] + max(
            900_000_000, round((command["seq"] - 1) * elapsed * 1_000_000) + 1
        )
    if not pause_at:
        (out / "model.json").write_text(encode(model))
    (out / "airm-steps.jsonl").write_text("".join(encode(step) + "\n" for step in steps))
    (out / "airm-report.json").write_text(encode(report))
    return report, steps


def example_row():
    plan = {
        "seed": 1,
        "gpu_uuid": UUID,
        "environment": {"research": {"versions": {"torch": "2.16.0+cu132"}}},
        "research": {"timeout_s": 120},
        "device": "gpu",
        "parameters": {"mb": 4, "ga": 4, "phase": "probe"},
        "gpu": {"purpose": "probe", "ordinal": 1},
    }
    return {
        "plan": plan,
        "run_id": uid(),
        "plan_hash": fingerprint(plan),
        "started_ns": 1,
        "ended_ns": 12_000_000_001,
        "actual": {"device": {"uuid": UUID, "source": "simulated"}},
    }


def test_example_is_a_bound_recipe():
    from airm.catalog import Specification
    from airm.gpu_planner import Profile, validate_bindings

    root = PLATFORM / "configs/gpu"
    cfg = Specification.model_validate(decode((root / "project.example.json").read_bytes()))
    profile = Profile.model_validate(decode((root / "profile.example.json").read_bytes()))
    assert cfg.gpu_uuid is None  # User selects hardware on the PC. Simulate it here.
    validate_bindings(cfg.model_dump() | {"gpu_uuid": UUID}, profile)
    assert digest((root / "adapter.py").read_bytes()) == reports.ENTRY_HASH
    assert profile.adapter == reports.ADAPTER


def test_t11_throughput_omits_first_update_validation_and_save(tmp_path):
    row = example_row()
    _, steps = simulated_report(row, tmp_path)
    files, _ = results.inventory(tmp_path, large=True)
    verified = reports.check(row, tmp_path, files)
    assert verified["throughput"] == (steps[2]["valid_units"] + steps[3]["valid_units"]) / 2
    assert verified["validation_save_ms"] == 2000
    assert verified["reserved_b"] == 1000
    path = tmp_path / "airm-report.json"
    other = tmp_path / "other"
    other.write_bytes(path.read_bytes())
    other.replace(path)
    with pytest.raises(Problem, match="gpu_output_changed"):
        reports.check(row, tmp_path, files)


@pytest.mark.parametrize(
    "change",
    [
        {"optimizer_applied": 1},
        {"optimizer_applied": False},
        {"micro": 8},
        {"accum": 2},
        {"shape_bucket": 8},
        {"valid_units": 0},
        {"loss": None},
        {"loss": 1e80},
        {"elapsed_ms": 1e-70},
        {"elapsed_ms": 86400000},
        {"sample_hash": uid()},
        {"seq": 1},
        {"run_id": uid()},
        {"plan_hash": uid()},
        {"phase": "warmup"},
        {"reserved_peak_b": 100},
        {"allocated_peak_b": True},
        {"elapsed_ms": -1},
        {"update": 1},
        {"unit": "samples"},
        {"extra": "x" * 16384},
    ],
)
def test_t11_partial_or_inconsistent_probe(tmp_path, change):
    row = example_row()
    _, steps = simulated_report(row, tmp_path)
    steps[2].update(change)
    (tmp_path / "airm-steps.jsonl").write_text("".join(encode(s) + "\n" for s in steps))
    with pytest.raises(Problem):
        reports.check(row, tmp_path, results.inventory(tmp_path, large=True)[0])


@pytest.mark.parametrize(
    "kind",
    [
        "truncated",
        "early",
        "order",
        "validation",
        "late",
        "seed",
        "device",
        "optimizer",
        "oversize",
        "metrics_only",
    ],
)
def test_t11_report_rejection(tmp_path, kind):
    row = example_row()
    report, steps = simulated_report(row, tmp_path)
    path = tmp_path / "airm-steps.jsonl"
    if kind == "truncated":
        path.write_text(path.read_text()[:-1])
    elif kind == "early":
        path.write_text(encode(steps[0]) + "\n")
    elif kind == "order":
        path.write_text("".join(encode(s) + "\n" for s in reversed(steps)))
    elif kind == "validation":
        report["failure"] = {"phase": "validation", "kind": "cuda_oom"}
    elif kind == "late":
        report["last_seq"] += 1
    elif kind in {"seed", "optimizer"}:
        report["actual_config"][kind] = "other"
    elif kind == "device":
        report["device"] = "cpu"
    elif kind == "oversize":
        report["reason"] = "x" * (256 * 1024)
    else:
        path.write_text("")
        (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "airm-report.json").write_text(encode(report))
    with pytest.raises(Problem):
        reports.check(row, tmp_path, results.inventory(tmp_path, large=True)[0])


@pytest.mark.parametrize(
    "change", ["version", "actual_uuid", "interval", "time_cap", "weights", "hash", "last"]
)
def test_t11_disagreeing_evidence(tmp_path, change):
    row = example_row()
    report, _ = simulated_report(row, tmp_path)
    if change == "version":
        report["framework"]["version"] = "2.16.9999+cu9999"
    elif change == "actual_uuid":
        row["actual"]["device"]["uuid"] = "other"
    elif change == "interval":
        row["ended_ns"] = 1_000_000
    elif change == "time_cap":
        row["plan"]["research"]["timeout_s"] = 5
    else:
        model = decode((tmp_path / "model.json").read_bytes())
        model["weights"][0] = 1e300 if change == "weights" else 2.0
        if change == "last":
            model["update"] -= 1
        if change != "hash":
            report["model_hash"] = fingerprint(model)
        (tmp_path / "model.json").write_text(encode(model))
    (tmp_path / "airm-report.json").write_text(encode(report))
    with pytest.raises(Problem):
        reports.check(row, tmp_path, results.inventory(tmp_path, large=True)[0])


@pytest.mark.parametrize("change", ["purpose", "ordinal", "bool", "float", "array"])
def test_t11_unsupported_attempts(tmp_path, change):
    row = example_row()
    simulated_report(row, tmp_path)
    if change == "array":
        (tmp_path / "model.json").write_text('["weights","ema"]')
    elif change in {"bool", "float"}:
        row["plan"]["parameters"].update(
            mb=True if change == "bool" else 0.5, ga=16 if change == "bool" else 32
        )
    else:
        row["plan"]["gpu"][change] = 0 if change == "ordinal" else "other"
    with pytest.raises(Problem, match="gpu_model|gpu_attempt"):
        reports.check(row, tmp_path, results.inventory(tmp_path, large=True)[0])


def test_supported_distribution_and_framework_agree():
    assert reports.supported("2.16.0+cu132") and reports.supported("2.16.0+cpu", cuda=False)
    for name in ("2.16.0+cu132.post1", "2.16.0+cpu", "2.16.0", "2.16.1.pre", "3.0+cu132"):
        assert not reports.supported(name)
