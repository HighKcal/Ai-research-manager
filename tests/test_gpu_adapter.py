"""Run the standalone research adapter only with the locked CPU interpreter."""

import os
import subprocess
import time

from airm.common import PLATFORM, decode, encode, fingerprint, uid
from airm.results import inventory

ROOT = PLATFORM / "configs/gpu"
PYTHON = PLATFORM / "configs/training/.venv/bin/python"


def cpu_case(root, purpose, micro=4):
    out = root / uid()
    out.mkdir()
    pair = [micro, 16 // micro]
    config = decode((ROOT / "project.example.json").read_bytes())
    evaluation = config["evaluation"] | {"split": config["split"], "dataset": config["dataset"]}
    plan = {
        "parameters": {"mb": micro, "ga": pair[1], "phase": purpose},
        "seed": "0012345678901234567890",
        "evaluation": evaluation,
        "device": "cpu",
        "environment": {"research": {"versions": {"torch": "2.16.0+cpu"}}},
        "research": {"timeout_s": 30},
        "gpu": {"purpose": purpose, "ordinal": 1},
    }
    row = {"run_id": uid(), "plan": plan, "plan_hash": fingerprint(plan)}
    spec = {
        "schema": 1,
        "ordinal": 1,
        "purpose": purpose,
        "plan_hash": row["plan_hash"],
        "pair": pair,
        "report": "airm-training-v1",
    }
    env = {
        "HOME": str(out.parent),
        "AIRM_RUN_ID": row["run_id"],
        "AIRM_OUTPUT": str(out),
        "AIRM_BACKEND": "cpu",
        "AIRM_EVALUATION": encode(evaluation),
        "AIRM_GPU_SPEC": encode(spec),
        "AIRM_SEED": plan["seed"],
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    args = [
        str(PYTHON),
        "-IBu",
        str(ROOT / "adapter.py"),
        "--mb",
        str(micro),
        "--ga",
        str(pair[1]),
        "--phase",
        purpose,
    ]
    return out, row, env, args


def run_cpu(out, env, args, ok=True):
    assert env["AIRM_BACKEND"] == "cpu" and env["CUDA_VISIBLE_DEVICES"] == ""
    r = subprocess.run(args, env=env, cwd=out, capture_output=True, timeout=30, check=False)
    assert (r.returncode == 0) == ok, r.stderr[-1024:]


def test_t11_real_cpu_probe_and_train_are_fresh(tmp_path):
    from airm.gpu_reports import check

    first = None
    for purpose, count in (("probe", 3), ("train", 10)):
        out, row, env, args = cpu_case(tmp_path, purpose)
        row["started_ns"] = time.monotonic_ns()
        run_cpu(out, env, args)
        row["ended_ns"] = time.monotonic_ns()
        assert not any(p.name.endswith(".tmp") for p in out.iterdir())
        files, metric = inventory(out, True, large=True)
        report = check(row, out, files)
        assert report["updates"] == count
        assert report["throughput"] > 0 and report["unit"] == "tokens"
        assert report["allocated_b"] is report["reserved_b"] is None
        steps = [decode(line) for line in (out / "airm-steps.jsonl").read_bytes().splitlines()]
        if first is None:
            assert metric is None
            first = [(s["sample_hash"], s["loss"]) for s in steps if s["optimizer_applied"]]
        else:
            assert metric and decode(metric)["observations"][0]["value"] >= 0
            assert (
                first
                == [(s["sample_hash"], s["loss"]) for s in steps if s["optimizer_applied"]][:3]
            )
        assert {s["phase"] for s in steps} == {"load", "warmup", "update", "validation", "save"}
        assert max(s["shape_bucket"] for s in steps) == 16
        assert sum(s["optimizer_applied"] for s in steps) == count


def test_t13_probe_requires_spec(tmp_path):
    out, _, env, args = cpu_case(tmp_path, "probe")
    env.pop("AIRM_GPU_SPEC")
    run_cpu(out, env, args, False)
    assert not os.listdir(out)


def test_t11_micro_partition_preserves_samples_and_gradient(tmp_path):
    import pytest

    from airm.gpu_reports import check

    base = None
    for micro in (16, 8, 4, 2, 1):
        out, row, env, args = cpu_case(tmp_path, "probe", micro)
        row["started_ns"] = time.monotonic_ns()
        run_cpu(out, env, args)
        row["ended_ns"] = time.monotonic_ns()
        report = check(row, out, inventory(out, True, large=True)[0])
        stages = [decode(s) for s in (out / "airm-steps.jsonl").read_bytes().splitlines()]
        model = decode((out / "model.json").read_bytes())
        values = {
            "order": [s["sample_hash"] for s in stages if s["optimizer_applied"]],
            "loss": [s["loss"] for s in stages if s["optimizer_applied"]],
            "tokens": report["tokens"],
            "weights": model["weights"],
            "ema": model["ema"],
        }
        if base is None:
            base = values
        assert values["order"] == base["order"] and values["tokens"] == base["tokens"]
        for key in ("loss", "weights", "ema"):
            assert values[key] == pytest.approx(base[key], rel=1e-6, abs=1e-7)


def test_t13_invalid_spec_is_not_a_free_train(tmp_path):
    for bad in ("null", "{}", "false"):
        out, _, env, args = cpu_case(tmp_path, "train")
        env["AIRM_GPU_SPEC"] = bad
        run_cpu(out, env, args, False)
        assert not os.listdir(out)


def test_t15_real_cpu_failure_keeps_verified_prefix_without_cuda_promotion(tmp_path):
    """Inject faults into the CPU tensor path, without modifying the registered program."""
    from airm.gpu_reports import check

    for exception, code in (
        ("MemoryError", "host_oom"),
        ("torch.OutOfMemoryError", "runtime"),
        ("ArithmeticError", "numeric"),
    ):
        out, row, env, args = cpu_case(tmp_path, "train")
        script = f"""
import sys,runpy,torch
sys.argv = sys.argv[1:]
calls = 0
original = torch.Tensor.backward
def break_step(self,*args,**kw):
    global calls
    calls += 1
    if calls == 6:
        raise {exception}("CUDA out of memory. private exception arguments")
    return original(self,*args,**kw)
torch.Tensor.backward = break_step
runpy.run_path(sys.argv[0],run_name="__main__")
"""
        row["started_ns"] = time.monotonic_ns()
        run_cpu(out, env, args[:2] + ["-c", script] + args[2:], False)
        row["ended_ns"] = time.monotonic_ns()
        files, metric = inventory(out, True, large=True)
        assert not metric and set(files) == {"airm-steps.jsonl", "airm-report.json"}
        report = check(row, out, files)
        assert (
            report["status"] == "failed" and report["updates"] == 1 and "throughput" not in report
        )
        fault = report["failure"]
        assert fault["backend"] == "cpu" and fault["code"] == code
        assert fault["last_update"] == 1 and fault["phase"] == "backward" and fault["seq"] == 3
        assert fault["allocated_b"] is fault["free_b"] is None
        assert "private" not in (out / "airm-report.json").read_text()


def test_t15_metrics_save_failure_preserves_model_but_not_success(tmp_path):
    from airm.gpu_reports import check

    out, row, env, args = cpu_case(tmp_path, "train")
    (out / "metrics.tmp").write_text("collision")
    row["started_ns"] = time.monotonic_ns()
    run_cpu(out, env, args, False)
    row["ended_ns"] = time.monotonic_ns()
    files, metric = inventory(out, True, large=True)
    assert not metric and (out / "metrics.tmp").read_text() == "collision"
    result = check(row, out, files)
    assert result["status"] == "failed" and "throughput" not in result
    assert result["failure"]["phase"] == "save" and result["failure"]["code"] == "storage"
    assert result["updates"] == 10 and result["model_hash"] == files["model.json"]["sha256"]


def test_t11_t13_t20_real_service_preserves_manual_recipe(lab, services):
    """The registered example must run unchanged on the ordinary research path."""
    import math
    import shutil

    import pytest
    from test_queue import clean_exit, wait_for

    from airm.catalog import Specification, register_root
    from airm.common import digest

    project = lab.path / "masked"
    project.mkdir()
    entry = project / "adapter.py"
    shutil.copyfile(ROOT / "adapter.py", entry)
    cfg = decode((ROOT / "project.example.json").read_bytes())
    cfg["root"] = str(project)
    cfg["research"]["venv"] = str(PYTHON.parent.parent)
    pid = lab.pc.register(register_root(lab.store, Specification.model_validate(cfg)))
    revision = lab.pc.revision(pid)
    p = lab.pc.view(pid)["project"]
    seed = "18446744073709551615"
    pairs = [(4, 4), (2, 8)]
    conditions = [
        {
            "name": f"CPU {mb} x {ga}",
            "form_version": 1,
            "revision_id": revision,
            "device": "cpu",
            "seed": seed,
            "parameters": {"mb": mb, "ga": ga, "phase": "train"},
        }
        for mb, ga in pairs
    ]
    keys = lab.phone.post(
        f"/projects/{pid}/batches",
        p["version"],
        title="ordinary CPU adapter",
        scope_hash=p["scope_hash"],
        conditions=conditions,
        code=201,
    )["run_ids"]
    assert len(set(keys)) == 2
    services.start("worker")
    for key in keys:
        wait_for(lab, key, {"succeeded"}, 60)
    clean_exit(lab, keys)
    previous = 0
    reference = None
    for key, (mb, ga) in zip(keys, pairs, strict=True):
        r = lab.pc.get("/runs/" + key)
        plan, actual = r["plan"], r["actual"]
        assert r["state"] == "succeeded" and r["exit_code"] == 0 and r["collection"] == "valid"
        assert r["actual_revision_id"] == revision and r["cleaned_at"]
        assert previous <= r["started_ns"] < r["ended_ns"]
        previous = r["ended_ns"]
        assert plan["device"] == actual["env"]["AIRM_BACKEND"] == "cpu"
        assert actual["env"]["AIRM_SEED"] == seed and "AIRM_GPU_SPEC" not in actual["env"]
        assert not plan.get("gpu") and not r.get("gpu_attempt")
        assert actual["argv"] == plan["argv"]
        assert plan["argv"][-6:] == ["--mb", str(mb), "--ga", str(ga), "--phase", "train"]
        out = lab.store.root / "runs" / key / "out"
        report = decode((out / "airm-report.json").read_bytes())
        model = decode((out / "model.json").read_bytes())
        assert report["device"] == "cpu" and report["framework"]["version"].endswith("+cpu")
        assert report["run_id"] == key and report["plan_hash"] is None
        assert (
            report["actual_config"]["pair"] == [mb, ga] and report["actual_config"]["seed"] == seed
        )
        assert report["status"] == "complete" and report["updates"] == model["update"] == 10
        assert report["samples"] == 160 and report["tokens"] > 0
        assert report["allocated_peak_b"] is report["reserved_peak_b"] is None
        assert {a["name"] for a in r["artifacts"]} >= set(cfg["required_outputs"])
        for a in r["artifacts"]:
            assert a["sha256"] == digest((out / a["name"]).read_bytes())
        steps = [decode(line) for line in (out / "airm-steps.jsonl").read_bytes().splitlines()]
        order = [s["sample_hash"] for s in steps if s["optimizer_applied"]]
        assert len(order) == 10 and all(s["run_id"] == key for s in steps)
        # Recompute validation MSE from the saved weights and fixed inputs
        # without asking the adapter or the training library for an answer.
        residual = [a - b for a, b in zip(model["weights"], [0.5, -0.2, 0.7, 1.2], strict=True)]
        score = (
            sum(
                sum(math.sin(i + j) * v for j, v in enumerate(residual)) ** 2
                for i in range(0, 1024, 4)
            )
            / 256
        )
        assert r["metrics"]["source"] == "measured"
        assert r["metrics"]["value"] == pytest.approx(score, rel=1e-6, abs=1e-7)
        if reference is None:
            reference = (order, report["tokens"], score)
        else:
            assert (order, report["tokens"]) == reference[:2]
            assert score == pytest.approx(reference[2], rel=1e-6, abs=1e-7)
    assert entry.read_bytes() == (ROOT / "adapter.py").read_bytes()
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()
        assert not db.execute("SELECT 1 FROM gpu_attempts").fetchone()
