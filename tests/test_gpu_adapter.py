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
