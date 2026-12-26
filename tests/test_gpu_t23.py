"""Exercise the T23 programs on CPU only. No integration test enables CUDA."""

import hashlib
import json
import math
import os
import subprocess

import pytest

from airm.common import PLATFORM
from airm.gpu_planner import Profile, memory_floor

PROGRAM = PLATFORM / "configs/gpu/t23.py"
CPU = PLATFORM / "configs/training/.venv/bin/python"


@pytest.mark.parametrize("kind", ["cnn", "transformer"])
def test_t23_partition_on_cpu(tmp_path, kind):
    from t23_workloads import case

    scenario = case(kind)
    profile = Profile.model_validate(scenario["profile"])
    full, small = profile.pairs
    assert (
        memory_floor(profile.model, profile.shape, full[0])["floor_b"]
        > memory_floor(profile.model, profile.shape, small[0])["floor_b"]
    )
    reports = []
    for i, (mb, ga) in enumerate(profile.pairs):
        out = tmp_path / str(i)
        out.mkdir()
        evaluation = scenario["evaluation"]
        env = {
            "AIRM_RUN_ID": "a" * 32,
            "AIRM_BACKEND": "cpu",
            "AIRM_OUTPUT": str(out),
            "AIRM_EVALUATION": json.dumps(evaluation),
            "AIRM_SEED": str(scenario["seed"]),
            "CUDA_VISIBLE_DEVICES": "",
            "HOME": str(tmp_path),
        }
        subprocess.run(
            [
                CPU,
                "-IB",
                PROGRAM,
                "--model",
                kind,
                "--mb",
                str(mb),
                "--ga",
                str(ga),
                "--updates",
                "2",
            ],
            env=env,
            timeout=90,
            check=True,
            capture_output=True,
        )
        report = json.loads((out / "t23.json").read_text())
        assert report["pair"] == [mb, ga] and report["backend"] == "cpu"
        assert report["parameters"] == profile.model.total == profile.model.trainable
        assert report["initial_hash"] != report["final_hash"]
        assert (
            report["checkpoint_hash"]
            == hashlib.sha256((out / "weights.npz").read_bytes()).hexdigest()
        )
        assert [p["name"] for p in report["phases"]] == [
            "load",
            "max_input",
            "steady",
            "validation",
            "save",
        ]
        assert all(
            p["peak_reserved_b"] is None and p["peak_allocated_b"] is None for p in report["phases"]
        )
        assert len(report["steps"]) == 2
        assert report["total_work"] == sum(x["denominator"] for x in report["steps"])
        assert report["valid_count"] == evaluation["denominator"]
        assert (
            report["val_loss"]
            == json.loads((out / "metrics.json").read_text())["observations"][0]["value"]
        )
        reports.append(report)
    a, b = reports
    for key in (
        "initial_hash",
        "train_hash",
        "valid_hash",
        "order_hash",
        "total_work",
        "valid_count",
    ):
        assert a[key] == b[key]
    if kind == "transformer":
        assert a["steps"][0]["denominator"] == 32 * 384
        assert a["steps"][1]["denominator"] < 32 * 384
    else:
        assert a["total_work"] == 128
    assert math.isclose(a["val_loss"], b["val_loss"], rel_tol=1e-5)
    assert os.path.getsize(tmp_path / "0" / "weights.npz") > 0


@pytest.mark.parametrize(
    ("micro", "message"),
    [(16, "invalid partition"), (64, "requires the isolated, monitored research form")],
)
def test_t23_no_unmonitored_training(tmp_path, micro, message):
    result = subprocess.run(
        [CPU, "-IB", PROGRAM, "--model", "cnn", "--mb", str(micro), "--ga", "1", "--updates", "64"],
        env={
            "HOME": str(tmp_path),
            "AIRM_OUTPUT": str(tmp_path),
            "AIRM_EVALUATION": "{}",
            "AIRM_SEED": "173",
            "AIRM_BACKEND": "cuda",
            "CUDA_VISIBLE_DEVICES": "",
        },
        capture_output=True,
        timeout=5,
        check=False,
        text=True,
    )
    assert result.returncode != 0 and message in result.stderr
    assert not list(tmp_path.iterdir())


def test_t23_cooperative_stop(tmp_path):
    (tmp_path / "stop_requested").touch()
    result = subprocess.run(
        [CPU, "-IB", PROGRAM, "--model", "cnn", "--mb", "16", "--ga", "4", "--updates", "2"],
        env={
            "HOME": str(tmp_path),
            "AIRM_OUTPUT": str(tmp_path),
            "AIRM_EVALUATION": "{}",
            "AIRM_SEED": "173",
            "AIRM_BACKEND": "cpu",
            "CUDA_VISIBLE_DEVICES": "",
        },
        capture_output=True,
        timeout=30,
        check=False,
        text=True,
    )
    assert result.returncode != 0 and "trial stopped by observer" in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stop_requested"]


def test_nonfinite_initial_evaluation_cannot_start_updates(tmp_path):
    # Use the isolated CPU interpreter. Never import the fixture into the server.
    code = """
import runpy, sys, torch
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

train = runpy.run_path(sys.argv[1])["train"]
train.__globals__["evaluate"] = lambda *_: (float("nan"), 0, 64)
with patch.object(torch, "randperm", side_effect=AssertionError("update attempted")):
    args = SimpleNamespace(model="cnn", updates=2, mb=64, ga=1)
    train(torch, args, "cpu", 173, Path(sys.argv[2]))
"""
    result = subprocess.run(
        [CPU, "-IBc", code, PROGRAM, tmp_path],
        env={"HOME": str(tmp_path), "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        timeout=30,
        check=False,
        text=True,
    )
    assert result.returncode != 0 and "non-finite initial loss" in result.stderr
    assert not list(tmp_path.iterdir())
