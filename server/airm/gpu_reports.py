"""Validate the sealed L2 output of the registered masked-linear reference adapter.

The server never imports the experiment or its framework. A self report is not
independent device or process evidence.
"""

import hashlib
import math
import os
import random
import re
import struct
from collections import Counter
from pathlib import Path

from .common import Problem, Record, decode, digest, encode, fingerprint, require
from .files import beneath, read_fd, root_handle

ADAPTER = "masked-linear-v1"
ENTRY_HASH = "cdecf7990663a1fdd75c8a704fc4fc6fa96fdde47e06271725c796f1e1279cf4"
REPORT = "airm-training-v1"
MAX_REPORT = 256 * 1024
MAX_ROW = 16 * 1024
MAX_STEPS = 16
INVALID = (
    Problem,
    OSError,
    TypeError,
    ValueError,
    ArithmeticError,
    KeyError,
    IndexError,
    RecursionError,
)


def spec(row: Record) -> Record:
    plan = row["plan"]
    values = plan["parameters"]
    tag = plan["gpu"]
    require(
        tag["purpose"] in ("probe", "train")
        and type(tag["ordinal"]) is int
        and tag["ordinal"] >= 1
        and all(type(values[k]) is int and values[k] >= 1 for k in ("mb", "ga"))
        and values["mb"] * values["ga"] == 16,
        "gpu_attempt",
    )
    return {
        "schema": 1,
        "ordinal": tag["ordinal"],
        "purpose": tag["purpose"],
        "plan_hash": row["plan_hash"],
        "pair": [values["mb"], values["ga"]],
        "report": REPORT,
    }


def expected_config(row: Record) -> Record:
    return {
        "model": ADAPTER,
        "trainable": 4,
        "frozen": 0,
        "shape": [8, 16],
        "seed": str(row["plan"]["seed"]),
        "optimizer": "sgd_momentum_fp32",
        "dtype": "fp32",
        "backend": "cuda" if row["plan"]["device"] == "gpu" else "cpu",
        "reduction": "sum_over_valid_tokens",
        "clip": 1.0,
        "lr": 0.03,
        "schedule": "inverse_per_update",
        "momentum": 0.9,
        "ema": 0.99,
        "pair": spec(row)["pair"],
        "effective_batch": 16,
        "validation": "fixed_256",
    }


def sealed(root: int, files: Record, name: str, limit: int) -> bytes:
    with beneath(root, name) as fd:
        info = os.fstat(fd)
        content = read_fd(fd, limit)
        require(
            files.get(name)
            == {
                "identity": [info.st_dev, info.st_ino],
                "size": len(content),
                "sha256": digest(content),
            },
            "gpu_output_changed",
        )
        return content


def allocation(step: Record, cuda: bool) -> tuple[int | None, int | None]:
    a, r = step["allocated_peak_b"], step["reserved_peak_b"]
    require(
        (type(a) is int and type(r) is int and 0 < a <= r < 2**53) if cuda else a is r is None,
        "gpu_allocation",
    )
    return a, r


def groups(seed: str) -> list[list[int]]:
    order = list(range(160))
    random.Random(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], "big")).shuffle(order)
    return [order[i : i + 16] for i in range(0, len(order), 16)]


def supported(version: str, *, cuda: bool = True) -> bool:
    return bool(re.fullmatch(r"2\.16\.\d{1,4}\+" + (r"cu\d{2,4}" if cuda else "cpu"), version))


def fp32(n: object) -> bool:
    return (
        type(n) is float
        and abs(n) <= 3.4028234663852886e38
        and struct.unpack("f", struct.pack("f", n))[0] == n
    )


def check(row: Record, out: Path, files: Record) -> Record:
    """Raises on any missing, duplicated, partial or inconsistent required observation."""
    params = spec(row)
    purpose = params["purpose"]
    config = expected_config(row)
    cuda = config["backend"] == "cuda"
    pair = params["pair"]
    count = 3 if purpose == "probe" else 10
    require(
        pair[0] * pair[1] == 16
        and pair[0] > 0
        and row["plan"]["parameters"]["phase"] == ("probe" if purpose == "probe" else "train"),
        "config_mismatch",
    )
    with root_handle(out) as root:
        report = decode(sealed(root, files, "airm-report.json", MAX_REPORT))
        raw = sealed(root, files, "airm-steps.jsonl", MAX_STEPS * MAX_ROW)
        model = decode(sealed(root, files, "model.json", MAX_ROW))
    require(
        isinstance(model, dict)
        and set(model) == {"weights", "ema", "update"}
        and type(model["update"]) is int
        and model["update"] == count
        and all(
            isinstance(v, list) and len(v) == 4 and all(fp32(n) for n in v)
            for v in (model["weights"], model["ema"])
        ),
        "gpu_model",
    )
    require(encode(report["actual_config"]) == encode(config), "config_mismatch")
    fw = report["framework"]
    require(
        fw["name"] == "torch"
        and set(fw) == {"name", "version"}
        and supported(fw["version"], cuda=cuda)
        and fw["version"] == row["plan"]["environment"]["research"]["versions"]["torch"],
        "gpu_framework",
    )
    identity = {"run_id": row["run_id"], "plan_hash": row["plan_hash"], "schema": 1}
    device = row["plan"]["gpu_uuid"] if cuda else "cpu"
    if cuda:
        require(row["actual"]["device"]["uuid"] == device, "gpu_device")
    phases = ["load", "warmup"] + ["update"] * (count - 1) + ["validation", "save"]
    require(raw.endswith(b"\n") and raw.count(b"\n") == len(phases), "gpu_phases")
    rows = raw[:-1].split(b"\n")
    total = timed = update = 0
    duration = overhead = 0.0
    elapsed_ns = 0
    allocated = reserved = None
    peaks: list[int] = []
    order = groups(config["seed"])
    for seq, (line, phase) in enumerate(zip(rows, phases, strict=True), start=1):
        require(0 < len(line) < MAX_ROW, "gpu_line")
        step = decode(line)
        a, r = allocation(step, cuda)
        if a is not None and r is not None:
            allocated = max(allocated or 0, a)
            reserved = max(reserved or 0, r)
        elapsed = step["elapsed_ms"]
        require(type(elapsed) in (float, int) and 1e-6 <= elapsed <= 86400_000, "gpu_elapsed")
        elapsed_ns += round(elapsed * 1_000_000)
        applied = phase in {"warmup", "update"}
        sample_hash = loss = None
        units = width = 0
        if applied:
            samples = order[update]
            sample_hash = fingerprint(samples)
            width = 8 if not update else 16
            units = width + sum(1 + i % width for i in samples[1:])
            total += units
            update += 1
            loss = step["loss"]
            require(fp32(loss) and loss is not None and loss >= 0, "gpu_loss")
        if phase == "update":
            if a is not None:
                peaks.append(a)
            timed += units
            duration += elapsed
        elif phase in {"validation", "save"}:
            overhead += elapsed
            if phase == "validation":
                width, units = 16, 256
        expected = identity | {
            "seq": seq,
            "phase": phase,
            "update": update,
            "micro": pair[0],
            "accum": pair[1],
            "valid_units": units,
            "unit": "tokens",
            "elapsed_ms": elapsed,
            "allocated_peak_b": a,
            "reserved_peak_b": r,
            "optimizer_applied": applied,
            "shape_bucket": width,
            "sample_hash": sample_hash,
            "loss": loss,
        }
        require(encode(step) == encode(expected), "gpu_step")
    timeout = row["plan"]["research"]["timeout_s"]
    require(
        elapsed_ns <= row["ended_ns"] - row["started_ns"]
        and (timeout is None or elapsed_ns <= timeout * 1_000_000_000),
        "gpu_elapsed",
    )
    expected = identity | {
        "model_hash": fingerprint(model),
        "purpose": purpose,
        "actual_config": config,
        "framework": fw,
        "device": device,
        "phases": dict(Counter(phases)),
        "last_seq": len(phases),
        "updates": update,
        "samples": update * 16,
        "tokens": total,
        "allocated_peak_b": allocated,
        "reserved_peak_b": reserved,
        "status": "complete",
        "failure": None,
        "checkpoint_manifest": None,
    }
    require(encode(report) == encode(expected), "gpu_report")
    speed = timed * 1000 / duration
    require(math.isfinite(speed), "gpu_elapsed")
    return {
        "status": "verified",
        "purpose": purpose,
        "updates": update,
        "tokens": total,
        "samples": update * 16,
        "unit": "tokens",
        "phases": expected["phases"],
        "throughput": speed,
        "timed_units": timed,
        "timed_ms": duration,
        "validation_save_ms": overhead,
        "allocated_b": allocated,
        "reserved_b": reserved,
        "framework": fw,
        "actual_config": config,
        "update_peaks_b": peaks,
        "model_hash": expected["model_hash"],
        "report_hash": files["airm-report.json"]["sha256"],
        "steps_hash": files["airm-steps.jsonl"]["sha256"],
    }


def collect(row: Record, folder: Path, data: Record) -> Record:
    """Independent of metrics.json; useful also for an abnormal, metric-less exit."""
    from .occupancy import evidence

    tag = row["plan"]["gpu"]
    probe = tag["purpose"] == "probe"
    try:
        require(data.get("collection_reason") != "output_replaced", "output_replaced")
        if not data.get("cuda_trace_id"):
            data["cuda_trace_id"] = evidence(row, folder)
        require(tag["level"] != "L1", "internal_unverified")
        if probe:
            require("metrics.json" not in data["files"], "gpu_probe_result")
        result = check(row, folder / "out", data["files"])
    except INVALID as exc:
        result = {
            "status": "unverified",
            "reason": exc.code if isinstance(exc, Problem) else "gpu_report",
        }
    if probe:
        data.update(collection=None, metrics=None, collection_reason=None)
    return result


def attach(row: Record, observation: Record, report: Record):
    tag = row["plan"]["gpu"]
    details = observation["details"]
    if observation["quality"] != "complete" and report["status"] == "verified":
        report.update(status="unverified", reason="gpu_samples")
    details["report"] = report
    if tag["purpose"] == "probe":
        details["probe_status"] = (
            "failed"
            if row["exit_code"] != 0
            else "passed"
            if report["status"] == "verified"
            else "unverified"
        )
