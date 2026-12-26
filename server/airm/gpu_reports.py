"""Validate sealed L2 outputs of pinned reference adapters.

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

from . import gpu_boundary, gpu_checkpoint, gpu_failures, gpu_meter, gpu_quota, gpu_transformer
from .common import Problem, Record, decode, digest, encode, fingerprint, require
from .files import beneath, read_fd, root_handle

ADAPTER = "masked-linear-v1"
LEGACY_HASHES = {
    "1909bb59eccd60604cdf7fc88b5fec0cce8683f602e3098dedd1cfeeae611251",
    "fca241e0147ef2ff3857236f68b311ee5e4608ca43bc986309cd841cc6e70563",
    "88c24822746bb4110092376b6ff395fc3e455c6fe9edbddcb2e10c07544bb3a0",
    "02cfebc9981ae64ee13141d12cfe8cd2d4b489cacbd5025f4d128b5144fb5a90",
}
ENTRY_HASH = "4d783ff4d9b54469878c404a790fe244a7fd58f5de3dfd54ba9729a3ec25adc3"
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
    if "adapter" in tag:
        require(tag["adapter"] == gpu_transformer.NAME, "gpu_adapter")
        return gpu_transformer.delegated(row)
    require(
        tag["purpose"] in ("probe", "train", "retry", "resume")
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
        **({"cuda_trial": gpu_meter.TRIAL} if gpu_meter.active(plan) else {}),
        **gpu_quota.contract(tag, [values["mb"], values["ga"]]),
        **gpu_checkpoint.spec(tag, row["run_id"]),
        **gpu_boundary.spec(row),
    }


def expected_config(row: Record) -> Record:
    if row["plan"]["gpu"].get("adapter") == gpu_transformer.NAME:
        return gpu_transformer.configuration(row)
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


def failure_prefix(fault: Record, count: int, offset: int, cp: Record | None) -> tuple[int, int]:
    phase, n = fault["phase"], fault["last_update"]
    require(type(n) is int and 0 <= n <= count, "gpu_update")
    if phase == "load":
        require(n == 0, "gpu_phase")
        return 0, 0
    require(n >= offset, "gpu_update")
    length = 1 + n - offset
    if phase in gpu_failures.STAGES or phase in {"group", "optimizer"}:
        require(n < count, "gpu_phase")
        return length, 16 if n else 8
    require(n == count, "gpu_phase")
    if phase == "checkpoint":
        require(cp, "gpu_phase")
        return length, 0
    require(phase in ("validation", "save") and not (cp and cp["pause_at"]), "gpu_phase")
    return length + int(bool(cp)) + int(phase == "save"), 16 if phase == "validation" else 0


def check_failure(
    row: Record,
    fault: Record,
    count: int,
    cuda: bool,
    device: str,
    offset: int,
    manifest: str | None,
) -> int:
    length, bucket = failure_prefix(fault, count, offset, row["plan"]["gpu"].get("checkpoint"))
    code = fault["code"]
    elapsed = fault["elapsed_ms"]
    want = fault["requested_b"]
    require(
        code in gpu_failures.EXCEPTIONS
        and type(elapsed) in (int, float)
        and 1e-6 <= elapsed <= 86400_000
        and (
            want is None
            or (code == "cuda_out_of_memory" and type(want) is int and 0 < want < 2**53)
        ),
        "gpu_failure",
    )
    mem = {
        key: fault[key]
        for key in ("free_b", "allocated_b", "reserved_b", "allocated_peak_b", "reserved_peak_b")
    }
    if cuda:
        size = row["actual"]["device"]["total_bytes"]
        require(
            type(size) is int
            and 0 < size < 2**53
            and all(type(n) is int and 0 <= n <= size for n in mem.values())
            and mem["allocated_b"] <= mem["reserved_b"] <= mem["reserved_peak_b"]
            and mem["allocated_b"] <= mem["allocated_peak_b"] <= mem["reserved_peak_b"]
            and mem["reserved_b"] + mem["free_b"] <= size,
            "gpu_allocation",
        )
    else:
        require(
            code != "cuda_out_of_memory" and all(n is None for n in mem.values()), "gpu_failure"
        )
    expected = mem | {
        "code": code,
        "exception": gpu_failures.EXCEPTIONS[code],
        "backend": "cuda" if cuda else "cpu",
        "device": device,
        "phase": fault["phase"],
        "last_update": fault["last_update"],
        "last_checkpoint": manifest,
        "shape_bucket": bucket,
        "requested_b": want,
        "seq": length + 1,
        "elapsed_ms": elapsed,
    }
    require(encode(fault) == encode(expected), "gpu_failure")
    return length


def check(row: Record, out: Path, files: Record) -> Record:
    """Raises on any missing, duplicated, partial or inconsistent required observation."""
    params = spec(row)
    purpose = params["purpose"]
    config = expected_config(row)
    transformer = params.get("adapter") == gpu_transformer.NAME
    batch = config["effective_batch"]
    cuda = config["backend"] == "cuda"
    pair = params["pair"]
    cp = params.get("checkpoint")
    source = cp["restore"] if cp else None
    offset = source["next_update"] - 1 if source else 0
    pause_at = cp["pause_at"] if cp else None
    receipt = gpu_boundary.Receipt(row, out.parent, params) if "online" in params else None
    require(
        pair[0] * pair[1] == batch
        and pair[0] > 0
        and row["plan"]["parameters"]["phase"] == ("probe" if purpose == "probe" else "train"),
        "config_mismatch",
    )
    with root_handle(out) as root:
        report = decode(sealed(root, files, "airm-report.json", MAX_REPORT))
        raw = sealed(root, files, "airm-steps.jsonl", MAX_STEPS * MAX_ROW)
        failed = report["status"] == "failed"
        paused = report["status"] == "checkpoint_exit"
        if paused and receipt and receipt.save:
            pause_at = gpu_checkpoint.PAUSE
        if transformer:
            require(report["status"] == "complete", "gpu_transformer")
            count = 4 if purpose == "probe" else 8
        else:
            count = 3 if purpose == "probe" else (pause_at or 10)
        require(
            (failed or paused == bool(pause_at))
            and (not paused or row["exit_code"] == gpu_checkpoint.EXIT and row["signal"] is None),
            "gpu_checkpoint",
        )
        saved = not paused and (not failed or "model.json" in files)
        if failed:
            require(
                "metrics.json" not in files and (not saved or report["failure"]["phase"] == "save"),
                "gpu_failed_output",
            )
        model = decode(sealed(root, files, "model.json", MAX_ROW)) if saved else None
        if transformer:
            require(isinstance(model, dict), "gpu_model")
            assert isinstance(model, dict)
            gpu_transformer.model_output(row, root, files, model, count)
    require(
        transformer
        or not saved
        or isinstance(model, dict)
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
    phases = ["load"] + ["warmup" if not i else "update" for i in range(offset, count)]
    if cp:
        phases.append("checkpoint")
    if not paused:
        phases.extend(["validation", "save"])
    fault = report["failure"] if failed else None
    if failed:
        require(isinstance(fault, dict), "gpu_failure")
        assert isinstance(fault, dict)
        length = check_failure(
            row, fault, count, cuda, device, offset, report["checkpoint_manifest"]
        )
        if offset and fault["phase"] == "load":
            offset = 0
        phases = phases[:length]
    require(
        (raw.endswith(b"\n") and raw.count(b"\n") == len(phases)) if phases else not raw,
        "gpu_phases",
    )
    rows = raw[:-1].split(b"\n") if raw else []
    timed = total = 0
    first_tokens = 0
    update = offset
    duration = overhead = 0.0
    elapsed_ns = 0
    allocated = reserved = None
    peaks: list[int] = []
    sample_ids: list[str] = []
    order = [] if transformer else groups(config["seed"])
    for i, earlier in enumerate(order[:offset]):
        width = 8 if i == 0 else 16
        total += width + sum(1 + n % width for n in earlier[1:])
    for seq, (line, phase) in enumerate(zip(rows, phases, strict=True), start=1):
        require(0 < len(line) < MAX_ROW, "gpu_line")
        step = decode(line)
        control = receipt.step(step, phase, update, paused, elapsed_ns) if receipt else {}
        if receipt and receipt.split is not None:
            if receipt.split == update:
                first_tokens = total
            pair = receipt.target["pair"]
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
            if transformer:
                width, units = gpu_transformer.WORK[update]
                sample_hash = step["sample_hash"]
                sample_ids.append(sample_hash)
            else:
                samples = order[update]
                sample_hash = fingerprint(samples)
                width = 8 if not update else 16
                units = width + sum(1 + i % width for i in samples[1:])
            total += units
            update += 1
            loss = step["loss"]
            require(fp32(loss) and loss is not None and loss >= 0, "gpu_loss")
            if transformer:
                assert loss is not None
                gpu_transformer.same_loss(loss / units, gpu_transformer.LOSSES[update - 1])
        if phase == "update":
            if params.get("allocator_test") and update == 2:
                require(a is not None and a >= gpu_quota.CHUNK * pair[0], "gpu_quota")
            if a is not None:
                peaks.append(a)
            timed += units
            duration += elapsed
        elif phase in {"validation", "save", "checkpoint"}:
            overhead += elapsed
            if phase == "validation":
                width, units = (384, 7680) if transformer else (16, 256)
        expected = identity | {
            **control,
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
    if fault is not None:
        elapsed_ns += round(fault["elapsed_ms"] * 1_000_000)
        if cuda:
            allocated = max(allocated or 0, fault["allocated_peak_b"])
            reserved = max(reserved or 0, fault["reserved_peak_b"])
            require(reserved <= row["actual"]["device"]["total_bytes"], "gpu_allocation")
    timeout = row["plan"]["research"]["timeout_s"]
    require(
        elapsed_ns <= row["ended_ns"] - row["started_ns"]
        and (timeout is None or elapsed_ns <= timeout * 1_000_000_000),
        "gpu_elapsed",
    )
    checkpoint = None
    if cp and (not failed or "checkpoint" in phases):
        checkpoint = gpu_checkpoint.check(
            row,
            out,
            files,
            config,
            order,
            update,
            total,
            saved=saved,
            metrics=not (failed or paused or purpose == "probe"),
        )
    outcome = receipt.finish(paused, elapsed_ns) if receipt else None
    segments = receipt.segments(update) if receipt else {}
    measurement = gpu_transformer.inputs(report, sample_ids, count) if transformer else {}
    if gpu_meter.active(row["plan"]):
        if checkpoint and model:
            require(
                checkpoint["weights_hash"] == fingerprint(model["weights"])
                and checkpoint["ema_hash"] == fingerprint(model["ema"]),
                "gpu_checkpoint",
            )
        edges = report["edges"]
        names = ["ready", *phases] + (["failure"] if failed else [])
        require(cuda and isinstance(edges, list) and len(edges) == len(names), "gpu_meter")
        earliest = row["started_ns"]
        for n, (edge, name) in enumerate(zip(edges, names, strict=True)):
            require(
                gpu_meter.checked(edge, n, earliest, row["ended_ns"]) and edge[1] == name,
                "gpu_meter",
            )
            if n:
                source_step = fault if name == "failure" else decode(rows[n - 1])
                assert source_step is not None
                require(edge[3] - edge[2] == round(source_step["elapsed_ms"] * 1e6), "gpu_meter")
            earliest = edge[3]
        initial, inputs = report["initial_hash"], report["input_hashes"]
        completed = update - offset
        extra = int(bool(fault and fault["phase"] in gpu_failures.STAGES | {"optimizer"}))
        require(
            (gpu_checkpoint.identifier(initial, 64) if "load" in phases else initial is None)
            and isinstance(inputs, list)
            and len(inputs) == completed + extra
            and all(gpu_checkpoint.identifier(k, 64) for k in inputs)
            and len(set(inputs)) == len(inputs),
            "gpu_meter",
        )
        measurement = {
            "edges": edges,
            "initial_hash": initial,
            "input_hashes": inputs,
            "allocator_b": min(2048, row["plan"]["research"]["vram_limit_mib"]) << 20,
        }
        if source and "load" in phases:
            restored = report.get("restored_state_hash")
            require(
                gpu_checkpoint.identifier(restored, 64)
                and row["actual"]["resume"]["files"]
                == {"manifest.json": source["manifest_hash"], "state.json": restored},
                "gpu_checkpoint",
            )
            gpu_checkpoint.verify_loaded(out.parent, source, restored, initial)
            measurement["restored_state_hash"] = restored
        if params.get("allocator_test"):
            measurement.update(gpu_quota.check_buffer(row["plan"]["gpu"], pair, report, fault))
            measurement["allocator_b"] = measurement["input_buffer"]["limit_b"]
    expected = identity | {
        **measurement,
        **segments,
        "model_hash": fingerprint(model) if saved else None,
        "purpose": purpose,
        "actual_config": config,
        "framework": fw,
        "device": device,
        "phases": dict(Counter(phases)),
        "last_seq": len(phases),
        "updates": update,
        "samples": update * batch,
        "tokens": total,
        "allocated_peak_b": allocated,
        "reserved_peak_b": reserved,
        "status": "failed" if failed else "checkpoint_exit" if paused else "complete",
        "failure": fault,
        "checkpoint_manifest": checkpoint["manifest_hash"] if checkpoint else None,
    }
    require(encode(report) == encode(expected), "gpu_report")
    result = {
        **measurement,
        "purpose": purpose,
        "updates": update,
        "tokens": total,
        "samples": update * batch,
        "unit": "tokens",
        "phases": expected["phases"],
        "allocated_b": allocated,
        "reserved_b": reserved,
        "framework": fw,
        "actual_config": config,
        "update_peaks_b": peaks,
        "report_hash": files["airm-report.json"]["sha256"],
        "steps_hash": files["airm-steps.jsonl"]["sha256"],
    }
    if transformer:
        result["weights_hash"] = files["weights.f32"]["sha256"]
    if outcome:
        result.update(control=outcome, **segments)
    if receipt and receipt.split is not None:
        result["segment_work"] = [
            {"updates": n, "samples": 16 * n, "tokens": tokens}
            for n, tokens in (
                (receipt.split, first_tokens),
                (update - receipt.split, total - first_tokens),
            )
        ]
    if checkpoint:
        result.update(checkpoint=checkpoint, first_update=offset + 1)
    if failed:
        if saved:
            result["model_hash"] = expected["model_hash"]
        return result | {"status": "failed", "failure": fault}
    speed = timed * 1000 / duration
    require(math.isfinite(speed), "gpu_elapsed")
    return result | {
        "status": "checkpoint_exit" if paused else "verified",
        "throughput": speed,
        "timed_units": timed,
        "timed_ms": duration,
        "validation_save_ms": overhead,
        "model_hash": expected["model_hash"],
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
        result: Record = check(row, folder / "out", data["files"])
    except INVALID as exc:
        result = {
            "status": "unverified",
            "reason": exc.code if isinstance(exc, Problem) else "gpu_report",
        }
        if "online" in tag:
            try:
                raw = gpu_boundary.read(folder)
                result["control"] = {
                    "state": "unknown",
                    "request_hash": digest(raw) if raw is not None else None,
                }
            except INVALID:
                result["control"] = {"state": "unknown"}
    if probe:
        data.update(collection=None, metrics=None, collection_reason=None)
    return result


def attach(row: Record, observation: Record, report: Record):
    tag = row["plan"]["gpu"]
    details = observation["details"]
    if not gpu_meter.reconcile(row, observation, report) and report["status"] in (
        "verified",
        "checkpoint_exit",
    ):
        report.update(
            status="unverified",
            reason="gpu_meter" if gpu_meter.active(row["plan"]) else "gpu_samples",
        )
    if "online" in tag:
        gpu_boundary.qualify(row, observation, report)
        if gpu_meter.active(row["plan"]):
            report["cuda_control"] = tag["online"]["cuda_control"]
    details["report"] = report
    if tag["purpose"] == "probe":
        details["probe_status"] = (
            "failed"
            if row["exit_code"] != 0
            else "passed"
            if report["status"] == "verified"
            else "unverified"
        )
