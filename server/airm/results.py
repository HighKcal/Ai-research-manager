"""Final-only metric validation and comparison. Never choose outputs by mtime."""

import math
import os
from decimal import Decimal
from pathlib import Path

from . import gpu_profile, training
from .common import Problem, Record, decode, digest, require
from .files import MAX_INPUT, beneath, read_fd, root_handle, scan, stream_hash


def inventory(out: Path, seal: bool = False, *, large: bool = False) -> tuple[Record, bytes | None]:
    manifest = {}
    metrics = None
    with root_handle(out) as root:
        if seal:
            os.fchmod(root, 0o500)
        for name in scan(root, max_files=None if large else 512):
            with beneath(root, name) as fd:
                if seal:
                    os.fchmod(fd, 0o400)
                if large and name != "metrics.json":
                    sha = stream_hash(fd)
                else:
                    data = read_fd(fd, MAX_INPUT)
                    sha = digest(data)
                    if name == "metrics.json":
                        metrics = data
                st = os.fstat(fd)
                manifest[name] = {
                    "size": st.st_size,
                    "sha256": sha,
                    "identity": [st.st_dev, st.st_ino],
                }
        if seal:
            for folder, _, _ in os.walk(out, topdown=False):
                os.chmod(folder, 0o500, follow_symlinks=False)
    return manifest, metrics


def evaluation(plan: Record, device: Record) -> Record:
    # A replay or simulated device can never produce a measured observation.
    if device.get("source") in ("simulated", "unknown"):
        return {**plan["evaluation"], "source": device["source"]}
    return plan["evaluation"]


def collect(r: Record, out: Path) -> Record:
    plan = r["plan"]
    try:
        large = bool(plan.get("research"))
        files, data = inventory(out, True, large=large)
        repeat, _ = inventory(out, large=large)
        require(files == repeat, "output_unstable", 503)
    except Problem as exc:
        if exc.code not in (
            "unsafe_path",
            "unsafe_file",
            "file_too_large",
            "too_deep",
            "too_many_files",
        ):
            raise
        return {
            "files": {},
            "collection": "invalid",
            "collection_reason": exc.code,
            "metrics": None,
            "differences": {},
        }
    old = r.get("provisional") or {}
    differences = {
        k: {"provisional": old.get(k), "final": files.get(k)}
        for k in old.keys() | files.keys()
        if old.get(k) != files.get(k)
    }
    result: Record = {
        "files": files,
        "differences": differences,
        "metrics": None,
        "collection": "missing",
        "collection_reason": "metrics_missing",
    }
    if any(
        k in old and k in files and old[k]["identity"] != files[k]["identity"] for k in differences
    ):
        return {**result, "collection": "invalid", "collection_reason": "output_replaced"}
    if not data:
        return (
            result
            if data is None
            else {**result, "collection": "invalid", "collection_reason": "empty_file"}
        )
    try:
        raw = decode(data)
        require(
            isinstance(raw, dict)
            and set(raw) == {"schema", "run_id", "observations"}
            and type(raw["schema"]) is int
            and raw["schema"] == 1,
            "metric_schema",
        )
        require(raw["run_id"] == r["run_id"], "wrong_run")
        require(
            isinstance(raw["observations"], list) and len(raw["observations"]) == 1, "metric_count"
        )
        value = raw["observations"][0]
        require(isinstance(value, dict), "metric_schema")
        score = value.pop("value")
        require(type(score) in (float, int) and math.isfinite(score), "invalid_value")
        require(
            value == evaluation(plan, gpu_profile.recorded_device(r))
            and value.get("source") != "unknown"
            and type(value["denominator"]) is int,
            "wrong_evaluation",
        )
        require(all(name in files for name in plan["required_outputs"]), "required_output_missing")
        extra = training.verify_out(r, out, score, files) if plan.get("training") else None
        if plan.get("research") and plan["device"] == "gpu":
            # A submitted GPU preference is not evidence that the payload used CUDA.
            # Only accept a matching allocation inside the actual execution interval.
            from .occupancy import evidence

            result["cuda_trace_id"] = evidence(r, out.parent)
        return {
            **result,
            "training": extra,
            "collection": "valid",
            "metrics": {**value, "value": score},
            "collection_reason": None,
        }
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        RecursionError,
        Problem,
    ) as exc:
        code = exc.code if isinstance(exc, Problem) else "metric_schema"
        return {**result, "collection": "invalid", "collection_reason": code}


def summary(row: Record) -> Record:
    plan = row["plan"]
    return {
        key: row.get(key)
        for key in (
            "run_id",
            "project_id",
            "batch_id",
            "position",
            "name",
            "state",
            "version",
            "device",
            "baseline_id",
            "dependency_id",
            "retry_of",
            "reason",
            "created_at",
            "started_at",
            "ended_at",
            "exit_code",
            "signal",
            "revision_id",
            "actual_revision_id",
            "metrics",
            "collection",
            "collection_reason",
        )
    } | {
        **({"research": plan["research"]} if plan.get("research") else {}),
        **(
            {"gpu_attempt": {k: plan["gpu"][k] for k in ("gpu_plan_id", "ordinal", "purpose")}}
            if plan.get("gpu")
            else {}
        ),
        "parameters": plan["parameters"],
        "seed": plan["seed"],
        "evaluation": evaluation(plan, gpu_profile.recorded_device(row)),
        "hypothesis": plan["hypothesis"],
        "partial": row["state"] != "succeeded" and row["metrics"] is not None,
    }


def compare(base: Record, run: Record) -> Record:
    from .gpu_comparison import evaluate

    result = _metrics(base, run)
    if any(r["plan"].get("gpu", {}).get("purpose") == "probe" for r in (base, run)):
        result.update(delta=None, reason="probe", direction=None, hypothesis="unjudged")
    return evaluate(result, base, run)


def _metrics(base: Record, run: Record) -> Record:
    before, after = summary(base), summary(run)
    changes = {
        k: [before[k], after[k]] for k in ("seed", "device", "revision_id") if before[k] != after[k]
    }
    for key in before["parameters"].keys() | after["parameters"].keys():
        left, right = before["parameters"].get(key), after["parameters"].get(key)
        if left != right:
            changes["parameters." + key] = [left, right]
    for key in before.get("research", {}).keys() | after.get("research", {}).keys():
        left, right = before.get("research", {}).get(key), after.get("research", {}).get(key)
        if left != right:
            changes["research." + key] = [left, right]
    result: Record = {
        "base": before,
        "target": after,
        "changed": changes,
        "delta": None,
        "direction": None,
        "hypothesis": "unjudged",
        "incompatible": [],
        "reason": None,
    }
    a, b = before["metrics"], after["metrics"]
    if not a or not b or before["collection"] != "valid" or after["collection"] != "valid":
        return {**result, "reason": "missing_or_invalid"}
    if before["partial"] or after["partial"]:
        return {**result, "reason": "partial"}
    incompatible = sorted(k for k in a.keys() | b.keys() if k != "value" and a.get(k) != b.get(k))
    if incompatible:
        return {**result, "reason": "different_evaluation", "incompatible": incompatible}
    delta = Decimal(str(b["value"])) - Decimal(str(a["value"]))
    if not math.isfinite(float(delta)):
        return {**result, "reason": "overflow"}
    gain = delta if a["direction"] == "higher" else -delta
    result.update(
        delta=float(delta),
        unit="%p" if a["unit"] == "%" else a["unit"],
        direction="improved" if gain > 0 else "worse" if gain < 0 else "equal",
    )
    hypothesis = after["hypothesis"]
    if (
        hypothesis
        and after["baseline_id"] == before["run_id"]
        and before["run_id"] != after["run_id"]
    ):
        score = delta if hypothesis["direction"] == "higher" else -delta
        result["hypothesis"] = (
            "supported"
            if score > 0 and score >= Decimal(str(hypothesis["threshold"]))
            else "unsupported"
        )
    return result
