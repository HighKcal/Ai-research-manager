"""Stream a sealed research trace. Never turn a device-wide reading into a run peak."""

import hashlib
import os
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from .gpu_meter import Trace

from .common import Problem, Record, decode, encode, fingerprint, now, require
from .db import DB
from .files import beneath, root_handle
from .gpu_failures import MIB, Pressure

MAX_LINE = 64 * 1024
MAX_GAP_NS = 1_500_000_000
KNOWN_ERRORS = {
    "cgroup",
    "pid_scope",
    "probe_error",
    "absent",
    "temperature_c_missing",
    "utilization_percent_missing",
    "monitor_lost",
    "external_compute",
    "busy",
    "gpu_load",
}


def empty(reason: str, quality: str = "missing") -> Record:
    return {
        "schema_version": 1,
        "quality": quality,
        "trace_hash": None,
        "sample_count": 0,
        "missing_count": 0,
        "max_gap_ns": None,
        "run_peak_b": None,
        "free_min_b": None,
        "ram_peak_b": None,
        "details": {"reason": reason},
    }


def number(value, limit: int = 2**63 - 1) -> int:
    require(type(value) is int and 0 <= value <= limit, "invalid_number")
    return value


def allocation(values, total: int) -> int | None:
    if values is None:
        return None
    require(isinstance(values, dict), "invalid_allocation")
    missing = not values
    amount = 0
    for pid, value in values.items():
        require(
            pid.isascii() and pid.isdecimal() and 0 < int(pid) < 2**31 and not pid.startswith("0"),
            "invalid_pid",
        )
        if value is None or value == "N/A":
            missing = True
        else:
            amount += number(value, total)
    require(amount <= total, "invalid_allocation")
    return None if missing else amount


def recorded_device(row: Record) -> Record:
    """Distinguish malformed execution evidence from an ordinary pending plan."""
    actual = row.get("actual")
    plan = row.get("plan") or {}
    if actual is None:
        return {"source": "unknown"} if plan.get("gpu") and row.get("started_at") else {}
    if not isinstance(actual, dict) or not isinstance(actual.get("device"), dict):
        return {"source": "unknown"}
    device = actual["device"]
    if "source" in device and device["source"] not in ("simulated", "measured"):
        return device | {"source": "unknown"}
    # Physical NVML readings can predate the explicit source field. For a
    # delegated attempt, the frozen evaluation also records the effective source.
    if plan.get("gpu") and plan.get("evaluation"):
        expected = plan["evaluation"]
        if device.get("source") == "simulated":
            expected = expected | {"source": "simulated"}
        env = actual.get("env")
        if (
            not isinstance(env, dict)
            or env.get("AIRM_EVALUATION") != encode(expected)
            or "source" not in device
            and not device.get("driver")
        ):
            return device | {"source": "unknown"}
    return device


def origin(row: Record) -> str:
    device = recorded_device(row)
    source = device.get("source", "measured" if device.get("driver") else "unknown")
    return source if source in ("measured", "simulated") else "unknown"


def _amount(item: Record, end: int | None = None) -> int | None:
    """Validity shared by recent, whole-file and positive CUDA evidence paths."""
    number(item["at"], 2**53 - 1)
    for k in ("cpu_usec", "memory_bytes"):
        if item[k] is not None:
            number(item[k])
    gpu, errors = item["gpu"], item["errors"]
    require(
        isinstance(gpu, dict)
        and isinstance(errors, list)
        and all(isinstance(k, str) for k in errors),
        "invalid_line",
    )
    values = gpu.get("run_vram_bytes")
    require(
        not values
        or (
            gpu.get("state") == "busy"
            and not ({"pid_scope", "monitor_lost", "absent", "probe_error"} & set(errors))
        ),
        "invalid_device",
    )
    if gpu["state"] in ("probe_error", "absent"):
        return None
    require(gpu["state"] in ("idle", "busy", "insufficient_memory"), "invalid_device")
    size = number(gpu["total_bytes"])
    free = number(gpu["free_bytes"], size)
    require(size > 0, "invalid_device")
    if "used_bytes" in gpu:
        require(number(gpu["used_bytes"], size) + free <= size, "invalid_device")
    amount = allocation(values, size)
    if "nvml_ns" in gpu or "scope_ns" in gpu:
        # An attributed reading needs both the NVML query and the final
        # membership check inside the process lifetime. Old traces have neither clock.
        nvml, scope = gpu.get("nvml_ns"), gpu.get("scope_ns")
        finish = item["meter"]["ended_ns"]
        require(
            type(nvml) is int
            and type(scope) is int
            and type(finish) is int
            and item["mono_ns"] <= nvml <= scope <= finish
            and (amount is None or end is None or finish <= end),
            "invalid_device",
        )
    return amount


def check_sample(item: Record, row: Record, previous: int) -> int:
    """Missing legacy tags are distinct from an explicit ownership conflict."""
    try:
        _amount(item, row.get("ended_ns"))
    except Problem, KeyError, TypeError, ValueError, OverflowError:
        raise Problem(409, "cuda_evidence") from None
    gpu = item["gpu"]
    stamp = item["mono_ns"]
    require(
        type(stamp) is int
        and previous < stamp < 2**63
        and item["run_id"] == row["run_id"]
        and item.get("scope", "service_cgroup") == "service_cgroup"
        and gpu.get("scope", "whole_device") == "whole_device"
        and all(item[k] == row.get(k) for k in ("boot", "invocation", "cgroup") if k in item)
        and gpu.get("source", origin(row)) == origin(row)
        and (
            "total_bytes" not in gpu
            or recorded_device(row).get("total_bytes", gpu["total_bytes"]) == gpu["total_bytes"]
        )
        and (
            gpu.get("uuid") == row["plan"]["gpu_uuid"]
            or ("uuid" not in gpu and gpu.get("state") in ("absent", "probe_error"))
        ),
        "cuda_evidence",
        409,
    )
    return stamp


def trace_id(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns


def summarize(
    stream: BinaryIO,
    run_id: str,
    start: int,
    end: int,
    uuid: str,
    *,
    identity: Record | None = None,
    source: str | None = None,
    initial_events: Record | None = None,
    headroom_b: int = 768 * MIB,
    device_bytes: int | None = None,
    meter: Trace | None = None,
) -> Record:
    """Single pass, bounded buffers and counters. Times are monotonic nanoseconds."""
    if type(start) is not int or type(end) is not int or not 0 < start <= end < 2**63:
        return empty("interval_missing")
    sha = hashlib.sha256()
    previous = count = missing = before = after = gap = offset = 0
    first_valid = None
    leading = trailing = 0
    last_valid = start
    peak = ram = low = cpu_start = cpu_end = ram_high = None
    external = external_peak = None
    pressure = Pressure(headroom_b)
    first_pressure = None
    cpu_count = 0
    total = device_bytes
    errors: Counter[str] = Counter()
    first_events = (
        {k: number(initial_events[k]) for k in ("oom", "oom_kill")} if initial_events else {}
    )
    start_covered = bool(first_events)
    end_covered = False
    last_events = first_events
    event_count = int(bool(first_events))
    invalid = None
    attributed = True
    while raw := stream.readline(MAX_LINE + 1):
        sha.update(raw)
        if invalid:
            continue
        if len(raw) > MAX_LINE or not raw.endswith(b"\n"):
            invalid = "line_limit" if len(raw) > MAX_LINE else "incomplete_line"
            continue
        try:
            item = decode(raw)
            require(isinstance(item, dict) and item["run_id"] == run_id, "wrong_run")
            stamp = number(item["mono_ns"])
            require(stamp > previous, "time_order")
            previous = stamp
            if identity:
                for key, expected in identity.items():
                    if key not in item:
                        attributed = False
                    else:
                        require(item[key] == expected, "service_mismatch")
            if item.get("scope") != "service_cgroup":
                require("scope" not in item, "wrong_scope")
                attributed = False
            gpu = item["gpu"]
            require(isinstance(gpu, dict), "invalid_device")
            if gpu.get("scope") != "whole_device":
                require("scope" not in gpu, "wrong_scope")
                attributed = False
            if source:
                require(gpu.get("source", source) == source, "mixed_source")
            absent = gpu["state"] in ("absent", "probe_error")
            require(gpu.get("uuid", uuid if absent else None) == uuid, "wrong_device")
            amount = _amount(item, end)
            size = 0
            free = None
            if not absent:
                size = gpu["total_bytes"]
                require(total in (None, size), "device_changed")
                total = size
                free = gpu["free_bytes"]
            # These kernel counters refer to the entire service, including teardown.
            if item.get("memory_peak_bytes") is not None:
                ram_high = max(ram_high or 0, number(item["memory_peak_bytes"]))
            if item.get("memory_events") is not None:
                events = {k: number(item["memory_events"][k]) for k in ("oom", "oom_kill")}
                if not first_events:
                    first_events = events
                require(all(events[k] >= last_events.get(k, 0) for k in events), "event_order")
                last_events = events
                event_count += 1
                start_covered |= stamp <= start
                end_covered |= stamp >= end
            if stamp < start or stamp > end:
                before += int(stamp < start)
                after += int(stamp > end)
                continue
            if meter:
                meter.feed(item, amount)
            count += 1
            issues = item["errors"]
            for issue in issues:
                errors[issue if issue in KNOWN_ERRORS else "other"] += 1
            if amount is None:
                missing += 1
                trailing += 1
            else:
                if first_valid is None:
                    first_valid = stamp
                    leading = missing
                trailing = 0
                gap = max(gap, stamp - last_valid)
                last_valid = stamp
                if peak is None or amount > peak:
                    peak, offset = amount, stamp - start
            if free is not None:
                low = free if low is None else min(low, free)
            if item.get("memory_bytes") is not None:
                ram = max(ram or 0, number(item["memory_bytes"]))
            if item.get("cpu_usec") is not None:
                cpu_count += 1
                current_cpu = number(item["cpu_usec"])
                require(cpu_end is None or current_cpu >= cpu_end, "cpu_order")
                cpu_end = current_cpu
                if cpu_start is None:
                    cpu_start = cpu_end
            occupancy = None
            if not absent and gpu.get("external_count") is not None:
                external = max(external or 0, number(gpu["external_count"]))
                if gpu.get("external_vram_bytes") is not None:
                    occupancy = number(gpu["external_vram_bytes"], size)
                    external_peak = max(external_peak or 0, occupancy)
            pressure.feed(free if not issues and amount is not None else None, occupancy)
            if pressure.active and first_pressure is None:
                first_pressure = stamp
        except Problem as exc:
            invalid = exc.code
        except ValueError, TypeError, KeyError, RecursionError, OverflowError:
            invalid = "invalid_line"
    if invalid or not previous:
        return empty(invalid or "empty_trace", "invalid" if invalid else "missing") | {
            "trace_hash": sha.hexdigest()
        }
    # A late first PID reading and an internal gap are different evidence.
    # Preserve the old quality gate and hashes of complete observations.
    window = {}
    if missing and first_valid is not None:
        window["vram_window"] = {
            "before_first": leading,
            "between": missing - leading - trailing,
            "after_last": trailing,
            "first_ms": (first_valid - start) / 1e6,
            "last_ms": (last_valid - start) / 1e6,
        }
    gap = max(gap, end - last_valid)
    complete = (
        attributed
        and not errors
        and not missing
        and count >= 3
        and gap <= MAX_GAP_NS
        and peak is not None
        and peak > 0
    )
    return {
        "schema_version": 1,
        "quality": "complete" if complete else "partial",
        "trace_hash": sha.hexdigest(),
        "sample_count": count,
        "missing_count": missing,
        "max_gap_ns": gap,
        "run_peak_b": peak,
        "ram_peak_b": ram,
        "free_min_b": low,
        "details": {
            **window,
            **({"cuda_window": meter.summary()} if meter else {}),
            "duration_ms": (end - start) / 1e6,
            "peak_offset_ms": offset / 1e6 if peak is not None else None,
            "before": before,
            "after": after,
            "errors": dict(errors),
            "attributed": attributed,
            "cpu_delta_usec": cpu_end - cpu_start
            if cpu_count > 1 and cpu_end is not None and cpu_start is not None
            else None,
            "memory_peak_b": ram_high,
            "events_complete": start_covered and end_covered and event_count > 1,
            "memory_events": {k: last_events[k] - v for k, v in first_events.items()}
            if event_count > 1
            else None,
            "external_count_max": external,
            "external_peak_b": external_peak,
            "pressure": pressure.summary(),
            "pressure_first_ns": first_pressure,
        },
    }


def eligible(row: Record) -> bool:
    return bool(row["device"] == "gpu" and row["plan"].get("research"))


def margin(db: DB, row: Record) -> int:
    from . import gpu_plans

    tag = row["plan"].get("gpu")
    return gpu_plans.get(db, tag["gpu_plan_id"])["policy"]["headroom_mib"] if tag else 768


def recent_pressure(samples: list[Record], headroom_mib: int) -> Record:
    """A display hint for a live run, based on the checked tail only."""
    trend = Pressure(headroom_mib * MIB)
    for item in samples:
        gpu = item["gpu"]
        amount = _amount(item)
        valid = amount is not None and not item["errors"]
        external = gpu.get("external_vram_bytes")
        trend.feed(
            gpu.get("free_bytes") if valid else None,
            number(external, gpu["total_bytes"]) if valid and external is not None else None,
        )
    return trend.summary()


def observe(folder: Path, row: Record, expected=None, *, headroom_mib: int = 768) -> Record:
    from . import gpu_meter

    actual = row.get("actual") or {}
    device = recorded_device(row)
    source = origin(row)
    ids = {k: row.get(k) for k in ("boot", "invocation", "cgroup")}
    uuid = row["plan"]["gpu_uuid"]
    try:
        require(
            device.get("uuid") == uuid
            and all(v and actual.get(k) == v for k, v in ids.items())
            and all(actual.get(k) == row[k] for k in ("run_id", "plan_hash")),
            "service_mismatch",
        )
        with (
            root_handle(folder) as root,
            beneath(root, "resources.jsonl") as fd,
            os.fdopen(fd, "rb", closefd=False) as stream,
        ):
            st = os.fstat(fd)
            require(expected is None or trace_id(st) == expected, "trace_changed")
            result = summarize(
                stream,
                row["run_id"],
                row["started_ns"],
                row["ended_ns"],
                uuid,
                identity=ids,
                source=source,
                initial_events=actual.get("memory_events_before"),
                headroom_b=headroom_mib * MIB,
                device_bytes=device.get("total_bytes"),
                meter=gpu_meter.Trace(row) if gpu_meter.active(row["plan"]) else None,
            )
            current = os.fstat(fd)
            with root_handle(folder) as check, beneath(check, "resources.jsonl") as again:
                require(
                    os.path.samestat(current, os.fstat(again))
                    and current.st_nlink == 1
                    and st.st_size == stream.tell() == current.st_size
                    and st.st_ctime_ns == current.st_ctime_ns,
                    "trace_changed",
                )
    except Problem as exc:
        result = (
            empty("trace_missing") if exc.code == "path_missing" else empty(exc.code, "invalid")
        )
    except (
        OSError,
        ValueError,
        TypeError,
        ArithmeticError,
        RuntimeError,
        LookupError,
        AttributeError,
    ):
        # Only this auxiliary read is optional. Failures persisting it must roll back.
        result = empty("summary_error", "invalid")
    result["details"].update(boot=ids["boot"], uuid=uuid, driver=device.get("driver"))
    return result | {"source": source}


def save(db: DB, row: Record, result: Record):
    db.execute(
        "INSERT INTO gpu_observations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            row["run_id"],
            row["project_id"],
            result["schema_version"],
            result["source"],
            result["quality"],
            result["trace_hash"],
            result["sample_count"],
            result["missing_count"],
            result["max_gap_ns"],
            result["run_peak_b"],
            result["free_min_b"],
            result["ram_peak_b"],
            encode(result["details"]),
            now(),
        ),
    )

    if row["plan"].get("gpu"):
        require(
            db.execute(
                "UPDATE gpu_attempts SET result_hash=? WHERE run_id=? AND result_hash IS NULL AND processed_at IS NULL",
                (fingerprint(raw_observation(db, row["run_id"])), row["run_id"]),
            ).rowcount
            == 1,
            "gpu_attempt",
            409,
        )


def raw_observation(db: DB, key: str) -> Record | None:
    return db.execute("SELECT * FROM gpu_observations WHERE run_id=?", (key,)).fetchone()


def stored(db: DB, key: str) -> Record | None:
    """A damaged attempt must not poison a whole screen or become observed history."""
    obs = raw_observation(db, key)
    seal = db.execute(
        "SELECT a.result_hash,p.grant_json,r.started_at,r.ended_at,r.released_at FROM gpu_attempts a "
        "JOIN gpu_plans p USING(gpu_plan_id,project_id) JOIN runs r USING(run_id,project_id) "
        "WHERE a.run_id=?",
        (key,),
    ).fetchone()
    if (
        seal
        and (
            seal["result_hash"] is not None
            or (
                seal["grant"].get("seal_observation")
                and seal["released_at"]
                and seal["started_at"]
                and seal["ended_at"]
            )
        )
        and (not obs or fingerprint(obs) != seal["result_hash"])
    ):
        return empty("gpu_integrity", "invalid") | {"source": "unknown"}
    return obs


def public(result: Record) -> Record:
    gap = result["max_gap_ns"]
    return {
        k: v
        for k, v in result.items()
        if k not in ("max_gap_ns", "schema_version", "project_id", "run_id")
    } | {
        "schema": result["schema_version"],
        "scope": "service_cgroup",
        "max_gap_ms": gap / 1e6 if gap is not None else None,
    }
