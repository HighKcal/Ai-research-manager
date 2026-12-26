"""Bounded NVML probes. A failed or incomplete observation can never authorize launch."""

import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import desktop, occupancy, training
from .common import PLATFORM, Problem, Record, decode, digest, encode, now, require
from .db import Store
from .secrets import local_file


def admission_state(has_compute: bool, free_bytes: int, minimum_mib: int) -> str:
    # This is the raw NVML state. Permission to coexist is a separate decision.
    if has_compute:
        return "busy"
    return "idle" if free_bytes >= minimum_mib * 1024**2 else "insufficient_memory"


def nvml_snapshot(
    target: str, minimum: int, *, graphics: bool = False, metered: bool = False
) -> Record:
    import pynvml as nv

    nv.nvmlInit()
    try:
        found = []
        count = nv.nvmlDeviceGetCount()
        for index in range(count):
            handle = nv.nvmlDeviceGetHandleByIndex(index)
            uuid = nv.nvmlDeviceGetUUID(handle)
            require(bool(uuid), "probe_error")
            if target == uuid:
                found.append(handle)
        if not found:
            return {"state": "absent", "uuid": target}
        require(len(found) == 1, "probe_error")
        h = found[0]
        # This runs inside the probe subprocess, after startup and device discovery.
        nvml_ns = time.monotonic_ns()
        memory: Any = nv.nvmlDeviceGetMemoryInfo(h)
        procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
        require(
            procs is not None and memory.total > 0 and 0 <= memory.free <= memory.total,
            "probe_error",
        )
        driver = nv.nvmlSystemGetDriverVersion()
        name = nv.nvmlDeviceGetName(h)
        minor = nv.nvmlDeviceGetMinorNumber(h)
        require(driver and name and type(minor) is int and minor >= 0, "probe_error")
        result: Record = {
            "state": admission_state(bool(procs), memory.free, minimum),
            "uuid": target,
            "minor": minor,
            "name": name,
            "driver": driver,
            "total_bytes": memory.total,
            "free_bytes": memory.free,
            "used_bytes": memory.used,
            "compute": {str(p.pid): p.usedGpuMemory for p in procs},
        }
        require(len(result["compute"]) == len(procs), "probe_error")
        if metered:
            result["nvml_ns"] = nvml_ns
        if graphics:
            result["device_count"] = count
            result["graphics"] = [str(p.pid) for p in nv.nvmlDeviceGetGraphicsRunningProcesses(h)]
        readings: dict[str, Any] = {
            "utilization_percent": lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu,
            "temperature_c": lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
        }
        for key, fn in readings.items():
            try:
                result[key] = fn()
            except nv.NVMLError:
                result[key] = None
        return result
    finally:
        nv.nvmlShutdown()


def validate_snapshot(result: Record, plan: Record):
    require(result["uuid"] == plan["gpu_uuid"], "probe_error")
    if result["state"] == "absent":
        return
    require(
        all(isinstance(result[k], str) and result[k] for k in ("name", "driver"))
        and all(
            type(result[k]) is int and result[k] >= 0
            for k in ("minor", "free_bytes", "total_bytes", "used_bytes")
        )
        and result["free_bytes"] + result["used_bytes"] <= result["total_bytes"]
        and result["total_bytes"] > 0
        and isinstance(result["compute"], dict)
        and all(
            pid.isdecimal()
            and int(pid) > 0
            and (amount is None or (type(amount) is int and amount >= 0))
            for pid, amount in result["compute"].items()
        ),
        "probe_error",
    )
    expected = admission_state(bool(result["compute"]), result["free_bytes"], plan["min_vram_mib"])
    require(result["state"] == expected, "probe_error")


def probe(plan: Record, *, graphics: bool = False, metered: bool = False) -> Record:
    if plan["device"] == "cpu":
        return {"state": "idle", "gpu": None}
    try:
        output = subprocess.run(
            [
                sys.executable,
                "-BEs",
                "-m",
                "airm.devices",
                plan["gpu_uuid"],
                str(plan["min_vram_mib"]),
                *(["graphics"] if graphics else []),
                *(["meter"] if metered else []),
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            timeout=4,
            check=True,
        )
        result = decode(output.stdout)
        validate_snapshot(result, plan)
        if graphics and result["state"] != "absent":
            positions = result["graphics"]
            require(
                isinstance(positions, list)
                and all(
                    isinstance(pid, str) and pid.isdecimal() and int(pid) > 0 for pid in positions
                )
                and len(set(positions)) == len(positions)
                and type(result["device_count"]) is int,
                "probe_error",
            )
        return result
    except KeyError, ValueError, TypeError, OSError, subprocess.SubprocessError, Problem:
        return {"state": "probe_error"}


type Observer = desktop.Trial | occupancy.Admission


def desktop_reading(plan: Record, trial: Observer) -> Record:
    observed = (
        probe(plan)
        if isinstance(trial, occupancy.Admission)
        and trial.available
        and not plan.get("gpu", {}).get("cuda_trial")
        else probe(plan, graphics=True)
    )
    require(observed["state"] not in ("absent", "probe_error"), observed["state"], 409)
    if plan.get("gpu", {}).get("cuda_trial"):
        from .gpu_meter import check_ready

        check_ready(observed, plan)
    if isinstance(trial, desktop.Trial):
        training.verify_hardware(observed)
    summary = trial.review(observed)
    return {k: v for k, v in observed.items() if k not in ("compute", "graphics")} | summary


def desktop_window(plan: Record, trial: Observer) -> Record:
    first = last = None
    peak = count = 0
    low = 2**64
    while True:
        before = time.monotonic()
        reading = desktop_reading(plan, trial)
        stamp = time.monotonic()
        if first is None:
            first = stamp
            last = before
        require(last is not None and 0 <= stamp - last <= desktop.MAX_GAP, "probe_error", 409)
        peak = max(peak, reading["utilization_percent"])
        low = min(low, reading["free_bytes"])
        count += 1
        if stamp - first >= desktop.WINDOW:
            return reading | {
                "window": {
                    "duration_ms": int((stamp - first) * 1000),
                    "samples": count,
                    "peak_percent": peak,
                    "min_free_bytes": low,
                    "ended_ns": time.monotonic_ns(),
                }
            }
        last = stamp
        time.sleep(0.4)


def memory_events(cgroup: str) -> Record | None:
    path = Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "memory.events"
    try:
        counters = dict(line.split() for line in path.read_text().splitlines())
        return {k: int(counters[k]) for k in ("oom", "oom_kill")}
    except OSError, ValueError, KeyError:
        return None


def sample(
    run_id: str,
    cgroup: str,
    plan: Record,
    trial: Observer | None = None,
    *,
    payload: str | None = None,
) -> Record:
    top = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    result: Record = {
        "run_id": run_id,
        "at": now(),
        "mono_ns": time.monotonic_ns(),
        "scope": "service_cgroup",
        "cpu_usec": None,
        "memory_bytes": None,
        "gpu": None,
        "errors": [],
    }
    try:
        stats = dict(line.split() for line in (top / "cpu.stat").read_text().splitlines())
        result["cpu_usec"] = int(stats["usage_usec"])
        result["memory_bytes"] = int((top / "memory.current").read_text())
    except OSError, ValueError, KeyError:
        result["errors"].append("cgroup")
    if plan["device"] == "gpu":
        if plan.get("research"):
            # Service lifetime counters are distinct from memory.current.
            result["memory_events"] = memory_events(cgroup)
            try:
                result["memory_peak_bytes"] = int((top / "memory.peak").read_text())
            except OSError, ValueError, KeyError:
                pass
        if payload is not None:
            gpu = probe(plan, graphics=True, metered=True)
        elif isinstance(trial, desktop.Trial) or (
            isinstance(trial, occupancy.Admission)
            and not trial.available
            and plan["research"]["sharing"] == "exclusive"
        ):
            gpu = probe(plan, graphics=True)
        else:
            gpu = probe(plan)
        gpu["scope"] = "whole_device"
        if gpu["state"] in ("probe_error", "absent"):
            result["errors"].append(gpu["state"])
        else:
            for field in ("temperature_c", "utilization_percent"):
                if gpu.get(field) is None:
                    result["errors"].append(field + "_missing")
        processes = gpu.pop("compute", {})
        if payload and gpu.get("driver"):
            gpu.setdefault("source", "measured")
        try:
            if payload and gpu.get("driver"):
                gpu["scope_ns"] = time.monotonic_ns()
            ids = set((top / "cgroup.procs").read_text().splitlines())
            gpu["run_vram_bytes"] = {k: v for k, v in processes.items() if k in ids}
            if trial:
                external = {k: v for k, v in processes.items() if k not in ids}
                if payload and payload in external:
                    pending = external.pop(payload)
                    if type(pending) is not int or not 0 < pending <= gpu["total_bytes"]:
                        result["errors"].append("pid_scope")
                        if pending is None or (type(pending) is int and pending == 0):
                            gpu["lost_payload"] = {"pid": payload, "bytes": pending}
                    else:
                        gpu["unresolved_b"] = pending
                if payload and external.keys() - set(gpu.get("graphics", [])):
                    result["errors"].append("external_compute")
                try:
                    gpu.update(trial.review(gpu | {"compute": external}, running=True))
                except Problem as exc:
                    result["errors"].append(exc.code)
                except OSError, ValueError, TypeError, KeyError, IndexError:
                    result["errors"].append("monitor_lost")
            elif set(processes) - ids:
                result["errors"].append("external_compute")
        except OSError:
            result["errors"].append("pid_scope")
        gpu.pop("graphics", None)
        result["gpu"] = gpu
    return result


def require_gpu_scope(store: Store, row: Record, manifest: Record):
    # Disjoint scopes: a diagnostic token cannot ever enable a training plan.
    plan = row["plan"]
    if plan.get("research"):
        from .catalog import project
        from .gpu_queue import binding
        from .jobs import verify_research

        with store.tx() as db:
            verify_research(project(db, row["project_id"]), row, manifest, binding(db, row))
        return
    if plan.get("training") == "cuda":
        with store.tx() as db:
            training.permission(db, row)
        require(
            manifest["files"] == training.allowed_inputs()
            and plan["argv"]
            == [
                "/usr/bin/python3.14",
                "-ISu",
                "/code/train.py",
                "--seed",
                "17",
                "--lr",
                plan["parameters"]["lr"],
            ],
            "training_form",
            409,
        )
        return
    allowed = digest((PLATFORM / "configs/gpu_check.py").read_bytes())
    try:
        permit = decode(local_file(store, "gpu-test", 1024))
        require(
            isinstance(permit, dict)
            and permit.get("gpu_uuid") == plan["gpu_uuid"]
            and isinstance(permit.get("run_ids"), list)
            and len(permit["run_ids"]) == 2
            and all(isinstance(k, str) for k in permit["run_ids"])
            and len(set(permit["run_ids"])) == 2
            and row["run_id"] in permit["run_ids"],
            "gpu_unverified",
            409,
        )
    except OSError, ValueError, Problem:
        raise Problem(409, "gpu_unverified") from None
    require(
        plan["argv"][2] == "/code/gpu_check.py"
        and manifest["files"] == {"code/gpu_check.py": allowed}
        and plan["evaluation"]["source"] == "measured",
        "gpu_unverified",
        409,
    )


if __name__ == "__main__":
    print(
        encode(
            nvml_snapshot(
                sys.argv[1],
                int(sys.argv[2]),
                graphics=sys.argv[3:4] == ["graphics"],
                metered=sys.argv[3:] == ["graphics", "meter"],
            )
        )
    )
