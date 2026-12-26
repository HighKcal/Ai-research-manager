"""T23 only. Measure our service, keep other workloads anonymous, never signal PIDs."""

import os
import shutil
import sys
import time
from pathlib import Path

import pynvml
from t23_workloads import MIB, MIN_FREE, RAM, TIMEOUT, VRAM

from airm import devices
from airm.common import Record, encode, require
from airm.files import root_handle
from airm.jobs import TERMINAL, run_row, slot
from tests.support import Lab


def check_target(gpu: Record, uuid: str):
    require(
        gpu.get("uuid") == uuid
        and gpu.get("device_count") == 1
        and gpu.get("name") == "NVIDIA GeForce RTX 5060 Ti"
        and type(gpu.get("total_bytes")) is int
        and 8000 * MIB <= gpu["total_bytes"] <= 8192 * MIB,
        "device_check",
    )


def read_gpu(uuid: str, service: Path | None = None, seen: set[str] | None = None) -> Record:
    def members():
        return set((service / "cgroup.procs").read_text().split()) if service else set()

    begin = time.monotonic_ns()
    before = members()
    gpu = devices.nvml_snapshot(uuid, MIN_FREE, graphics=True)
    after = members()
    devices.validate_snapshot(gpu, {"gpu_uuid": uuid, "min_vram_mib": MIN_FREE})
    check_target(gpu, uuid)
    require(
        type(gpu["temperature_c"]) is int and type(gpu["utilization_percent"]) is int,
        "device_check",
    )
    compute = gpu["compute"]
    require(
        all(type(v) is int and 0 <= v <= gpu["total_bytes"] for v in compute.values()),
        "unknown_memory",
    )
    ours = compute.keys() & before & after
    # The driver can still list an exiting payload after it leaves cgroup.procs.
    # Do not silently transfer its memory to another job, or reclaim a reused PID.
    if seen is None:
        seen = set()
    seen.update(compute.keys() & (before | after))
    external = compute.keys() - seen
    unresolved = compute.keys() - ours - external
    ram = int((service / "memory.current").read_text()) if service else None
    return {
        "start_ns": begin,
        "end_ns": time.monotonic_ns(),
        "temperature": gpu["temperature_c"],
        "load": gpu["utilization_percent"],
        "free_b": gpu["free_bytes"],
        "used_b": gpu["used_bytes"],
        "external_count": len(external),
        "compute_only": len(external - set(gpu["graphics"])),
        "external_b": sum(compute[pid] for pid in external),
        "unresolved_count": len(unresolved),
        "unresolved_b": sum(compute[pid] for pid in unresolved),
        "members": len(ours),
        "pid_sum_b": sum(compute[pid] for pid in ours) if ours else None,
        "ram_b": ram,
    }


def preflight_issues(s: Record) -> set[str]:
    limits = {
        "vram": s["free_b"] >= MIN_FREE * MIB,
        "external_compute": s["compute_only"] == 0,
        "temperature": s["temperature"] < 70,
        "utilization": s["load"] <= 20,
    }
    return {key for key, ok in limits.items() if not ok}


def ready(s: Record) -> bool:
    return not preflight_issues(s)


def safe(s: Record) -> bool:
    return (
        s["free_b"] >= 1024 * MIB
        and s["temperature"] < 80
        and (s["pid_sum_b"] or 0) + s["unresolved_b"] <= VRAM * MIB
        and 0 <= s["ram_b"] <= RAM * MIB
    )


def preflight(directory: Path, uuid: str) -> Record:
    reads = []
    for i in range(5):
        if i:
            time.sleep(0.4)
        reads.append(read_gpu(uuid))
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    ram = int(info["MemAvailable"].split()[0]) * 1024
    disk = shutil.disk_usage(directory).free
    blocked = {key for sample in reads for key in preflight_issues(sample)}
    if ram < 8192 * MIB:
        blocked.add("ram")
    if disk < 1024 * MIB:
        blocked.add("disk")
    if blocked:
        # Fail before writing reusable pins. Only public reason codes leave the observer.
        print(encode({"preflight_load": sorted(blocked)}), file=sys.stderr)
    require(not blocked, "preflight_load")
    return {"ram_b": ram, "disk_b": disk, "samples": reads}


def observe(lab: Lab, key: str, uuid: str, output: Path):
    """Independent samples have start and end bounds. Discard straddlers in analysis."""
    timeout = time.monotonic() + TIMEOUT + 90
    folder = lab.store.root / "runs" / key
    seen: set[str] = set()
    with output.open("x") as out:
        while time.monotonic() < timeout:
            with lab.store.tx() as db:
                r = run_row(db, key)
                current = slot(db)["run_id"]
            require(current in (None, key), "wrong_slot")
            if r["state"] in TERMINAL and (not r["unit"] or r["cleaned_at"]):
                return
            # Launch and exit confirmation can transiently lag the live child.
            # Never dispatch, retry, or infer termination from an unknown state.
            require(r["state"] != "held", "trial_blocked")
            if r["started_ns"] and not r["ended_ns"] and not (folder / "end.json").exists():
                require(
                    current == key
                    and r["cgroup"].startswith("/")
                    and Path(r["cgroup"]).name == r["unit"]
                    and ".." not in Path(r["cgroup"]).parts
                    and r["actual"]["device"]["uuid"] == uuid,
                    "wrong_service",
                )
                service = Path("/sys/fs/cgroup" + r["cgroup"])
                sample_until = time.monotonic() + 0.25
                while time.monotonic() < sample_until and not (folder / "end.json").exists():
                    reading = read_gpu(uuid, service, seen)
                    out.write(encode(reading) + "\n")
                    require(safe(reading), "trial_stop")
                    time.sleep(0.003)
            else:
                time.sleep(0.04)
    raise TimeoutError("trial incomplete")


def capture(lab: Lab, key: str, uuid: str, label: str, services, timing: Record):
    pynvml.nvmlInit()
    try:
        timing["preflight"] = preflight(lab.path, uuid)
        timing["worker_ns"] = time.monotonic_ns()
        try:
            services.start("worker")
            observe(lab, key, uuid, lab.path / f"{label}.samples.jsonl")
        except BaseException:
            # Only the current disposable fixture reads this file. The supervisor
            # independently enforces RAM, VRAM, timeout and monitor heartbeat.
            folder = lab.store.root / "runs" / key
            if (folder / "out").is_dir() and not (folder / "end.json").exists():
                with root_handle(folder / "out") as fd:
                    os.close(
                        os.open(
                            "stop_requested",
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o600,
                            dir_fd=fd,
                        )
                    )
            raise
    finally:
        try:
            if "worker" in services.active:
                services.stop("worker")
            timing["stopped_ns"] = time.monotonic_ns()
        finally:
            pynvml.nvmlShutdown()
