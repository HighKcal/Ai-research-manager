"""Admission for PC-registered research. Keep raw NVML state separate from permission."""

import time
from dataclasses import dataclass

from . import desktop
from .common import Problem, Record, require

# Only used for the optional, conservative low-load desktop start profile.
PROGRAMS = desktop.BINARIES | {"/usr/bin/nautilus", "/usr/bin/ptyxis"}


@dataclass
class Admission:
    plan: Record
    pins: Record | None = None
    last: Record | None = None

    @property
    def available(self) -> bool:
        return self.plan["research"]["sharing"] == "available"

    def advisory(self, gpu: Record, *, running: bool) -> Record:
        """App identities are irrelevant to available-memory scheduling."""
        processes = gpu["compute"]
        free, total = gpu["free_bytes"], gpu["total_bytes"]
        minimum = self.plan["min_vram_mib"] << 20
        require(
            gpu["uuid"] == self.plan["gpu_uuid"]
            and gpu["state"] in ("busy", "idle", "insufficient_memory")
            and type(free) is int
            and type(total) is int
            and 0 <= free <= total
            and total > 0
            and isinstance(processes, dict)
            and (running or (gpu["state"] == "busy") == bool(processes)),
            "probe_error",
            409,
        )
        require(running or (free > 0 and free >= minimum), "insufficient_memory", 409)
        warnings = []
        if processes:
            warnings.append("gpu_coexistence")
        if free < max(minimum, 512 << 20):
            warnings.append("low_vram")
        load = gpu.get("utilization_percent")
        if not running and type(load) is int and load > desktop.MAX_LOAD:
            warnings.append("gpu_pressure")
        if type(load) is not int or gpu.get("temperature_c") is None:
            warnings.append("gpu_telemetry")
        result = {
            "admission": "available",
            "external_count": len(processes),
            "external_vram_bytes": sum(processes.values())
            if all(type(v) is int and 0 <= v <= total for v in processes.values())
            else None,
            "warnings": warnings,
        }
        if not running:
            result["observed_ns"] = time.monotonic_ns()
            self.last = result.copy()
        return result

    def review(self, gpu: Record, *, running: bool = False) -> Record:
        try:
            if self.available or (running and self.plan["research"]["sharing"] == "desktop"):
                return self.advisory(gpu, running=running)
            return self._review(gpu, running)
        except OSError, ValueError, KeyError, TypeError, IndexError:
            raise Problem(409, "probe_error") from None
        except Problem as exc:
            if running and exc.code == "busy":
                raise Problem(409, "external_compute") from None
            raise

    def _review(self, gpu: Record, running: bool) -> Record:
        # When running, the caller has already removed this service's processes.
        plan = self.plan
        processes = gpu["compute"]
        load = gpu["utilization_percent"]
        require(
            gpu["uuid"] == plan["gpu_uuid"]
            and gpu["state"] in ("idle", "busy", "insufficient_memory")
            and gpu["device_count"] > 0
            and type(load) is int
            and 0 <= load <= 100
            and type(gpu["temperature_c"]) is int
            and all(type(v) is int and 0 <= v <= gpu["total_bytes"] for v in processes.values())
            and sum(processes.values()) <= gpu["total_bytes"],
            "probe_error",
            409,
        )
        if not running:
            require(
                (gpu["state"] == "busy") == bool(processes),
                "probe_error",
                409,
            )
            require(
                gpu["free_bytes"] > 0 and gpu["free_bytes"] >= plan["min_vram_mib"] << 20,
                "insufficient_memory",
                409,
            )
            require(load <= desktop.MAX_LOAD, "gpu_load", 409)
        require(
            not processes
            or (
                plan["research"]["sharing"] == "desktop" and set(processes) <= set(gpu["graphics"])
            ),
            "busy",
            409,
        )
        allowed = PROGRAMS | set(plan["research"].get("desktop_apps", []))
        current = {key: desktop.identity(key, binaries=allowed) for key in processes}
        if self.pins is None:
            require(not running, "probe_error", 409)
            self.pins = current
        else:
            # A desktop application may exit during training. New PIDs, an exec
            # or PID reuse do not inherit its identity or the earlier measurement.
            require(
                (running or current.keys() == self.pins.keys())
                and all(self.pins.get(key) == pin for key, pin in current.items()),
                "busy",
                409,
            )
        return {
            "admission": "shared_desktop" if current else "exclusive",
            "desktop_count": len(current),
            "desktop_vram_bytes": sum(processes.values()),
        }


def guard(plan: Record, reading: Record) -> str | None:
    """Only limits explicitly chosen in the recorded plan apply to research."""
    policy = plan["research"]
    memory = policy["memory_limit_mib"]
    used = reading.get("memory_bytes")
    if memory is not None:
        if type(used) is not int or used < 0:
            return "monitor_lost"
        if used > memory << 20:
            return "memory_limit"
    if plan["device"] == "cpu":
        return None
    gpu = reading.get("gpu") or {}
    values = gpu.get("run_vram_bytes")
    limit = policy["vram_limit_mib"]
    strict = policy["sharing"] == "exclusive"
    if not strict and limit is None:
        # Warnings, including temporarily missing telemetry, are not kill switches.
        return None
    if strict and "external_compute" in reading["errors"]:
        return "external_compute"
    if (
        set(reading["errors"]) - {"temperature_c_missing", "utilization_percent_missing"}
        or gpu.get("uuid") != plan["gpu_uuid"]
        or gpu.get("state") not in ("idle", "busy", "insufficient_memory")
        or not isinstance(values, dict)
        or any(type(v) is not int or not 0 <= v <= gpu["total_bytes"] for v in values.values())
        or gpu.get("admission") not in ("available", "exclusive")
        or (gpu["state"] == "busy")
        != bool(
            values
            or gpu.get("external_count")
            or plan.get("gpu", {}).get("cuda_trial")
            and gpu.get("unresolved_b")
        )
    ):
        return "monitor_lost"
    if limit is not None and sum(values.values()) + gpu.get("unresolved_b", 0) > limit << 20:
        return "vram_limit"
    return None


def evidence(row: Record, folder) -> tuple[int, int, int, int]:
    """Stream even a multi-day trace. A machine-wide utilization number is not attribution."""
    import os

    from . import gpu_meter
    from .common import decode
    from .files import beneath, root_handle
    from .gpu_profile import MAX_LINE, allocation, check_sample, trace_id

    meter = gpu_meter.Trace(row) if gpu_meter.active(row["plan"]) else None
    seen = False
    previous = 0
    try:
        with (
            root_handle(folder) as root,
            beneath(root, "resources.jsonl") as fd,
            os.fdopen(fd, "rb", closefd=False) as source,
        ):
            before = os.fstat(fd)
            while line := source.readline(MAX_LINE + 1):
                require(len(line) <= MAX_LINE and line.endswith(b"\n"), "cuda_evidence")
                item = decode(line)
                stamp = check_sample(item, row, previous)
                previous = stamp
                if row["started_ns"] <= stamp <= row["ended_ns"]:
                    gpu = item["gpu"]
                    reason = guard(row["plan"], item)
                    if meter:
                        require(meter.post_exit_ns is None, "cuda_evidence")
                        meter.feed(
                            item, allocation(gpu.get("run_vram_bytes"), gpu.get("total_bytes"))
                        )
                        if reason == "monitor_lost" and meter.ok and meter.post_exit_ns is not None:
                            continue
                    require(reason is None, "cuda_evidence")
                    if gpu.get("state") in ("absent", "probe_error"):
                        continue
                    require(gpu["uuid"] == row["plan"]["gpu_uuid"], "cuda_evidence")
                    values = gpu["run_vram_bytes"].values()
                    seen |= any(type(v) is int and 0 < v <= gpu["total_bytes"] for v in values)
            after = os.fstat(fd)
            with root_handle(folder) as current, beneath(current, "resources.jsonl") as again:
                require(
                    os.path.samestat(after, os.fstat(again))
                    and after.st_nlink == 1
                    and before.st_size == source.tell() == after.st_size
                    and before.st_ctime_ns == after.st_ctime_ns,
                    "cuda_evidence",
                )
        require(seen, "cuda_evidence")
        return trace_id(after)
    except OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError:
        raise Problem(409, "cuda_evidence") from None
