"""Correlate a sealed report with service, cgroup and device evidence.

Only a confirmed, shape-bounded failure may justify considering another pair.
No process control, input changes or allocation based on a log message.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from .common import Problem, Record

MIB = 1024 * 1024
STAGES = {"input", "forward", "backward"}
EXCEPTIONS = {
    "cuda_out_of_memory": "torch.cuda.OutOfMemoryError",
    "host_oom": "MemoryError",
    "runtime": "RuntimeError",
    "data": "ValueError",
    "storage": "OSError",
    "numeric": "ArithmeticError",
}


@dataclass
class Pressure:
    headroom_b: int
    active: bool = False
    episodes: int = 0
    low: int = 0
    high: int = 0
    baseline: int | None = None
    external_jump_b: int | None = None
    minimum_external: int | None = None

    def feed(self, free: int | None, external: int | None):
        if external is not None:
            if self.baseline is None:
                self.baseline = external
            if self.minimum_external is None or external < self.minimum_external:
                self.minimum_external = external
            self.external_jump_b = max(self.external_jump_b or 0, external - self.minimum_external)
        self.low = self.low + 1 if free is not None and free < self.headroom_b else 0
        self.high = self.high + 1 if free is not None and free >= self.headroom_b + 256 * MIB else 0
        if not self.active and self.low >= 3:
            self.episodes += 1
            self.active = True
        elif self.active and self.high >= 3:
            self.active = False

    def summary(self) -> Record:
        return {
            "headroom_b": self.headroom_b,
            "active": self.active,
            "episodes": self.episodes,
            "external_baseline_b": self.baseline,
            "external_jump_b": self.external_jump_b,
        }


OOM_MARKER = b"AIRM: torch.cuda.OutOfMemoryError\n"


def clue(folder: Path) -> str | None:
    """A log can only veto the adapter evidence, never supply it."""
    from .files import beneath, root_handle

    try:
        with root_handle(folder) as root, beneath(root, "stderr") as fd:
            before = os.fstat(fd)
            if before.st_size > 16384:
                return "incomplete"
            content = os.pread(fd, 16385, 0)
            with beneath(root, "stderr") as again:
                final = os.fstat(again)
                if not (
                    os.path.samestat(before, final)
                    and before.st_ctime_ns == final.st_ctime_ns
                    and before.st_size == len(content) == final.st_size
                ):
                    return "incomplete"
            if content == OOM_MARKER:
                return "marker"
            if any(
                t in content.lower() for t in (b"out of memory", b"outofmemoryerror", b"cuda oom")
            ):
                return "suspected_oom"
    except OSError, Problem:
        return "incomplete"
    return None


def ramp(peaks: list[int]) -> bool:
    # Only steady updates have the same shape. Warm-up and the failing step are excluded.
    return len(peaks) >= 3 and peaks[-3] < peaks[-2] < peaks[-1]


def classify(
    row: Record, service: Record, observation: Record, guard: str | None, folder: Path, trace: bool
) -> Record:
    from . import gpu_meter

    info = observation["details"]
    events = info.get("memory_events") or {}
    report = info.get("report") or {}
    fault = report.get("failure") or {}
    cuda = bool(
        trace
        and gpu_meter.qualified(observation, row.get("plan", {}).get("gpu", {}))
        and observation["run_peak_b"]
        and observation["source"] in ("measured", "simulated")
    )
    rising = ramp(report.get("update_peaks_b", []))
    result = {
        "class": "unknown_failure",
        "guard": guard,
        "phase": fault.get("phase"),
        "requested_b": fault.get("requested_b"),
        "cuda_evidence": cuda,
        "rising": rising,
        "reducible": False,
    }
    if guard:
        return result | {"class": "policy_stop"}
    if events.get("oom") or events.get("oom_kill") or service.get("Result") == "oom-kill":
        return result | {"class": "host_oom"}
    if (
        row.get("exit_code") != 1
        or row.get("signal") is not None
        or not service.get("InvocationID")
        or service["InvocationID"] != row.get("invocation")
        or service.get("ActiveState") != "active"
        or service.get("SubState") != "exited"
        or service.get("Result") != "success"
        or service.get("ExecMainStatus") != "0"
    ):
        return result
    hint = clue(folder)
    if report.get("status") != "failed":
        return result | {"class": "suspected_oom"} if hint == "suspected_oom" else result
    if fault["code"] != "cuda_out_of_memory":
        return result | {"class": fault["code"]}
    if hint != "marker" or not (
        cuda and info.get("events_complete") and events == {"oom": 0, "oom_kill": 0}
    ):
        return result
    pair = report["actual_config"]["pair"]
    return result | {
        "class": "cuda_oom_confirmed",
        **(
            {"allocator_test": True}
            if report.get("input_buffer")
            and row.get("plan", {}).get("gpu", {}).get("allocator_test")
            else {}
        ),
        "reducible": fault["phase"] in STAGES and pair[0] > 1 and not rising,
    }
