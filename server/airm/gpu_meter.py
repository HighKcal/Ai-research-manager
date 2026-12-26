"""Opt-in, bounded physical observations for the pinned CUDA example.

The entire service trace retains its original grade. A separate certificate
requires an independent reading while the adapter is held at *each* boundary.
No NVML process entry is inferred from a step, from free memory or from a PID
that has left the service. Missing body samples always break this certificate.
"""

import itertools
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .common import Problem, Record, decode, digest, encode, fingerprint, require
from .files import atomic, optional, root_handle
from .gpu_failures import MIB
from .gpu_profile import MAX_GAP_NS

if TYPE_CHECKING:
    from .gpu_planner import Profile

TRIAL = "bounded-v1"
ERR = "gpu_meter"
MAX_EDGES = 17
BOUND = {"timeout_s": 120, "vram_limit_mib": 3072, "memory_limit_mib": 6144}


def execution_hashes(row: Record) -> Record:
    return {
        "actual.json": fingerprint(row["actual"]),
        "plan.json": fingerprint(
            {"run_id": row["run_id"], "plan": row["plan"], "hash": row["plan_hash"]}
        ),
    }


def same_work(first: Record, current: Record, purpose: str) -> bool:
    """A different partition may not change the starting point or the common input prefix."""
    if purpose == "resume":
        # Bound separately to a specific, sealed checkpoint and next sampler offset.
        return True
    start = first.get("initial_hash")
    before, after = first.get("input_hashes"), current.get("input_hashes")
    if not (
        start
        and current.get("initial_hash") == start
        and isinstance(before, list)
        and isinstance(after, list)
    ):
        return False
    return all(x == y for x, y in zip(before, after, strict=False))


def grant(profile: Profile, view: Record) -> Record:
    """These limits are specific to the opt-in example, not general research defaults."""
    if not profile.cuda_trial:
        return {}
    limits = view["limits"]
    require(
        profile.cuda_trial == TRIAL
        and view["level"] in ("L2", "L3")
        and view["budget"]["source"] == "measured"
        and limits["sharing"] == "available"
        and limits["min_vram_mib"] >= 5120
        and all(type(limits[k]) is int and 0 < limits[k] <= v for k, v in BOUND.items()),
        ERR,
    )
    return {"cuda_trial": TRIAL}


def active(plan: Record) -> bool:
    return (plan.get("gpu") or {}).get("cuda_trial") == TRIAL


def checked(edge, n: int, previous: int, stamp: int) -> bool:
    return (
        isinstance(edge, list)
        and len(edge) == 4
        and n < MAX_EDGES
        and type(edge[0]) is int
        and edge[0] == n
        and (
            edge[1] == "ready"
            if n == 0
            else edge[1]
            in ("load", "warmup", "update", "checkpoint", "validation", "save", "failure")
        )
        and type(edge[2]) is int
        and type(edge[3]) is int
        and previous <= edge[2] <= edge[3] <= stamp
    )


class Trace:
    """Streaming sidecar. Hold at most one small record per acknowledged phase."""

    def __init__(self, row: Record):
        self.row = row
        self.last = self.first = row["started_ns"]
        self.previous = self.last
        self.end = row["ended_ns"]
        self.boundaries: list[Record] = []
        self.samples = self.gap = self.peak = self.device_gap = self.unresolved = 0
        self.timed: bool | None = None
        self.post_exit_ns: int | None = None
        self.missing = False
        self.ok = True
        self.target = row["plan"].get("gpu", {}).get("online")
        self.trigger: Record | None = None
        self.low: list[list[int]] = []

    def feed(self, item: Record, amount: int | None):
        # Mixing clock formats would let an untimed PID reading change the
        # service peak. Reject the entire trace, not just the phase certificate.
        timed = "nvml_ns" in item["gpu"]
        require(self.timed is None or self.timed == timed, "cuda_evidence", 409)
        self.timed = timed
        if not self.ok:
            return
        try:
            self._feed(item, amount)
        except Problem, KeyError, TypeError, ValueError, ArithmeticError:
            self.ok = False

    def _feed(self, item: Record, amount: int | None):
        row = self.row
        stamp = item["mono_ns"]
        value = item["meter"]
        finish = value["ended_ns"]
        gpu = item["gpu"]
        pending = value["unresolved_b"]
        require(
            type(finish) is int
            and self.last <= stamp <= finish
            and 0 <= finish - self.previous <= MAX_GAP_NS
            and type(pending) is int
            and 0 <= pending <= gpu["total_bytes"]
            and type(value["member"]) is bool
            and self.post_exit_ns is None
            and type(item["memory_bytes"]) is int
            and item.get("memory_events") is not None
            and gpu.get("source") == "measured"
            and gpu["driver"] == row["actual"]["device"]["driver"]
            and type(gpu.get("temperature_c")) is int
            and 0 <= gpu["temperature_c"] < 80
            and type(gpu.get("utilization_percent")) is int
            and 0 <= gpu["utilization_percent"] <= 100
            and gpu["free_bytes"] >= 1024 * MIB
            and gpu["uuid"] == row["plan"]["gpu_uuid"]
            and type(gpu.get("external_vram_bytes")) is int
            and all(item[k] == row[k] for k in ("boot", "invocation", "cgroup", "run_id")),
            ERR,
        )
        if item["errors"]:
            # The raw trace and the live guards still report this as missing. Only
            # the final, wholly post-exit GPU query can fall outside the certificate.
            lost = gpu["lost_payload"]
            nvml, scope = gpu["nvml_ns"], gpu["scope_ns"]
            require(
                active(row["plan"])
                and type(row["exit_code"]) is int
                and row["exit_code"] == 0
                and self.boundaries
                and self.boundaries[-1]["edge"][1] == "save"
                and self.end - self.first <= MAX_GAP_NS
                and type(nvml) is type(scope) is int
                and stamp <= self.end < nvml <= scope <= finish
                and item["errors"] == ["pid_scope"]
                and item["memory_events"] == {"oom": 0, "oom_kill": 0}
                and 0 <= item["memory_bytes"] <= row["plan"]["research"]["memory_limit_mib"] * MIB
                and gpu["admission"] == "available"
                and gpu["state"] == "busy"
                and type(gpu["external_count"]) is int
                and gpu["external_count"] >= 0
                and lost["pid"] == str(row["pid"])
                and (lost["bytes"] is None or type(lost["bytes"]) is int and lost["bytes"] == 0)
                and not value["member"]
                and "edge" not in value
                and not pending
                and "unresolved_b" not in gpu
                and amount is None
                and gpu["run_vram_bytes"] == {},
                ERR,
            )
            self.post_exit_ns = nvml
            return
        require("lost_payload" not in gpu, ERR)
        self.device_gap = max(self.device_gap, finish - self.previous)
        self.previous, self.last = stamp, finish
        edge = value.get("edge")
        if amount is None:
            require(
                not gpu["run_vram_bytes"]
                and edge is None
                and not (pending and not self.boundaries),
                ERR,
            )
            self.missing = bool(self.boundaries)
            self.unresolved += int(pending > 0)
            return
        require(
            pending == 0
            and value["member"]
            and not self.missing
            and set(gpu["run_vram_bytes"]) == {str(row["pid"])}
            and 0 <= amount <= BOUND["vram_limit_mib"] * MIB,
            ERR,
        )
        if not self.boundaries and edge is None:
            return
        require(amount > 0, ERR)
        if self.target and self.trigger is None:
            require(item["memory_events"] == {"oom": 0, "oom_kill": 0}, ERR)
            # The three samples must belong to the same observed CUDA process.
            if gpu["free_bytes"] < self.target["headroom_b"]:
                self.low = (self.low + [[stamp, finish, amount, gpu["free_bytes"]]])[-3:]
            else:
                self.low.clear()
        if edge is not None:
            require(
                checked(
                    edge,
                    len(self.boundaries),
                    self.boundaries[-1]["end_ns"] if self.boundaries else row["started_ns"],
                    stamp,
                )
                and finish <= self.end,
                ERR,
            )
            if self.target and self.trigger is None:
                expected = (
                    "ready"
                    if edge[0] == 0
                    else "load"
                    if edge[0] == 1
                    else "warmup"
                    if edge[0] == 2
                    else "update"
                )
                # No pressure hint after the fixed training prefix.
                require(edge[1] == expected or edge[0] >= 12 or edge[1] == "failure", ERR)
            if self.target and self.trigger is None and len(self.low) == 3:
                update = edge[0] - 1
                stop = self.target["action"] == "save_and_exit"
                if (
                    edge[1] in ("warmup", "update")
                    and 1 <= update <= self.target["valid_until_update"]
                    and (not stop or update == 4)
                    and finish < self.target["deadline_ns"]
                ):
                    self.trigger = {"update": update, "samples": self.low, "observed_ns": finish}
            self.boundaries.append(
                {
                    "edge": edge,
                    "start_ns": stamp,
                    "end_ns": finish,
                    "pid_b": amount,
                    "free_b": gpu["free_bytes"],
                    "ram_b": item["memory_bytes"],
                }
            )
            # Only boundaries known to be followed by another phase are
            # interior to the workload. The service exit is accounted above.
            self.boundaries[-1].update(
                samples=self.samples + 1,
                peak_b=max(self.peak, amount),
                gap_ns=max(self.gap, finish - self.first) if self.samples else finish - stamp,
            )
        self.gap = max(self.gap, finish - self.first) if self.samples else finish - stamp
        self.samples += 1
        self.peak = max(self.peak, amount)
        self.first = stamp

    def summary(self) -> Record:
        last = self.boundaries[-1] if self.boundaries else {}
        gap = max(self.device_gap, self.end - self.previous)
        ok = self.ok and len(self.boundaries) >= 3 and gap <= MAX_GAP_NS
        return {
            "quality": "pending" if ok else "partial",
            "boundaries": self.boundaries,
            "samples": last.get("samples", 0),
            "max_gap_ns": last.get("gap_ns"),
            "device_max_gap_ns": gap,
            "peak_b": last.get("peak_b"),
            "unresolved_tail": self.unresolved,
            **({"post_exit_ns": self.post_exit_ns} if self.post_exit_ns else {}),
            **({"control_trigger": self.trigger} if self.target else {}),
        }


def reconcile(row: Record, observation: Record, report: Record) -> bool:
    """Match the supervisor's independent trace against the full sealed program journal."""
    details = observation["details"]
    if not active(row["plan"]):
        return observation["quality"] == "complete"
    win = details.get("cuda_window") or {}
    edges = report.get("edges")
    ok = bool(
        win.get("quality") == "pending"
        and observation["source"] == "measured"
        and observation["quality"] in ("complete", "partial")
        and details.get("attributed")
        and (
            details.get("errors") == {"pid_scope": 1} and report["status"] == "verified"
            if win.get("post_exit_ns")
            else not details.get("errors")
        )
        and details.get("events_complete")
        and details.get("memory_events") == {"oom": 0, "oom_kill": 0}
        and observation.get("run_peak_b")
        and win["peak_b"] > 0
        and edges
        and encode(edges) == encode([r["edge"] for r in win["boundaries"]])
        and report["status"] in ("verified", "checkpoint_exit", "failed")
    )
    win["quality"] = "complete" if ok else "partial"
    details["cuda_window"] = win
    return ok


def qualified(obs: Record, scope: Record) -> bool:
    if scope.get("cuda_trial") != TRIAL:
        return obs["quality"] == "complete"
    return (
        obs["quality"] in ("complete", "partial")
        and obs.get("source") == "measured"
        and (obs["details"].get("cuda_window") or {}).get("quality") == "complete"
    )


def check_ready(frame: Record, plan: Record):
    require(
        frame.get("state") in ("idle", "busy")
        and frame.get("source", "measured") == "measured"
        and frame.get("name") == "NVIDIA GeForce RTX 5060 Ti"
        and frame["device_count"] == 1
        and 8000 * MIB <= frame["total_bytes"] <= 8192 * MIB
        and frame["uuid"] == plan["gpu_uuid"]
        and frame["free_bytes"] >= max(plan["min_vram_mib"], 5120) * MIB
        and type(frame["temperature_c"]) is int
        and 0 <= frame["temperature_c"] < 70
        and type(frame["utilization_percent"]) is int
        and 0 <= frame["utilization_percent"] <= 20
        and set(frame["compute"]) <= set(frame["graphics"])
        and all(
            type(x) is int and 0 <= x <= frame["total_bytes"] for x in frame["compute"].values()
        ),
        ERR,
        409,
    )


def preflight(root: Path, plan: Record) -> Record:
    """Fresh checks per attempt, including automatic candidates. No process names or PIDs."""
    from . import devices

    readings = []
    for i in range(5):
        if i:
            time.sleep(0.4)
        frame = devices.probe(plan, graphics=True)
        check_ready(frame, plan)
        readings.append(
            {
                "free_b": frame["free_bytes"],
                "external_b": sum(frame["compute"].values()),
                "temperature_c": frame["temperature_c"],
                "utilization_percent": frame["utilization_percent"],
                "mono_ns": time.monotonic_ns(),
                "driver": frame["driver"],
            }
        )
    ram = next(
        int(r.split()[1]) * 1024
        for r in Path("/proc/meminfo").read_text().splitlines()
        if r.startswith("MemAvailable:")
    )
    disk = shutil.disk_usage(root).free
    load = [r["external_b"] for r in readings]
    require(
        ram >= 8192 * MIB
        and disk >= 1024 * MIB
        and max(load) - min(load) <= 256 * MIB
        and len({r["driver"] for r in readings}) == 1
        and all(
            0 < b["mono_ns"] - a["mono_ns"] <= MAX_GAP_NS for a, b in itertools.pairwise(readings)
        ),
        ERR,
        409,
    )
    return {"readings": readings, "ram_b": ram, "disk_b": disk}


def safe(frame: Record) -> bool:
    gpu = frame["gpu"]
    return bool(
        not frame["errors"]
        and gpu.get("source") == "measured"
        and type(gpu.get("temperature_c")) is int
        and 0 <= gpu["temperature_c"] < 80
        and type(gpu.get("utilization_percent")) is int
        and 0 <= gpu["utilization_percent"] <= 100
        and gpu["free_bytes"] >= 1024 * MIB
        and gpu.get("external_vram_bytes") is not None
        and frame["meter"]["unresolved_b"] <= BOUND["vram_limit_mib"] * MIB
        and frame["meter"]["ended_ns"] - frame["mono_ns"] <= MAX_GAP_NS
    )


class Monitor:
    """Acknowledge only after the independent observation was durably appended."""

    def __init__(self, folder: Path, row: Record):
        self.folder, self.row = folder, row
        self.posted: Record | None = None
        self.ack: bytes | None = None
        self.n = 0
        self.last = row["started_ns"]

    def member(self) -> bool:
        from .actor import ticks

        pid = self.row["pid"]
        try:
            return (
                str(pid)
                in Path("/sys/fs/cgroup" + self.row["cgroup"] + "/cgroup.procs").read_text().split()
                and ticks(pid) == self.row["pid_ticks"]
            )
        except FileNotFoundError, ProcessLookupError:
            return False

    def poll(self):
        with root_handle(self.folder / "out") as fd:
            raw = optional(fd, "airm-meter.json", 1024)
        if raw is None or digest(raw).encode() == self.ack:
            return
        body = decode(raw)
        edge = body["edge"]
        require(
            encode(
                {"run_id": self.row["run_id"], "plan_hash": self.row["plan_hash"], "edge": edge}
            ).encode()
            == raw
            and checked(edge, self.n, self.last, time.monotonic_ns()),
            ERR,
        )
        self.posted = body

    def mark(self, frame: Record, before: bool):
        gpu = frame["gpu"]
        values = gpu.get("run_vram_bytes", {})
        member = (
            before
            and self.member()
            and set(values) == {str(self.row["pid"])}
            and type(next(iter(values.values()))) is int
        )
        frame["meter"] = {
            "member": member,
            "ended_ns": time.monotonic_ns(),
            "unresolved_b": gpu.get("unresolved_b", 0),
        }
        if (
            set(values) == {str(self.row["pid"])}
            and not member
            and self.n
            and not self.posted
            and not gpu.get("unresolved_b")
            and before
        ):
            # A read straddling exit is not independent PID evidence.
            frame["meter"]["unresolved_b"] = gpu["unresolved_b"] = sum(
                v or 0 for v in values.values()
            )
            if any(v is None for v in values.values()):
                frame["errors"].append("pid_scope")
            gpu["run_vram_bytes"] = {}
        elif values and not member:
            frame["errors"].append("pid_scope")
        if self.posted and member and next(iter(values.values())) > 0 and not frame["errors"]:
            frame["meter"]["edge"] = self.posted["edge"]

    def confirm(self, frame: Record):
        if "edge" not in frame["meter"]:
            return
        stamp = frame["meter"]["ended_ns"]
        require(self.posted and self.last <= stamp <= time.monotonic_ns(), ERR)
        self.ack = digest(encode(self.posted).encode()).encode()
        atomic(self.folder / "meter" / "ack", self.ack)
        self.n += 1
        self.last = stamp
        self.posted = None
