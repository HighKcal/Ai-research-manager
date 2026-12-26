"""L3 boundary control. Real CUDA needs a separate grant and fresh measured evidence."""

import os
import time
from contextlib import ExitStack
from pathlib import Path

from . import gpu_boundary, gpu_meter, gpu_profile
from .common import Problem, Record, encode, now, require
from .files import atomic, root_handle
from .gpu_boundary import ERR
from .gpu_checkpoint import PAUSE
from .gpu_planner import MIB, Policy, Profile


def rules(p: Record) -> Record:
    save = p["reuse"] == "checkpoint"
    control = p.get("cuda_control")
    return {
        "source": "measured" if control else "simulated",
        **({"cuda_control": control} if control else {}),
        "headroom_b": (8192 if control == "trial_reserve" else p["headroom_mib"]) * MIB,
        "action": "save_and_exit" if save else "shrink_next",
        "valid_until_update": PAUSE if save else 9,
    }


def grant(pol: Policy, profile: Profile, view: Record) -> Record:
    if not pol.online_change:
        return {}
    require(
        pol.mode == "auto"
        and profile.level == view["level"] == "L3"
        and profile.restart == "checkpoint"
        and pol.headroom_mib > 0
        and (
            (
                profile.cuda_trial == gpu_meter.TRIAL
                and view["budget"]["source"] == "measured"
                and pol.headroom_mib >= 1025
                and pol.max_probes >= len(view["pairs"])
                and pol.allow_unmeasured_probe
                and not profile.allocator_test
            )
            if pol.cuda_control
            else view["budget"]["source"] == "simulated" and not profile.cuda_trial
        )
        and (
            pol.reuse == "checkpoint"
            and pol.max_extra_runs == 1
            or pol.reuse == "none"
            and len(view["pairs"]) >= 2
            and pol.max_probes >= 1
        ),
        ERR,
    )
    return {"online": rules(pol.model_dump())}


def checks_probes(plan: Record) -> bool:
    return (
        plan["policy"]["reuse"] != "none"
        or bool(plan["policy"].get("online_change"))
        or bool(plan["grant"].get("cuda_trial"))
    )


def selection(plan: Record, purpose: str, best: Record, allowed: list[Record]) -> Record:
    if not plan["policy"].get("online_change"):
        return {}
    result: Record = {"boundary_check": True}
    if purpose != "train":
        return result
    if plan["policy"].get("cuda_control"):
        require(best["prediction"].get("probe_id"), ERR, 409)
    if plan["policy"]["reuse"] == "checkpoint":
        return result | {"control_candidate": best["candidate_id"]}
    # Only a smaller, already tested pair in this same delegation. An absent
    # fallback is never grounds for a new probe or for switching on the fly.
    options = [
        c
        for c in allowed
        if c["prediction"].get("probe_id")
        and c["pair"][0] < best["pair"][0]
        and c["prediction"]["upper_b"] <= best["prediction"]["upper_b"]
    ]
    if not options:
        return result | {"fixed_reason": "no_smaller_probe"}
    other = max(options, key=lambda c: c["pair"][0])
    return result | {
        "control_candidate": other["candidate_id"],
        "control_probe": other["prediction"]["probe_id"],
    }


def contract(parent: Record, picked: Record) -> Record:
    p, grant = parent["policy"], parent["grant"]
    target = picked.get("control_candidate")
    if not p.get("online_change"):
        require(
            "online" not in grant
            and not {"boundary_check", "control_candidate", "control_probe"} & picked.keys(),
            ERR,
            409,
        )
        return {}
    require(
        picked.get("boundary_check") is True
        and p["mode"] == "auto"
        and grant["level"] == "L3"
        and (
            grant.get("cuda_trial") == gpu_meter.TRIAL and picked["budget"]["source"] == "measured"
            if p.get("cuda_control")
            else picked["budget"]["source"] == "simulated" and not grant.get("cuda_trial")
        )
        and encode(grant["online"]) == encode(rules(p)),
        ERR,
        409,
    )
    if picked["purpose"] != "train" or target is None:
        require(
            target is None
            and "control_probe" not in picked
            and (
                picked["purpose"] != "train"
                or p["reuse"] == "none"
                and picked.get("fixed_reason") == "no_smaller_probe"
            ),
            ERR,
            409,
        )
        return {}
    c = next((item for item in grant["candidates"] if item["candidate_id"] == target), None)
    require(
        c
        and (
            target == picked["candidate_id"] and "control_probe" not in picked
            if p["reuse"] == "checkpoint"
            else c["pair"][0] < picked["pair"][0] and picked.get("control_probe")
        ),
        ERR,
        409,
    )
    assert c
    target_spec = rules(p) | {"candidate_id": target, "pair": c["pair"]}
    if p.get("cuda_control"):
        target_spec.update(
            deadline_ns=parent["created_mono_ns"] + p["valid_for_s"] * 10**9,
            expires_at=parent["expires_at"],
        )
    return {"online": target_spec}


def check_link(parent: Record, prior: list[Record], picked: Record):
    online = contract(parent, picked).get("online")
    if online and online["source"] == "measured":
        require(
            any(
                a["run_id"] == picked["prediction"].get("probe_id")
                and a["purpose"] == "probe"
                and a["verdict"] == "passed"
                and a["candidate_hash"] == picked["candidate_id"]
                and a["selection"]["pair"] == picked["pair"]
                and a["selection"]["budget"]["source"] == "measured"
                and a.get("support")
                for a in prior
            ),
            ERR,
            409,
        )
    if online and online["action"] == "shrink_next":
        require(
            any(
                a["run_id"] == picked["control_probe"]
                and a["verdict"] == "passed"
                and a["purpose"] == "probe"
                and a["candidate_hash"] == online["candidate_id"]
                and a["selection"]["pair"] == online["pair"]
                and a["selection"]["budget"]["source"] == online["source"]
                and (online["source"] == "simulated" or a.get("support"))
                for a in prior
            ),
            ERR,
            409,
        )


def handle(folder: Path, stack: ExitStack) -> int:
    directory = stack.enter_context(root_handle(folder / "control"))
    require(not os.listdir(directory), ERR, 409)
    return directory


class Publisher:
    """Only a hint. The lifetime/limit channel proceeds independently, including on write failure."""

    def __init__(self, row: Record):
        self.row = row
        self.frames: list[Record] = []
        self.previous = 0
        self.done = False
        target = row["plan"]["gpu"]["online"]
        self.trace = (
            gpu_meter.Trace(row | {"ended_ns": target["deadline_ns"]})
            if target.get("source") == "measured"
            else None
        )

    def measured(self, folder: Path, frame: Record):
        """Only publish while the adapter awaits confirmation of this exact update."""
        if self.done:
            return
        try:
            stamp = gpu_profile.check_sample(frame, self.row, self.previous)
            if stamp < self.row["started_ns"]:
                return
            self.previous = stamp
            require(
                frame.get("scope") == "service_cgroup"
                and frame["gpu"].get("scope") == "whole_device",
                ERR,
            )
            assert self.trace is not None
            values = frame["gpu"]["run_vram_bytes"]
            self.trace.feed(frame, sum(values.values()) if values else None)
            target = self.trace.target
            require(self.trace.ok and target and not self.trace.missing, ERR)
            assert target
            if self.trace.trigger is not None:
                self.done = True
                self.publish(folder)
        except Problem, OSError, TypeError, ValueError, KeyError, OverflowError:
            self.done = True

    def publish(self, folder: Path):
        payload = gpu_boundary.request(self.row)
        # One writer per run. Never replace a command, even after a lost response.
        with root_handle(folder / "control") as directory:
            if os.listdir(directory):
                return
            if self.trace is not None:
                target = self.trace.target
                edge = self.trace.boundaries[-1]
                stamp = time.monotonic_ns()
                # Use the earlier phase end, before the supervisor began measuring.
                require(
                    target
                    and self.trace.trigger
                    and edge["end_ns"]
                    == self.trace.trigger["observed_ns"]
                    <= stamp
                    < target["deadline_ns"]
                    and stamp - edge["edge"][3] <= gpu_meter.MAX_GAP_NS
                    and now() < target["expires_at"],
                    ERR,
                )
            atomic(folder / gpu_boundary.PATH, payload)

    def offer(self, folder: Path, frame: Record):
        if self.done:
            return
        if self.trace is not None:
            self.measured(folder, frame)
            return
        row = self.row
        try:
            stamp = gpu_profile.check_sample(frame, row, self.previous)
            if self.previous and stamp - self.previous > gpu_profile.MAX_GAP_NS:
                self.frames.clear()
            self.previous = stamp
            require(
                stamp >= row["started_ns"]
                and frame["scope"] == "service_cgroup"
                and frame["gpu"]["scope"] == "whole_device"
                and frame["gpu"].get("source") == "simulated"
                and all(frame[k] == row[k] for k in ("boot", "invocation", "cgroup")),
                ERR,
            )
            self.frames.append(frame)
            self.frames = self.frames[-3:]
            h = row["plan"]["gpu"]["online"]["headroom_b"]
            if (
                len(self.frames) == 3
                and gpu_profile.recent_pressure(self.frames, h // MIB)["active"]
            ):
                self.done = True
                self.publish(folder)
        except Problem, OSError, TypeError, ValueError, KeyError, OverflowError:
            self.frames.clear()
