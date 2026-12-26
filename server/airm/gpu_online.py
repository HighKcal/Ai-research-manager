"""Optional, simulated-only L3 control. The existing plan and service own authorization."""

import os
from contextlib import ExitStack
from pathlib import Path

from . import gpu_boundary, gpu_profile
from .common import Problem, Record, encode, require
from .files import atomic, root_handle
from .gpu_boundary import ERR
from .gpu_checkpoint import PAUSE
from .gpu_planner import MIB, Policy, Profile


def rules(p: Record) -> Record:
    save = p["reuse"] == "checkpoint"
    return {
        "source": "simulated",
        "headroom_b": p["headroom_mib"] * MIB,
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
        and view["budget"]["source"] == "simulated"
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
        and picked["budget"]["source"] == "simulated"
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
    return {"online": rules(p) | {"candidate_id": target, "pair": c["pair"]}}


def check_link(parent: Record, prior: list[Record], picked: Record):
    online = contract(parent, picked).get("online")
    if online and online["action"] == "shrink_next":
        require(
            any(
                a["run_id"] == picked["control_probe"]
                and a["verdict"] == "passed"
                and a["purpose"] == "probe"
                and a["candidate_hash"] == online["candidate_id"]
                and a["selection"]["pair"] == online["pair"]
                and a["selection"]["budget"]["source"] == "simulated"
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

    def offer(self, folder: Path, frame: Record):
        if self.done:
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
                payload = gpu_boundary.request(row)
                # One writer per run. Never replace a command, even after a lost response.
                with root_handle(folder / "control") as directory:
                    if not os.listdir(directory):
                        atomic(folder / gpu_boundary.PATH, payload)
        except Problem, OSError, TypeError, ValueError, KeyError, OverflowError:
            self.frames.clear()
