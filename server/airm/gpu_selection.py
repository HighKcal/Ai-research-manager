"""Deterministic, bounded single-condition search. No IO and no mutation of a run."""

import time

from . import gpu_online, gpu_resume, gpu_transformer
from . import gpu_planner as planner
from . import gpu_recovery as recovery
from .common import Problem, Record, now, require

WAITING = {
    "probe_error",
    "absent",
    "gpu_load",
    "busy",
    "insufficient_memory",
    "ram_capacity",
    "disk_capacity",
    "gpu_cooling",
    "gpu_external_wait",
    "gpu_sampling",
    "low_space",
}


def remaining_ms(policy: Record, attempts: list[Record]) -> int:
    total = policy["probe_total_s"] * 1000
    if not attempts or attempts[0]["purpose"] != "probe":
        return total
    a = attempts[0]
    elapsed = max(now() - a["issued_at"], (time.monotonic_ns() - a["issued_mono_ns"]) // 1_000_000)
    return max(0, total - elapsed)


def needed(c: Record) -> int:
    prediction = c["prediction"]
    return max(
        prediction["upper_b"] or 0, prediction["observed_lower_b"] or 0, c["memory"]["floor_b"]
    )


def capacity(b: Record, upper: int):
    require(b["capacity_b"] is not None, "probe_error", 409)
    if b["limit_b"] is not None:
        require(upper <= b["limit_b"], "gpu_limit", 409)
    require(
        min(b["free_b"], b["capacity_b"]) > 0
        and b["free_b"] >= b["minimum_b"]
        and upper <= b["capacity_b"],
        "insufficient_memory",
        409,
    )


def scoped_prediction(c: Record, attempt: Record) -> Record:
    """A probe can qualify only its own plan. Never add it to long-term history."""
    p = c["prediction"]
    obs = attempt["outcome"]
    peak = max(obs["peak_b"], obs["reserved_b"], p.get("max_peak_b") or 0)
    margin = max(256 * planner.MIB, (peak + 9) // 10, p.get("positive_error_b") or 0)
    upper = (
        (max(peak, c["memory"]["floor_b"]) + margin + planner.MIB - 1) // planner.MIB * planner.MIB
    )
    return p | {
        "upper_b": upper,
        "max_peak_b": peak,
        "throughput": obs["throughput"],
        "probe_id": attempt["run_id"],
        "reusable": False,
    }


def probe_timeout(
    policy: Record, attempts: list[Record], limit: int | None, *, physical: bool = False
) -> int:
    # Leave scheduling room when the total period is itself the binding cap.
    # The measured example also rehashes the CUDA environment and takes five
    # fresh readings. The check at actual consumption still enforces the deadline.
    seconds = max(0, remaining_ms(policy, attempts) // 1000 - (20 if physical else 1))
    return min(limit or policy["probe_timeout_s"], policy["probe_timeout_s"], seconds)


def select(plan: Record, view: Record, attempts: list[Record], gpu: Record) -> Record:
    policy, grant = plan["policy"], plan["grant"]
    candidates = sorted(view["candidates"], key=lambda c: c["pair"][0])
    require(candidates and len(attempts) < grant["max_starts"], "gpu_exhausted", 409)
    b = view["budget"]
    if grant.get("cuda_trial"):
        require(b["source"] == "measured", "gpu_meter", 409)
    if policy.get("online_change"):
        require(
            (
                grant.get("cuda_trial") == "bounded-v1"
                and b["source"] == "measured"
                and grant["online"]["source"] == "measured"
            )
            if policy.get("cuda_control")
            else b["source"] == "simulated",
            "gpu_boundary",
            409,
        )
    if gpu_resume.pending(attempts):
        a = attempts[-1]
        previous = a["selection"]
        match = next((c for c in candidates if c["candidate_id"] == a["candidate_hash"]), None)
        require(
            match
            and match["history_key"] == previous["history_key"]
            and match["pair"] == previous["pair"],
            "gpu_checkpoint",
            409,
        )
        assert match
        cost = gpu_resume.link(attempts)
        required = max(gpu_resume.minimum(a), needed(match) + gpu_resume.VRAM_B)
        capacity(b, required)
        host = view["host"].copy()
        host["required_ram_b"] += gpu_resume.RAM_B
        host["required_disk_b"] += cost["copy_b"]
        return {
            **cost,
            "resume_window": {"first_ns": gpu["first_ns"], "last_ns": gpu["observed_ns"]},
            "purpose": "resume",
            **gpu_online.selection(plan, "resume", match, []),
            "reason": "gpu_resume",
            "pair": match["pair"],
            "candidate_id": match["candidate_id"],
            "history_key": match["history_key"],
            "budget": b,
            "host": host,
            "driver": gpu["driver"],
            "uuid": gpu["uuid"],
            "timeout_s": grant["limits"]["timeout_s"],
            "required_b": required,
            "floor_b": match["memory"]["floor_b"],
            "prediction": match["prediction"] | {"upper_b": required, "reusable": False},
            "max_probed_micro": previous["max_probed_micro"],
            "monotone": previous["monotone"],
            "estimated_s": None,
            "remaining_probe_ms": remaining_ms(policy, attempts),
        }
    allowed: list[Record] = []
    fresh: list[Record] = []
    waiting = False
    over_limit = within_limit = False
    prev_peak = largest = 0
    growing = True
    bad = recovery.recovered(attempts)
    limit = min((a["selection"]["pair"][0] for a in bad), default=None)
    retry = bool(attempts and attempts[-1]["purpose"] == "train")
    tried = {a["candidate_hash"]: a for a in attempts if a["purpose"] == "probe"}
    for c in candidates:
        if limit is not None and c["pair"][0] >= limit:
            continue
        c = c.copy()
        pred = c["prediction"]
        if policy["mode"] == "reproduce" and not pred["reusable"]:
            require(b["minimum_b"] > 0, "gpu_minimum", 409)
        attempt = tried.get(c["candidate_id"])
        if attempt:
            require(
                attempt["verdict"] == "passed"
                and attempt["selection"]["history_key"] == c["history_key"]
                and attempt["outcome"]["source"] == b["source"],
                "gpu_probe_changed",
                409,
            )
            pred = c["prediction"] = scoped_prediction(c, attempt)
            peak = pred["max_peak_b"]
            growing &= peak >= prev_peak
            prev_peak = peak
            largest = max(largest, c["pair"][0])
        if c["reason"] in ("ram_capacity", "disk_capacity"):
            raise Problem(409, c["reason"])
        if b["limit_b"] is not None and needed(c) > b["limit_b"]:
            over_limit = True
            continue
        within_limit = True
        if not c["eligible"] or needed(c) > (b["capacity_b"] or 0):
            waiting = True
            continue
        if attempt or pred["reusable"] or policy["mode"] == "reproduce":
            allowed.append(c)
        elif (pred["upper_b"] is not None and not pred["recheck"]) or policy[
            "allow_unmeasured_probe"
        ]:
            fresh.append(c)
    # An immutable per-run ceiling will not improve with a fresh device sample.
    require(not over_limit or within_limit, "gpu_limit", 409)
    best = None
    timeout = grant["limits"]["timeout_s"]
    remaining = probe_timeout(policy, attempts, timeout, physical=bool(grant.get("cuda_trial")))
    if (
        policy["mode"] == "auto"
        and len(tried) < policy["max_probes"]
        and remaining
        and growing
        and not any(a["purpose"] != "probe" for a in attempts)
    ):
        options = [c for c in fresh if c["pair"][0] > largest]
        if options:
            # Start with an observed candidate when one exists, then expand one step.
            known = [c for c in options if c["prediction"]["ids"]]
            best = (
                options[(len(options) - 1) // 2]
                if limit is not None
                else (known if not tried and known else options)[0]
            )
            timeout = remaining
    purpose = "probe" if best else "retry" if retry else "train"
    if best is None:
        micro = next(
            (c["pair"][0] for c in candidates if not c["differences"]), grant["original_micro"]
        )
        best = planner.best_candidate(
            [c | {"prediction": c["prediction"] | {"reusable": True}} for c in allowed],
            micro,
            policy["goal"],
        )
        if best:
            best = next(c for c in allowed if c["candidate_id"] == best["candidate_id"])
    require(
        best,
        "insufficient_memory"
        if waiting
        else "gpu_probe_time"
        if not remaining and policy["max_probes"]
        else "gpu_unverified",
        409,
    )
    assert best is not None
    upper = needed(best)
    capacity(b, upper)
    speed = best["prediction"]["throughput"]
    return {
        "purpose": purpose,
        **({"meter_check": True} if grant.get("cuda_trial") else {}),
        **gpu_online.selection(plan, purpose, best, allowed),
        **recovery.link(attempts, gpu),
        "candidate_id": best["candidate_id"],
        "pair": best["pair"],
        "history_key": best["history_key"],
        "prediction": best["prediction"],
        "floor_b": best["memory"]["floor_b"],
        "required_b": upper,
        "budget": b,
        "host": view["host"],
        "driver": gpu["driver"],
        "uuid": gpu["uuid"],
        "timeout_s": timeout,
        "max_probed_micro": largest or None,
        "monotone": growing,
        "estimated_s": estimate_time(plan, best, attempts),
        "reason": (
            "gpu_smaller_retry"
            if retry
            else "probe_smaller"
            if purpose == "probe" and bad
            else "probe_next"
            if purpose == "probe"
            else "fixed"
            if policy["mode"] == "reproduce"
            else "throughput"
            if policy["goal"] == "throughput" and speed
            else "headroom"
        ),
        "remaining_probe_ms": remaining_ms(policy, attempts),
    }


def estimate_time(plan: Record, candidate: Record, attempts: list[Record]) -> list[float] | None:
    """Token work / observed speed plus measured validation and save. No score tuning."""
    from .gpu_reports import groups

    prediction = candidate["prediction"]
    sample = next(
        (a.get("outcome") for a in attempts if a["run_id"] == prediction.get("probe_id")), None
    )
    if not sample or not prediction["throughput"] or sample.get("overhead_ms") is None:
        return None
    speeds = prediction.get("range") or [prediction["throughput"]]
    if plan.get("grant", {}).get("adapter") == gpu_transformer.NAME:
        tokens = sum(count for _, count in gpu_transformer.WORK)
    else:
        tokens = 0
        for index, ids in enumerate(groups(str(plan["requested"]["seed"]))):
            width = 16 if index else 8
            tokens += width + sum(1 + i % width for i in ids[1:])
    return [tokens / rate + sample["overhead_ms"] / 1000 for rate in (max(speeds), min(speeds))]
