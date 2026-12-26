"""Local, one-plan allocator exercise. Never use a project file as operator consent."""

import time

from .common import Record, boot_id, encode, now, require
from .db import DB, Store, one
from .gpu_failures import MIB
from .secrets import setting

ERR = "gpu_quota"
NAME = "allocation-test-v1"
LIMIT = 128 * MIB
CHUNK = 16 * MIB
PAIRS = [[1, 16], [16, 1]]


def grant(profile, policy, view: Record) -> Record:
    if not profile.allocator_test:
        return {}
    require(
        profile.cuda_trial == "bounded-v1"
        and profile.level == "L2"
        and profile.allocator_test == NAME
        and policy.mode == "auto"
        and view["budget"]["source"] == "measured"
        and view["pairs"] == PAIRS
        and policy.max_probes == 2
        and policy.max_extra_runs == 1
        and policy.allow_unmeasured_probe
        and policy.reuse == "from_start"
        and policy.goal == "throughput"
        and policy.advice == "off"
        and policy.headroom_mib >= 1536
        and policy.valid_for_s <= 300
        and policy.probe_timeout_s <= 40
        and policy.probe_total_s <= 200
        and view["limits"]["timeout_s"] <= 40
        and view["limits"]["vram_limit_mib"] == 3072,
        ERR,
        409,
    )
    return {"allocator_test": NAME}


def check(
    store: Store,
    who: Record,
    project: str,
    revision: str,
    profile: str,
    *,
    plan: Record | None = None,
):
    info = setting(store, "gpu-allocation-trial", ERR)
    elapsed = time.monotonic_ns()
    require(
        who["role"] == "admin"
        and info.get("test") == NAME
        and info.get("boot") == boot_id()
        and info.get("project_id") == project
        and info.get("revision_id") == revision
        and info.get("profile_id") == profile
        and type(info.get("expires_at")) is int
        and 0 < info["expires_at"] - now() <= 300000
        and type(info.get("until_ns")) is int
        and 0 < info["until_ns"] - elapsed <= 300 * 10**9
        and (not plan or plan["created_by"] == who["device_id"]),
        ERR,
        403,
    )

    return info


def remaining_s(started: int) -> int:
    """Count the full 40 s per remaining issue, plus the post-failure cooldown."""
    from .gpu_recovery import COOLDOWN_S

    require(0 <= started < 4, ERR, 409)
    return (4 - started) * 40 + (COOLDOWN_S if started < 3 else 0)


def contract(tag: Record, pair: list[int]) -> Record:
    if not tag.get("allocator_test"):
        return {}
    p, n = tag["purpose"], tag["ordinal"]
    require(
        tag["level"] == "L2"
        and tag.get("cuda_trial") == "bounded-v1"
        and tag["allocator_test"] == NAME
        and pair in PAIRS
        and (
            p == "probe"
            and n in (1, 2)
            and pair == PAIRS[n - 1]
            or p == "train"
            and n == 3
            or p == "retry"
            and n == 4
            and pair == PAIRS[0]
        ),
        ERR,
        409,
    )
    return {"allocator_test": NAME}


def check_runtime(store: Store, db: DB, plan: Record):
    """The local permit can be removed until the last start transaction."""
    if plan["grant"].get("allocator_test"):
        user = one(db, "SELECT role,device_id FROM devices WHERE device_id=?", plan["accepted_by"])
        info = check(
            store, user, plan["project_id"], plan["revision_id"], plan["profile_id"], plan=plan
        )
        count = one(
            db,
            "SELECT count(*) AS n FROM gpu_attempts a JOIN runs r USING(run_id,project_id) WHERE a.gpu_plan_id=? AND r.consumed_at IS NOT NULL",
            plan["gpu_plan_id"],
        )
        reserved = remaining_s(count["n"])
        require(
            info["until_ns"] - time.monotonic_ns() >= reserved * 10**9
            and info["expires_at"] - now() >= reserved * 1000,
            ERR,
            409,
        )


def check_buffer(tag: Record, pair: list[int], report: Record, fault: Record | None):
    """A diagnostic alone cannot attribute a failure to the per-process ceiling."""
    extra = contract(tag, pair)
    if not extra:
        return {}
    amount = CHUNK * pair[0]
    probe = tag["purpose"] == "probe"
    denied = not probe and amount > LIMIT
    expected = {
        "request_b": amount,
        "update": 2,
        "ooms_before": 0,
        "ooms_after": int(denied),
        "limit_b": (2048 * MIB if probe else LIMIT),
    }
    require(
        encode(report["input_buffer"]) == encode(expected)
        and report["reserved_peak_b"] <= expected["limit_b"]
        and (
            fault is not None
            and fault["phase"] == "input"
            and fault["code"] == "cuda_out_of_memory"
            and fault["last_update"] == 1
            and fault["requested_b"] == amount
            and fault["free_b"] >= 1024 * MIB
            and fault["reserved_b"] <= fault["reserved_peak_b"] <= LIMIT
            if denied
            else fault is None and report["allocated_peak_b"] >= amount
        ),
        ERR,
    )
    return {"input_buffer": expected}
