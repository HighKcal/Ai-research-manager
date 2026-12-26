"""The ordinary scheduler owns issuance and cleanup. No secondary launcher or slot."""

import time
from collections.abc import Callable

from . import (
    desktop,
    devices,
    gpu_meter,
    gpu_online,
    gpu_quota,
    gpu_resume,
    gpu_transformer,
    jobs,
    research,
)
from . import gpu_planner as planner
from . import gpu_plans as plans
from . import gpu_profiles as profiles
from . import gpu_recovery as recovery
from . import gpu_selection as selection
from .common import Problem, Record, boot_id, encode, fingerprint, now, require, uid
from .db import DB, Store, all_rows, control, event, expect, one
from .occupancy import Admission


def active(db: DB) -> bool:
    return bool(
        db.execute("SELECT 1 FROM gpu_plans WHERE " + plans.OPEN + " LIMIT 1").fetchone()
        or db.execute("SELECT 1 FROM gpu_attempts WHERE processed_at IS NULL LIMIT 1").fetchone()
    )


def attempt(db: DB, row: Record) -> Record | None:
    a = db.execute("SELECT * FROM gpu_attempts WHERE run_id=?", (row["run_id"],)).fetchone()
    require(("gpu" in row["plan"]) == bool(a), "gpu_attempt", 409)
    return a


def check_cost(plan: Record, prior: list[Record], picked: Record):
    p = plan["policy"]
    purpose = picked["purpose"]
    require(
        len(prior) < plan["grant"]["max_starts"] and all(a["processed_at"] for a in prior),
        "gpu_exhausted",
        409,
    )
    retry = purpose == "retry"
    recovery.check_link(prior, picked)
    gpu_online.check_link(plan, prior, picked)
    if purpose == "resume":
        require(
            gpu_resume.pending(prior)
            and p["mode"] == "auto"
            and p["reuse"] == "checkpoint"
            and p["max_extra_runs"] == 1
            and plan["grant"]["level"] == "L3"
            and all(a["purpose"] == "probe" and a["verdict"] == "passed" for a in prior[:-1]),
            "gpu_checkpoint",
            409,
        )
        return
    if retry:
        require(
            prior
            and prior[-1]["purpose"] == "train"
            and prior[-1]["verdict"] == "failed"
            and p["mode"] == "auto"
            and p["max_extra_runs"] == 1
            and p["reuse"] == "from_start",
            "gpu_exhausted",
            409,
        )
    require(
        all(
            a["purpose"] == "probe" and (a["verdict"] == "passed" or a.get("recovery"))
            for a in (prior[:-1] if retry else prior)
        ),
        "gpu_exhausted",
        409,
    )
    if purpose == "probe":
        require(
            p["mode"] == "auto"
            and len(prior) < p["max_probes"]
            and all(a["candidate_hash"] != picked["candidate_id"] for a in prior)
            and 0 < picked["timeout_s"] <= p["probe_timeout_s"]
            and picked["timeout_s"] * 1000 <= selection.remaining_ms(p, prior),
            "gpu_probe_time",
            409,
        )
        require(
            picked["prediction"]["upper_b"] or p["allow_unmeasured_probe"], "gpu_unverified", 409
        )
    else:
        require(
            purpose in ("train", "retry")
            and (
                p["mode"] == "reproduce"
                or picked["prediction"]["reusable"]
                or any(
                    a["purpose"] == "probe"
                    and a["verdict"] == "passed"
                    and a["candidate_hash"] == picked["candidate_id"]
                    and a["selection"]["history_key"] == picked["history_key"]
                    and a["run_id"] == picked["prediction"].get("probe_id")
                    for a in prior
                )
            ),
            "gpu_unverified",
            409,
        )


def build(
    ctx: profiles.Context, parent: Record, picked: Record, ordinal: int, env: Record
) -> Record:
    """Reassemble a single allowed condition; never trust stored argv or candidate parameters."""
    assert ctx.profile
    grant = parent["grant"]
    require(fingerprint(env) == grant["environment_hash"], "environment_changed", 409)
    profile = planner.Profile.model_validate(ctx.profile["spec"])
    original = jobs.plan_for(ctx.project, ctx.rev, ctx.condition, env)
    variants, _ = planner.variants(
        ctx.project["spec"], profile, ctx.policy, ctx.condition.model_dump(), original
    )
    candidate = next((v for v in variants if v["candidate_id"] == picked["candidate_id"]), None)
    require(
        candidate
        and candidate["pair"] == picked["pair"]
        and any(
            v["candidate_id"] == picked["candidate_id"] and v["pair"] == picked["pair"]
            for v in grant["candidates"]
        ),
        "gpu_candidates",
        409,
    )
    assert candidate
    body = candidate["condition"]
    purpose = picked["purpose"]
    if purpose == "probe":
        name = profile.bindings.purpose
        ceiling = grant["limits"]["timeout_s"]
        require(name and (not ceiling or picked["timeout_s"] <= ceiling), "gpu_probe_time", 409)
        body = body | {
            "baseline": None,
            "hypothesis": None,
            "parameters": body["parameters"] | {name: profile.probe_value},
            "research": (body.get("research") or {}) | {"timeout_s": picked["timeout_s"]},
        }
    c = jobs.Condition.model_validate(body)
    plan = jobs.plan_for(ctx.project, ctx.rev, c, env)
    if profile.cuda_trial:
        require(
            grant.get("cuda_trial") == profile.cuda_trial
            and picked["budget"]["source"] == "measured",
            "gpu_meter",
            409,
        )
        gpu_meter.grant(
            profile,
            {"limits": plan["research"], "level": profile.level, "budget": picked["budget"]},
        )
    transformer = profile.level == "L2" and profile.adapter == gpu_transformer.NAME
    if transformer:
        require(grant.get("adapter") == gpu_transformer.NAME, "gpu_transformer", 409)
        gpu_transformer.limits(plan["research"])
    tag = {
        "schema": 1,
        **({"adapter": gpu_transformer.NAME} if transformer else {}),
        "gpu_plan_id": parent["gpu_plan_id"],
        "ordinal": ordinal,
        "purpose": purpose,
        "profile_hash": grant["profile_hash"],
        "consent_hash": parent["consent_hash"],
        "candidate_hash": picked["candidate_id"],
        "prediction_hash": fingerprint(picked),
        "level": profile.level,
        **({"cuda_trial": profile.cuda_trial} if profile.cuda_trial else {}),
        **({"allocator_test": profile.allocator_test} if profile.allocator_test else {}),
        **gpu_resume.contract(parent, picked),
        **gpu_online.contract(parent, picked),
    }
    predecessor = picked.get("recovery", {}).get("failures")
    retry_of = predecessor[-1] if predecessor and purpose in ("probe", "retry") else None
    if purpose == "resume":
        tag["resume_hash"] = fingerprint(picked["restore"])
        retry_of = picked["restore"]["run_id"]
    return {"plan": plan | {"gpu": tag}, "baseline_id": c.baseline, "retry_of": retry_of}


def binding(db: DB, row: Record) -> Record | None:
    a = attempt(db, row)
    if not a:
        return None
    parent = plans.get(db, a["gpu_plan_id"])
    ctx = plans.validate(db, parent)
    require(
        parent["state"] == "active"
        and not control(db)["paused"]
        and row["project_id"] == a["project_id"] == parent["project_id"]
        and parent["accepted_by"] == row["device_id"]
        and not row["blocked_at"]
        and not row["consumed_at"]
        and a["processed_at"] is None
        and row["position"] == 1
        and row["dependency_id"] is None,
        "gpu_consent",
        409,
    )
    prior = outcomes(db, a["gpu_plan_id"])
    require(len(prior) == a["ordinal"] and prior[-1]["run_id"] == row["run_id"], "gpu_attempt", 409)
    picked = a["selection"]
    gpu_resume.check_row(a)
    check_cost(parent, prior[:-1], picked)
    recovery.verify_stamp(db, prior[:-1], picked)
    recovery.check_link(prior[:-1], picked, issued_ms=a["issued_at"], issued_ns=a["issued_mono_ns"])
    if a["purpose"] == "probe":
        require(
            picked["timeout_s"] * 1000 <= selection.remaining_ms(parent["policy"], prior),
            "gpu_probe_time",
            409,
        )
    rebuilt = build(ctx, parent, picked, a["ordinal"], row["plan"]["environment"])
    tag = rebuilt["plan"]["gpu"]
    history = one(
        db,
        "SELECT detail_json FROM gpu_plan_history WHERE gpu_plan_id=? AND version=? AND state='active'",
        parent["gpu_plan_id"],
        parent["version"],
        code="gpu_attempt",
        status=409,
    )["detail"]
    require(
        history["run_id"] == row["run_id"]
        and history["prediction_hash"] == tag["prediction_hash"]
        and all(a[k] == tag[k] for k in ("purpose", "candidate_hash", "prediction_hash"))
        and row["baseline_id"] == rebuilt["baseline_id"]
        and row["retry_of"] == rebuilt["retry_of"]
        and fingerprint(rebuilt["plan"]) == row["plan_hash"] == fingerprint(row["plan"]),
        "gpu_attempt",
        409,
    )
    return tag


def check_start(db: DB, row: Record, reading: Record | None, *, copied: bool = False):
    tag = binding(db, row)
    if not tag:
        return
    require(reading is not None, "gpu_unverified", 409)
    assert reading is not None
    parent = plans.get(db, tag["gpu_plan_id"])
    grant = parent["grant"]
    picked = one(db, "SELECT selection_json FROM gpu_attempts WHERE run_id=?", row["run_id"])[
        "selection"
    ]
    require(
        0 <= time.monotonic_ns() - reading["observed_ns"] <= desktop.MAX_GAP * 10**9
        and reading["uuid"] == grant["gpu_uuid"]
        and reading.get("total_bytes") == picked["budget"]["total_b"]
        and reading["driver"] == picked["driver"]
        and reading.get("source", "measured") == picked["budget"]["source"],
        "gpu_unverified",
        409,
    )
    if "window" in reading:
        low = reading["window"]["min_free_bytes"]
        require(type(low) is int and 0 <= low <= reading["free_bytes"], "gpu_unverified", 409)
        reading = reading | {"free_bytes": low}
    require(
        reading["free_bytes"] >= picked.get("recovery", {}).get("free_required_b", 0),
        "gpu_external_wait",
        409,
    )
    selection.capacity(
        planner.budget(reading, row["plan"], parent["policy"]["headroom_mib"]), picked["required_b"]
    )
    required = picked["host"]
    if copied:
        require(tag["purpose"] == "resume", "gpu_checkpoint", 409)
        required = required | {"required_disk_b": required["required_disk_b"] - picked["copy_b"]}
    check_host(required, reading["host"])


def check_host(requirements: Record, host: Record):
    for key, reason in (("ram_b", "ram_capacity"), ("disk_b", "disk_capacity")):
        need = requirements.get("required_" + key)
        if need:
            require(host[key] is not None and host[key] >= need, reason, 409)


def issue(db: DB, plan: Record, picked: Record, env: Record, gpu: Record):
    current = plans.get(db, plan["gpu_plan_id"])
    expect(current, plan["version"])
    require(
        current["state"] == "pending" and not control(db)["paused"] and not jobs.slot(db)["run_id"],
        "gpu_state",
        409,
    )
    ctx = plans.validate(db, current)
    prior = outcomes(db, current["gpu_plan_id"])
    check_cost(current, prior, picked)
    recovery.verify_stamp(db, prior, picked)
    ordinal = len(prior) + 1
    entry = build(ctx, current, picked, ordinal, env)
    rid = uid()
    jobs.add_batch(
        db,
        ctx.project,
        {"device_id": current["accepted_by"]},
        ctx.condition.name,
        [entry | {"run_id": rid}],
    )
    prediction_hash = fingerprint(picked)
    issued_ms, issued_ns = now(), time.monotonic_ns()
    require(not plans.expired(current, issued_ms, issued_ns), "gpu_expired", 409)
    require(
        0 <= issued_ns - gpu["observed_ns"] <= desktop.MAX_GAP * 10**9
        and 0 <= issued_ns - gpu["first_ns"] <= 3 * 10**9,
        "gpu_sampling",
        409,
    )
    recovery.check_link(prior, picked, issued_ms=issued_ms, issued_ns=issued_ns)
    db.execute(
        "INSERT INTO gpu_attempts(gpu_plan_id,ordinal,project_id,run_id,purpose,candidate_hash,"
        "prediction_hash,selection_json,issued_at,issued_mono_ns,resume_from_run_id,manifest_hash) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            current["gpu_plan_id"],
            ordinal,
            current["project_id"],
            rid,
            picked["purpose"],
            picked["candidate_id"],
            prediction_hash,
            encode(picked),
            issued_ms,
            issued_ns,
            picked.get("restore", {}).get("run_id"),
            picked.get("restore", {}).get("manifest_hash"),
        ),
    )
    plans.change(
        db,
        current,
        "active",
        detail={
            "run_id": rid,
            "purpose": picked["purpose"],
            "ordinal": ordinal,
            "prediction_hash": prediction_hash,
            "remaining": current["grant"]["max_starts"] - ordinal,
        },
    )
    return rid


def intact(parent: Record, a: Record, obs: Record | None) -> bool:
    if a.get("result_hash") is not None:
        return bool(obs and fingerprint(obs) == a["result_hash"])
    return not (
        parent["grant"].get("seal_observation")
        and (obs is not None or (a["started_at"] and a["ended_at"]))
    )


def outcomes(db: DB, key: str) -> list[Record]:
    rows = plans.attempts(db, key)
    parent = plans.get(db, key)
    for a in rows:
        if a["processed_at"] is None:
            continue
        obs = db.execute(
            "SELECT * FROM gpu_observations WHERE run_id=?",
            (a["run_id"],),
        ).fetchone()
        require(intact(parent, a, obs), "gpu_recovery_proof", 409)
        if a["verdict"] == "failed":
            a["recovery"] = recovery.recorded(db, parent, a)
        elif a["verdict"] == "checkpoint_exit":
            require(obs, "gpu_checkpoint", 409)
            detail = one(
                db,
                "SELECT detail_json FROM gpu_plan_history WHERE gpu_plan_id=? AND state='pending' AND json_extract(detail_json,'$.run_id')=? AND json_extract(detail_json,'$.verdict')='checkpoint_exit'",
                key,
                a["run_id"],
                code="gpu_checkpoint",
                status=409,
            )["detail"]
            a["support"] = gpu_resume.proof(db, parent, a, obs, detail.get("after_ns"))
            require(detail.get("support_hash") == fingerprint(a["support"]), "gpu_checkpoint", 409)
        elif a["verdict"] == "passed":
            require(obs, "gpu_probe_changed", 409)
            if parent["grant"]["level"] == "L3":
                require(obs["details"]["report"].get("checkpoint"), "gpu_checkpoint", 409)
                gpu_resume.artifacts(db, a["run_id"], obs["details"]["report"])
            a["support"] = recovery.probe_proof(db, parent, a, obs)
            if gpu_online.checks_probes(parent):
                detail = one(
                    db,
                    "SELECT detail_json FROM gpu_plan_history WHERE gpu_plan_id=? AND state='pending' AND json_extract(detail_json,'$.run_id')=? AND json_extract(detail_json,'$.verdict')='passed'",
                    key,
                    a["run_id"],
                    code="gpu_probe_changed",
                    status=409,
                )["detail"]
                require(
                    detail.get("support_hash") == fingerprint(a["support"]),
                    "gpu_probe_changed",
                    409,
                )
        if obs:
            info = obs["details"].get("report") or {}
            a["outcome"] = {
                "source": obs["source"],
                "peak_b": obs["run_peak_b"],
                "reserved_b": info.get("reserved_b"),
                "throughput": info.get("throughput"),
                "overhead_ms": info.get("validation_save_ms"),
            }
    return rows


def match_probes(db: DB, row: Record, observation: Record):
    """Compare only bounded hashes from this grant before sealing its observation."""
    if not gpu_meter.active(row["plan"]):
        return
    from .gpu_profile import stored

    tag = row["plan"]["gpu"]
    details = observation["details"]
    info = details.get("report") or {}
    if info.get("status") not in ("verified", "failed", "checkpoint_exit"):
        return
    if tag["purpose"] == "resume":
        ref = tag["checkpoint"]["restore"]
        original = stored(db, ref["run_id"])
        prior = original["details"].get("report") if original else None
        if info["status"] == "verified" and (not prior or not gpu_resume.loaded(prior, info, ref)):
            info.update(status="unverified", reason="gpu_checkpoint")
        return
    for earlier in db.execute(
        "SELECT run_id FROM gpu_attempts WHERE gpu_plan_id=? AND ordinal<? AND verdict='passed'",
        (tag["gpu_plan_id"], tag["ordinal"]),
    ):
        old = stored(db, earlier["run_id"])
        prior = old["details"].get("report") if old else None
        if not prior or not gpu_meter.same_work(prior, info, tag["purpose"]):
            info.update(status="unverified", reason="gpu_work_changed")
            if tag["purpose"] == "probe":
                details["probe_status"] = "unverified"
            if details.get("failure"):
                details["failure"].update(reducible=False)
            return


def assess(a: Record, parent: Record) -> str:
    details = a["details"] or {}
    probe = a["purpose"] == "probe"
    l1 = parent["grant"]["level"] == "L1"
    verified = (
        gpu_meter.qualified(a, parent["grant"])
        and (details.get("report") or {}).get("status") == "verified"
    )
    if (
        a["purpose"] == "train"
        and parent["policy"]["reuse"] == "checkpoint"
        and a["state"] == "failed"
        and a["reason"] == "exit_75"
        and gpu_meter.qualified(a, parent["grant"])
        and (details.get("report") or {}).get("status") == "checkpoint_exit"
    ):
        return "checkpoint_exit"
    return (
        "passed"
        if probe
        and a["state"] == "succeeded"
        and details.get("probe_status") == "passed"
        and verified
        else "completed"
        if not probe
        and a["state"] == "succeeded"
        and a["collection"] == "valid"
        and (l1 or verified)
        else "failed"
        if a["state"] != "succeeded"
        else "unverified"
    )


def process(db: DB, *, stopped_only: bool = False):
    """Consume terminal children only after service cleanup, including stopped parents."""
    for a in all_rows(
        db,
        "SELECT a.*,r.state,r.collection,r.reason,r.unit,r.released_at,r.cleaned_at,"
        "r.unit_result_json,r.boot,r.consumed_at,r.started_at,r.ended_at,o.details_json,o.quality,o.source FROM gpu_attempts a "
        "JOIN runs r USING(run_id,project_id) LEFT JOIN gpu_observations o USING(run_id) "
        "WHERE a.processed_at IS NULL AND r.state IN ('succeeded','failed','cancelled','skipped','interrupted')",
    ):
        parent = plans.get(db, a["gpu_plan_id"])
        if stopped_only and parent["state"] != "stopped":
            continue
        if a["unit"] and not (
            a["released_at"]
            and (
                a["cleaned_at"]
                or a["boot"] != boot_id()
                or (a["unit_result"] or {}).get("confirmed") == "service_not_created"
            )
        ):
            continue
        obs = db.execute("SELECT * FROM gpu_observations WHERE run_id=?", (a["run_id"],)).fetchone()
        valid = intact(parent, a, obs)
        verdict = assess(a, parent) if valid else "unverified"
        a["processed_at"] = now()
        require(
            db.execute(
                "UPDATE gpu_attempts SET processed_at=?,verdict=? WHERE run_id=? AND processed_at IS NULL",
                (a["processed_at"], verdict, a["run_id"]),
            ).rowcount
            == 1,
            "stale",
            409,
        )
        if parent["state"] == "stopped":
            # The parent remains immutable. Its final child still changes
            # accounting and must wake clients watching the change sequence.
            event(db, "gpu_attempt", a["run_id"], 1, parent["project_id"])
            continue
        require(parent["state"] == "active", "gpu_state", 409)
        reason = None
        detail: Record = {"run_id": a["run_id"], "verdict": verdict}
        if not valid:
            next_state = "review"
            reason = "gpu_recovery_proof"
        elif verdict == "passed":
            next_state = "pending"
            if gpu_online.checks_probes(parent):
                assert obs is not None
                try:
                    detail["support_hash"] = fingerprint(
                        recovery.probe_proof(db, parent, a | {"verdict": verdict}, obs)
                    )
                except Problem, KeyError, TypeError, ValueError:
                    next_state, reason = "review", "gpu_probe_changed"
        elif verdict == "checkpoint_exit":
            try:
                assert obs is not None
                detail["after_ns"] = time.monotonic_ns()
                proof = gpu_resume.proof(
                    db, parent, a | {"verdict": verdict}, obs, detail["after_ns"]
                )
            except Problem, KeyError, TypeError, ValueError:
                next_state = "review"
                reason = "gpu_checkpoint"
            else:
                detail["support_hash"] = fingerprint(proof)
                next_state = "pending"
                reason = "gpu_resume"
        elif verdict == "completed":
            next_state = "completed"
        else:
            next_state = "review"
            reason = (
                a["reason"]
                or ((a.get("details") or {}).get("report") or {}).get("reason")
                or "gpu_unverified"
            )
            if verdict == "failed" and recovery.eligible(parent, a, a.get("details") or {}):
                try:
                    detail["recovery"] = recovery.receipt(db, parent, a, time.monotonic_ns())
                except Problem, KeyError, ValueError, TypeError:
                    reason = "gpu_recovery_proof"
                else:
                    next_state = "pending"
                    reason = "gpu_cooling"
        plans.change(db, parent, next_state, reason, detail=detail)


def verified_context(store: Store, ctx: profiles.Context, plan: Record) -> Record:
    profiles.verify(store, ctx.project, ctx.rev)
    env = research.runtime(jobs.runtime(), ctx.project["spec"]["research_environment"])
    require(fingerprint(env) == plan["grant"]["environment_hash"], "environment_changed", 409)
    return env


def view_for(db: DB, ctx: profiles.Context, env: Record, gpu: Record, host: Record) -> Record:
    hints = {"source": "unknown"}
    v = profiles.describe(ctx, env, gpu, host, hints)
    keys = {c["history_key"] for c in v["candidates"]}
    past = profiles.observations(db, ctx, gpu, keys)
    return profiles.describe(ctx, env, gpu, host, hints, past) if past else v


def drift(db: DB, plan: Record, code: str):
    current = plans.get(db, plan["gpu_plan_id"])
    if current["version"] != plan["version"]:
        return
    if plans.expired(current):
        plans.stop(db, current, "gpu_expired")
    elif code in selection.WAITING:
        if current["state"] != "waiting" or current["reason"] != code:
            plans.change(db, current, "waiting", code, next_check_at=now() + 1500)
        else:
            db.execute(
                "UPDATE gpu_plans SET next_check_at=? WHERE gpu_plan_id=? AND version=?",
                (now() + 1500, current["gpu_plan_id"], current["version"]),
            )
    else:
        plans.change(db, current, "review", code)


class Dispatch:
    """A sample window lives only in this worker and is never reused after reload."""

    def __init__(self, store: Store, stopping: Callable[[], bool] | None):
        self.store = store
        self.stopping = stopping or (lambda: False)
        self.windows: dict[str, list[Record]] = {}
        self.proofs: dict[str, str | None] = {}

    def sample(self, key: str, plan: Record) -> Record | None:
        try:
            gpu = (
                devices.probe(plan, graphics=True)
                if plan["research"]["sharing"] != "available"
                else devices.probe(plan)
            )
            require(gpu["state"] not in ("absent", "probe_error"), gpu["state"], 409)
            Admission(plan).review(gpu)
            require(
                gpu.get("driver") and gpu.get("source", "measured") in ("measured", "simulated"),
                "probe_error",
                409,
            )
        except (Problem, ValueError, IndexError, KeyError, TypeError, OSError) as exc:
            self.windows.pop(key, None)
            raise Problem(409, exc.code if isinstance(exc, Problem) else "probe_error") from None
        stamp = time.monotonic_ns()
        new = {
            "stamp": stamp,
            "boot": boot_id(),
            "uuid": gpu["uuid"],
            "source": gpu.get("source", "measured"),
            "driver": gpu["driver"],
            "total": gpu["total_bytes"],
            "free": gpu["free_bytes"],
        }
        window = [
            r
            for r in self.windows.get(key, [])
            if 0 < stamp - r["stamp"] <= 3 * 10**9
            and all(r[k] == new[k] for k in ("boot", "uuid", "source", "driver", "total"))
        ]
        # Never roll a campaign forward if an earlier sample expired or
        # the identity changed during the device call. Yield to later plans.
        require(len(window) == len(self.windows.get(key, [])), "gpu_sampling", 409)
        window = window[-2:] + [new]
        self.windows[key] = window
        if len(window) < 3:
            return None
        return gpu | {
            "free_bytes": min(r["free"] for r in window),
            "observed_ns": stamp,
            "first_ns": window[0]["stamp"],
        }

    def advance(self):
        if self.stopping():
            return
        with self.store.tx(True) as db:
            if jobs.slot(db)["run_id"] or control(db)["paused"] or control(db)["boot"] != boot_id():
                return
            process(db)
            queue = all_rows(
                db,
                "SELECT p.* FROM gpu_plans p WHERE state IN ('pending','waiting') "
                "AND (next_check_at IS NULL OR next_check_at<=?) "
                "ORDER BY coalesce(next_check_at,0),coalesce((SELECT max(issued_at) FROM gpu_attempts a "
                "WHERE a.gpu_plan_id=p.gpu_plan_id),created_at),gpu_plan_id",
                now(),
            )
        live = {p["gpu_plan_id"] for p in queue}
        self.windows = {k: v for k, v in self.windows.items() if k in live}
        self.proofs = {k: v for k, v in self.proofs.items() if k in self.windows}
        for plan in queue:
            if self.stopping():
                return
            key = plan["gpu_plan_id"]
            try:
                with self.store.tx() as db:
                    ctx = plans.validate(db, plan)
                    gpu_quota.check_runtime(self.store, db, plan)
                    previous = outcomes(db, key)
                # Long reads must precede the short device window. A fresh
                # plan/context is loaded every tick, and reserve + consume
                # still rehash the actual inputs outside the writer lock.
                recovery.enforce_delay(previous)
                window = self.windows.get(key)
                if not window and recovery.sealed_inputs(previous):
                    self.proofs[key] = recovery.verify_files(self.store, previous)
                if window and not 0 <= time.monotonic_ns() - window[0]["stamp"] <= 3 * 10**9:
                    raise Problem(409, "gpu_sampling")
                env = (
                    verified_context(self.store, ctx, plan)
                    if key not in self.windows
                    else research.runtime(
                        jobs.runtime(), ctx.project["spec"]["research_environment"]
                    )
                )
                if self.stopping():
                    return
                recipe = jobs.plan_for(ctx.project, ctx.rev, ctx.condition, env)
                gpu = self.sample(key, recipe)
                if gpu is None:
                    # Don't interleave another project's expensive verification
                    # with this window. The ordinary CPU queue can still run.
                    return
                assert ctx.profile
                spec = ctx.profile["spec"]
                host = profiles.host_budget(self.store.root, recipe) | {
                    "required_ram_b": spec.get("ram_b"),
                    "required_disk_b": spec.get("output_b"),
                }
                check_host(host, host)
                with self.store.tx() as db:
                    view = view_for(db, ctx, env, gpu, host)
                picked = selection.select(plan, view, previous, gpu)
                check_host(picked["host"], host)
                if recovery.sealed_inputs(previous):
                    picked["recovery_stamp"] = self.proofs.get(key)
                with self.store.tx(True) as db:
                    if self.stopping() or control(db)["paused"] or jobs.slot(db)["run_id"]:
                        return
                    current = plans.get(db, key)
                    if current["version"] != plan["version"]:
                        continue
                    stamp = time.monotonic_ns()
                    require(
                        stamp - gpu["observed_ns"] <= desktop.MAX_GAP * 10**9
                        and stamp - gpu["first_ns"] <= 3 * 10**9,
                        "gpu_sampling",
                        409,
                    )
                    if self.stopping():
                        return
                    if current["state"] == "waiting":
                        current = plans.change(db, current, "pending")
                    issue(db, current, picked, env, gpu)
                    self.windows.pop(key, None)
                    return
            except (Problem, OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
                if isinstance(exc, Problem) and exc.status == 503 and exc.code == "busy":
                    raise
                self.windows.pop(key, None)
                with self.store.tx(True) as db:
                    drift(db, plan, exc.code if isinstance(exc, Problem) else "gpu_plan_invalid")


def check_attempts(db: DB, parent: Record, profile: Record, history: list[Record]):
    """Use the recorded registration, even after archival or profile retirement."""
    from .catalog import project

    prior = plans.attempts(db, parent["gpu_plan_id"])
    events = [h for h in history if h["state"] == "active"]
    require(
        len(prior) == len(events) and len(events) <= parent["grant"]["max_starts"],
        "archive_gpu_attempt",
        409,
    )
    if not prior:
        return
    p = project(db, parent["project_id"], history=True, inspect=False)
    rev = profiles.revision(db, p, parent["revision_id"])
    ctx = profiles.Context(
        p,
        rev,
        profile,
        jobs.Condition.model_validate(parent["requested"]),
        planner.Policy.model_validate(parent["policy"]),
    )
    for index, (item, issued) in enumerate(zip(prior, events, strict=True), start=1):
        ev = issued["detail"]
        follow = history[issued["version"]] if issued["version"] < len(history) else None
        run = jobs.run_row(db, item["run_id"])
        picked = item["selection"]
        require(
            item["ordinal"] == index == ev.get("ordinal")
            and plans.within_term(parent, item["issued_at"], item["issued_mono_ns"])
            and run["run_id"] == ev.get("run_id")
            and item["prediction_hash"] == ev.get("prediction_hash") == fingerprint(picked)
            and item["candidate_hash"] == picked["candidate_id"]
            and item["purpose"] == ev.get("purpose") == picked["purpose"]
            and run["device_id"] == parent["accepted_by"]
            and run["project_id"] == parent["project_id"]
            and run["revision_id"] == parent["revision_id"],
            "archive_gpu_attempt",
            409,
        )
        gpu_resume.check_row(item)
        gpu_online.check_link(parent, prior[: index - 1], picked)
        if parent["grant"].get("cuda_trial"):
            gpu_resume.check_execution(db, item, run, content_hash=parent["grant"]["content_hash"])
        elif parent["grant"]["level"] == "L3":
            gpu_resume.check_execution(db, item, run)
        recovery.check_link(
            prior[: index - 1],
            picked,
            issued_ms=item["issued_at"],
            issued_ns=item["issued_mono_ns"],
        )
        entry = build(ctx, parent, picked, index, run["plan"]["environment"])
        if item["purpose"] == "resume":
            gpu_resume.check_recorded_copy(prior[: index - 1], run)
        require(
            fingerprint(entry["plan"]) == run["plan_hash"] == fingerprint(run["plan"])
            and run["baseline_id"] == entry["baseline_id"]
            and run["retry_of"] == entry["retry_of"]
            and (
                item["purpose"] != "probe" or (run["metrics"] is None and run["collection"] is None)
            ),
            "archive_gpu_attempt",
            409,
        )
        obs = db.execute(
            "SELECT * FROM gpu_observations WHERE run_id=?", (run["run_id"],)
        ).fetchone()
        require(intact(parent, item, obs), "archive_gpu_report", 409)
        if item["processed_at"] is not None:
            verdict = assess(item | (obs or {"quality": None, "details": {}}), parent)
            expected = {"passed": "pending", "completed": "completed"}.get(verdict, "review")
            if verdict == "checkpoint_exit" and follow and follow["state"] == "pending":
                require(obs, "archive_gpu_report", 409)
                item["support"] = gpu_resume.proof(
                    db, parent, item, obs, follow["detail"].get("after_ns")
                )
                require(
                    follow["detail"].get("support_hash") == fingerprint(item["support"]),
                    "archive_gpu_attempt",
                    409,
                )
                expected = "pending"
            if follow and "recovery" in follow["detail"]:
                require(
                    verdict == "failed" and follow["state"] == "pending", "archive_gpu_attempt", 409
                )
                proof = follow["detail"]["recovery"]
                recovery.check_receipt(db, parent, item, proof)
                item["recovery"] = proof
                expected = "pending"
            require(
                run["state"] in jobs.TERMINAL
                and item["verdict"] == verdict
                and follow
                and (
                    follow["state"] == "stopped"
                    or (
                        follow["state"] == expected
                        and follow["detail"].get("run_id") == item["run_id"]
                        and follow["detail"].get("verdict") == verdict
                    )
                ),
                "archive_gpu_attempt",
                409,
            )
        else:
            require(not follow or follow["state"] == "stopped", "archive_gpu_attempt", 409)
        report = (obs["details"].get("report") or {}) if obs else {}
        if report.get("checkpoint"):
            gpu_resume.artifacts(db, item["run_id"], report)
        required_files = [
            ("report_hash", "airm-report.json"),
            ("model_hash", "model.json"),
            ("steps_hash", "airm-steps.jsonl"),
        ]
        if parent["grant"].get("adapter") == gpu_transformer.NAME:
            required_files.append(("weights_hash", "weights.f32"))
        for k, name in required_files:
            if (
                report.get("status") == "verified"
                or report.get(k) is not None
                or (report.get("status") == "failed" and k != "model_hash")
            ):
                require(
                    k in report
                    and db.execute(
                        "SELECT 1 FROM artifacts WHERE run_id=? AND name=? AND sha256=?",
                        (run["run_id"], name, report[k]),
                    ).fetchone(),
                    "archive_gpu_report",
                    409,
                )
        if item["verdict"] == "passed":
            item["support"] = recovery.probe_proof(db, parent, item, obs)
            if gpu_online.checks_probes(parent) and follow and follow["state"] != "stopped":
                require(
                    follow["detail"].get("support_hash") == fingerprint(item["support"]),
                    "archive_gpu_attempt",
                    409,
                )
