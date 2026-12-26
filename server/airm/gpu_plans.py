"""Versioned, expiring GPU grants. Only the existing worker may issue children."""

import time
from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import Field

from . import (
    gpu_consult,
    gpu_meter,
    gpu_online,
    gpu_quota,
    gpu_resume,
    gpu_transformer,
    jobs,
    research,
)
from . import gpu_planner as planner
from . import gpu_profiles as profiles
from . import gpu_reports as reports
from .access import Api, Id, Write
from .catalog import project
from .common import Problem, Record, boot_id, encode, fingerprint, now, require, uid
from .db import DB, all_rows, control, event, expect, one

router = APIRouter()
OPEN = "state IN ('draft','pending','waiting','active')"
STATES = {
    "draft": {"pending", "stopped"},
    "pending": {"waiting", "active", "review", "stopped"},
    "waiting": {"pending", "review", "stopped", "waiting"},
    "active": {"pending", "completed", "review", "stopped"},
}
type Hash = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


class Deployment(Write):
    enabled: bool


class Draft(Write):
    scope_hash: Hash
    condition: jobs.Condition
    profile_id: Id
    policy: planner.Policy
    preview_hash: Hash
    prior_plan_id: Id | None = None
    advice_hash: Hash | None = Field(default=None, exclude_if=lambda v: v is None)


class Decision(Write):
    consent_hash: Hash


def setting(db: DB) -> Record:
    row = one(db, "SELECT * FROM gpu_control WHERE singleton=1")
    return {"enabled": bool(row["enabled"]), "version": row["version"], "kind": "gpu_control"}


@router.get("/gpu-control")
def deployment(api: Api):
    return api.read(lambda db, a: setting(db))


@router.post("/gpu-control")
def deploy(body: Deployment, api: Api):
    def commit(db: DB, actor: Record):
        expect(setting(db), body.version)
        db.execute("UPDATE gpu_control SET enabled=?,version=version+1", (body.enabled,))
        if not body.enabled:
            stop_all(db, "gpu_disabled")
        event(db, "gpu_control", "deployment", body.version + 1)
        return setting(db)

    return api.write(body, commit, admin=True)


def get(db: DB, key: str) -> Record:
    return one(db, "SELECT * FROM gpu_plans WHERE gpu_plan_id=?", key)


def attempts(db: DB, key: str) -> list[Record]:
    return all_rows(
        db,
        "SELECT a.*,r.state,r.reason,r.batch_id,r.started_at,r.ended_at,r.boot,r.started_ns,r.ended_ns,"
        "r.cleaned_at,r.consumed_at,r.collection,r.exit_code,r.released_at,r.retry_of "
        "FROM gpu_attempts a JOIN runs r USING(project_id,run_id) WHERE a.gpu_plan_id=? ORDER BY ordinal",
        key,
    )


def record(
    db: DB,
    plan: Record,
    *,
    actor: str = "worker",
    device: str | None = None,
    op: str | None = None,
    detail: Record | None = None,
):
    db.execute(
        "INSERT INTO gpu_plan_history(gpu_plan_id,version,time,state,reason,actor_kind,device_id,op_id,detail_json)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        (
            plan["gpu_plan_id"],
            plan["version"],
            now(),
            plan["state"],
            plan["reason"],
            actor,
            device,
            op,
            encode(detail or {}),
        ),
    )
    event(db, "gpu_plan", plan["gpu_plan_id"], plan["version"], plan["project_id"])


def change(
    db: DB,
    plan: Record,
    state: str,
    reason: str | None = None,
    *,
    actor: str = "worker",
    device: str | None = None,
    op: str | None = None,
    detail: Record | None = None,
    next_check_at: int | None = None,
) -> Record:
    require(state in STATES.get(plan["state"], set()), "gpu_state", 409)
    accept = plan["state"] == "draft" and state == "pending"
    stamp, mono = now(), time.monotonic_ns()
    if accept:
        require(device and actor == "user" and not expired(plan, stamp, mono), "gpu_expired", 409)
    row = one(
        db,
        "UPDATE gpu_plans SET state=?,reason=?,version=version+1,next_check_at=?,"
        "accepted_by=?,accepted_at=?,accepted_boot=?,accepted_mono_ns=? "
        "WHERE gpu_plan_id=? AND version=? AND state=? RETURNING *",
        state,
        reason,
        next_check_at,
        device if accept else plan["accepted_by"],
        stamp if accept else plan["accepted_at"],
        boot_id() if accept else plan["accepted_boot"],
        mono if accept else plan["accepted_mono_ns"],
        plan["gpu_plan_id"],
        plan["version"],
        plan["state"],
        code="stale",
        status=409,
    )
    record(db, row, actor=actor, device=device, op=op, detail=detail)
    return row


def stop(
    db: DB, plan: Record, reason: str, *, device: str | None = None, op: str | None = None
) -> Record:
    """Revoke an unconsumed start, never free a reservation or kill an active payload."""
    child = db.execute(
        "SELECT r.* FROM gpu_attempts a JOIN runs r USING(project_id,run_id) "
        "WHERE a.gpu_plan_id=? AND a.processed_at IS NULL",
        (plan["gpu_plan_id"],),
    ).fetchone()
    if child and child["consumed_at"] is None and child["state"] not in jobs.TERMINAL:
        if child["token"]:
            jobs.block(db, child, reason)
        else:
            jobs.update(db, child, "cancelled", reason=reason)
    return change(
        db, plan, "stopped", reason, actor="user" if device else "system", device=device, op=op
    )


def stop_all(db: DB, reason: str, *, profile: str | None = None, device: str | None = None):
    for plan in all_rows(
        db,
        "SELECT * FROM gpu_plans WHERE "
        + OPEN
        + " AND (? IS NULL OR profile_id=?) AND (? IS NULL OR coalesce(accepted_by,created_by)=?)",
        profile,
        profile,
        device,
        device,
    ):
        stop(db, plan, reason)


def within_term(plan: Record, stamp: int, mono: int) -> bool:
    return (
        (plan["accepted_at"] or plan["created_at"]) <= stamp < plan["expires_at"]
        and mono >= (plan["accepted_mono_ns"] or plan["created_mono_ns"])
        and mono - plan["created_mono_ns"] < plan["policy"]["valid_for_s"] * 10**9
    )


def expired(plan: Record, stamp: int | None = None, mono: int | None = None) -> bool:
    stamp = now() if stamp is None else stamp
    mono = time.monotonic_ns() if mono is None else mono
    return plan["created_boot"] != boot_id() or not within_term(plan, stamp, mono)


def expire(db: DB):
    stamp, mono = now(), time.monotonic_ns()
    for plan in all_rows(db, "SELECT * FROM gpu_plans WHERE " + OPEN):
        if expired(plan, stamp, mono):
            stop(db, plan, "gpu_expired")


def consent(plan: Record) -> str:
    return fingerprint(
        {
            k: plan[k]
            for k in (
                "gpu_plan_id",
                "project_id",
                "revision_id",
                "profile_id",
                "prior_plan_id",
                "scope_hash",
                "requested",
                "policy",
                "grant",
                "created_at",
                "created_by",
                "created_boot",
                "created_mono_ns",
                "expires_at",
            )
        }
    )


def baseline(db: DB, pid: str, c: jobs.Condition):
    require(c.depends_on is None and not isinstance(c.baseline, int), "gpu_independent")
    require(not c.hypothesis or c.baseline, "missing_baseline")
    if c.baseline:
        one(
            db,
            "SELECT 1 FROM runs r WHERE r.project_id=? AND r.run_id=? "
            "AND r.state IN ('succeeded','failed','cancelled','interrupted','skipped') AND "
            "NOT EXISTS(SELECT 1 FROM gpu_attempts a WHERE a.run_id=r.run_id AND purpose='probe')",
            pid,
            c.baseline,
            code="invalid_baseline",
            status=422,
        )


def instrumented(ctx: profiles.Context, profile: planner.Profile):
    """Each profile requires its own pinned source, inputs and compatible controls."""
    if profile.adapter == gpu_transformer.NAME:
        gpu_transformer.validate(ctx, profile, reports.ENTRY_HASH)
        return
    spec = ctx.project["spec"]
    versions = spec["research_environment"]["versions"]
    require(
        profile.adapter == reports.ADAPTER
        and (
            profile.level == "L2"
            or (
                profile.level == "L3"
                and profile.restart == "checkpoint"
                and (profile.output_b or 0) >= 1 << 20
                and (profile.ram_b or 0) >= 64 << 20
            )
        )
        and profile.report == reports.REPORT
        and ctx.rev["manifest"]["files"].get("code/adapter.py") == reports.ENTRY_HASH
        and spec["entry"] == "adapter.py"
        and spec["files"] == ["adapter.py"]
        and spec["cwd"] == "."
        and not spec["data"]
        and not spec["research"]["inputs"]
        and spec["research"]["arguments"] == ["--mb", "{mb}", "--ga", "{ga}", "--phase", "{phase}"]
        and spec["dataset"] == reports.ADAPTER
        and spec["split"] == "validation"
        and spec["evaluation"]
        == {
            "metric": "mse",
            "definition": reports.ADAPTER,
            "unit": "MSE",
            "denominator": 256,
            "aggregation": "mean",
            "interval": "last",
            "direction": "lower",
            "source": "measured",
        }
        and set(spec["required_outputs"]) == {"model.json", "airm-steps.jsonl", "airm-report.json"}
        and reports.supported(versions.get("torch", ""))
        and versions.get("numpy")
        and profile.bindings.model_dump() == {"micro": "mb", "accum": "ga", "purpose": "phase"}
        and profile.probe_value == "probe"
        and profile.train_value == "train"
        and profile.model.identity == reports.ADAPTER
        and profile.model.total == profile.model.trainable == 4
        and profile.model.optimizer == "sgd_momentum_fp32"
        and profile.model.autocast == "none"
        and profile.model.weights == profile.model.grads == "fp32"
        and profile.model.master == "none"
        and not profile.model.storage
        and profile.model.load_peak_b
        and profile.shape.unit == "tokens"
        and profile.shape.fixed_groups
        and profile.shape.tokens_max == 16
        and profile.shape.valid_tokens == "loss_mask"
        and profile.shape.bucket == "variable_8_16"
        and profile.effective_batch == 16
        and profile.loss_reduction == "sum_over_valid_tokens"
        and profile.ram_b
        and profile.output_b
        and not {"phase", "purpose"} & set(profile.fixed + ctx.policy.independent),
        "gpu_adapter",
    )


def grant(ctx: profiles.Context, view: Record) -> Record:
    pol = ctx.policy
    require(
        pol.mode in ("auto", "reproduce") and not (pol.online_change and pol.reuse == "from_start"),
        "gpu_mode",
    )
    require(ctx.profile and view["candidates"], "gpu_candidates")
    assert ctx.profile
    profile = planner.Profile.model_validate(ctx.profile["spec"])
    if profile.level != "L1" or pol.mode == "auto":
        instrumented(ctx, profile)
    transformer = profile.level == "L2" and profile.adapter == gpu_transformer.NAME
    if transformer:
        gpu_transformer.limits(view["limits"])
    if pol.max_extra_runs:
        require(
            pol.mode == "auto"
            and pol.max_extra_runs == 1
            and (
                pol.reuse == profile.restart == "from_start"
                and len(view["pairs"]) > 1
                or pol.reuse == profile.restart == "checkpoint"
                and profile.level == "L3"
            ),
            "gpu_reuse",
        )
    if pol.mode == "reproduce":
        require(
            view["limits"]["min_vram_mib"] or view["candidates"][0]["prediction"]["reusable"],
            "gpu_minimum",
        )
    else:
        require(sorted(view["pairs"]) == sorted(pol.pairs), "gpu_candidates")
    return {
        **{
            k: view[k]
            for k in (
                "project_version",
                "preview_hash",
                "content_hash",
                "environment_hash",
                "profile_hash",
                "pairs",
                "level",
                "locked",
                "argv",
                "limits",
                "algorithm",
            )
        },
        "gpu_uuid": ctx.project["spec"]["gpu_uuid"],
        "original_micro": int(ctx.condition.parameters[profile.bindings.micro]),
        "candidates": [
            {"pair": c["pair"], "candidate_id": c["candidate_id"], "differences": c["differences"]}
            for c in view["candidates"]
        ],
        "evaluation": ctx.project["spec"]["evaluation"],
        "max_starts": pol.max_probes + 1 + pol.max_extra_runs,
        "seal_observation": True,
        **({"adapter": gpu_transformer.NAME} if transformer else {}),
        **gpu_meter.grant(profile, view),
        **gpu_quota.grant(profile, pol, view),
        **gpu_online.grant(pol, profile, view),
        **({"checkpoint": gpu_resume.allowance()} if pol.reuse == "checkpoint" else {}),
    }


def validate(db: DB, plan: Record, *, draft: bool = False) -> profiles.Context:
    require(setting(db)["enabled"], "gpu_disabled", 403)
    require(consent(plan) == plan["consent_hash"] and not expired(plan), "gpu_expired", 409)
    require(
        control(db)["boot"] == boot_id()
        and jobs.device_ok(db, plan["accepted_by"] or plan["created_by"]),
        "gpu_revoked",
        409,
    )
    p = project(db, plan["project_id"], inspect=False)
    require(p["scope_hash"] == plan["scope_hash"], "scope_changed", 409)
    ctx = profiles.context(
        db,
        p,
        jobs.Condition.model_validate(plan["requested"]),
        plan["profile_id"],
        planner.Policy.model_validate(plan["policy"]),
    )
    require(
        ctx.profile
        and ctx.profile["profile_hash"] == plan["grant"]["profile_hash"]
        and ctx.rev["content_hash"] == plan["grant"]["content_hash"]
        and ctx.rev["revision_id"] == plan["revision_id"],
        "profile_changed",
        409,
    )
    require(plan["grant"]["algorithm"] == planner.ALGORITHM, "stale_preview", 409)
    assert ctx.profile
    profile = planner.Profile.model_validate(ctx.profile["spec"])
    require(profile.allocator_test == plan["grant"].get("allocator_test"), "gpu_quota", 409)
    require(profile.cuda_trial == plan["grant"].get("cuda_trial"), "gpu_meter", 409)
    if profile.level == "L2" and profile.adapter == gpu_transformer.NAME:
        require(plan["grant"].get("adapter") == gpu_transformer.NAME, "gpu_transformer", 409)
        gpu_transformer.limits(plan["grant"]["limits"])
    else:
        require("adapter" not in plan["grant"], "gpu_adapter", 409)
    if profile.level != "L1" or ctx.policy.mode == "auto":
        require(
            ctx.rev["manifest"]["files"].get("code/adapter.py") == reports.ENTRY_HASH,
            "profile_changed",
            409,
        )
        instrumented(ctx, profile)
    if draft:
        expect(p, plan["grant"]["project_version"])
        if "advice" in plan["grant"]:
            check_advice(db, plan)
    else:
        first = one(
            db,
            "SELECT * FROM gpu_plan_history WHERE gpu_plan_id=? AND version=2 AND state='pending' AND actor_kind='user'",
            plan["gpu_plan_id"],
            code="gpu_consent",
            status=409,
        )
        checked_receipt(db, plan, first)
        require(
            first["device_id"] == plan["accepted_by"]
            and first["detail"]["consent_hash"] == plan["consent_hash"],
            "gpu_consent",
            409,
        )
    baseline(db, plan["project_id"], ctx.condition)
    return ctx


def check_advice(db: DB, plan: Record):
    first = one(
        db,
        "SELECT * FROM gpu_plan_history WHERE gpu_plan_id=? AND version=1",
        plan["gpu_plan_id"],
        code="archive_gpu_history",
        status=409,
    )
    checked_receipt(db, plan, first)
    require(first["detail"] == {"advice": plan["grant"]["advice"]}, "archive_gpu_history", 409)
    gpu_consult.check_reference(db, plan, plan["grant"])


def receipt(db: DB, plan: Record, *, creating: bool = False) -> Record:
    rows = attempts(db, plan["gpu_plan_id"])
    data = {
        k: plan[k]
        for k in (
            "gpu_plan_id",
            "project_id",
            "version",
            "state",
            "reason",
            "expires_at",
            "consent_hash",
            "next_check_at",
            "profile_id",
            "revision_id",
            "prior_plan_id",
            "created_at",
            "accepted_at",
            "requested",
            "policy",
            "grant",
            "scope_hash",
        )
    } | {
        "kind": "gpu_plan",
        "max_starts": plan["grant"]["max_starts"],
        "pairs": plan["grant"]["pairs"],
        "issued": len(rows),
        "remaining": plan["grant"]["max_starts"] - len(rows),
        "current_run_id": next((r["run_id"] for r in rows if r["processed_at"] is None), None),
    }
    if not creating and "advice" in data["grant"]:
        try:
            check_advice(db, plan)
        except Problem, TypeError, KeyError, ValueError, AttributeError:
            data["grant"] = {k: v for k, v in data["grant"].items() if k != "advice"}
            data["advice_unavailable"] = True
    return data


@router.post("/projects/{key}/gpu-plans")
def create(key: str, body: Draft, api: Api):
    result: Record = {}
    selected_view: Record = {}

    def checked(db: DB, a: Record):
        require(setting(db)["enabled"], "gpu_disabled", 403)
        p = project(db, key)
        expect(p, body.version)
        require(p["scope_hash"] == body.scope_hash, "scope_changed", 409)
        baseline(db, key, body.condition)
        if body.prior_plan_id:
            prior = get(db, body.prior_plan_id)
            require(prior["project_id"] == key and prior["state"] not in STATES, "gpu_prior", 409)
        ctx = profiles.context(db, p, body.condition, body.profile_id, body.policy)
        if ctx.profile and ctx.profile["spec"].get("allocator_test"):
            require(
                not api.boundary.private
                and not body.advice_hash
                and not db.execute("SELECT 1 FROM gpu_plans LIMIT 1").fetchone()
                and not db.execute("SELECT 1 FROM runs LIMIT 1").fetchone(),
                "gpu_quota",
                403,
            )
            gpu_quota.check(api.store, a, key, body.condition.revision_id, body.profile_id)
        return ctx

    def prepare(db: DB, a: Record):
        ctx = checked(db, a)

        def inspect():
            view = profiles.inspect_context(api.store, ctx)
            require(view["preview_hash"] == body.preview_hash, "stale_preview", 409)
            result.update(grant(ctx, view))
            if body.advice_hash:
                selected_view.update(view)

        return inspect

    def commit(db: DB, a: Record):
        ctx = checked(db, a)
        require(
            ctx.profile and result["profile_hash"] == ctx.profile["profile_hash"],
            "profile_changed",
            409,
        )
        detail = {}
        if body.advice_hash:
            detail["advice"] = gpu_consult.reference(
                db, selected_view, body.profile_id, body.advice_hash
            )
            result.update(detail)
        stamp = now()
        row = {
            "gpu_plan_id": uid(),
            "project_id": key,
            "revision_id": body.condition.revision_id,
            "profile_id": body.profile_id,
            "prior_plan_id": body.prior_plan_id,
            "scope_hash": body.scope_hash,
            "created_at": stamp,
            "created_boot": boot_id(),
            "created_mono_ns": time.monotonic_ns(),
            "created_by": a["device_id"],
            "expires_at": stamp + body.policy.valid_for_s * 1000,
            "requested": body.condition.model_dump(),
            "policy": body.policy.model_dump(),
            "grant": result,
        }
        columns = {
            k + "_json" if isinstance(v, dict) else k: encode(v) if isinstance(v, dict) else v
            for k, v in row.items()
        }
        columns.update(state="draft", consent_hash=consent(row))
        plan = one(
            db,
            "INSERT INTO gpu_plans("
            + ",".join(columns)
            + ") VALUES("
            + ",".join("?" for k in columns)
            + ") RETURNING *",
            *columns.values(),
        )
        record(db, plan, actor="user", device=a["device_id"], op=body.op_id, detail=detail)
        return receipt(db, plan, creating=True)

    return api.write(body, commit, status=201, prepare=prepare)


@router.post("/gpu-plans/{key}/accept")
def accept(key: str, body: Decision, api: Api):
    def checked(db: DB, a: Record):
        plan = get(db, key)
        expect(plan, body.version)
        require(
            plan["state"] == "draft" and plan["consent_hash"] == body.consent_hash,
            "gpu_consent",
            409,
        )
        if plan["grant"].get("allocator_test"):
            require(not api.boundary.private, "gpu_quota", 403)
            gpu_quota.check(
                api.store, a, plan["project_id"], plan["revision_id"], plan["profile_id"], plan=plan
            )
        return plan, validate(db, plan, draft=True)

    def prepare(db: DB, a: Record):
        plan, ctx = checked(db, a)

        def inspect():
            profiles.verify(api.store, ctx.project, ctx.rev)
            env = research.runtime(jobs.runtime(), ctx.project["spec"]["research_environment"])
            require(
                fingerprint(env) == plan["grant"]["environment_hash"], "environment_changed", 409
            )

        return inspect

    def commit(db: DB, a: Record):
        plan, _ = checked(db, a)
        return receipt(
            db,
            change(
                db,
                plan,
                "pending",
                actor="user",
                device=a["device_id"],
                op=body.op_id,
                detail={"consent_hash": body.consent_hash},
            ),
        )

    return api.write(body, commit, prepare=prepare, status=202)


@router.post("/gpu-plans/{key}/stop")
def halt(key: str, body: Decision, api: Api):
    def commit(db: DB, a: Record):
        plan = get(db, key)
        expect(plan, body.version)
        require(
            plan["state"] in STATES and plan["consent_hash"] == body.consent_hash,
            "gpu_consent",
            409,
        )
        return receipt(db, stop(db, plan, "gpu_user_stop", device=a["device_id"], op=body.op_id))

    return api.write(body, commit)


def display(db: DB, plan: Record, *, full: bool = False) -> Record:
    data = receipt(db, plan)
    data["attempts"] = attempts(db, plan["gpu_plan_id"])
    data["cost"] = accounting(db, plan, data["attempts"])
    for row in data["attempts"]:
        for internal in ("boot", "started_ns", "ended_ns"):
            del row[internal]
    if full:
        data["history"] = all_rows(
            db,
            "SELECT version,time,state,reason,actor_kind,detail_json "
            "FROM gpu_plan_history WHERE gpu_plan_id=? ORDER BY version",
            plan["gpu_plan_id"],
        )
        for item in data["history"]:
            if item["version"] == 1:
                item["detail"] = (
                    {"advice": data["grant"]["advice"]} if "advice" in data["grant"] else {}
                )
            else:
                item["detail"].pop("advice", None)
    return data


@router.get("/gpu-plans/{key}/advice")
def advice_preview(key: str, api: Api):
    return gpu_consult.metrics_preview(key, api)


@router.get("/gpu-plans/{key}")
def single(key: str, api: Api):
    def view(db: DB, a: Record):
        plan = get(db, key)
        project(db, plan["project_id"], history=True, inspect=False)
        return display(db, plan, full=True)

    return api.read(view)


def listing(db: DB, pid: str, cursor: str | None = None, limit: int = 10) -> Record:
    offset = ""
    args: list[object] = [pid]
    if cursor:
        anchor = one(
            db, "SELECT created_at FROM gpu_plans WHERE project_id=? AND gpu_plan_id=?", pid, cursor
        )
        offset = " AND (created_at,gpu_plan_id)<(?,?)"
        args.extend([anchor["created_at"], cursor])
    rows = all_rows(
        db,
        "SELECT * FROM gpu_plans WHERE project_id=?"
        + offset
        + " ORDER BY created_at DESC,gpu_plan_id DESC LIMIT ?",
        *args,
        limit + 1,
    )
    return {
        "plans": [display(db, row) for row in rows[:limit]],
        "next_cursor": rows[limit - 1]["gpu_plan_id"] if len(rows) > limit else None,
    }


@router.get("/projects/{key}/gpu-plans")
def list_plans(
    key: str, api: Api, cursor: Id | None = None, limit: Annotated[int, Query(ge=1, le=50)] = 10
):
    def view(db: DB, a: Record):
        project(db, key, history=True, inspect=False)
        return listing(db, key, cursor, limit)

    return api.read(view)


def checked_receipt(db: DB, plan: Record, h: Record):
    op = one(
        db,
        "SELECT * FROM operations WHERE op_id=? AND state='recorded' AND project_id=? AND device_id=?",
        h["op_id"],
        plan["project_id"],
        h["device_id"],
        code="archive_gpu_history",
        status=409,
    )
    original = op["result"]
    require(
        original.get("kind") == "gpu_plan"
        and all(original.get(k) == h[k] for k in ("gpu_plan_id", "state", "reason", "version"))
        and all(
            encode(original.get(k)) == encode(plan[k])
            for k in ("consent_hash", "grant", "requested", "policy")
        )
        and (h["version"] == 1 or original["accepted_at"] == plan["accepted_at"]),
        "archive_gpu_history",
        409,
    )


def check_records(db: DB):
    archived = control(db)["host"] == "archive"
    require(not archived or not setting(db)["enabled"], "archive_gpu_control", 409)
    for plan in db.execute("SELECT * FROM gpu_plans"):
        check_record(db, plan, archived=archived)


def check_record(db: DB, plan: Record, *, archived: bool = False):
    from .gpu_queue import check_attempts

    history = all_rows(
        db,
        "SELECT * FROM gpu_plan_history WHERE gpu_plan_id=? ORDER BY version",
        plan["gpu_plan_id"],
    )
    profile = one(db, "SELECT * FROM gpu_profiles WHERE profile_id=?", plan["profile_id"])
    require(
        consent(plan) == plan["consent_hash"]
        and len(history) == plan["version"]
        and history[0]["state"] == "draft"
        and history[-1]["state"] == plan["state"]
        and profile["profile_hash"] == plan["grant"]["profile_hash"]
        and profile["revision_id"] == plan["revision_id"]
        and profile["scope_hash"] == plan["scope_hash"]
        and (not archived or plan["state"] not in STATES),
        "archive_gpu_consent",
        409,
    )
    if "advice" in plan["grant"]:
        gpu_consult.check_reference(db, plan, plan["grant"])
    require(
        history[0]["detail"]
        == ({"advice": plan["grant"]["advice"]} if "advice" in plan["grant"] else {}),
        "archive_gpu_history",
        409,
    )
    check_attempts(db, plan, profile, history)
    accepted = len(history) > 1 and history[1]["state"] == "pending"
    require(
        accepted == (plan["accepted_at"] is not None)
        and history[-1]["reason"] == plan["reason"]
        and history[0]["device_id"] == plan["created_by"],
        "archive_gpu_history",
        409,
    )
    for i, h in enumerate(history):
        user = not i or i == 1 and accepted or h["reason"] == "gpu_user_stop"
        require(
            user == (h["actor_kind"] == "user")
            and user == bool(h["device_id"])
            and user == bool(h["op_id"]),
            "archive_gpu_history",
            409,
        )
        if user:
            checked_receipt(db, plan, h)
        require(
            h["version"] == i + 1
            and (not i or h["state"] in STATES.get(history[i - 1]["state"], set())),
            "archive_gpu_history",
            409,
        )
    if plan["accepted_at"] is not None:
        require(
            len(history) >= 2
            and history[1]["state"] == "pending"
            and history[1]["device_id"] == plan["accepted_by"]
            and history[1]["detail"].get("consent_hash") == plan["consent_hash"],
            "archive_gpu_history",
            409,
        )


def effective_rate(rows: list[Record], plan: Record, end: int) -> Record | None:
    """Count the delivered model's tokens once over the full accepted plan."""
    start, mono = plan["accepted_at"], plan["accepted_mono_ns"]
    if (
        not rows
        or type(start) is not int
        or type(mono) is not int
        or end <= start
        or rows[-1]["verdict"] != "completed"
        or not plan["accepted_boot"]
    ):
        return None
    cursor = start
    for row in rows:
        m = row["measurement"]
        if (
            m["source"] != "measured"
            or m["duration_ms"] is None
            or row["boot"] != plan["accepted_boot"]
        ):
            return None
        verdict = row["verdict"]
        if verdict == "failed":
            failure = m.get("failure") or {}
            if (
                m["report_status"] != "failed"
                or failure.get("class") != "cuda_oom_confirmed"
                or not failure.get("reducible")
            ):
                return None
        elif (
            verdict not in ("passed", "completed", "checkpoint_exit")
            or m["report_status"]
            != ("checkpoint_exit" if verdict == "checkpoint_exit" else "verified")
            or type(m["tokens"]) is not int
            or m["tokens"] <= 0
        ):
            return None
        for key in (
            "issued_at",
            "consumed_at",
            "started_at",
            "ended_at",
            "cleaned_at",
            "processed_at",
        ):
            if row[key] is None or not cursor <= row[key] <= end:
                return None
            cursor = row[key]
        # Check waits as well as training across the same boot. Absolute
        # timestamps are recorded to one millisecond.
        for wall_key, ns_key in (
            ("issued_at", "issued_mono_ns"),
            ("started_at", "started_ns"),
            ("ended_at", "ended_ns"),
        ):
            stamp = row[ns_key]
            if (
                type(stamp) is not int
                or stamp < mono
                or abs((row[wall_key] - start) * 1_000_000 - (stamp - mono)) > 1_000_000
            ):
                return None
        if (row["ended_ns"] - row["started_ns"]) / 1e6 != m["duration_ms"]:
            return None
    final = rows[-1]
    m = final["measurement"]
    if final["purpose"] == "resume":
        m = m.get("combined") or {}
    tokens = m.get("tokens")
    if type(tokens) is not int or tokens <= 0:
        return None
    return {"tokens": tokens, "tokens_per_second": tokens * 1000 / (end - start)}


def accounting(db: DB, plan: Record, rows: list[Record]) -> Record:
    """Show failed work, preparation, pauses and cleanup in addition to train duration."""
    from . import gpu_profile
    from .gpu_selection import remaining_ms

    duration = {"probe": 0.0, "failed_main": 0.0, "successful_main": 0.0, "checkpoint": 0.0}
    unknown = 0
    phases = {"prepare_ms": 0, "cleanup_ms": 0}
    missing = {"prepare_ms": 0, "cleanup_ms": 0}
    for i, row in enumerate(rows):
        measure = gpu_profile.stored(db, row["run_id"])
        d = measure["details"] if measure and isinstance(measure["details"], dict) else {}
        report = d["report"] if isinstance(d.get("report"), dict) else {}
        upper = row["selection"]["prediction"]["upper_b"]
        qualified = measure and gpu_meter.qualified(measure, plan["grant"])
        actual = (
            max(measure["run_peak_b"] or 0, report["reserved_b"])
            if qualified and measure and report.get("reserved_b")
            else None
        )
        timing = (
            report
            if qualified
            and (
                (row["verdict"] in ("passed", "completed") and report.get("status") == "verified")
                or (
                    row["verdict"] == "checkpoint_exit"
                    and report.get("status") == "checkpoint_exit"
                )
            )
            else {}
        )
        row["measurement"] = {
            "duration_ms": d.get("duration_ms"),
            "source": measure["source"] if measure else None,
            "quality": measure["quality"] if measure else None,
            **({"cuda_quality": d["cuda_window"]["quality"]} if d.get("cuda_window") else {}),
            "peak_b": actual,
            "error_b": actual - upper if actual is not None and upper is not None else None,
            "unit": report.get("unit"),
            "throughput": timing.get("throughput"),
            "timed_ms": timing.get("timed_ms"),
            "timed_units": timing.get("timed_units"),
            "tokens": timing.get("timed_units" if row["purpose"] == "resume" else "tokens"),
            "probe_status": d.get("probe_status"),
            "report_status": report.get("status"),
            "failure": d.get("failure"),
            "checkpoint": report.get("checkpoint"),
            "control": report.get("control"),
            **({"cuda_control": report["cuda_control"]} if "cuda_control" in report else {}),
            "segments": report.get("segments"),
            "segment_work": report.get("segment_work"),
            "first_update": report.get("first_update"),
            "updates": report.get("updates"),
            "combined": gpu_resume.combined(db, rows[i - 1] if i else None, row, measure),
            "pressure": d.get("pressure"),
        }
        if row["started_at"] and d.get("duration_ms") is not None:
            category = (
                "probe"
                if row["purpose"] == "probe"
                else "checkpoint"
                if row["verdict"] == "checkpoint_exit"
                else "successful_main"
                if row["verdict"] == "completed"
                else "failed_main"
            )
            duration[category] += d["duration_ms"]
        elif row["consumed_at"]:
            unknown += 1
        for phase, start, end in (
            ("prepare_ms", "issued_at", "started_at"),
            ("cleanup_ms", "ended_at", "cleaned_at"),
        ):
            if row[start] is not None and row[end] is not None and row[start] <= row[end]:
                phases[phase] += row[end] - row[start]
            else:
                missing[phase] += 1
    policy = plan["policy"]
    issued = sum(r["purpose"] == "probe" for r in rows)
    anchor = plan["accepted_at"]
    latest = one(
        db,
        "SELECT time FROM gpu_plan_history WHERE gpu_plan_id=? AND version=?",
        plan["gpu_plan_id"],
        plan["version"],
    )["time"]
    closed = plan["state"] not in STATES and all(r["processed_at"] for r in rows)
    end = (
        max([latest] + [r["processed_at"] for r in rows if r["processed_at"]]) if closed else now()
    )
    return {
        "observed_ms": duration,
        "unmeasured_runs": unknown,
        **phases,
        "missing_phases": missing,
        "elapsed_ms": end - anchor if anchor and end >= anchor else None,
        "includes_simulation": any(row["measurement"]["source"] == "simulated" for row in rows),
        "effective": effective_rate(rows, plan, end)
        if closed and plan["state"] == "completed"
        else None,
        "closed": closed,
        "probes_issued": issued,
        "probes_left": policy["max_probes"] - issued,
        "extra_left": policy["max_extra_runs"]
        - sum(r["purpose"] in ("retry", "resume") for r in rows),
        "probe_time_left_ms": remaining_ms(policy, rows)
        if not closed and all(r["purpose"] == "probe" for r in rows)
        else None,
    }
