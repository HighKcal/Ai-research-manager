"""Immutable PC metadata, non-mutating previews and row-specific manual choices."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter
from pydantic import Field

from . import devices, gpu_profile, jobs, research
from . import gpu_planner as planner
from .access import Api, Id, Write
from .catalog import Input, capture, project
from .common import Problem, Record, encode, fingerprint, now, require, uid
from .db import DB, MIN_FREE, Store, all_rows, event, expect, one
from .files import hash_tree

router = APIRouter()


class Register(Write):
    scope_hash: str
    revision_id: Id
    spec: planner.Profile


class Preview(Input):
    project_version: int = Field(ge=1)
    scope_hash: str
    condition: jobs.Condition
    profile_id: Id | None = None
    policy: planner.Policy


def profile_hash(pid: str, rid: str, scope: str, spec: Record) -> str:
    return fingerprint([pid, rid, scope, spec])


def active(db: DB, p: Record, rid: str, key: str) -> Record:
    row = one(
        db,
        "SELECT * FROM gpu_profiles WHERE project_id=? AND profile_id=? AND revision_id=? AND retired_at IS NULL",
        p["project_id"],
        key,
        rid,
        code="profile_changed",
        status=409,
    )
    require(
        row["scope_hash"] == p["scope_hash"]
        and profile_hash(p["project_id"], rid, p["scope_hash"], row["spec"]) == row["profile_hash"],
        "profile_changed",
        409,
    )
    return row


def revision(db: DB, p: Record, rid: str) -> Record:
    return one(
        db, "SELECT * FROM revisions WHERE project_id=? AND revision_id=?", p["project_id"], rid
    )


def verify(store: Store, p: Record, rev: Record) -> bytes:
    """Hash registered code, snapshot, data and environment outside any write transaction."""
    spec = p["spec"]
    require(spec.get("research") and spec["gpu_uuid"], "research_form")
    _, manifest, files = capture(spec, p["proof"])
    require(
        manifest == rev["manifest"] and fingerprint(manifest) == rev["content_hash"],
        "input_drift",
        409,
    )
    require(
        hash_tree(store.root / "snapshots" / rev["revision_id"], large=True) == manifest["files"],
        "snapshot_changed",
        409,
    )
    require(research.environment(spec) == spec["research_environment"], "environment_changed", 409)
    return files["code/" + spec["entry"]]


def receipt(row: Record) -> Record:
    return {k: row[k] for k in ("profile_id", "project_id", "profile_hash", "version")} | {
        "kind": "gpu_profile",
        "state": "retired" if row["retired_at"] is not None else "active",
    }


@router.post("/projects/{key}/gpu-profiles")
def register(key: str, body: Register, api: Api):
    def checked(db: DB):
        p = project(db, key)
        expect(p, body.version)
        require(p["scope_hash"] == body.scope_hash, "scope_changed", 409)
        return p, revision(db, p, body.revision_id)

    def prepare(db: DB, actor: Record):
        p, rev = checked(db)
        planner.validate_bindings(p["spec"], body.spec)

        def inspect():
            verify(api.store, p, rev)

        return inspect

    def commit(db: DB, actor: Record):
        checked(db)
        spec = body.spec.model_dump(by_alias=True)
        digest = profile_hash(key, body.revision_id, body.scope_hash, spec)
        require(
            not db.execute(
                "SELECT 1 FROM gpu_profiles WHERE project_id=? AND revision_id=? AND profile_hash=?",
                (key, body.revision_id, digest),
            ).fetchone(),
            "duplicate_profile",
            409,
        )
        row = one(
            db,
            "INSERT INTO gpu_profiles(profile_id,project_id,revision_id,scope_hash,profile_hash,spec_json,created_by,created_at) VALUES(?,?,?,?,?,?,?,?) RETURNING *",
            uid(),
            key,
            body.revision_id,
            body.scope_hash,
            digest,
            encode(spec),
            actor["device_id"],
            now(),
        )
        event(db, "gpu_profile", row["profile_id"], row["version"], key)
        return receipt(row)

    return api.write(body, commit, admin=True, prepare=prepare, status=201)


@router.post("/gpu-profiles/{key}/retire")
def retire(key: str, body: Write, api: Api):
    def commit(db: DB, actor: Record):
        row = one(db, "SELECT * FROM gpu_profiles WHERE profile_id=?", key)
        project(db, row["project_id"])
        expect(row, body.version)
        require(row["retired_at"] is None, "profile_changed", 409)
        from .gpu_plans import stop_all

        stop_all(db, "profile_changed", profile=key)
        row = one(
            db,
            "UPDATE gpu_profiles SET retired_at=?, version=version+1 WHERE profile_id=? AND version=? RETURNING *",
            now(),
            key,
            body.version,
        )
        event(db, "gpu_profile", key, row["version"], row["project_id"])
        return receipt(row)

    return api.write(body, commit, admin=True)


def profiles(db: DB, pid: str, rid: str | None = None) -> list[Record]:
    rows = all_rows(
        db,
        "SELECT * FROM gpu_profiles WHERE project_id=? AND retired_at IS NULL AND (? IS NULL OR revision_id=?) ORDER BY created_at DESC,profile_id",
        pid,
        rid,
        rid,
    )
    return [receipt(r) | {"revision_id": r["revision_id"], "spec": r["spec"]} for r in rows]


@router.get("/projects/{key}/gpu-profiles")
def listing(key: str, api: Api, revision_id: str | None = None):
    def view(db: DB, a: Record):
        project(db, key)
        return {"profiles": profiles(db, key, revision_id)}

    return api.read(view)


def host_budget(root: Path, plan: Record) -> Record:
    """The current user manager's app.slice is only a prospective service parent."""
    available = remaining = disk = None
    cap = plan["research"]["memory_limit_mib"]
    try:
        values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(values["MemAvailable"].split()[0]) * 1024
    except OSError, KeyError, ValueError, IndexError:
        pass
    try:
        uid = os.getuid()
        base = Path("/sys/fs/cgroup")
        folder = base / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service" / "app.slice"
        bounds = []
        while folder != base:
            limit = (folder / "memory.max").read_text().strip()
            if limit != "max":
                bounds.append(max(0, int(limit) - int((folder / "memory.current").read_text())))
            folder = folder.parent
        remaining = min(bounds, default=None)
        ancestors = True
    except OSError, ValueError:
        ancestors = False
    try:
        disk = max(0, shutil.disk_usage(root).free - MIN_FREE)
    except OSError:
        pass
    limits = [
        v for v in (available, remaining, cap * planner.MIB if cap else None) if v is not None
    ]
    return {
        "available_b": available,
        "ancestor_b": remaining,
        "ancestors_checked": ancestors,
        "limit_b": cap * planner.MIB if cap else None,
        "ram_b": min(limits, default=None),
        "disk_b": disk,
        "offload": False,
    }


@dataclass
class Context:
    project: Record
    rev: Record
    profile: Record | None
    condition: jobs.Condition
    policy: planner.Policy


def context(
    db: DB, p: Record, c: jobs.Condition, profile_id: str | None, policy: planner.Policy
) -> Context:
    require(
        c.device == "gpu" and p["spec"].get("research") and p["spec"]["gpu_uuid"], "research_form"
    )
    require(len(encode(c.model_dump()).encode()) <= 65536, "gpu_preview_size")
    profile = active(db, p, c.revision_id, profile_id) if profile_id else None
    rev = revision(db, p, c.revision_id)
    # Check the requested training argv against every current reservation on
    # preview, draft, acceptance, issue and consumption. Use the declared form
    # only here. Runtime inspection and the worker's recheck remain separate.
    declared = {"research": p["spec"]["research_environment"]}
    adapter = (
        profile["spec"].get("adapter")
        if profile and profile["spec"]["level"] == "L2" and policy.mode in ("reproduce", "auto")
        else None
    )
    jobs.check_training_purpose(db, p, rev, jobs.plan_for(p, rev, c, declared), adapter=adapter)
    return Context(p, rev, profile, c, policy)


def history_key(plan: Record, profile_hash: str, driver: str | None) -> str:
    return fingerprint(
        [
            planner.ALGORITHM,
            profile_hash,
            driver,
            {k: v for k, v in plan.items() if k not in ("name", "hypothesis", "gpu")},
        ]
    )


def describe(
    ctx: Context,
    env: Record,
    gpu: Record,
    host: Record,
    hints: Record,
    history: dict[str, list[Record]] | None = None,
) -> Record:
    """Build the same immutable candidate set on preview, selection and draft."""
    p, c, policy = ctx.project, ctx.condition, ctx.policy
    plan = jobs.plan_for(p, ctx.rev, c, env)
    original = c.model_dump()
    budget = planner.budget(gpu, plan, policy.headroom_mib)
    candidates = []
    reasons = ["profile_required"]
    profile = None
    level = "L0"
    locks = set(plan["parameters"]) | {"seed", "device", "revision_id", "evaluation", "limits"}
    if ctx.profile:
        profile = planner.Profile.model_validate(ctx.profile["spec"])
        candidates, reasons = planner.variants(p["spec"], profile, policy, original, plan)
        level = "L0" if "edited_arguments" in reasons else profile.level
        if candidates and policy.mode != "reproduce":
            locks -= {profile.bindings.micro, profile.bindings.accum}
        locks.update(profile.fixed + policy.independent)
        for candidate in candidates:
            recipe = jobs.plan_for(
                p, ctx.rev, jobs.Condition.model_validate(candidate["condition"]), env
            )
            key = history_key(recipe, ctx.profile["profile_hash"], gpu.get("driver"))
            memory = planner.memory_floor(profile.model, profile.shape, candidate["pair"][0])
            prediction = planner.predict(memory["floor_b"], (history or {}).get(key, []))
            bound = max(
                prediction["upper_b"] or 0, prediction["observed_lower_b"] or 0, memory["floor_b"]
            )
            capacity = budget["capacity_b"]
            reason = None
            if any(value is not None and bound > value for value in (budget["limit_b"], capacity)):
                reason = "capacity"
            elif profile.ram_b and host.get("ram_b") is not None and profile.ram_b > host["ram_b"]:
                reason = "ram_capacity"
            elif (
                profile.output_b
                and host.get("disk_b") is not None
                and profile.output_b > host["disk_b"]
            ):
                reason = "disk_capacity"
            candidate.update(
                history_key=key,
                memory=memory,
                prediction=prediction,
                eligible=not reason,
                reason=reason
                or (
                    "history"
                    if prediction["ids"]
                    else "observed_lower"
                    if prediction["observation_ids"]
                    else "estimate_only"
                ),
            )
        if history and budget["source"] == "measured":
            planner.probe_estimates(profile, candidates)
    stable = {
        "algorithm": planner.ALGORITHM,
        "project_id": p["project_id"],
        "project_version": p["version"],
        "scope_hash": p["scope_hash"],
        "requested": original,
        "policy": policy.model_dump(),
        "profile_hash": ctx.profile["profile_hash"] if ctx.profile else None,
        "locked": sorted(locks),
        "pairs": [cand["pair"] for cand in candidates],
        "environment_hash": fingerprint(env),
        "content_hash": ctx.rev["content_hash"],
    }
    best = (
        planner.best_candidate(
            candidates, int(plan["parameters"][profile.bindings.micro]), policy.goal
        )
        if candidates and profile
        else None
    )
    warnings = reasons + budget["warnings"]
    if profile and profile.level == "L1":
        warnings.append("internal_unverified")
    if policy.advice == "agent":
        warnings.append("local_only")
    return {
        **stable,
        "preview_hash": fingerprint(stable),
        "level": level,
        "candidates": candidates,
        "recommended_id": best["candidate_id"] if best else None,
        "budget": budget,
        "host": host,
        "availability": budget["availability"],
        "warnings": warnings,
        "observed_at": now(),
        "static": hints,
        "argv": plan["argv"],
        "limits": {
            k: v for k, v in plan["research"].items() if k not in ("arguments", "desktop_apps")
        },
        "provenance": {
            "model": "declared" if profile else "unknown",
            "shape": "declared" if profile else "unknown",
            "locations": hints["source"],
            "floor": "inferred" if profile else "unknown",
            "measurements": budget["source"],
        },
    }


def historical(row: Record) -> Record:
    report = row["details"].get("report") or {}
    return {
        "run_id": row["run_id"],
        "purpose": row["purpose"],
        "peak_b": row["run_peak_b"],
        "source": row["source"],
        "reserved_b": report.get("reserved_b"),
        "allocated_b": report.get("allocated_b"),
        "throughput": report.get("throughput"),
        "upper_b": row["selection"]["prediction"]["upper_b"],
        "failure_class": (row["details"].get("failure") or {}).get("class")
        if row["state"] == "failed"
        else None,
        "valid": (
            row["state"] == "succeeded"
            and row["verdict"] == "completed"
            and row["quality"] == "complete"
            and row["collection"] == "valid"
            and report.get("status") == "verified"
            and (row.get("metrics") or {}).get("source") == "measured"
            and not report.get("segments")
        ),
    }


def observations(db: DB, ctx: Context, gpu: Record, keys: set[str]) -> dict[str, list[Record]]:
    """A manual run can prove only a lower bound. Recompute the key from the executed plan."""
    if (
        not keys
        or not ctx.profile
        or ctx.profile["spec"].get("allocator_test")
        or ctx.policy.cuda_control
        or not gpu.get("driver")
        or gpu.get("source", "measured") != "measured"
    ):
        return {}
    result: dict[str, list[Record]] = {}
    for row in db.execute(
        "SELECT r.run_id,r.started_at,r.plan_json,r.plan_hash,r.actual_json,r.state,r.collection,r.metrics_json,o.details_json,"
        "o.run_peak_b,o.quality,o.source,a.selection_json,a.prediction_hash,a.purpose,a.verdict "
        "FROM gpu_attempts a JOIN gpu_plans p USING(gpu_plan_id,project_id) JOIN runs r USING(run_id,project_id) "
        "LEFT JOIN gpu_observations o USING(run_id,project_id) WHERE p.project_id=? AND p.profile_id=? "
        "AND a.processed_at IS NOT NULL AND a.purpose='train' AND r.started_at IS NOT NULL "
        "AND r.actual_revision_id=r.revision_id ORDER BY r.started_at DESC,a.rowid DESC",
        (ctx.project["project_id"], ctx.profile["profile_id"]),
    ):
        # A started child can lose its entire trace or exit record. Its
        # independent launch receipt still excludes automatic history reuse.
        actual = gpu_profile.recorded_device(row)
        if (
            actual.get("source", "measured") != "measured"
            or actual.get("driver") != gpu["driver"]
            or actual.get("uuid") != ctx.project["spec"]["gpu_uuid"]
            or row["source"] == "simulated"
        ):
            continue
        if row["plan"].get("gpu", {}).get("online", {}).get("cuda_control"):
            continue
        key = history_key(row["plan"], ctx.profile["profile_hash"], gpu["driver"])
        if key not in keys or len(result.get(key, [])) >= planner.HISTORY:
            continue
        if (
            row["source"] != "measured"
            or row["quality"] != "complete"
            or (gpu_profile.stored(db, row["run_id"]) or {}).get("quality") != "complete"
        ):
            row = row | {
                "source": "measured",
                "details": actual,
                "run_peak_b": None,
                "quality": "missing",
            }
        if (
            row["details"].get("driver") != gpu["driver"]
            or row["details"].get("uuid") != ctx.project["spec"]["gpu_uuid"]
            or row["selection"].get("history_key") != key
            or row["prediction_hash"] != fingerprint(row["selection"])
            or row["plan"].get("gpu", {}).get("prediction_hash") != row["prediction_hash"]
            or fingerprint(row["plan"]) != row["plan_hash"]
        ):
            continue
        result.setdefault(key, []).append(historical(row) | {"started_at": row["started_at"]})
    lower: dict[str, list[Record]] = {}
    for row in db.execute(
        "SELECT r.run_id,r.plan_json,r.plan_hash,o.details_json,o.run_peak_b,o.source,"
        "COALESCE(r.started_at,o.collected_at) AS observed_at "
        "FROM gpu_choices c JOIN runs r USING(run_id) JOIN gpu_observations o USING(run_id) "
        "WHERE c.project_id=? AND c.profile_id=? AND c.selected_hash=r.plan_hash "
        "AND o.source='measured' AND o.quality='complete' AND r.actual_revision_id=r.revision_id "
        "AND r.state='succeeded' AND r.collection='valid' ORDER BY observed_at DESC,c.rowid DESC",
        (ctx.project["project_id"], ctx.profile["profile_id"]),
    ):
        device = row["details"]
        if (
            device.get("driver") != gpu["driver"]
            or device.get("uuid") != ctx.project["spec"]["gpu_uuid"]
            or fingerprint(row["plan"]) != row["plan_hash"]
        ):
            continue
        key = history_key(row["plan"], ctx.profile["profile_hash"], gpu["driver"])
        if key not in keys:
            continue
        bucket = lower.setdefault(key, [])
        if len(bucket) < planner.HISTORY:
            bucket.append(
                {
                    "run_id": row["run_id"],
                    "purpose": "manual",
                    "started_at": row["observed_at"],
                    "peak_b": row["run_peak_b"],
                    "source": row["source"],
                    "valid": False,
                }
            )
    # Keep all recent delegated starts for calibration. Manual readings
    # compete for the recent observation window, not the calibration budget.
    for key, extra in lower.items():
        result[key] = sorted(
            extra + result.get(key, []), key=lambda r: r["started_at"], reverse=True
        )
    return result


def inspect_context(
    store: Store, ctx: Context, env: Record | None = None, *, cache: dict[str, Record] | None = None
) -> Record:
    # Scope reuse strictly to a single preview or batch request. A worker always remeasures.
    if cache is None:
        cache = {}
    p = ctx.project
    rid = ctx.rev["revision_id"]
    if rid not in cache:
        cache[rid] = planner.static_hints(verify(store, p, ctx.rev))
    env = env or research.runtime(jobs.runtime(), p["spec"]["research_environment"])
    plan = jobs.plan_for(p, ctx.rev, ctx.condition, env)
    probe_key = "gpu:" + str(plan["min_vram_mib"])
    if probe_key not in cache:
        cache[probe_key] = devices.probe(plan)
    gpu = cache[probe_key]
    host = host_budget(store.root, plan)
    data = describe(ctx, env, gpu, host, cache[rid])
    keys = {c["history_key"] for c in data["candidates"]}
    if not keys:
        return data
    with store.tx() as db:
        history = observations(db, ctx, gpu, keys)
    return describe(ctx, env, gpu, host, cache[rid], history) if history else data


@router.post("/projects/{key}/gpu-preview")
def preview(key: str, body: Preview, api: Api):
    def load(db: DB, a: Record):
        p = project(db, key)
        expect(p, body.project_version)
        require(p["scope_hash"] == body.scope_hash, "scope_changed", 409)
        return {"context": context(db, p, body.condition, body.profile_id, body.policy)}

    initial = api.read(load)
    result = inspect_context(api.store, initial["context"])

    def checked(db: DB, a: Record):
        from . import gpu_consult

        current = load(db, a)["context"]
        view = result | gpu_consult.preview(db, a, current, result)
        if current.policy.mode in ("auto", "reproduce"):
            from . import gpu_plans

            try:
                require(gpu_plans.setting(db)["enabled"], "gpu_disabled", 403)
                gpu_plans.baseline(db, key, current.condition)
                gpu_plans.grant(current, result)
            except Problem as exc:
                if exc.status >= 500:
                    raise
                return view | {"draft_blocked": exc.code}
            return view | {"draft_blocked": None}
        return view

    return api.read(checked)


def choices_for(db: DB, p: Record, body: jobs.Batch) -> dict[int, Context]:
    result = {}
    for item in body.gpu_choices or []:
        require(
            item.position <= len(body.conditions) and item.position not in result, "gpu_position"
        )
        require(item.policy.mode == "recommend", "gpu_mode")
        result[item.position] = context(
            db, p, item.original_condition, item.profile_id, item.policy
        )
    return result


def save_choices(
    db: DB, p: Record, body: jobs.Batch, entries: list[Record], choices: dict[int, Record]
):
    for choice in body.gpu_choices or []:
        pos = choice.position
        data = choices.get(pos)
        require(data and data["preview_hash"] == choice.preview_hash, "stale_preview", 409)
        assert data is not None
        row = active(db, p, choice.original_condition.revision_id, choice.profile_id)
        require(
            row["profile_hash"] == data["profile_hash"] and data["project_version"] == p["version"],
            "profile_changed",
            409,
        )
        item = next(
            (x for x in data["candidates"] if x["candidate_id"] == choice.selected_candidate_id),
            None,
        )
        require(
            item
            and item["eligible"]
            and fingerprint(item["condition"])
            == fingerprint(body.conditions[pos - 1].model_dump()),
            "candidate_changed",
            409,
        )
        entry = entries[pos - 1]
        basis = {
            k: v for k, v in data.items() if k not in ("candidates", "argv", "requested", "static")
        }
        if choice.advice_hash:
            from . import gpu_consult

            basis["advice_op_id"] = body.op_id
            basis["advice"] = gpu_consult.reference(db, data, choice.profile_id, choice.advice_hash)
        basis["selected"] = item
        basis["evidence_hash"] = fingerprint([entry["run_id"], entry["plan"], basis])
        db.execute(
            "INSERT INTO gpu_choices(run_id,project_id,profile_id,requested_json,selected_hash,preview_hash,basis_json,created_at) VALUES(?,?,?,?,?,?,?,?)",
            (
                entry["run_id"],
                p["project_id"],
                choice.profile_id,
                encode(choice.original_condition.model_dump()),
                fingerprint(entry["plan"]),
                choice.preview_hash,
                encode(basis),
                now(),
            ),
        )


def choice_for(db: DB, key: str) -> Record | None:
    row = db.execute("SELECT * FROM gpu_choices WHERE run_id=?", (key,)).fetchone()
    if row and "advice" in row["basis"]:
        from . import gpu_consult

        try:
            run = one(db, "SELECT revision_id,batch_id FROM runs WHERE run_id=?", key)
            gpu_consult.check_reference(db, row | run, row["basis"])
        except Problem, KeyError, TypeError, ValueError, AttributeError:
            row["basis"].pop("advice")
            row["basis"]["advice_unavailable"] = True
    if row:
        row["basis"].pop("advice_op_id", None)
    return row


def check_records(db: DB):
    for row in db.execute("SELECT * FROM gpu_profiles"):
        require(
            profile_hash(row["project_id"], row["revision_id"], row["scope_hash"], row["spec"])
            == row["profile_hash"],
            "archive_profile",
            409,
        )
    for row in db.execute(
        "SELECT c.*,r.plan_json,r.plan_hash,r.revision_id,r.batch_id,p.profile_hash,p.revision_id AS registered FROM gpu_choices c JOIN runs r USING(run_id) JOIN gpu_profiles p USING(profile_id)"
    ):
        basis = row["basis"]
        integrity = basis.pop("evidence_hash", None)
        require(
            integrity == fingerprint([row["run_id"], row["plan"], basis]), "archive_choice", 409
        )
        require(("advice" in basis) == ("advice_op_id" in basis), "archive_choice", 409)
        if "advice" in basis:
            from . import gpu_consult

            gpu_consult.check_reference(db, row, basis)
        p = project(db, row["project_id"], inspect=False, history=True)
        registered = one(
            db, "SELECT spec_json FROM gpu_profiles WHERE profile_id=?", row["profile_id"]
        )
        profile = planner.Profile.model_validate(registered["spec"])
        original = jobs.Condition.model_validate(row["requested"])
        rev = revision(db, p, row["revision_id"])
        original_plan = jobs.plan_for(p, rev, original, row["plan"]["environment"])
        variants, _ = planner.variants(
            p["spec"],
            profile,
            planner.Policy.model_validate(basis["policy"]),
            row["requested"],
            original_plan,
        )
        candidate = basis["selected"]
        selected_plan = jobs.plan_for(
            p,
            rev,
            jobs.Condition.model_validate(candidate["condition"]),
            row["plan"]["environment"],
        )
        require(
            any(all(v[k] == candidate.get(k) for k in v) for v in variants)
            and fingerprint(selected_plan) == row["plan_hash"],
            "archive_choice",
            409,
        )
        require(
            row["selected_hash"] == row["plan_hash"] == fingerprint(row["plan"])
            and row["revision_id"] == row["registered"]
            and basis["profile_hash"] == row["profile_hash"]
            and basis["preview_hash"] == row["preview_hash"]
            and basis["selected"]["condition"]["parameters"] == row["plan"]["parameters"]
            and fingerprint(
                {
                    k: basis[k]
                    for k in (
                        "algorithm",
                        "project_id",
                        "project_version",
                        "scope_hash",
                        "policy",
                        "profile_hash",
                        "locked",
                        "pairs",
                        "environment_hash",
                        "content_hash",
                    )
                }
                | {"requested": row["requested"]}
            )
            == row["preview_hash"],
            "archive_choice",
            409,
        )
