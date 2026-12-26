"""Project fixed experiment forms into the exact conditions shown before WebAuthn."""

from .. import experiments, jobs
from ..common import Record, boot_id, fingerprint, require
from ..db import DB, control, expect, one
from .scope import target


def available(db: DB, p: Record) -> bool:
    state = control(db)
    return bool(
        p["state"] == "active"
        and p["spec"]["entry"]
        and p["spec"].get("training") != "cuda"
        and not state["paused"]
        and state["boot"] == boot_id()
    )


def effective(plan: Record) -> Record:
    # Host inventory is collected during preparation. Pin its registered part.
    env = plan["environment"]
    return {
        **{k: v for k, v in plan.items() if k != "environment"},
        "registered_environment": fingerprint(
            {k: env[k] for k in ("training", "research") if k in env}
        ),
    }


def fixed(db: DB, p: Record, condition: jobs.Condition) -> Record:
    spec = p["spec"]
    require(spec.get("training") != "cuda" and condition.research is None, "pc_form_only", 403)
    # Unconstrained text substitutions and optional CLI overrides remain local.
    defaults = (spec.get("research") or {}).get("defaults", {})
    require(all(condition.parameters.get(k) == v for k, v in defaults.items()), "pc_form_only", 403)
    revision = one(
        db,
        "SELECT * FROM revisions WHERE project_id=? AND revision_id=?",
        p["project_id"],
        condition.revision_id,
    )
    env = {k: spec[k + "_environment"] for k in ("training", "research") if spec.get(k)}
    plan = jobs.plan_for(p, revision, condition, env)
    # A GPU-enabled PC uses this same read-only check in submit and retry. Never
    # provide an adapter grant on an ordinary mobile request. A V1-only build
    # cannot interpret an existing GPU profile carried over from another PC.
    check = getattr(jobs, "check_training_purpose", None)
    if check is not None:
        check(db, p, revision, plan)
    else:
        require(
            not db.execute(
                "SELECT 1 FROM gpu_profiles WHERE project_id=? AND revision_id=? "
                "AND retired_at IS NULL LIMIT 1",
                (p["project_id"], condition.revision_id),
            ).fetchone(),
            "pc_form_only",
            403,
        )
    return plan


def describe(plan: Record) -> Record:
    research = plan.get("research")
    limits = {
        k: (research or {}).get(k)
        for k in ("timeout_s", "memory_limit_mib", "vram_limit_mib", "sharing")
    }
    if not research and (plan.get("training") or plan["device"] == "gpu"):
        limits["timeout_s"] = 60
    return {
        **{
            k: plan[k]
            for k in (
                "name",
                "seed",
                "parameters",
                "form_version",
                "device",
                "revision_id",
                "content_hash",
                "argv",
                "cwd",
                "min_vram_mib",
                "gpu_uuid",
                "evaluation",
                "required_outputs",
                "hypothesis",
            )
        },
        "limits": limits,
        "plan_fingerprint": fingerprint(effective(plan)),
    }


def check_form(db: DB, p: Record, run: Record):
    for key in ("baseline_id", "dependency_id", "retry_of"):
        if run[key]:
            target(db, "run", run[key], p["project_id"])
    plan = run["plan"]
    condition = jobs.Condition.model_validate(
        {
            k: plan[k]
            for k in (
                "name",
                "seed",
                "parameters",
                "form_version",
                "device",
                "revision_id",
                "hypothesis",
            )
        }
    )
    rebuilt = fixed(db, p, condition)
    require(
        fingerprint(plan) == run["plan_hash"]
        and fingerprint(effective(rebuilt)) == fingerprint(effective(plan))
        and plan["revision_id"] == run["revision_id"]
        and plan["device"] == run["device"],
        "pc_form_only",
        403,
    )


def retry_plan(db: DB, p: Record, run: Record) -> Record:
    require(run["state"] in jobs.TERMINAL and run["state"] != "cancelled", "not_final", 409)
    check_form(db, p, run)
    return {
        **describe(run["plan"]),
        "baseline": run["baseline_id"] or run["run_id"],
        "depends_on": run["dependency_id"],
        "retry_of": run["run_id"],
    }


def preview(db: DB, p: Record, key: str, body: jobs.Batch | experiments.Retry) -> list[Record]:
    require(available(db, p), "queue_unavailable", 409)
    if isinstance(body, experiments.Retry):
        run = jobs.run_row(db, key)
        expect(p, body.project_version)
        expect(run, body.version)
        require(run["plan_hash"] == body.plan_hash, "plan_changed", 409)
        return [retry_plan(db, p, run)]
    expect(p, body.version)
    require(body.scope_hash == p["scope_hash"], "scope_changed", 409)
    require(p["spec"].get("research") or len(body.conditions) <= 100, "condition_count")
    entries = []
    for position, condition in enumerate(body.conditions, 1):
        baseline = condition.baseline
        if isinstance(baseline, int):
            require(1 <= baseline <= len(body.conditions), "invalid_baseline")
        elif baseline:
            target(db, "run", baseline, p["project_id"])
        parent = condition.depends_on
        require(parent is None or 1 <= parent < position, "invalid_dependency")
        require(not condition.hypothesis or (baseline and baseline != position), "missing_baseline")
        entries.append(
            {
                **describe(fixed(db, p, condition)),
                "baseline": baseline,
                "depends_on": parent,
                "retry_of": None,
            }
        )
    return entries


def verify_saved(db: DB, plans: list[Record], receipt: Record):
    ids = receipt["run_ids"]
    require(len(ids) == len(plans), "plan_changed", 409)

    def resolve(value):
        return ids[value - 1] if isinstance(value, int) else value

    for pos, (plan, key) in enumerate(zip(plans, ids, strict=True), 1):
        row = jobs.run_row(db, key)
        require(
            row["position"] == pos
            and row["project_id"] == receipt["project_id"]
            and row["batch_id"] == receipt["batch_id"]
            and row["baseline_id"] == resolve(plan["baseline"])
            and row["dependency_id"] == resolve(plan["depends_on"])
            and row["retry_of"] == plan["retry_of"]
            and fingerprint(row["plan"]) == row["plan_hash"]
            and fingerprint(effective(row["plan"])) == plan["plan_fingerprint"],
            "plan_changed",
            409,
        )
