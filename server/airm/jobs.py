"""Run-plan validation, immutable identifiers and transactional queue transitions."""

import platform
import time
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field, field_serializer

from . import gpu_reports, gpu_transformer, training
from . import research as programs
from .access import Id, Write
from .catalog import Input, capture, project
from .common import Problem, Record, boot_id, digest, encode, fingerprint, now, require, uid
from .db import DB, Store, all_rows, control, event, expect, one
from .files import hash_tree
from .gpu_advice import Hash
from .gpu_planner import Policy, check_probe_flag, regular_purpose
from .isolate import PYTHON
from .results import summary

TERMINAL = {"succeeded", "failed", "cancelled", "skipped", "interrupted"}
OCCUPIED = {"starting", "running", "finalizing", "unknown"}
DEVICE_HOLDS = {
    "busy",
    "absent",
    "probe_error",
    "insufficient_memory",
    "gpu_unverified",
    "training_held",
    "training_expired",
    "gpu_load",
    "ram_capacity",
    "gpu_external_wait",
    "disk_capacity",
}


def failure_reason(exc: Exception, fallback: str = "probe_error") -> str:
    """Keep SQLite's HTTP 503 busy code distinct from a GPU occupancy hold."""
    if not isinstance(exc, Problem):
        return fallback
    if exc.status == 503 and exc.code == "busy":
        return "storage_busy"
    return exc.code


class Hypothesis(Input):
    direction: Literal["higher", "lower"]
    threshold: float = Field(ge=0, le=1e99)
    statement: str = Field(min_length=1, max_length=512)


class Condition(Input):
    name: str = Field(min_length=1, max_length=100)
    seed: int | str
    parameters: dict[str, programs.LiteralValue]
    revision_id: Id
    form_version: int
    device: Literal["cpu", "gpu"]
    baseline: int | Id | None = None
    depends_on: int | None = None
    hypothesis: Hypothesis | None = None
    research: programs.Options | None = Field(default=None, exclude_if=lambda v: v is None)

    @field_serializer("research")
    def overrides(self, options: programs.Options | None):
        # Preserve pre-research operation hashes and distinguish an explicit
        # null (no cap) from an omitted field (use the registered default).
        return options.model_dump(exclude_unset=True) if options else None


class Choice(Input):
    position: int = Field(ge=1)
    original_condition: Condition
    profile_id: Id
    preview_hash: str = Field(pattern="^[0-9a-f]{64}$")
    selected_candidate_id: str = Field(pattern="^[0-9a-f]{64}$")
    policy: Policy
    advice_hash: Hash | None = Field(default=None, exclude_if=lambda v: v is None)


class Batch(Write):
    title: str = Field(min_length=1, max_length=100)
    scope_hash: str
    conditions: list[Condition] = Field(min_length=1)
    gpu_choices: list[Choice] | None = Field(
        default=None, min_length=1, exclude_if=lambda v: v is None
    )


def runtime(backend: str | None = None) -> Record:
    # Fixed local runtime, not the worker's site-packages. No dependency resolution during a run.
    binary = Path(PYTHON)
    return {
        "python": PYTHON,
        "version": platform.python_version(),
        "executable_hash": digest(binary.read_bytes()),
        "os": platform.release(),
        "architecture": platform.machine(),
        "packages": "stdlib (-IS)" if not backend else "/packages (read-only)",
        **({"training": training.runtime(backend)} if backend else {}),
        "bwrap": digest(Path("/usr/bin/bwrap").read_bytes()),
        "runner": digest(Path(__file__).with_name("runner.py").read_bytes()),
        "limitations": "호스트 커널·공유 라이브러리·드라이버는 사본에 포함되지 않음",
    }


def plan_for(p: Record, revision: Record, c: Condition, env: Record) -> Record:
    spec = p["spec"]
    require(spec["entry"] and c.form_version == 1, "form_changed", 409)
    require(c.device == "cpu" or spec["gpu_uuid"], "gpu_not_selected")
    form = spec.get("research")
    if not form:
        require(not c.research and type(c.seed) is int and 0 <= c.seed < 2**32, "invalid_condition")
    defaults = form["defaults"] if form else {}
    require(set(c.parameters) == set(spec["parameters"]) | set(defaults), "parameter_names")
    argv = [PYTHON, "-ISu", "/code/" + spec["entry"], "--seed", str(c.seed)]
    canonical = {key: c.parameters[key] for key in defaults}
    for name, options in sorted(spec["parameters"].items()):
        value = c.parameters[name]
        # JavaScript serializes 1.0 as 1. Use the PC's original value and argument
        # spelling even when JSON transports it as an integer.
        require(value in options, "parameter_value")
        canonical[name] = options[options.index(value)]
        argv.extend(["--" + name, str(canonical[name])])
    if spec.get("training"):
        require(env.get("training") == spec["training_environment"], "training_drift", 409)
    extra = {}
    minimum = spec["min_vram_mib"]
    if form:
        require(env.get("research") == spec["research_environment"], "environment_changed", 409)
        settings, argv = programs.settings(spec, c.seed, canonical, c.research, c.device)
        extra = {"research": settings}
        minimum = settings["min_vram_mib"]
    elif spec.get("training"):
        extra = training.plan_fields(spec, revision, c.device, int(c.seed))
    return {
        **extra,
        **c.model_dump(exclude={"baseline", "depends_on", "research"}),
        "parameters": canonical,
        "scope_hash": p["scope_hash"],
        "content_hash": revision["content_hash"],
        "argv": argv,
        "cwd": "/code" if spec["cwd"] == "." else "/code/" + spec["cwd"],
        "environment": env,
        "evaluation": {**spec["evaluation"], "dataset": spec["dataset"], "split": spec["split"]},
        "gpu_uuid": spec["gpu_uuid"] if c.device == "gpu" else None,
        "min_vram_mib": minimum,
        "required_outputs": spec["required_outputs"],
    }


def verify_research(p: Record, row: Record, manifest: Record, tag: Record | None = None):
    """Rebuild from the registered form. A changed argv plus a new hash is not a grant."""
    plan = row["plan"]
    require(
        p["spec"].get("research")
        and plan.get("research")
        and p["project_id"] == row["project_id"]
        and row["revision_id"] == plan["revision_id"]
        and row["device"] == plan["device"]
        and row["plan_hash"] == fingerprint(plan),
        "research_form",
        409,
    )
    condition = Condition.model_validate(
        {
            **{
                k: plan[k]
                for k in (
                    "name",
                    "revision_id",
                    "form_version",
                    "parameters",
                    "hypothesis",
                    "device",
                    "seed",
                )
            },
            "research": {k: plan["research"][k] for k in programs.Options.model_fields},
        }
    )
    revision = {"manifest": manifest, "content_hash": fingerprint(manifest)}
    rebuilt = plan_for(p, revision, condition, plan["environment"])
    if tag is not None:
        rebuilt["gpu"] = tag
    require(fingerprint(rebuilt) == row["plan_hash"], "research_form", 409)


def device_ok(db: DB, key: str) -> bool:
    return bool(
        db.execute(
            "SELECT 1 FROM devices WHERE device_id=? AND revoked_at IS NULL", (key,)
        ).fetchone()
    )


def owned(db: DB, key: str, token: str) -> Record:
    return one(
        db,
        "SELECT r.* FROM runs r JOIN slot s USING(run_id,token) WHERE r.run_id=? AND r.token=?",
        key,
        token,
        code="lost_reservation",
        status=409,
    )


def run_row(db: DB, key: str) -> Record:
    return one(db, "SELECT * FROM runs WHERE run_id=?", key)


def slot(db: DB) -> Record:
    return one(db, "SELECT * FROM slot WHERE singleton=1")


def record(db: DB, r: Record, drift: list[Record] | None = None):
    db.execute(
        "INSERT INTO run_history(run_id,version,state,reason,occurred_at,boot,mono_ns,drift_json) "
        "VALUES(?,?,?,?,?,?,?,?)",
        (
            r["run_id"],
            r["version"],
            r["state"],
            r["reason"],
            now(),
            boot_id(),
            time.monotonic_ns(),
            encode(drift) if drift else None,
        ),
    )
    event(db, "run", r["run_id"], r["version"], r["project_id"])


def update(
    db: DB, row: Record, state: str, *, drift: list[Record] | None = None, **values
) -> Record:
    require(row["state"] not in TERMINAL, "terminal", 409)
    columns = "".join(k + "=?," for k in values)
    r = one(
        db,
        "UPDATE runs SET " + columns + "state=?,version=version+1 WHERE run_id=? AND version=? "
        "AND token IS ? RETURNING *",
        *values.values(),
        state,
        row["run_id"],
        row["version"],
        row["token"],
        code="stale",
        status=409,
    )
    record(db, r, drift)
    return r


def add_batch(db: DB, p: Record, actor: Record, title: str, entries: list[Record]) -> Record:
    bid, stamp = uid(), now()
    db.execute(
        "INSERT INTO batches(batch_id,project_id,title,device_id,created_at) VALUES(?,?,?,?,?)",
        (bid, p["project_id"], title, actor["device_id"], stamp),
    )
    for i, entry in enumerate(entries, 1):
        plan = entry["plan"]
        r = one(
            db,
            "INSERT INTO runs(run_id,project_id,batch_id,position,device_id,name,device,"
            "revision_id,baseline_id,dependency_id,retry_of,plan_json,plan_hash,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) RETURNING *",
            entry["run_id"],
            p["project_id"],
            bid,
            i,
            actor["device_id"],
            plan["name"],
            plan["device"],
            plan["revision_id"],
            entry["baseline_id"],
            entry.get("dependency_id"),
            entry.get("retry_of"),
            encode(plan),
            fingerprint(plan),
            stamp,
        )
        record(db, r)
    db.execute("UPDATE projects SET version=version+1 WHERE project_id=?", (p["project_id"],))
    event(db, "project", p["project_id"], p["version"] + 1, p["project_id"])
    return {
        "kind": "batch",
        "batch_id": bid,
        "project_id": p["project_id"],
        "version": 1,
        "state": "queued",
        "run_ids": [e["run_id"] for e in entries],
    }


def is_probe(db: DB, key: str) -> bool:
    return bool(
        db.execute(
            "SELECT 1 FROM gpu_attempts WHERE run_id=? AND purpose='probe'", (key,)
        ).fetchone()
    )


def check_training_purpose(
    db: DB, p: Record, revision: Record, plan: Record, *, adapter: str | None = None
):
    """An ordinary request cannot claim an active probe, even through another profile."""
    # The pinned adapter has its own fixed flag in either form, even
    # without a profile. Other scripts keep their ordinary arguments.
    entry = "code/" + p["spec"]["entry"]
    source = revision["manifest"]["files"].get(entry)
    if source in {
        gpu_reports.ENTRY_HASH,
        gpu_transformer.ENTRY_HASH,
        *gpu_reports.LEGACY_HASHES,
    }:
        check_probe_flag(plan["argv"][3:], "--phase", "probe")
    if source == gpu_transformer.ENTRY_HASH:
        require(adapter == gpu_transformer.NAME, gpu_transformer.ERR)
    if p["spec"].get("research"):
        for profile in all_rows(
            db,
            "SELECT spec_json FROM gpu_profiles WHERE project_id=? AND revision_id=? AND retired_at IS NULL",
            p["project_id"],
            revision["revision_id"],
        ):
            regular_purpose(p["spec"]["research"]["arguments"], plan, profile["spec"])


def submit(
    db: DB,
    project_id: str,
    actor: Record,
    body: Batch,
    env: Record,
    choices: dict[int, Record] | None = None,
) -> Record:
    p = project(db, project_id)
    expect(p, body.version)
    require(body.scope_hash == p["scope_hash"], "scope_changed", 409)
    require(p["spec"].get("research") or len(body.conditions) <= 100, "condition_count")
    ids = [uid() for _ in body.conditions]
    entries = []
    for i, c in enumerate(body.conditions, 1):
        revision = one(
            db,
            "SELECT * FROM revisions WHERE revision_id=? AND project_id=?",
            c.revision_id,
            project_id,
        )
        plan = plan_for(p, revision, c, env)
        check_training_purpose(db, p, revision, plan)
        if isinstance(c.baseline, int):
            require(1 <= c.baseline <= len(ids), "invalid_baseline")
            baseline = ids[c.baseline - 1]
        elif c.baseline:
            one(db, "SELECT 1 FROM runs WHERE run_id=? AND project_id=?", c.baseline, project_id)
            require(not is_probe(db, c.baseline), "invalid_baseline")
            baseline = c.baseline
        else:
            baseline = None
        require(c.depends_on is None or 1 <= c.depends_on < i, "invalid_dependency")
        if c.hypothesis:
            require(baseline and baseline != ids[i - 1], "missing_baseline")
        entries.append(
            {
                "run_id": ids[i - 1],
                "baseline_id": baseline,
                "dependency_id": ids[c.depends_on - 1] if c.depends_on else None,
                "plan": plan,
            }
        )
    receipt = add_batch(db, p, actor, body.title, entries)
    if body.gpu_choices:
        from .gpu_profiles import save_choices

        save_choices(db, p, body, entries, choices or {})
        linked = {
            entries[c.position - 1]["run_id"]: c.advice_hash
            for c in body.gpu_choices
            if c.advice_hash
        }
        if linked:
            receipt["gpu_advice"] = linked
    if p["spec"].get("training") == "cuda":
        training.validate_pair(db, receipt["batch_id"])
    return receipt


class InputDrift(Problem):
    """Record differences without copying changed source or new unselected data."""

    def __init__(self, code: str, expected: Record, observed: Record):
        super().__init__(409, code)
        self.changes = [
            {"name": name, "expected": expected.get(name), "observed": observed.get(name)}
            for name in sorted(expected.keys() | observed.keys())
            if expected.get(name) != observed.get(name)
        ]


def input_evidence(manifest: Record) -> Record:
    return {
        **manifest["files"],
        "git/commit": manifest["commit"],
        **{
            "git/index/" + name: change["index_blob"] or "deleted"
            for name, change in manifest["changes"].items()
            if "staged" in change
        },
    }


def verify_sources(store: Store, row: Record) -> Record:
    from .gpu_queue import binding, outcomes
    from .gpu_recovery import verify_files

    with store.tx() as db:
        p = project(db, row["project_id"])
        tag = binding(db, row)
        prior = outcomes(db, tag["gpu_plan_id"])[:-1] if tag and tag["ordinal"] > 1 else []
        version = one(
            db,
            "SELECT * FROM revisions WHERE revision_id=? AND project_id=?",
            row["revision_id"],
            row["project_id"],
        )
    verify_files(store, prior)
    plan = row["plan"]
    require(
        fingerprint(plan) == row["plan_hash"] and p["scope_hash"] == plan["scope_hash"],
        "form_changed",
        409,
    )
    _, manifest, _ = capture(p["spec"], p["proof"])
    if manifest != version["manifest"]:
        raise InputDrift(
            "input_drift", input_evidence(version["manifest"]), input_evidence(manifest)
        )
    require(fingerprint(manifest) == plan["content_hash"], "plan_changed", 409)
    root = store.root / "snapshots" / row["revision_id"]
    current = hash_tree(root, large=bool(p["spec"].get("research")))
    if current != manifest["files"]:
        raise InputDrift("snapshot_changed", manifest["files"], current)
    if p["spec"].get("research") or plan.get("research"):
        verify_research(p, row, manifest, tag)
        expected = p["spec"]["research_environment"]
        observed = programs.environment(p["spec"])
        if observed != expected:
            raise InputDrift("environment_changed", expected, observed)
    if plan.get("training"):
        require(
            plan["training"] == p["spec"].get("training")
            and plan["environment"].get("training") == p["spec"]["training_environment"]
            and manifest["files"] == training.allowed_inputs(),
            "training_drift",
            409,
        )
    return manifest


def verify_environment(plan: Record):
    env = runtime(plan.get("training"))
    if plan.get("research"):
        env = programs.runtime(env, plan["environment"]["research"])
    if plan.get("training"):
        require(env.get("training") == plan["environment"].get("training"), "training_drift", 409)
    if env != plan["environment"]:
        raise InputDrift("environment_changed", plan["environment"], env)


def verify_inputs(store: Store, row: Record) -> Record:
    manifest = verify_sources(store, row)
    verify_environment(row["plan"])
    return manifest


def batch_status(runs: list[Record]) -> Record:
    count = Counter(r["state"] for r in runs)
    state = (
        "unknown"
        if count["unknown"]
        else "completed"
        if set(count) <= TERMINAL
        else "running"
        if set(count) & OCCUPIED
        else "held"
        if count["held"]
        else "queued"
    )
    return {"state": state, "counts": dict(count)}


def batch_summary(db: DB, b: Record) -> Record:
    runs = all_rows(db, "SELECT * FROM runs WHERE batch_id=? ORDER BY position", b["batch_id"])
    return {**b, **batch_status(runs), "runs": [summary(r) for r in runs]}


def block(db: DB, row: Record, reason: str, drift: list[Record] | None = None) -> Record:
    if row["blocked_at"] or row["consumed_at"]:
        return row
    return update(
        db, row, row["state"], blocked_at=now(), blocked_reason=reason, reason=reason, drift=drift
    )


def revoke(db: DB, device_id: str, *, project_id: str | None = None):
    for r in all_rows(
        db,
        "SELECT * FROM runs WHERE device_id=? AND consumed_at IS NULL "
        "AND state IN ('queued','held','starting','unknown') AND (? IS NULL OR project_id=?)",
        device_id,
        project_id,
        project_id,
    ):
        if r["token"]:
            block(db, r, "device_revoked")
        else:
            update(db, r, "cancelled", reason="device_revoked")


def dependency_state(db: DB, r: Record) -> str:
    if not r["dependency_id"]:
        return "ready"
    parent = run_row(db, r["dependency_id"])
    if parent["state"] not in TERMINAL:
        return "wait"
    return "ready" if parent["state"] == "succeeded" and parent["collection"] == "valid" else "skip"


def reserve(
    db: DB, r: Record, *, cuda_batch: str | None = None, gpu_reading: Record | None = None
) -> Record:
    current = run_row(db, r["run_id"])
    expect(current, r["version"])
    require(
        current["state"] == "queued"
        and current["token"] is None
        and not control(db)["paused"]
        and control(db)["boot"] == boot_id()
        and not db.execute(
            "SELECT 1 FROM runs WHERE state IN ('starting','running','finalizing','unknown')"
        ).fetchone()
        and device_ok(db, current["device_id"])
        and dependency_state(db, current) == "ready",
        "cannot_reserve",
        409,
    )
    p = project(db, r["project_id"])
    require(p["scope_hash"] == current["plan"]["scope_hash"], "scope_changed", 409)
    from .gpu_queue import check_start

    check_start(db, current, gpu_reading)
    if current["plan"].get("training") == "cuda":
        require(cuda_batch == current["batch_id"], "training_held", 403)
        training.permission(db, current)
    token = uid()
    current = update(
        db,
        current,
        "starting",
        token=token,
        boot=boot_id(),
        reserved_at=now(),
        reason=None,
        unit=f"airm-run-{r['run_id']}.service",
    )
    require(
        db.execute(
            "UPDATE slot SET run_id=?,token=? WHERE singleton=1 AND run_id IS NULL",
            (r["run_id"], token),
        ).rowcount
        == 1,
        "occupied",
        409,
    )
    return current
