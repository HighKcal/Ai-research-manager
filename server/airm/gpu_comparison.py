"""Keep a numeric evaluation separate from an intervention and its total cost."""

from . import gpu_profile, gpu_profiles
from .common import Record, fingerprint
from .db import DB, one

QUALIFIED = {
    "micro",
    "accum",
    "batch_norm",
    "clip",
    "scaler_skipped",
    "successful_updates",
    "scheduler_steps",
    "order_hash",
    "rng_hash",
    "sample_hash",
    "partial_batch",
    "autocast",
    "kernel",
    "checkpoint",
    "dtype",
    "weights",
    "grads",
    "master",
    "token_count",
    "denominator",
    "segments",
    "resume",
}
REQUIRED = {
    "successful_updates",
    "scheduler_steps",
    "scaler_skipped",
    "batch_norm",
    "partial_batch",
    "clip",
    "order_hash",
    "effective_batch",
    "denominator",
    "sample_hash",
    "rng_hash",
    "shape_bucket",
    "unit",
    "token_count",
}


def context(db: DB, r: Record) -> Record | None:
    choice = gpu_profiles.choice_for(db, r["run_id"])
    if not choice:
        return delegated(db, r)
    basis = choice["basis"]
    spec = one(db, "SELECT spec_json FROM gpu_profiles WHERE profile_id=?", choice["profile_id"])[
        "spec"
    ]
    b = spec["bindings"]
    obs = gpu_profile.stored(db, r["run_id"])
    return {
        "purpose": "train",
        "requested": choice["requested"],
        "profile_hash": basis["profile_hash"],
        "independent": basis["policy"]["independent"],
        "binding": [b["micro"], b["accum"]],
        "evidence_ids": [
            choice["profile_id"],
            *basis["selected"]["prediction"]["ids"],
            *basis["selected"]["prediction"]["observation_ids"],
        ],
        "verified": False,
        "controls": {
            "effective_batch": spec["effective_batch"],
            "shape": spec["shape"],
            **{
                key: spec["model"].get(key)
                for key in (
                    "optimizer",
                    "total",
                    "trainable",
                    "weights",
                    "grads",
                    "master",
                    "autocast",
                    "identity",
                )
            },
            "storage": spec["model"].get("storage", []),
            "denominator": spec["loss_reduction"],
        },
        "resources": {
            "run_peak_b": obs["run_peak_b"] if obs and obs["quality"] == "complete" else None
        },
    }


def _pair(r: Record, meta: Record) -> Record:
    return {
        "run_id": r["run_id"],
        "requested": (meta.get("requested") or {}).get("parameters"),
        "applied": r["plan"]["parameters"],
        "verified": meta.get("verified", False),
        "controls": meta.get("controls", {}),
        "purpose": meta.get("purpose", "train"),
    }


def _resources(a: Record, b: Record) -> Record:
    keys = ("unit", "shape_bucket", "interval")
    matched = all(a.get(k) and a[k] == b.get(k) for k in keys) and all(
        a.get(k) == b.get(k) for k in ("source", "timed_units")
    )
    return {
        k: b[k] - a[k] if matched and a.get(k) is not None and b.get(k) is not None else None
        for k in ("throughput", "run_peak_b", "duration_ms")
    } | {"unit": a["unit"] if matched else None}


def evaluate(result: Record, base: Record, run: Record) -> Record:
    left, right = [row.get("gpu_comparison") or {} for row in (base, run)]
    if not left and not right:
        return result
    a, b = left.get("controls", {}), right.get("controls", {})
    independently_set = set(left.get("independent", [])) & set(right.get("independent", []))
    if not left or not right:
        independently_set = set((left or right).get("independent", []))
    bindings = set(left.get("binding", [])) | set(right.get("binding", []))
    differences: Record = {
        k: [a.get(k), b.get(k)] for k in a.keys() | b.keys() if a.get(k) != b.get(k)
    }
    qualified = not (
        left.get("verified")
        and right.get("verified")
        and REQUIRED <= a.keys()
        and REQUIRED <= b.keys()
    )
    new = False
    if left and right:
        if left.get("profile_hash") != right.get("profile_hash"):
            differences["profile_hash"] = [left.get("profile_hash"), right.get("profile_hash")]
            qualified = True
        for key in differences:
            if key in independently_set:
                continue
            if key in QUALIFIED or key == "profile_hash":
                qualified = True
            else:
                new = True
    for key, change in result["changed"].items():
        if key.startswith("research.") and key != "research.arguments":
            continue
        name = key.removeprefix("parameters.")
        if name in independently_set:
            continue
        differences[key] = change
        if name in bindings or name in QUALIFIED or name in {"device", "seed"}:
            qualified = True
        else:
            new = True
    for key in ("content_hash", "environment", "gpu_uuid"):
        if base["plan"].get(key) != run["plan"].get(key):
            differences[key] = "different"
            qualified = True
    for row in (left, right):
        if row.get("purpose") == "probe":
            result["reason"] = "probe"
        if row.get("config_mismatch"):
            result["reason"] = "config_mismatch"
    grade = (
        "incompatible"
        if result["reason"]
        else "new_condition"
        if new
        else "qualified"
        if qualified
        else "controlled"
    )
    if grade == "incompatible":
        result.update(delta=None, direction=None)
    if grade != "controlled":
        result["hypothesis"] = "unjudged"
    return {
        **result,
        "comparability": grade,
        "control_differences": differences,
        "requested_vs_applied": [_pair(base, left), _pair(run, right)],
        "evidence_ids": sorted(
            {
                base["run_id"],
                run["run_id"],
                *left.get("evidence_ids", []),
                *right.get("evidence_ids", []),
            }
        ),
        "resource_delta": _resources(left.get("resources", {}), right.get("resources", {}))
        if grade != "incompatible"
        else None,
        "excluded_cost": [left.get("cost"), right.get("cost")],
        "performance_warning": "external_load",
    }


def delegated(db: DB, r: Record) -> Record | None:
    from . import gpu_meter, gpu_plans, gpu_reports, gpu_transformer

    a = db.execute(
        "SELECT * FROM gpu_attempts WHERE project_id=? AND run_id=?", (r["project_id"], r["run_id"])
    ).fetchone()
    if not a:
        return None
    parent = gpu_plans.get(db, a["gpu_plan_id"])
    obs = gpu_profile.stored(db, r["run_id"])
    details = obs["details"] if obs else {}
    report = details.get("report") or {}
    rows = gpu_plans.attempts(db, a["gpu_plan_id"])
    cost = gpu_plans.accounting(db, parent, rows)
    verified = bool(
        obs
        and a["verdict"] in ("passed", "completed")
        and report.get("status") == "verified"
        and gpu_meter.qualified(obs, parent["grant"])
    )
    rate = report
    duration = details.get("duration_ms")
    peak = obs["run_peak_b"] if obs and obs["quality"] == "complete" else None
    picked = a["selection"]
    prediction = picked["prediction"]
    evidence = [
        parent["profile_id"],
        a["gpu_plan_id"],
        *prediction["ids"],
        *prediction["observation_ids"],
    ]
    if prediction.get("probe_id"):
        evidence.append(prediction["probe_id"])
    if a["purpose"] == "resume":
        # The result describes the whole model. Never compare just the suffix
        # against a continuous run, even if that suffix was valid in isolation.
        joined = (
            rows[-1]["measurement"]["combined"]
            if len(rows) >= 2 and rows[-1]["run_id"] == r["run_id"]
            else None
        )
        verified = verified and joined is not None
        if verified and joined:
            rate = joined
            previous = rows[-2]
            evidence.append(previous["run_id"])
            before = previous["measurement"]["duration_ms"]
            duration = before + duration if before is not None and duration is not None else None
            prior = gpu_profile.stored(db, previous["run_id"])
            peak = (
                max(prior["run_peak_b"], peak)
                if prior
                and prior["quality"] == "complete"
                and prior["run_peak_b"] is not None
                and peak is not None
                else None
            )
    controls = {}
    if verified:
        config = report["actual_config"]
        if config["model"] == gpu_transformer.NAME:
            # Every four updates visit each of the 128 examples once. The
            # verified digest for each group includes ordered IDs and masked input.
            schedule = {
                "clip": "none",
                "scheduler_steps": 0,
                "order_hash": fingerprint(report["input_hashes"]),
                "sample_hash": fingerprint([config["training_hash"], report["samples"]]),
            }
        else:
            order = gpu_reports.groups(config["seed"])[: report["updates"]]
            schedule = {
                "clip": config["clip"],
                "scheduler_steps": report["updates"],
                "order_hash": fingerprint(order),
                "sample_hash": fingerprint(sorted(i for group in order for i in group)),
            }
        controls = {
            "optimizer": config["optimizer"],
            "model": config["model"],
            "dtype": config["dtype"],
            "micro": config["pair"][0],
            "accum": config["pair"][1],
            "effective_batch": config["effective_batch"],
            "denominator": config["reduction"],
            **schedule,
            "batch_norm": False,
            "successful_updates": report["updates"],
            "scaler_skipped": 0,
            "partial_batch": False,
            "shape_bucket": config["shape"],
            "unit": report["unit"],
            "token_count": report["tokens"],
            "resume": a["resume_from_run_id"],
            "kernel": report["framework"],
            "segments": report.get("segments"),
        }
        # Without a sealed RNG digest the grade remains qualified.
        if "rng_hash" in report:
            controls["rng_hash"] = report["rng_hash"]
    return {
        "purpose": a["purpose"],
        "requested": parent["requested"],
        "profile_hash": parent["grant"]["profile_hash"],
        "independent": parent["policy"]["independent"],
        "binding": ["mb", "ga"],
        "verified": verified,
        "controls": controls,
        "config_mismatch": report.get("reason") == "config_mismatch",
        "resources": {
            "unit": report.get("unit"),
            "shape_bucket": controls.get("shape_bucket"),
            "interval": "post_warmup" if verified else None,
            "source": obs["source"] if obs else None,
            "timed_units": rate.get("timed_units") if verified else None,
            "throughput": rate.get("throughput") if verified else None,
            "run_peak_b": peak if verified else None,
            "duration_ms": duration if verified else None,
        },
        "evidence_ids": evidence,
        "cost": cost,
    }
