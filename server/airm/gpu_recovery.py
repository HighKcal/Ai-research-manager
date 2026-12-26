"""Bind a smaller, separately granted attempt to its predecessor's failure evidence."""

import os
import time
from pathlib import Path

from . import desktop, gpu_meter, gpu_resume, gpu_transformer
from . import gpu_failures as failures
from .common import Problem, Record, encode, fingerprint, now, require
from .db import DB, Store, one
from .files import beneath, root_handle, stream_hash

COOLDOWN_S = 30
SURGE_B = 256 * failures.MIB


def eligible(parent: Record, a: Record, details: Record) -> bool:
    p = parent["policy"]
    failure = details.get("failure") or {}
    return (
        p["mode"] == "auto"
        and p["reuse"] == "from_start"
        and p["max_extra_runs"] == 1
        and a["state"] == "failed"
        and a["purpose"] in ("probe", "train")
        and (
            not parent["grant"].get("allocator_test")
            or a["purpose"] == "train"
            and a["selection"]["pair"] == [16, 1]
            and failure.get("allocator_test") is True
        )
        and failure.get("class") == "cuda_oom_confirmed"
        and failure.get("reducible") is True
        and any(v["pair"][0] < a["selection"]["pair"][0] for v in parent["grant"]["candidates"])
    )


def receipt(db: DB, parent: Record, a: Record, mono: int) -> Record:
    """The transition and evidence digest are written in one transaction after cleanup."""
    rid = a["run_id"]
    row = one(db, "SELECT * FROM runs WHERE run_id=? AND project_id=?", rid, parent["project_id"])
    obs = one(db, "SELECT * FROM gpu_observations WHERE run_id=?", rid)
    details = obs["details"]
    info = details["report"]
    error = info["failure"]
    picked = a["selection"]
    service = row["unit_result"]
    ended = one(
        db,
        "SELECT mono_ns FROM run_history WHERE run_id=? AND state='failed' AND boot=? ORDER BY version LIMIT 1",
        rid,
        row["boot"],
        code="gpu_recovery_proof",
        status=409,
    )
    require(
        eligible(parent, a, details)
        and row["state"] == "failed"
        and row["exit_code"] == 1
        and row["signal"] is None
        and row["consumed_at"]
        and row["ended_at"]
        and row["released_at"]
        and row["cleaned_at"]
        and row["ended_at"] <= row["released_at"] <= row["cleaned_at"] <= a["processed_at"]
        and type(mono) is int
        and mono >= ended["mono_ns"] >= a["issued_mono_ns"]
        and row["boot"] == parent["accepted_boot"] == details["boot"]
        and service["InvocationID"] == row["invocation"]
        and service["Result"] == "success"
        and service["ExecMainStatus"] == "0"
        and service["Id"] == row["unit"]
        and service["SubState"] == "exited"
        and row["plan_hash"] == fingerprint(row["plan"])
        and row["plan"]["gpu"]["prediction_hash"] == fingerprint(picked) == a["prediction_hash"]
        and gpu_meter.qualified(obs, parent["grant"])
        and obs["source"] == picked["budget"]["source"]
        and details["driver"] == picked["driver"]
        and details["uuid"] == picked["uuid"]
        and details["events_complete"]
        and details["memory_events"] == {"oom": 0, "oom_kill": 0}
        and not failures.ramp(info["update_peaks_b"])
        and info["status"] == "failed"
        and info["actual_config"]["pair"] == picked["pair"]
        and error["phase"] in failures.STAGES
        and error["phase"] == details["failure"]["phase"]
        and error["code"] == "cuda_out_of_memory"
        and error["backend"] == "cuda"
        and error["device"] == picked["uuid"]
        and error["exception"] == failures.EXCEPTIONS[error["code"]],
        "gpu_recovery_proof",
        409,
    )
    hashes = {
        "resources.jsonl": obs["trace_hash"],
        "out/airm-report.json": info["report_hash"],
        "out/airm-steps.jsonl": info["steps_hash"],
    }
    for name, sha in hashes.items():
        if name.startswith("out/"):
            require(
                db.execute(
                    "SELECT 1 FROM artifacts WHERE run_id=? AND name=? AND sha256=?",
                    (rid, name[4:], sha),
                ).fetchone(),
                "gpu_recovery_proof",
                409,
            )
    if gpu_meter.active(row["plan"]):
        hashes.update(gpu_meter.execution_hashes(row))
    pressure = details["pressure"]
    free = 0
    if pressure["active"] or pressure["episodes"]:
        free = pressure["headroom_b"] + SURGE_B
    if (pressure["external_jump_b"] or 0) >= SURGE_B:
        free = max(free, picked["budget"]["free_b"])
    return {
        "run_id": rid,
        "after_ns": mono,
        "after_ms": a["processed_at"],
        "evidence_hash": fingerprint(
            [
                obs,
                service,
                row["plan_hash"],
                row["cleaned_at"],
                a["processed_at"],
                mono,
                ended["mono_ns"],
            ]
        ),
        "hashes": hashes,
        "free_required_b": free,
    }


def check_receipt(db: DB, parent: Record, a: Record, proof: Record):
    try:
        require(
            isinstance(proof, dict)
            and encode(proof) == encode(receipt(db, parent, a, proof["after_ns"])),
            "gpu_recovery_proof",
            409,
        )
    except KeyError, TypeError, ValueError, IndexError, AttributeError:
        raise Problem(409, "gpu_recovery_proof") from None


def recorded(db: DB, parent: Record, a: Record) -> Record:
    detail = one(
        db,
        "SELECT detail_json FROM gpu_plan_history WHERE gpu_plan_id=? AND state='pending' "
        "AND json_extract(detail_json,'$.run_id')=? AND json_extract(detail_json,'$.verdict')='failed'",
        parent["gpu_plan_id"],
        a["run_id"],
        code="gpu_recovery_proof",
        status=409,
    )["detail"]
    check_receipt(db, parent, a, detail.get("recovery"))
    return detail["recovery"]


def recovered(attempts: list[Record]) -> list[Record]:
    return [a for a in attempts if a["verdict"] == "failed"]


def enforce_delay(attempts: list[Record]):
    for a in recovered(attempts):
        proof = a["recovery"]
        require(
            now() - proof["after_ms"] >= COOLDOWN_S * 1000
            and time.monotonic_ns() - proof["after_ns"] >= COOLDOWN_S * 10**9,
            "gpu_cooling",
            409,
        )


def probe_proof(db: DB, parent: Record, a: Record, obs: Record) -> Record:
    details = obs["details"]
    report = details.get("report") or {}
    require(
        a["purpose"] == "probe"
        and a["state"] == "succeeded"
        and a["verdict"] == "passed"
        and gpu_meter.qualified(obs, parent["grant"])
        and details.get("probe_status") == "passed"
        and report.get("status") == "verified"
        and report["actual_config"]["pair"] == a["selection"]["pair"]
        and a["prediction_hash"] == fingerprint(a["selection"]),
        "gpu_probe_changed",
        409,
    )
    execution = {}
    physical = parent["grant"].get("cuda_trial") == gpu_meter.TRIAL
    if physical or parent["policy"].get("online_change"):
        row = one(
            db,
            "SELECT * FROM runs WHERE project_id=? AND run_id=?",
            parent["project_id"],
            a["run_id"],
        )
        gpu_resume.check_execution(db, a, row, content_hash=parent["grant"]["content_hash"])
        plan = row["plan"]
        require(
            row["consumed_at"]
            and row["cleaned_at"]
            and row["device_id"] == parent["accepted_by"]
            and row["revision_id"] == parent["revision_id"]
            and row["actual"]["device"].get("source", "measured")
            == obs["source"]
            == ("measured" if physical else "simulated")
            and row["plan_hash"] == fingerprint(plan)
            and plan["gpu"]["candidate_hash"] == a["candidate_hash"]
            and plan["gpu"]["prediction_hash"] == a["prediction_hash"]
            and plan["gpu"]["consent_hash"] == parent["consent_hash"],
            "gpu_probe_changed",
            409,
        )
        execution = gpu_meter.execution_hashes(row)
    weights = {}
    if parent["grant"].get("adapter") == gpu_transformer.NAME:
        require(report.get("weights_hash"), "gpu_probe_changed", 409)
        weights["out/weights.f32"] = report["weights_hash"]
    return {
        "run_id": a["run_id"],
        "hashes": {
            **execution,
            **weights,
            "resources.jsonl": obs["trace_hash"],
            "out/airm-report.json": report["report_hash"],
            "out/airm-steps.jsonl": report["steps_hash"],
            "out/model.json": report["model_hash"],
            **gpu_resume.hashes(report),
        },
        "evidence_hash": fingerprint(obs),
    }


def sealed_inputs(attempts: list[Record]) -> bool:
    return (
        bool(recovered(attempts))
        or gpu_resume.pending(attempts)
        or bool(
            attempts
            and (
                attempts[0].get("selection", {}).get("boundary_check")
                or attempts[0].get("selection", {}).get("meter_check")
            )
        )
    )


def exact_contents(folder: int, expected: set[str]):
    children = {n.split("/", 1)[0] for n in expected}
    with os.scandir(folder) as entries:
        for entry in entries:
            require(entry.name in children, "gpu_recovery_proof", 409)
            children.remove(entry.name)
            nested = {n.split("/", 1)[1] for n in expected if n.startswith(entry.name + "/")}
            if nested:
                with beneath(folder, entry.name, directory=True) as child:
                    exact_contents(child, nested)
        require(not children, "gpu_recovery_proof", 409)


def file_stamp(root: Path, attempts: list[Record]) -> str:
    """Small metadata check for an already streamed set, including negative file evidence."""
    items = []
    try:
        for a in attempts:
            proof = a["recovery"] if a["verdict"] == "failed" else a["support"]
            names = set(proof["hashes"])
            expected = {k[4:] for k in names if k.startswith("out/")}
            names.update(("start.json", "end.json"))
            if a["verdict"] == "failed":
                names.add("stderr")
            with root_handle(root / "runs" / a["run_id"]) as fd:
                with beneath(fd, "out", directory=True) as out:
                    exact_contents(out, expected)
                for name in sorted(names):
                    with beneath(fd, name) as node:
                        st = os.fstat(node)
                        items.append(
                            (a["run_id"], name, st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns)
                        )
        return fingerprint(items)
    except OSError, Problem, ValueError, KeyError, TypeError:
        raise Problem(409, "gpu_recovery_proof") from None


def verify_stamp(db: DB, attempts: list[Record], picked: Record):
    if not sealed_inputs(attempts):
        require("recovery_stamp" not in picked, "gpu_recovery_proof", 409)
        return
    root = Path(one(db, "SELECT file FROM pragma_database_list WHERE name='main'")["file"]).parent
    require(
        root.is_absolute() and picked.get("recovery_stamp") == file_stamp(root, attempts),
        "gpu_recovery_proof",
        409,
    )


def verify_files(store: Store, attempts: list[Record]) -> str | None:
    """No file reads under the SQLite writer lock. Called also at preflight and launch."""
    from .scheduler import read_evidence

    if not sealed_inputs(attempts):
        return None
    before = file_stamp(store.root, attempts)
    for a in attempts:
        proof = a["recovery"] if a["verdict"] == "failed" else a["support"]
        rid = a["run_id"]
        with store.tx() as db:
            row = one(db, "SELECT * FROM runs WHERE run_id=?", rid)
        folder = store.root / "runs" / rid
        try:
            require(
                all(row.get(k) == v for k, v in read_evidence(folder, row).items())
                and (a["verdict"] != "failed" or failures.clue(folder) == "marker"),
                "gpu_recovery_proof",
                409,
            )
            with root_handle(folder) as fd:
                for name, sha in proof["hashes"].items():
                    with beneath(fd, name) as file:
                        require(stream_hash(file) == sha, "gpu_recovery_proof", 409)
        except OSError, ValueError, KeyError, TypeError, Problem:
            raise Problem(409, "gpu_recovery_proof") from None
    require(file_stamp(store.root, attempts) == before, "gpu_recovery_proof", 409)
    return before


def link(attempts: list[Record], gpu: Record) -> Record:
    bad = recovered(attempts)
    if not bad:
        return {}
    proofs = [a["recovery"] for a in bad]
    free = max(proof["free_required_b"] for proof in proofs)
    require(gpu["free_bytes"] >= free, "gpu_external_wait", 409)
    return {
        "recovery": {
            "failures": [a["run_id"] for a in bad],
            "proof_hash": fingerprint(
                [proofs, [a["support"] for a in attempts if a["verdict"] == "passed"]]
            ),
            "free_required_b": free,
            "first_ns": gpu["first_ns"],
            "last_ns": gpu["observed_ns"],
        }
    }


def check_link(
    prior: list[Record],
    picked: Record,
    *,
    issued_ms: int | None = None,
    issued_ns: int | None = None,
):
    gpu_resume.check_link(prior, picked, issued_ms, issued_ns)
    bad = recovered(prior)
    if not bad:
        require(
            "recovery" not in picked and picked["purpose"] != "retry", "gpu_recovery_proof", 409
        )
        return
    at = now() if issued_ms is None else issued_ms
    stamp = time.monotonic_ns() if issued_ns is None else issued_ns
    ref = picked.get("recovery")
    require(
        isinstance(ref, dict)
        and type(ref.get("first_ns")) is int
        and type(ref.get("last_ns")) is int,
        "gpu_recovery_proof",
        409,
    )
    assert isinstance(ref, dict)
    if issued_ns is not None:
        require(
            0 <= stamp - ref["last_ns"] <= desktop.MAX_GAP * 10**9
            and stamp - ref["first_ns"] <= 3 * 10**9,
            "gpu_recovery_proof",
            409,
        )
    require(
        0 < ref["last_ns"] - ref["first_ns"] <= 3 * 10**9
        and ref["last_ns"] <= stamp
        and all(
            picked["pair"][0] < a["selection"]["pair"][0]
            and picked["driver"] == a["selection"]["driver"]
            and picked["budget"]["source"] == a["selection"]["budget"]["source"]
            and picked["budget"]["total_b"] == a["selection"]["budget"]["total_b"]
            and at >= a["recovery"]["after_ms"] + COOLDOWN_S * 1000
            and ref["first_ns"] >= a["recovery"]["after_ns"] + COOLDOWN_S * 10**9
            for a in bad
        )
        and ref
        == link(
            prior,
            {
                "first_ns": ref["first_ns"],
                "observed_ns": ref["last_ns"],
                "free_bytes": picked["budget"]["free_b"],
            },
        )["recovery"],
        "gpu_recovery_proof",
        409,
    )
