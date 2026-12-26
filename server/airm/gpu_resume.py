"""A single, pre-authorized continuation of a completed update. No arbitrary restore paths."""

import os
from contextlib import ExitStack
from pathlib import Path

from . import desktop, gpu_boundary, gpu_meter, gpu_online, gpu_profile
from . import gpu_checkpoint as cp
from .common import Problem, Record, digest, encode, fingerprint, require
from .db import DB, Store, all_rows, one
from .files import beneath, copy_file, identity, root_handle, stream_hash, sync_dir

# Conservative reservations for this small pinned example, not measured device peaks.
RAM_B = 16 << 20
VRAM_B = 256 << 20
ERR = "gpu_checkpoint"


def allowance() -> Record:
    return {
        "pause_at": cp.PAUSE,
        "max_copy_b": cp.MAX_MANIFEST + cp.MAX_STATE,
        "additional_ram_b": RAM_B,
        "additional_vram_b": VRAM_B,
    }


def contract(parent: Record, picked: Record) -> Record:
    g, policy = parent["grant"], parent["policy"]
    if g["level"] != "L3":
        require("restore" not in picked and policy["reuse"] != "checkpoint", ERR, 409)
        return {}
    scope = {k: parent[k] for k in cp.IDS}
    scope.update({k: g[k] if k != "consent_hash" else parent[k] for k in cp.HASHES})
    pause = None
    if policy["reuse"] == "checkpoint":
        require(
            g.get("checkpoint") == allowance()
            and policy["mode"] == "auto"
            and policy["max_extra_runs"] == 1,
            ERR,
            409,
        )
        if picked["purpose"] == "train" and not policy.get("online_change"):
            pause = cp.PAUSE
    else:
        require("restore" not in picked, ERR, 409)
    return {"checkpoint": {"scope": scope, "pause_at": pause, "restore": picked.get("restore")}}


def hashes(report: Record) -> Record:
    state = report.get("checkpoint")
    if not state:
        return {}
    folder = "out/" + cp.generation(state["next_update"] - 1)
    return {
        folder + "/manifest.json": state["manifest_hash"],
        folder + "/state.json": state["state_hash"],
    }


def artifacts(db: DB, rid: str, report: Record) -> list[Record]:
    rows = all_rows(
        db, "SELECT artifact_id,name,size,sha256 FROM artifacts WHERE run_id=? ORDER BY name", rid
    )
    expected = hashes(report)
    if expected:
        actual = [r for r in rows if "out/" + r["name"] in expected]
        require(
            len(actual) == 2
            and report["checkpoint"].get("artifact_ids")
            == {r["name"]: r["artifact_id"] for r in actual}
            and all(r["sha256"] == expected["out/" + r["name"]] and r["size"] > 0 for r in actual)
            and sum(r["size"] for r in actual) == report["checkpoint"]["bytes"],
            ERR,
            409,
        )
    return rows


def check_execution(db: DB, a: Record, row: Record, *, content_hash: str | None = None):
    """The receipt must predate the reservation and bind the actual training process."""
    from .gpu_reports import spec

    if row["reserved_at"] is not None:
        reserved = one(
            db,
            "SELECT mono_ns FROM run_history WHERE run_id=? AND state='starting' ORDER BY version LIMIT 1",
            row["run_id"],
            code=ERR,
            status=409,
        )
        require(
            row["created_at"] <= a["issued_at"] <= row["reserved_at"]
            and a["issued_mono_ns"] <= reserved["mono_ns"],
            ERR,
            409,
        )
    if row["consumed_at"] is None:
        return
    actual = row["actual"] or {}
    plan = row["plan"]
    picked = a["selection"]
    require(
        isinstance(actual, dict)
        and isinstance(actual.get("env"), dict)
        and isinstance(actual.get("device"), dict)
        and gpu_profile.origin(row) == picked["budget"]["source"]
        and actual["device"].get("uuid") == picked["uuid"]
        and actual["device"].get("driver") == picked["driver"]
        and actual["device"].get("total_bytes") == picked["budget"]["total_b"]
        and row["reserved_at"]
        and row["reserved_at"] <= row["consumed_at"]
        and row["actual_revision_id"] == row["revision_id"]
        and all(
            actual.get(k) == row[k] for k in ("run_id", "boot", "invocation", "cgroup", "plan_hash")
        )
        and all(actual.get(k) == plan[k] for k in ("argv", "environment", "cwd"))
        and fingerprint(actual.get("revision"))
        == (content_hash or plan["gpu"]["checkpoint"]["scope"]["content_hash"])
        and actual["env"].get("AIRM_GPU_SPEC") == encode(spec(row))
        and actual["env"].get("AIRM_SEED") == str(plan["seed"]),
        ERR,
        409,
    )


def proof(db: DB, parent: Record, a: Record, obs: Record, after_ns: int) -> Record:
    """Pin the sealed generation, original service and artifact identities after cleanup."""
    rid = a["run_id"]
    row = one(db, "SELECT * FROM runs WHERE run_id=? AND project_id=?", rid, parent["project_id"])
    check_execution(db, a, row)
    d = obs["details"]
    report = d["report"]
    state = report["checkpoint"]
    picked = a["selection"]
    service = row["unit_result"]
    end = one(
        db,
        "SELECT mono_ns FROM run_history WHERE run_id=? AND state='failed' AND boot=? ORDER BY version LIMIT 1",
        rid,
        row["boot"],
        code=ERR,
        status=409,
    )
    tag = row["plan"]["gpu"]
    require(
        a["purpose"] == "train"
        and type(after_ns) is int
        and after_ns >= end["mono_ns"] >= a["issued_mono_ns"]
        and a["verdict"] == "checkpoint_exit"
        and parent["policy"]["reuse"] == "checkpoint"
        and row["state"] == "failed"
        and row["reason"] == "exit_75"
        and row["exit_code"] == cp.EXIT
        and row["signal"] is None
        and row["metrics"] is None
        and row["collection"] == "missing"
        and not row["observations"]
        and row["consumed_at"]
        and row["started_at"]
        and row["ended_at"]
        and row["collected_at"]
        and row["released_at"]
        and row["cleaned_at"]
        and row["consumed_at"]
        <= row["started_at"]
        <= row["ended_at"]
        <= row["released_at"]
        <= row["cleaned_at"]
        <= a["processed_at"]
        and row["boot"] == parent["accepted_boot"] == d["boot"]
        and row["actual_revision_id"] == row["revision_id"] == parent["revision_id"]
        and row["device_id"] == parent["accepted_by"]
        and row["actual"]["plan_hash"] == row["plan_hash"] == fingerprint(row["plan"])
        and service["InvocationID"] == row["invocation"]
        and service["Id"] == row["unit"]
        and service["ActiveState"] == "active"
        and service["SubState"] == "exited"
        and service["Result"] == "success"
        and service["ExecMainStatus"] == "0"
        and tag["purpose"] == "train"
        and tag["consent_hash"] == parent["consent_hash"]
        and tag["checkpoint"] == contract(parent, picked)["checkpoint"]
        and tag["prediction_hash"] == a["prediction_hash"] == fingerprint(picked)
        and tag["candidate_hash"] == a["candidate_hash"] == picked["candidate_id"]
        and report["status"] == "checkpoint_exit"
        and report["first_update"] == 1
        and report["updates"] == cp.PAUSE
        and state["next_update"] == cp.PAUSE + 1
        and state["bytes"] <= cp.MAX_STATE + cp.MAX_MANIFEST
        and report["actual_config"]["pair"] == picked["pair"]
        and gpu_meter.qualified(obs, parent["grant"])
        and obs["source"] == picked["budget"]["source"]
        and d["events_complete"]
        and d["memory_events"] == {"oom": 0, "oom_kill": 0}
        and d["uuid"] == picked["uuid"]
        and d["driver"] == picked["driver"],
        ERR,
        409,
    )
    files = artifacts(db, rid, report)
    expected = {
        **hashes(report),
        "out/airm-report.json": report["report_hash"],
        "out/airm-steps.jsonl": report["steps_hash"],
    }
    require({"out/" + item["name"]: item["sha256"] for item in files} == expected, ERR, 409)
    if gpu_meter.active(row["plan"]):
        expected.update(gpu_meter.execution_hashes(row))
    if parent["policy"].get("online_change"):
        target = gpu_online.contract(parent, picked)["online"]
        command = digest(gpu_boundary.request(row))
        received = report["control"]["received_ns"]
        require(
            tag["online"] == target
            and target["action"] == "save_and_exit"
            and type(received) is int
            and (
                gpu_boundary.measured_receipt(row, obs, report["control"])
                if target["source"] == "measured"
                else type(d.get("pressure_first_ns")) is int
                and row["started_ns"] <= d["pressure_first_ns"] <= received < row["ended_ns"]
            )
            and encode(report.get("control"))
            == encode(
                {
                    "action": "save_and_exit",
                    "state": "applied",
                    "request_hash": command,
                    "received_ns": received,
                    "ack": {
                        "seq": 1,
                        "after_update": cp.PAUSE,
                        "applied_update": cp.PAUSE,
                        "reason": None,
                    },
                }
            ),
            ERR,
            409,
        )
        expected[gpu_boundary.PATH] = command
    return {
        "restore": {
            "run_id": rid,
            "plan_hash": row["plan_hash"],
            "manifest_hash": state["manifest_hash"],
            "next_update": state["next_update"],
        },
        "hashes": expected | {"resources.jsonl": obs["trace_hash"]},
        "bytes": state["bytes"],
        "peak_b": max(obs["run_peak_b"], report["reserved_b"]),
        "after_ns": after_ns,
        "after_ms": a["processed_at"],
        "evidence_hash": fingerprint(
            [obs, files, row["actual"], service, row["cleaned_at"], a["processed_at"]]
        ),
    }


def pending(attempts: list[Record]) -> bool:
    return bool(attempts and attempts[-1]["verdict"] == "checkpoint_exit")


def link(attempts: list[Record]) -> Record:
    old = attempts[-1]
    support = old["support"]
    return {
        "restore": support["restore"],
        "copy_b": support["bytes"],
        "checkpoint_hash": fingerprint([a["support"] for a in attempts]),
    }


def minimum(previous: Record) -> int:
    observed = previous["support"]["peak_b"]
    return (
        max(previous["selection"]["required_b"], observed + max(256 << 20, (observed + 9) // 10))
        + VRAM_B
    )


def check_link(prior: list[Record], picked: Record, issued_ms: int | None, issued_ns: int | None):
    if not pending(prior):
        require(
            not {"restore", "copy_b", "checkpoint_hash", "resume_window"} & picked.keys()
            and picked["purpose"] != "resume",
            ERR,
            409,
        )
        return
    old = prior[-1]
    before = old["selection"]
    host = picked["host"]
    window = picked["resume_window"]
    first, last = window["first_ns"], window["last_ns"]
    require(
        type(first) is int
        and type(last) is int
        and old["support"]["after_ns"] <= first < last
        and last - first <= 3 * 10**9,
        ERR,
        409,
    )
    if issued_ns is not None:
        require(
            issued_ms is not None
            and issued_ms >= old["support"]["after_ms"]
            and 0 <= issued_ns - last <= desktop.MAX_GAP * 10**9
            and issued_ns - first <= 3 * 10**9,
            "gpu_sampling",
            409,
        )
    require(
        old["purpose"] == "train"
        and picked["purpose"] == "resume"
        and all(encode(picked.get(k)) == encode(v) for k, v in link(prior).items())
        and all(
            picked[k] == before[k]
            for k in ("pair", "candidate_id", "history_key", "driver", "uuid", "timeout_s")
        )
        and all(picked["budget"][k] == before["budget"][k] for k in ("source", "total_b"))
        and picked["required_b"] >= minimum(old)
        and host["required_ram_b"] >= before["host"]["required_ram_b"] + RAM_B
        and host["required_disk_b"] >= before["host"]["required_disk_b"] + picked["copy_b"],
        ERR,
        409,
    )


def check_row(a: Record):
    restore = a["selection"].get("restore") or {}
    require(
        a["resume_from_run_id"] == restore.get("run_id")
        and a["manifest_hash"] == restore.get("manifest_hash")
        and bool(restore) == (a["purpose"] == "resume"),
        ERR,
        409,
    )


def copy_inputs(store: Store, row: Record, folder: Path) -> Record:
    """Copy two verified files into the new run, never resolve a caller-supplied path."""
    from . import jobs
    from .gpu_profiles import host_budget
    from .gpu_queue import check_host

    with store.tx() as db:
        a = one(db, "SELECT * FROM gpu_attempts WHERE run_id=?", row["run_id"])
        check_row(a)
        source = jobs.run_row(db, a["resume_from_run_id"])
        obs = one(db, "SELECT * FROM gpu_observations WHERE run_id=?", source["run_id"])
    picked = a["selection"]
    ref = picked["restore"]
    cp.spec(row["plan"]["gpu"], row["run_id"])
    require(
        source["project_id"] == row["project_id"]
        and source["run_id"] == ref["run_id"]
        and row["plan"]["gpu"]["checkpoint"]["restore"] == ref
        and source["plan_hash"] == ref["plan_hash"]
        and source["cleaned_at"],
        ERR,
        409,
    )
    check_host(picked["host"], host_budget(store.root, row["plan"]))
    generation = cp.generation(ref["next_update"] - 1)
    original = store.root / "runs" / ref["run_id"] / "out" / generation
    target = folder / "resume"
    target.mkdir(mode=0o700)
    report = obs["details"]["report"]
    state = report["checkpoint"]
    require(
        ref["manifest_hash"] == state["manifest_hash"] and picked["copy_b"] == state["bytes"],
        ERR,
        409,
    )
    inputs = {}
    for name, sha in (("state.json", state["state_hash"]), ("manifest.json", ref["manifest_hash"])):
        require(copy_file(original, name, target) == sha, ERR, 409)
        path = target / name
        path.chmod(0o400)
        inputs[name] = sha
    target.chmod(0o500)
    sync_dir(target)
    sync_dir(folder)
    return inputs


def handles(folder: Path, inputs: Record, stack: ExitStack) -> dict[str, int]:
    """Mount precisely the two checked file descriptors, not the containing run."""
    mounts = {}
    require(set(inputs) == {"manifest.json", "state.json"}, ERR, 409)
    root = stack.enter_context(root_handle(folder / "resume"))
    require(not os.fstat(root).st_mode & 0o222 and set(os.listdir(root)) == set(inputs), ERR, 409)
    for name, sha in inputs.items():
        fd = stack.enter_context(beneath(root, name))
        require(not os.fstat(fd).st_mode & 0o222 and stream_hash(fd) == sha, ERR, 409)
        mounts["/resume/" + name] = fd
    return mounts


def copy_stamp(folder: Path, inputs: Record) -> str:
    """Only identity and ctime are rechecked inside the short consumption transaction."""
    with ExitStack() as stack:
        root = stack.enter_context(root_handle(folder / "resume"))
        require(
            set(inputs) == {"manifest.json", "state.json"} and set(os.listdir(root)) == set(inputs),
            ERR,
            409,
        )
        mounts = {name: stack.enter_context(beneath(root, name)) for name in inputs}
        return fingerprint(
            {path: identity(fd) + [os.fstat(fd).st_ctime_ns] for path, fd in mounts.items()}
        )


def check_copy(db: DB, row: Record, actual: Record):
    ref = row["plan"]["gpu"].get("checkpoint", {}).get("restore")
    if not ref:
        require("resume" not in actual, ERR, 409)
        return
    info = one(db, "SELECT details_json FROM gpu_observations WHERE run_id=?", ref["run_id"])[
        "details"
    ]["report"]["checkpoint"]
    inputs = {"state.json": info["state_hash"], "manifest.json": ref["manifest_hash"]}
    root = Path(one(db, "SELECT file FROM pragma_database_list WHERE name='main'")["file"]).parent
    require(
        actual.get("resume")
        == {"files": inputs, "stamp": copy_stamp(root / "runs" / row["run_id"], inputs)},
        ERR,
        409,
    )


def check_recorded_copy(prior: list[Record], run: Record):
    if run["plan"]["gpu"]["purpose"] != "resume" or not run["consumed_at"]:
        return
    require(pending(prior), ERR, 409)
    proof = prior[-1]["support"]
    original = proof["restore"]
    files = {
        name: proof["hashes"]["out/" + cp.generation(original["next_update"] - 1) + "/" + name]
        for name in ("state.json", "manifest.json")
    }
    require(
        ((run["actual"] or {}).get("resume") or {}).get("files") == files
        and run["plan"]["gpu"]["checkpoint"]["restore"] == original,
        ERR,
        409,
    )


def loaded(old: Record, current: Record, ref: Record) -> bool:
    """A delivered file is insufficient evidence of a contiguous measured continuation."""
    try:
        before, after = old["input_hashes"], current["input_hashes"]
        first = old["checkpoint"]
        return bool(
            old["status"] == "checkpoint_exit"
            and current["status"] == "verified"
            and first["manifest_hash"] == ref["manifest_hash"]
            and cp.identifier(first["state_hash"], 64)
            and first["state_hash"] == current.get("restored_state_hash")
            and cp.identifier(first["weights_hash"], 64)
            and first["weights_hash"] == current["initial_hash"]
            and old["actual_config"] == current["actual_config"]
            and old["first_update"] == 1
            and old["updates"] == cp.PAUSE
            and first["next_update"]
            == ref["next_update"]
            == current["first_update"]
            == cp.PAUSE + 1
            and current["updates"] == 10
            and current["tokens"] == old["tokens"] + current["timed_units"]
            and isinstance(before, list)
            and isinstance(after, list)
            and len(before) == cp.PAUSE
            and len(after) == 10 - cp.PAUSE
            and all(cp.identifier(i, 64) for i in before + after)
            and len(set(before + after)) == 10
        )
    except KeyError, TypeError, AttributeError:
        return False


def combined(db: DB, previous: Record | None, current: Record, obs: Record | None) -> Record | None:
    """Compute a rate only for a verified, continuous sequence over both attempts."""
    from . import gpu_plans
    from .gpu_profile import stored

    if not (
        previous and current["purpose"] == "resume" and current["verdict"] == "completed" and obs
    ):
        return None
    try:
        plan = gpu_plans.get(db, current["gpu_plan_id"])
        gpu_plans.check_record(db, plan)
    except Problem, AttributeError, ArithmeticError, KeyError, TypeError, ValueError, IndexError:
        return None
    first = stored(db, previous["run_id"])
    if not first or not all(gpu_meter.qualified(record, plan["grant"]) for record in (first, obs)):
        return None
    old = first["details"]["report"]
    new = obs["details"]["report"]
    ref = current["selection"].get("restore") or {}
    if not (
        previous["verdict"] == "checkpoint_exit"
        and previous["purpose"] == "train"
        and previous["run_id"]
        == current["resume_from_run_id"]
        == current["retry_of"]
        == ref.get("run_id")
        and old["status"] == "checkpoint_exit"
        and new["status"] == "verified"
        and old["checkpoint"]["manifest_hash"]
        == current["manifest_hash"]
        == ref.get("manifest_hash")
        and old["first_update"] == 1
        and old["updates"] == cp.PAUSE
        and old["checkpoint"]["next_update"]
        == new["first_update"]
        == ref.get("next_update")
        == cp.PAUSE + 1
        and new["updates"] == 10
        and old["actual_config"] == new["actual_config"]
        and (not plan["grant"].get("cuda_trial") or loaded(old, new, ref))
        and new["tokens"] == old["tokens"] + new["timed_units"]
        and first["source"] == obs["source"]
        and first["details"]["uuid"] == obs["details"]["uuid"]
        and old["unit"] == new["unit"] == "tokens"
    ):
        return None
    timed = old["timed_ms"] + new["timed_ms"]
    units = old["timed_units"] + new["timed_units"]
    # Only update 1 is warmup. Show the cost of the resumed process's first
    # update separately without removing it from the verified denominator.
    first_ms = next(
        ((end - start) / 1e6 for _, phase, start, end in new.get("edges", []) if phase == "update"),
        None,
    )
    return {
        **({"resume_first_ms": first_ms} if first_ms is not None else {}),
        "source": obs["source"],
        "updates": new["updates"],
        "samples": new["samples"],
        "tokens": new["tokens"],
        "timed_units": units,
        "timed_ms": timed,
        "throughput": units * 1000 / timed,
    }
