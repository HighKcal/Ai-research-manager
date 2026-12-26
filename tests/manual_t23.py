"""Manual T23. Both modes read the real GPU. Only --run-four-in starts a worker."""

import argparse
import itertools
import os
import shutil
import time
from pathlib import Path

from conftest import Services
from manual_cuda import finish
from t23_observer import capture, preflight
from t23_workloads import MIB, MIN_FREE, RAM, SOURCE, TIMEOUT, UPDATES, VRAM, case, project_spec

from airm import units
from airm.catalog import register_root
from airm.common import PLATFORM, Record, decode, digest, encode, require
from airm.db import overlaps
from airm.jobs import run_row, slot
from airm.worker import exclusive_worker
from tests.support import API, Lab, integration_turn, make_lab


def save(path: Path, record: Record):
    with path.open("x") as f:
        f.write(encode(record) + "\n")


def project(lab: Lab, kind: str, venv: Path, uuid: str) -> Record:
    root = lab.path / kind
    root.mkdir(mode=0o700)
    shutil.copyfile(SOURCE, root / SOURCE.name)
    spec = project_spec(kind, root, venv, uuid)
    pid = lab.pc.register(register_root(lab.store, spec))
    rid = lab.pc.revision(pid)
    p = lab.pc.view(pid)["project"]
    c = case(kind)
    profile = lab.pc.post(
        f"/projects/{pid}/gpu-profiles",
        p["version"],
        scope_hash=p["scope_hash"],
        revision_id=rid,
        spec=c["profile"],
        code=201,
    )
    return c | {"project_id": pid, "revision_id": rid, "profile_id": profile["profile_id"]}


def select(lab: Lab, c: Record, baseline: str | None, label: str) -> str:
    pid, profile = c["project_id"], c["profile_id"]
    p = lab.pc.view(pid)["project"]
    full, small = c["profile"]["pairs"]
    original = {
        "device": "gpu",
        "seed": c["seed"],
        "revision_id": c["revision_id"],
        "name": label,
        "form_version": 1,
        "parameters": {"mb": full[0], "ga": 1},
        "baseline": baseline,
    }
    reply = lab.pc.client.post(
        API + f"/projects/{pid}/gpu-preview",
        json={
            "project_version": p["version"],
            "scope_hash": p["scope_hash"],
            "condition": original,
            "profile_id": profile,
            "policy": c["policy"],
        },
    )
    require(reply.status_code == 200, "preview_failed")
    view = reply.json()
    save(lab.path / f"{label}.preview.json", view)
    require(
        view["level"] == "L1"
        and view["availability"] == "available"
        and view["budget"]["source"] == "measured"
        and view["budget"]["capacity_b"] == VRAM * MIB
        and [item["pair"] for item in view["candidates"]] == [full, small]
        and all(item["eligible"] for item in view["candidates"]),
        "unavailable",
    )
    base, candidate = view["candidates"]
    require(
        view["recommended_id"] == candidate["candidate_id"]
        and base["differences"] == {}
        and candidate["differences"] == {"mb": [full[0], small[0]], "ga": [1, 4]},
        "wrong_recommendation",
    )
    selected = candidate if baseline else base
    receipt = lab.pc.post(
        f"/projects/{pid}/batches",
        p["version"],
        scope_hash=p["scope_hash"],
        title=label,
        conditions=[selected["condition"]],
        gpu_choices=[
            {
                "position": 1,
                "profile_id": profile,
                "original_condition": original,
                "preview_hash": view["preview_hash"],
                "selected_candidate_id": selected["candidate_id"],
                "policy": c["policy"],
            }
        ],
        code=201,
    )
    (key,) = receipt["run_ids"]
    return key


def check_queue(lab: Lab, key: str, c: Record, baseline: str | None, uuid: str, site: str):
    with lab.store.tx() as db:
        require(not slot(db)["run_id"], "slot_busy")
        pending = list(
            db.execute("SELECT run_id FROM runs WHERE state NOT IN ('succeeded','cancelled')")
        )
        require([r["run_id"] for r in pending] == [key], "unexpected_queue")
    r = lab.pc.get("/runs/" + key)
    plan = r["plan"]
    settings = plan["research"]
    pair = c["profile"]["pairs"][int(bool(baseline))]
    mb, ga = pair
    basis = r["gpu_choice"]["basis"]
    runtime = plan["environment"]["research"]
    require(
        r["state"] == "queued"
        and not r["consumed_at"]
        and not r["retry_of"]
        and r["baseline_id"] == baseline
        and r["device"] == "gpu"
        and r["revision_id"] == c["revision_id"]
        and r["project_id"] == c["project_id"]
        and r["gpu_choice"]["profile_id"] == c["profile_id"]
        and r["gpu_choice"]["selected_hash"] == r["plan_hash"]
        and basis["selected"]["pair"] == pair
        and basis["selected"]["eligible"]
        and basis["policy"]["mode"] == "recommend"
        and (basis["recommended_id"] == basis["selected"]["candidate_id"]) == bool(baseline)
        and plan["gpu_uuid"] == uuid
        and not plan.get("gpu")
        and plan["min_vram_mib"] == settings["min_vram_mib"] == MIN_FREE
        and settings["timeout_s"] == TIMEOUT
        and settings["vram_limit_mib"] == VRAM
        and settings["memory_limit_mib"] == RAM
        and settings["sharing"] == "available"
        and plan["seed"] == c["seed"]
        and plan["parameters"] == {"mb": mb, "ga": ga}
        and plan["argv"]
        == [
            runtime["python"],
            "-SBu",
            "/code/t23.py",
            "--model",
            c["kind"],
            "--updates",
            str(UPDATES),
            "--mb",
            str(mb),
            "--ga",
            str(ga),
        ]
        and runtime["versions"]["torch"] == "2.16.0+cu132"
        and runtime["site_hash"] == site
        and (lab.store.root / "snapshots" / c["revision_id"] / "code" / SOURCE.name).read_bytes()
        == SOURCE.read_bytes(),
        "wrong_trial_scope",
    )
    print(
        r["name"],
        key[:8],
        "approved pair",
        pair,
        "floor MiB",
        round(basis["selected"]["memory"]["floor_b"] / MIB, 3),
        flush=True,
    )
    return r


def idle():
    with exclusive_worker():
        require(not units.units(), "other_service")


def exercise(directory: Path, live: bool, venv: Path, uuid: str, site: str):
    require(
        __debug__
        and directory.is_absolute()
        and directory.resolve() == directory
        and not directory.exists()
        and not overlaps(directory, PLATFORM)
        and not overlaps(directory, venv)
        and venv.resolve() == venv
        and venv.is_dir(),
        "trial_paths",
    )
    idle()
    started = time.monotonic_ns()
    directory.mkdir(mode=0o700)
    save(
        directory / "start.json",
        {
            "live": live,
            "source_hash": digest(SOURCE.read_bytes()),
            "start_ns": started,
            "utc_ns": time.time_ns(),
            "site_hash": site,
            "uuid": uuid,
        },
    )
    save(directory / "load.json", preflight(directory, uuid))
    lab = make_lab(directory)
    keys = []
    try:
        for kind in ("cnn", "transformer"):
            registered = time.monotonic_ns()
            c = project(lab, kind, venv, uuid)
            save(
                directory / (kind + ".json"),
                c | {"register_ns": registered, "ready_ns": time.monotonic_ns()},
            )
            baseline = None
            for arm in ("baseline", "recommended"):
                require(len(keys) < 4, "trial_count")
                label = f"{kind}-{arm}"
                timing = {"request_ns": time.monotonic_ns()}
                key = select(lab, c, baseline, label)
                keys.append(key)
                timing["receipt_ns"] = time.monotonic_ns()
                row = check_queue(lab, key, c, baseline, uuid, site)
                if live:
                    require(
                        time.monotonic_ns() - started < (1200 - TIMEOUT) * 10**9, "trial_budget"
                    )
                    launch(lab, key, uuid, label, timing)
                else:
                    lab.pc.post(f"/runs/{key}/cancel", row["version"])
                if not baseline:
                    baseline = key
    finally:
        finish(lab)
    idle()
    with lab.store.tx() as db:
        rows = [run_row(db, key) for key in keys]
        require(not slot(db)["run_id"] and len(set(keys)) == 4, "trial_count")
    if live:
        require(
            len({r["invocation"] for r in rows}) == 4
            and all(a["ended_ns"] <= b["started_ns"] for a, b in itertools.pairwise(rows)),
            "trial_overlap",
        )
    else:
        require(
            all(r["state"] == "cancelled" and not r["consumed_at"] for r in rows)
            and not list((lab.store.root / "runs").iterdir()),
            "unexpected_execution",
        )
    save(directory / "end.json", {"keys": keys, "end_ns": time.monotonic_ns()})
    print(
        "4 runs, 1 slot, all cleaned" if live else "4 forms cancelled, no worker or starts",
        flush=True,
    )


def launch(lab: Lab, key: str, uuid: str, label: str, timing: Record):
    idle()
    services = Services(lab.store.root)
    try:
        capture(lab, key, uuid, label, services, timing)
    finally:
        save(lab.path / (label + ".timing.json"), timing | {"run_id": key})
    idle()
    r = lab.pc.get("/runs/" + key)
    print(label, r["state"], r["reason"], r["collection"], r["collection_reason"], flush=True)
    root = lab.store.root / "runs" / key
    start = decode((root / "start.json").read_bytes())
    end = decode((root / "end.json").read_bytes())
    identity = ("run_id", "boot", "invocation")
    require(
        all(start[k] == r[k] for k in (*identity, "pid", "ns_pid", "pid_ticks", "started_ns"))
        and all(end[k] == r[k] for k in (*identity, "ended_ns", "exit_code"))
        and end["guard"] is None
        and r["consumed_at"] <= r["started_at"] <= r["ended_at"]
        and r["state"] == "succeeded"
        and r["exit_code"] == 0
        and r["collection"] == "valid"
        and r["cleaned_at"]
        and r["released_at"]
        and r["consumed_at"]
        and r["metrics"]["source"] == "measured"
        and r["actual_revision_id"] == r["revision_id"]
        and r["actual"]["argv"] == r["plan"]["argv"]
        and r["actual"]["environment"] == r["plan"]["environment"]
        and r["actual"]["env"]["AIRM_BACKEND"] == "cuda"
        and r["actual"]["device"]["uuid"] == uuid
        and r["invocation"] == r["unit_result"]["InvocationID"]
        and any(x["state"] == "running" for x in r["history"])
        and 0 < r["ended_ns"] - r["started_ns"] <= TIMEOUT * 10**9
        and r["gpu_summary"]["source"] == "measured"
        and r["gpu_summary"]["run_peak_b"] > 0,
        "trial_failed",
    )
    folder = root / "out"
    data = decode((folder / "t23.json").read_bytes())
    require(
        data["run_id"] == key
        and data["pid"] == r["ns_pid"]
        and data["seed"] == r["plan"]["seed"]
        and data["pair"] == r["gpu_choice"]["basis"]["selected"]["pair"]
        and data["backend"] == "cuda"
        and data["initial_hash"] != data["final_hash"]
        and data["checkpoint_hash"] == digest((folder / "weights.npz").read_bytes())
        and len(data["steps"]) == UPDATES
        and data["valid_count"] == r["metrics"]["denominator"]
        and data["val_loss"] == r["metrics"]["value"] < data["initial_loss"],
        "bad_training_result",
    )
    save(lab.path / (label + ".checked.json"), {"run_id": key, "checked_ns": time.monotonic_ns()})
    print(
        label,
        "G1",
        r["gpu_summary"]["quality"],
        "run MiB",
        round(r["gpu_summary"]["run_peak_b"] / MIB, 2),
        "loss",
        data["val_loss"],
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-in", type=Path, help="test real preview and queue, no worker")
    mode.add_argument(
        "--run-four-in", type=Path, help="four real starts, separate consent required"
    )
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--site-hash", required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    with integration_turn(0):
        exercise(
            args.check_in or args.run_four_in,
            bool(args.run_four_in),
            args.venv,
            args.gpu_uuid,
            args.site_hash,
        )
