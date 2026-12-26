"""Read back the disposable CUDA trial. This module never starts or selects a run."""

import itertools
import math

from manual_t23 import save
from t23_workloads import MIB

from airm import gpu_meter
from airm.common import Record, decode, digest, fingerprint, require
from tests.support import Lab

TIMEOUT = 40
PAIRS = [[1, 16], [16, 1]]
SEED = 123


def verify_allocator(lab: Lab, runs: list[Record]):
    first, large, failed, retry = runs
    reports = [r["gpu_summary"]["details"]["report"] for r in runs]
    details = failed["gpu_summary"]["details"]
    a, b, fault, last = reports
    cooldown_ms = retry["started_at"] - failed["cleaned_at"]
    require(
        [r["plan"]["gpu"]["purpose"] for r in runs] == ["probe", "probe", "train", "retry"]
        and [rep["actual_config"]["pair"] for rep in reports]
        == [PAIRS[0], PAIRS[1], PAIRS[1], PAIRS[0]]
        and [rep["input_buffer"]["ooms_after"] for rep in reports] == [0, 0, 1, 0]
        and all(rep["input_buffer"]["ooms_before"] == 0 for rep in reports)
        and [rep["input_buffer"]["request_b"] // MIB for rep in reports] == [16, 256, 256, 16]
        and [rep["allocator_b"] // MIB for rep in reports] == [2048, 2048, 128, 128]
        and details["failure"]["class"] == "cuda_oom_confirmed"
        and details["failure"]["allocator_test"] is True
        and details["failure"]["reducible"] is True
        and details["events_complete"]
        and details["memory_events"] == {"oom": 0, "oom_kill": 0}
        and fault["failure"]["free_b"] >= 1024 * MIB
        and fault["failure"]["phase"] == "input"
        and fault["failure"]["last_update"] == 1
        and not failed["metrics"]
        and (lab.store.root / "runs" / failed["run_id"] / "stderr").read_bytes()
        == b"AIRM: torch.cuda.OutOfMemoryError\n"
        and retry["retry_of"] == failed["run_id"]
        and cooldown_ms >= 30000
        and len({rep["initial_hash"] for rep in reports}) == 1
        and a["input_hashes"] == b["input_hashes"] == last["input_hashes"][:3]
        and fault["input_hashes"] == last["input_hashes"][:2]
        and len(last["input_hashes"]) == 10
        and last["tokens"] == 1349
        and last["samples"] == 160
        and first["run_id"] != large["run_id"],
        "trial_allocator",
    )
    save(
        lab.path / "allocator-proof.json",
        {
            "cooldown_ms": cooldown_ms,
            "failure": details["failure"],
            "free_b": fault["failure"]["free_b"],
            "counters": [r["input_buffer"] for r in reports],
            "retry_of": retry["retry_of"],
            "restart": retry["run_id"],
            "mse": retry["metrics"]["value"],
        },
    )


def verify(lab: Lab, key: str, name: str, cap: int, site: str, uuid: str) -> str:
    plan = lab.pc.get("/gpu-plans/" + key)
    save(lab.path / (name + ".result.json"), plan)
    require(plan["state"] == "completed" and plan["issued"] == cap, "trial_incomplete")
    require(
        len([h for h in plan["history"] if h["actor_kind"] == "user" and h["state"] == "pending"])
        == 1,
        "trial_accept",
    )
    runs = []
    restore = name in ("checkpoint", "save")
    for a in plan["attempts"]:
        r = lab.pc.get("/runs/" + a["run_id"])
        runs.append(r)
        p, actual = r["plan"], r["actual"]
        folder = lab.store.root / "runs" / r["run_id"]
        tag = p["gpu"]
        phase = "probe" if a["purpose"] == "probe" else "train"
        g = r["gpu_summary"]
        report = g["details"]["report"]
        pair = a["selection"]["pair"]
        m, ga = pair
        denied = name == "allocator" and a["purpose"] == "train"
        paused = restore and a["purpose"] == "train"
        code = 75 if paused else int(denied)
        require(
            a["verdict"]
            == (
                "failed"
                if denied
                else "checkpoint_exit"
                if paused
                else "passed"
                if phase == "probe"
                else "completed"
            )
            and r["state"] == ("failed" if code else "succeeded")
            and r["exit_code"] == code
            and r["collection"] == ("missing" if code else None if phase == "probe" else "valid")
            and bool(r["retry_of"]) == (a["purpose"] in ("retry", "resume"))
            and tag["purpose"] == a["purpose"]
            and tag.get("allocator_test") == plan["grant"].get("allocator_test")
            and r["released_at"]
            and r["cleaned_at"]
            and r["actual_revision_id"] == r["revision_id"] == plan["revision_id"]
            and tag["gpu_plan_id"] == key
            and tag["ordinal"] == a["ordinal"]
            and tag["candidate_hash"] == a["candidate_hash"] == a["selection"]["candidate_id"]
            and tag["consent_hash"] == plan["consent_hash"]
            and fingerprint(a["selection"]) == tag["prediction_hash"] == a["prediction_hash"]
            and r["invocation"] == r["unit_result"]["InvocationID"]
            and p["parameters"] == {"mb": m, "ga": ga, "phase": phase}
            and pair in plan["pairs"]
            and int(p["seed"]) == SEED
            and actual["argv"]
            == p["argv"]
            == [
                p["environment"]["research"]["python"],
                "-SBu",
                "/code/adapter.py",
                "--mb",
                str(m),
                "--ga",
                str(ga),
                "--phase",
                phase,
            ]
            and actual["environment"] == p["environment"]
            and actual["environment"]["research"]["site_hash"] == site
            and actual["env"]["AIRM_BACKEND"] == "cuda"
            and actual["device"]["uuid"] == uuid
            and len(actual["cuda_preflight"]["readings"]) == 5
            and g["source"] == "measured"
            and g["run_peak_b"] > 0
            and g["details"]["cuda_window"]["quality"] == "complete"
            and report["actual_config"]["pair"] == pair
            and report["updates"]
            == (1 if denied else 4 if paused else 3 if phase == "probe" else 10)
            and report["status"]
            == ("failed" if denied else "checkpoint_exit" if paused else "verified")
            and (denied or report["throughput"] > 0)
            and 0 < r["ended_ns"] - r["started_ns"] <= TIMEOUT * 10**9
            and digest((folder / "resources.jsonl").read_bytes()) == g["trace_hash"]
            and all(
                digest((folder / n).read_bytes()) == h
                for n, h in gpu_meter.execution_hashes(r).items()
            )
            and decode((folder / "start.json").read_bytes())["started_ns"] == r["started_ns"]
            and decode((folder / "end.json").read_bytes())["ended_ns"] == r["ended_ns"],
            "trial_evidence",
        )
    if name == "allocator":
        verify_allocator(lab, runs)
    if name in ("save", "shrink"):
        verify_control(lab, runs[-2 if restore else -1], restore)
    main = runs[-1]
    if restore:
        last = plan["attempts"][-1]
        combined = last["measurement"]["combined"]
        require(
            last["resume_from_run_id"] == main["retry_of"] == runs[-2]["run_id"]
            and last["manifest_hash"]
            == runs[-2]["gpu_summary"]["details"]["report"]["checkpoint"]["manifest_hash"]
            and combined
            and combined["source"] == "measured"
            and combined["tokens"] == 1349
            and combined["updates"] == 10
            and combined["samples"] == 160
            and combined["timed_units"]
            == sum(r["gpu_summary"]["details"]["report"]["timed_units"] for r in runs[-2:]),
            "trial_continuity",
        )
    chosen = plan["attempts"][-2 if restore else -1]["selection"]
    require(
        main["plan"]["gpu"]["purpose"]
        == ("retry" if name == "allocator" else "resume" if restore else "train")
        and main["metrics"]["source"] == "measured"
        and len({r["invocation"] for r in runs}) == len({r["batch_id"] for r in runs}) == cap
        and all(a["ended_ns"] <= b["started_ns"] for a, b in itertools.pairwise(runs))
        and (
            cap == 1
            or any(
                r["run_id"] == chosen["prediction"]["probe_id"]
                and r["plan"]["gpu"]["candidate_hash"] == chosen["candidate_id"]
                for r in runs[:-1]
            )
        ),
        "trial_choice",
    )
    return main["run_id"]


def checkpoint_state(lab: Lab, row: Record) -> Record:
    """Read only the known, bounded synthetic JSON fixture; no user checkpoints."""
    key = row["run_id"]
    report = row["gpu_summary"]["details"]["report"]
    proof = report["checkpoint"]
    update = report["updates"]
    folder = lab.store.root / "runs" / key / "out" / f"checkpoint-{update:06d}"
    raw = (folder / "state.json").read_bytes()
    manifest = (folder / "manifest.json").read_bytes()
    require(
        0 < len(raw) <= 131072
        and 0 < len(manifest) <= 16384
        and digest(raw) == proof["state_hash"]
        and digest(manifest) == proof["manifest_hash"],
        "trial_checkpoint",
    )
    state, info = decode(raw), decode(manifest)
    require(
        info["run_id"] == key
        and info["plan_hash"] == row["plan_hash"]
        and info["update"] == update
        and info["next_update"] == update + 1
        and info["tokens"] == state["tokens"] == report["tokens"]
        and info["files"][0]["sha256"] == proof["state_hash"]
        and info["sampler_hash"] == fingerprint(state["sampler"])
        and info["weights_hash"] == fingerprint(state["weights"])
        and info["ema_hash"] == fingerprint(state["ema"])
        and state["sampler"]["cursor"] == report["samples"]
        and state["scheduler"] == {"completed": update, "next_lr": 0.03 / (update + 1)}
        and state["pending_gradients"] == 0
        and state["scaler"] is None
        and set(state["rng"]) == {"python", "numpy", "cuda", "cpu"}
        and all(state["rng"].values())
        and set(state["optimizer"]) == {"velocity"},
        "trial_checkpoint",
    )
    if update == 10:
        exported = decode((folder.parent / "model.json").read_bytes())
        require(
            fingerprint(exported) == report["model_hash"]
            and exported == {"weights": state["weights"], "ema": state["ema"], "update": update},
            "trial_export",
        )
    return state


def prefix(lab: Lab, row: Record, baseline: str, steps: list[Record]):
    """Reassemble work without equating a copy digest with a successful load."""
    key = row["run_id"]
    report = row["gpu_summary"]["details"]["report"]
    previous = lab.pc.get("/runs/" + row["retry_of"])
    initial = previous["gpu_summary"]["details"]["report"]
    before = checkpoint_state(lab, previous)
    carried = checkpoint_state(lab, row)
    continuous = checkpoint_state(lab, lab.pc.get("/runs/" + baseline))
    original = lab.store.root / "runs" / previous["run_id"] / "out" / "checkpoint-000004"
    copy = lab.store.root / "runs" / key / "resume"
    require({p.name for p in copy.iterdir()} == {"manifest.json", "state.json"}, "trial_copy")
    for name in ("manifest.json", "state.json"):
        current = copy / name
        require(
            current.is_file()
            and not current.is_symlink()
            and not current.samefile(original / name)
            and current.stat().st_mode & 0o222 == 0
            and (original / name).read_bytes() == current.read_bytes()
            and digest(current.read_bytes()) == row["actual"]["resume"]["files"][name],
            "trial_copy",
        )
    raw = (original.parent / "airm-steps.jsonl").read_bytes()
    prior = [s for s in map(decode, raw.splitlines()) if s["optimizer_applied"]]
    require(
        previous["exit_code"] == 75
        and previous["cleaned_at"] <= row["started_at"]
        and digest(raw) == initial["steps_hash"]
        and initial["status"] == "checkpoint_exit"
        and report["first_update"] == 5
        and initial["checkpoint"]["state_hash"]
        == report["restored_state_hash"]
        == fingerprint(before)
        and fingerprint(before["weights"]) == report["initial_hash"]
        and before["sampler"]["cursor"] == 64
        and before["sampler"]["next_sample"] == continuous["sampler"]["order"][64]
        and before["sampler"]["order"] == continuous["sampler"]["order"]
        and steps[0]["sample_hash"] == fingerprint(continuous["sampler"]["order"][64:80])
        and [v["update"] for v in prior] == [1, 2, 3, 4]
        and [v["update"] for v in steps] == [5, 6, 7, 8, 9, 10]
        and report["tokens"] == initial["tokens"] + sum(s["valid_units"] for s in steps)
        and all(
            continuous[k] == carried[k]
            for k in ("sampler", "config", "scheduler", "rng", "tokens", "segments")
        )
        and all(
            close(x, y)
            for k in ("weights", "ema", "optimizer")
            for x, y in zip(
                continuous[k] if k != "optimizer" else continuous[k]["velocity"],
                carried[k] if k != "optimizer" else carried[k]["velocity"],
                strict=True,
            )
        ),
        "trial_restore",
    )
    save(
        lab.path / "continuity.json",
        {
            "initial_updates": len(prior),
            "next": steps[0]["update"],
            "restored_state": report["restored_state_hash"],
            "copied_files": row["actual"]["resume"]["files"],
            "prior_tokens": initial["tokens"],
            "total_tokens": report["tokens"],
            "identical_final_state": continuous == carried,
            "identical_rng": continuous["rng"] == carried["rng"],
        },
    )
    return prior + steps, initial["input_hashes"] + report["input_hashes"], initial["initial_hash"]


def quality(lab: Lab, baseline: str, selected: str):
    """Check both full programs independently of eligibility and product grading."""
    comparison = lab.pc.get(f"/compare?baseline_id={baseline}&target_id={selected}&metric=mse")
    save(lab.path / "comparison.json", comparison)
    require(
        comparison["base"]["run_id"] == baseline
        and comparison["target"]["run_id"] == selected
        and comparison["target"]["baseline_id"] == baseline
        and comparison["hypothesis"] == "unjudged"
        and comparison["comparability"] in ("controlled", "qualified")
        and comparison["delta"] is not None
        and comparison["reason"] is None,
        "trial_comparison",
    )
    values = []
    for key in (baseline, selected):
        row = lab.pc.get("/runs/" + key)
        report = row["gpu_summary"]["details"]["report"]
        out = lab.store.root / "runs" / key / "out"
        stages = (out / "airm-steps.jsonl").read_bytes()
        model = decode((out / "model.json").read_bytes())
        steps = [s for s in map(decode, stages.splitlines()) if s["optimizer_applied"]]
        inputs, initial = report["input_hashes"], report["initial_hash"]
        if report.get("purpose") == "resume":
            steps, inputs, initial = prefix(lab, row, baseline, steps)
        # A separate implementation of the fixed validation set in double precision.
        error = [v - t for v, t in zip(model["weights"], [0.5, -0.2, 0.7, 1.2], strict=True)]
        score = (
            math.fsum(
                math.fsum(w * math.sin(i * 4 + j) for j, w in enumerate(error)) ** 2
                for i in range(256)
            )
            / 256
        )
        require(
            digest(stages) == report["steps_hash"]
            and fingerprint(model) == report["model_hash"]
            and len(steps) == len(inputs) == 10
            and initial
            and report["samples"] == 160
            and report["tokens"] == sum(s["valid_units"] for s in steps)
            and report["actual_config"]["effective_batch"] == 16
            and row["metrics"]["denominator"] == 256
            and close(score, row["metrics"]["value"]),
            "trial_measure",
        )
        values.append(
            {
                "initial": initial,
                "inputs": inputs,
                "work": [
                    [s["update"], s["sample_hash"], s["valid_units"], s["shape_bucket"]]
                    for s in steps
                ],
                "config": {k: v for k, v in report["actual_config"].items() if k != "pair"},
                "weights": model["weights"],
                "ema": model["ema"],
                "mse": [row["metrics"]["value"]],
                "reference_mse": [score],
                "loss": [s["loss"] for s in steps],
            }
        )
    save(lab.path / "quality.json", {"values": values, "abs": 1e-5, "rel": 1e-5})
    left, right = values
    require(
        all(left[k] == right[k] for k in ("initial", "inputs", "work", "config"))
        and all(
            close(a, b)
            for k in ("weights", "ema", "mse", "reference_mse", "loss")
            for a, b in zip(left[k], right[k], strict=True)
        ),
        "trial_quality",
    )


def close(a: float, b: float):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-5)


def verify_control(lab: Lab, row: Record, stop: bool):
    """Cross-check the trial reserve against raw samples and exported work, not real OOM."""
    tag = row["plan"]["gpu"]
    target = tag["online"]
    action = "save_and_exit" if stop else "shrink_next"
    root = lab.store.root / "runs" / row["run_id"]
    details = row["gpu_summary"]["details"]
    report = details["report"]
    control = report["control"]
    trigger = details["cuda_window"]["control_trigger"]
    n = trigger["update"]
    command = (root / "control" / "request.json").read_bytes()
    steps = list(map(decode, (root / "out" / "airm-steps.jsonl").read_bytes().splitlines()))
    receipts = [s for s in steps if "control" in s]
    require(
        decode(row["actual"]["env"]["AIRM_GPU_SPEC"])["online"] == target
        and report["cuda_control"] == target["cuda_control"] == "trial_reserve"
        and target["source"] == "measured"
        and target["headroom_b"] == 8192 * MIB
        and decode(command)
        == {
            "run_id": row["run_id"],
            "plan_hash": row["plan_hash"],
            "seq": 1,
            "action": action,
            "valid_until_update": 4 if stop else 9,
            "candidate_id": target["candidate_id"],
        }
        and len(receipts) == 1
        and control
        == {
            "state": "applied",
            "action": action,
            "request_hash": digest(command),
            "ack": receipts[0]["control"],
            "received_ns": receipts[0]["received_ns"],
        }
        and control["ack"]
        == {"seq": 1, "after_update": n, "applied_update": n if stop else n + 1, "reason": None}
        and (n == 4 if stop else 1 <= n < 10)
        and steps[n + 1] == receipts[0]
        and steps[n]["optimizer_applied"]
        and steps[n]["update"] == n
        and receipts[0]["phase"] == ("checkpoint" if stop else "update")
        and trigger["observed_ns"] <= control["received_ns"] <= report["edges"][n + 2][2]
        and control["received_ns"] < target["deadline_ns"]
        and 0 <= control["received_ns"] - report["edges"][n + 1][3] <= 1_500_000_000,
        "trial_ack",
    )
    stream = list(map(decode, (root / "resources.jsonl").read_bytes().splitlines()))
    end = next(i for i, s in enumerate(stream) if s["meter"]["ended_ns"] == trigger["observed_ns"])
    evidence = stream[end - 2 : end + 1]
    require(
        len(evidence) == 3
        and all(
            s["meter"]["member"]
            and not s["errors"]
            and set(s["gpu"]["run_vram_bytes"]) == {str(row["pid"])}
            and s["gpu"]["source"] == "measured"
            and 1024 * MIB <= s["gpu"]["free_bytes"] < 8192 * MIB
            for s in evidence
        )
        and trigger["samples"]
        == [
            [
                s["mono_ns"],
                s["meter"]["ended_ns"],
                sum(s["gpu"]["run_vram_bytes"].values()),
                s["gpu"]["free_bytes"],
            ]
            for s in evidence
        ]
        and evidence[-1]["meter"]["edge"] == report["edges"][n + 1],
        "trial_pressure",
    )
    applied = [s for s in steps if s["optimizer_applied"]]
    pairs = [[s["micro"], s["accum"]] for s in applied]
    require(
        [s["update"] for s in applied] == list(range(1, len(applied) + 1))
        and pairs == ([PAIRS[0]] * 4 if stop else [PAIRS[1]] * n + [PAIRS[0]] * (10 - n))
        and sum(s["valid_units"] for s in applied) == report["tokens"]
        and (
            stop
            or (
                report["tokens"] == 1349
                and report["samples"] == 160
                and sum(v["updates"] for v in report["segment_work"]) == 10
            )
        ),
        "trial_segments",
    )
    save(
        lab.path / "control-proof.json",
        {
            "trigger": trigger,
            "receipt": control,
            "applied_pairs": pairs,
            "updates": len(applied),
            "tokens": report["tokens"],
        },
    )
