"""Manifest and transition checks on opaque synthetic training state."""

import pytest

from airm import gpu_reports, results
from airm.common import Problem, decode, digest, encode, fingerprint, uid
from tests.test_gpu_reports import example_row, simulated_report


def checkpoint_row():
    r = example_row()
    p = r["plan"]
    p["parameters"]["phase"] = "train"
    p["environment"]["research"]["versions"]["numpy"] = "2.5.5"
    p["gpu"].update(
        level="L3",
        purpose="train",
        checkpoint={
            "scope": {
                "gpu_plan_id": uid(),
                "project_id": uid(),
                "revision_id": uid(),
                "content_hash": fingerprint("source"),
                "consent_hash": fingerprint("grant"),
                "environment_hash": fingerprint("host"),
                "profile_hash": fingerprint("profile"),
            },
            "pause_at": 4,
            "restore": None,
        },
    )
    r.update(plan_hash=fingerprint(p), exit_code=75, signal=None)
    return r


def paused(out):
    r = checkpoint_row()
    simulated_report(r, out)
    return r


@pytest.mark.parametrize(
    "damage",
    [
        None,
        "exit",
        "signal",
        "normal",
        "metric",
        "model",
        "extra",
        "temp",
        "old",
        "next",
        "tokens",
        "size",
        "format",
        "version",
        "order",
        "run",
        "scope",
        "plan",
        "hash",
        "state",
        "partial",
        "link",
        "new",
        "over",
        "sequence",
        "load",
    ],
)
def test_t17_manifest_and_cooperative_exit(tmp_path, damage):
    out = tmp_path / "out"
    out.mkdir()
    r = paused(out)
    report = out / "airm-report.json"
    info = decode(report.read_bytes())
    folder = out / "checkpoint-000004"
    manifest = folder / "manifest.json"
    state = folder / "state.json"
    original = results.inventory(out, large=True)[0]
    if damage is None:
        observed = gpu_reports.check(r, out, original)
        cp = observed["checkpoint"]
        assert observed["status"] == "checkpoint_exit" and observed["updates"] == 4
        assert cp == {
            "manifest_hash": digest(manifest.read_bytes()),
            "state_hash": digest(state.read_bytes()),
            "next_update": 5,
            "bytes": state.stat().st_size + manifest.stat().st_size,
        }
        return
    if damage == "exit":
        r["exit_code"] = 0
    elif damage == "signal":
        r["signal"] = 9
    elif damage == "normal":
        info["status"] = "complete"
    elif damage == "metric":
        (out / "metrics.json").write_text("{}")
    elif damage == "model":
        model = {"weights": [1.0] * 4, "ema": [1.0] * 4, "update": 4}
        (out / "model.json").write_text(encode(model))
        info["model_hash"] = fingerprint(model)
    elif damage == "extra":
        (folder / "extra.json").write_text("{}")
    elif damage == "temp":
        manifest.rename(folder / "manifest.tmp")
    elif damage == "old":
        folder.rename(out / "checkpoint-000003")
    elif damage == "state":
        state.write_text("{}")
    elif damage == "partial":
        manifest.write_bytes(manifest.read_bytes()[:-1])
    elif damage == "link":
        state.rename(tmp_path / "moved")
        state.symlink_to(tmp_path / "moved")
    elif damage == "new":
        manifest.rename(folder / "other")
        manifest.write_bytes((folder / "other").read_bytes())
    elif damage == "over":
        state.write_bytes(b"x" * (128 * 1024 + 1))
    elif damage in {"sequence", "load"}:
        steps = out / "airm-steps.jsonl"
        lines = steps.read_text().splitlines()
        index = 3 if damage == "sequence" else 0
        lines[index] = encode(decode(lines[index]) | {"update": 4})
        steps.write_text("\n".join(lines) + "\n")
    else:
        meta = decode(manifest.read_bytes())
        match damage:
            case "next":
                meta["next_update"] = 6
            case "tokens":
                meta["tokens"] += 1
            case "size":
                meta["files"][0]["size"] += 1
            case "format":
                meta["files"][0]["format"] = "unknown"
            case "version":
                meta["framework"]["torch"] = "2.16.1+cu132"
            case "order":
                meta["sampler_hash"] = fingerprint("wrong")
            case "run":
                meta["run_id"] = uid()
            case "scope":
                meta["scope"]["revision_id"] = uid()
            case "plan":
                meta["plan_hash"] = fingerprint("another")
            case "hash":
                meta["files"][0]["sha256"] = fingerprint("other")
            case _:
                raise AssertionError(damage)
        info["checkpoint_manifest"] = fingerprint(meta)
        manifest.write_text(encode(meta))
    if damage != "new":
        report.write_text(encode(info))
    files = original if damage in ("link", "new") else results.inventory(out, large=True)[0]
    with pytest.raises((Problem, OSError)):
        gpu_reports.check(r, out, files)


@pytest.mark.parametrize(
    "damage",
    [
        None,
        "manifest",
        "state",
        "unverified",
        "wrong_restored",
        "duplicate",
        "initial",
        "model",
        "ema",
        "copy",
    ],
)
def test_t17_trial_resume_requires_actual_snapshot_and_next_inputs(tmp_path, damage):
    """Synthetic envelope only. The worker still requires the independent CUDA window."""
    r = checkpoint_row()
    p = r["plan"]
    p["research"]["vram_limit_mib"] = 3072
    p["gpu"].update(cuda_trial="bounded-v1", purpose="resume", ordinal=3)
    previous = uid()
    state = fingerprint("actual")
    original = {"weights_hash": fingerprint("restored w"), "files": [{"sha256": state}]}
    copy = tmp_path / "resume"
    copy.mkdir()
    (copy / "manifest.json").write_text(encode(original))
    manifest = fingerprint(original)
    tmp_path = tmp_path / "out"
    tmp_path.mkdir()
    cp = p["gpu"]["checkpoint"]
    cp.update(
        pause_at=None,
        restore={
            "run_id": previous,
            "plan_hash": fingerprint("first"),
            "manifest_hash": manifest,
            "next_update": 5,
        },
    )
    r.update(plan_hash=fingerprint(p), exit_code=0)
    r["actual"]["device"]["total_bytes"] = 8 << 30
    r["actual"]["resume"] = {"files": {"state.json": state, "manifest.json": manifest}}
    report, steps = simulated_report(r, tmp_path, elapsed=100)
    (tmp_path / "metrics.json").write_text("{}")
    data = r["actual"]["resume"]["files"]
    edges = [[0, "ready", 5, 10]]
    for step in steps:
        start = edges[-1][-1] + 100
        edges.append([step["seq"], step["phase"], start, start + 100000000])
    report.update(
        initial_hash=fingerprint("restored w"),
        input_hashes=[fingerprint(i) for i in range(5, 11)],
        edges=edges,
        allocator_b=2048 << 20,
        restored_state_hash=state,
    )
    if damage == "manifest":
        data["manifest.json"] = fingerprint("replaced")
    elif damage == "state":
        data["state.json"] = fingerprint("replaced")
    elif damage == "unverified":
        del report["restored_state_hash"]
    elif damage == "wrong_restored":
        report["restored_state_hash"] = fingerprint("replaced")
    elif damage == "initial":
        report["initial_hash"] = fingerprint("not the saved weight")
    elif damage == "copy":
        (copy / "manifest.json").write_text(encode(original | {"extra": True}))
    elif damage in ("model", "ema"):
        model = decode((tmp_path / "model.json").read_bytes())
        model["weights" if damage == "model" else "ema"][1] = 1.0
        (tmp_path / "model.json").write_text(encode(model))
        report["model_hash"] = fingerprint(model)
    elif damage == "duplicate":
        report["input_hashes"][-1] = report["input_hashes"][0]
    (tmp_path / "airm-report.json").write_text(encode(report))
    files, _ = results.inventory(tmp_path, large=True)
    if damage:
        with pytest.raises(Problem):
            gpu_reports.check(r, tmp_path, files)
        return
    checked = gpu_reports.check(r, tmp_path, files)
    assert checked["restored_state_hash"] == state
    assert checked["first_update"] == 5 and checked["updates"] == 10
    assert len(checked["input_hashes"]) == 6


@pytest.mark.parametrize(
    "change",
    [
        "valid",
        "duplicate",
        "missing",
        "modified",
        "wrong_state",
        "stale",
        "no_prior",
        "weights",
        "missing_digest",
    ],
)
def test_t17_recheck_the_loaded_prefix_before_marking_resume_complete(change, monkeypatch):
    from typing import cast

    from airm import gpu_profile, gpu_queue
    from airm.db import DB

    tags = checkpoint_row()["plan"]["gpu"]
    src = {"run_id": uid(), "manifest_hash": fingerprint("manifest"), "next_update": 5}
    tags.update(purpose="resume", cuda_trial="bounded-v1")
    tags["checkpoint"].update(pause_at=None, restore=src)
    r = {"plan": {"gpu": tags}}
    old = {
        "checkpoint": src | {"state_hash": fingerprint("state"), "weights_hash": fingerprint("w")},
        "status": "checkpoint_exit",
        "input_hashes": [fingerprint(i) for i in range(4)],
        "updates": 4,
        "first_update": 1,
        "tokens": 35,
        "actual_config": {"pair": [1, 16]},
    }
    current = {
        "restored_state_hash": old["checkpoint"]["state_hash"],
        "initial_hash": fingerprint("w"),
        "status": "verified",
        "input_hashes": [fingerprint(i) for i in range(4, 10)],
        "updates": 10,
        "first_update": 5,
        "tokens": 95,
        "timed_units": 60,
        "actual_config": {"pair": [1, 16]},
    }
    if change == "duplicate":
        current["input_hashes"][0] = old["input_hashes"][-1]
    if change == "missing":
        current["input_hashes"].pop()
    if change == "modified":
        current["tokens"] = 96
    if change == "weights":
        current["initial_hash"] = fingerprint("other")
    if change == "missing_digest":
        del old["checkpoint"]["weights_hash"]
    if change == "wrong_state":
        current["restored_state_hash"] = fingerprint("another")
    if change == "stale":
        src["manifest_hash"] = fingerprint("another")
    monkeypatch.setattr(
        gpu_profile,
        "stored",
        lambda db, key: (
            {"details": {"report": old}} if key == src["run_id"] and change != "no_prior" else None
        ),
    )
    gpu_queue.match_probes(cast(DB, None), r, {"details": {"report": current}})
    if change == "valid":
        assert current["status"] == "verified"
    else:
        assert current["status"] == "unverified" and current["reason"] == "gpu_checkpoint"
