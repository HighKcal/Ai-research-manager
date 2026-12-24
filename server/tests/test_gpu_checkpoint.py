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
