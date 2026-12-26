"""T18. There is only one command and one legal acknowledgement transition."""

import pytest

from airm import gpu_boundary, gpu_reports, results
from airm.common import Problem, encode, fingerprint
from airm.files import atomic
from tests.test_gpu_checkpoint import checkpoint_row
from tests.test_gpu_reports import simulated_report


def training(save=False):
    row = checkpoint_row()
    row["exit_code"] = 75 if save else 0
    p = row["plan"]
    p["gpu"]["checkpoint"]["pause_at"] = None
    p["gpu"]["online"] = {
        "source": "simulated",
        "action": "save_and_exit" if save else "shrink_next",
        "candidate_id": fingerprint("allowed"),
        "pair": [4, 4] if save else [2, 8],
        "headroom_b": 768 << 20,
        "valid_until_update": 4 if save else 9,
    }
    row.update(plan_hash=fingerprint(p), ended_ns=20_000_000_001)
    return row


@pytest.mark.parametrize(
    "change",
    [
        {"pair": [4, 4]},
        {"pair": [2, 4]},
        {"pair": [True, 16]},
        {"pair": [8, 2]},
        {"action": "save_and_exit"},
        {"action": "grow"},
        {"headroom_b": 0},
        {"valid_until_update": 9.0},
        {"valid_until_update": 10},
        {"candidate_id": "old"},
        {"source": "measured"},
        {"unexpected": True},
    ],
)
def test_t18_only_approved_control_contract(change):
    row = training()
    row["plan"]["gpu"]["online"].update(change)
    row["plan_hash"] = fingerprint(row["plan"])
    with pytest.raises(Problem, match="gpu_boundary"):
        gpu_reports.spec(row)


@pytest.mark.parametrize(
    "damage",
    [
        None,
        "late",
        "early",
        "repeat",
        "misplaced",
        "pair",
        "load",
        "seq",
        "unconfirmed",
        "prefix",
        "trailing",
        "segments",
        "sample",
        "no_request",
        "malformed",
        "measured",
        "timing_early",
        "timing_late",
        "timing_type",
    ],
)
def test_t18_full_evidence_required(tmp_path, damage):
    row = training()
    out = tmp_path / "out"
    out.mkdir()
    atomic(tmp_path / gpu_boundary.PATH, gpu_boundary.request(row))
    rep, steps = simulated_report(row, out, shrink_after=2)
    ack = steps[3]["control"]
    if damage == "late":
        ack["after_update"] += 1
    if damage == "early":
        ack["applied_update"] -= 1
    if damage == "repeat":
        steps[4]["control"] = ack
    if damage == "misplaced":
        steps[-1]["control"] = steps[3].pop("control")
    if damage == "pair":
        steps[4].update(micro=1, accum=16)
    if damage == "load":
        steps[0]["control"] = ack
    if damage == "seq":
        ack["seq"] = True
    if damage == "unconfirmed":
        del steps[3]["control"]
    if damage == "prefix":
        steps[2].update(micro=2, accum=8)
    if damage == "trailing":
        steps[-1].update(micro=4, accum=4)
    if damage == "segments":
        rep["segments"][0]["end"] = 3
    if damage == "sample":
        steps[3]["sample_hash"] = steps[2]["sample_hash"]
    if damage == "no_request":
        (tmp_path / gpu_boundary.PATH).unlink()
    if damage == "malformed":
        (tmp_path / gpu_boundary.PATH).write_text("{")
    if damage == "measured":
        row["actual"]["device"]["source"] = "measured"
    if damage == "timing_early":
        steps[3]["received_ns"] = row["started_ns"] + 10
    if damage == "timing_late":
        steps[3]["received_ns"] = row["ended_ns"] - 10
    if damage == "timing_type":
        steps[3]["received_ns"] = float(steps[3]["received_ns"])
    (out / "airm-report.json").write_text(encode(rep))
    (out / "airm-steps.jsonl").write_text("".join(encode(step) + "\n" for step in steps))
    (out / "metrics.json").write_text("{}")
    files = results.inventory(out, large=True)[0]
    if damage:
        with pytest.raises(Problem):
            gpu_reports.check(row, out, files)
    else:
        verified = gpu_reports.check(row, out, files)
        assert verified["status"] == "verified" and verified["control"]["state"] == "applied"
        assert verified["segments"] == rep["segments"]


@pytest.mark.parametrize("missing", [None, "pressure", "margin", "source", "quality", "device"])
def test_t18_checkpoint_cannot_claim_control_without_pressure(tmp_path, missing):
    row = training(save=True)
    out = tmp_path / "out"
    out.mkdir()
    atomic(tmp_path / gpu_boundary.PATH, gpu_boundary.request(row))
    simulated_report(row, out, stop=True)
    files = results.inventory(out, large=True)[0]
    receipt = gpu_reports.check(row, out, files)
    pressure = {
        "headroom_b": (768 if missing != "margin" else 769) << 20,
        "episodes": 0 if missing == "pressure" else 1,
    }
    obs = {
        "quality": "partial" if missing == "quality" else "complete",
        "source": "measured" if missing == "source" else "simulated",
        "details": {"pressure": pressure, "pressure_first_ns": 2},
    }
    if missing == "device":
        row["actual"]["device"]["source"] = "measured"
    gpu_reports.attach(row, obs, receipt)
    if missing:
        assert receipt["status"] == "unverified" and receipt["control"]["state"] == "unknown"
    else:
        assert receipt["status"] == "checkpoint_exit" and receipt["control"]["state"] == "applied"


@pytest.mark.parametrize("changed", ["source", "pair"])
def test_t18_issuance_rechecks_frozen_target(changed):
    row = training()
    if changed == "pair":
        row["plan"]["gpu"]["online"]["pair"] = [1, 16]
    else:
        row["actual"]["device"]["source"] = "measured"
    with pytest.raises(Problem, match="gpu_boundary"):
        gpu_boundary.request(row)


@pytest.mark.parametrize(
    "change",
    [{"episodes": True}, {"episodes": 0.5}, {"episodes": "1"}, {"headroom_b": float(768 << 20)}],
)
def test_t18_pressure_evidence_must_be_integral(change):
    row = training()
    receipt = {"status": "verified", "control": {"state": "applied"}}
    pressure = {"episodes": 1, "headroom_b": 768 << 20} | change
    obs = {"details": {"pressure": pressure}, "quality": "complete", "source": "simulated"}
    gpu_reports.attach(row, obs, receipt)
    assert receipt["status"] == "unverified" and receipt["control"]["state"] == "unknown"
