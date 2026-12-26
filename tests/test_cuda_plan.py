"""Offline checks for the optional physical run verifier. No device or service access."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from airm.common import Problem, digest, encode, fingerprint


@pytest.mark.parametrize("status", ["live", "wrong_plan", "wrong_service", "ended", "other_slot"])
def test_t23_stop_only_the_attached_disposable_process(lab, monkeypatch, status):
    import manual_cuda_plan as pc

    out = lab.store.root / "runs" / "a" / "out"
    out.mkdir(parents=True)
    row = {
        "plan": {"gpu": {"cuda_trial": "bounded-v1", "gpu_plan_id": "p"}},
        "actual": {"device": {"uuid": "device"}, "invocation": "call"},
        "invocation": "other" if status == "wrong_service" else "call",
        "unit": "unit",
        "cgroup": "/test/unit",
        "consumed_at": 10,
        "ended_ns": None,
    }
    db = SimpleNamespace(execute=lambda *args: SimpleNamespace(fetchone=lambda: True))
    monkeypatch.setattr(type(lab.store), "tx", lambda self: nullcontext(db))
    monkeypatch.setattr(pc, "slot", lambda db: {"run_id": None if status == "other_slot" else "a"})
    monkeypatch.setattr(pc, "run_row", lambda db, current: row)
    if status == "ended":
        (out.parent / "end.json").touch()
    if status in ("wrong_plan", "wrong_service"):
        with pytest.raises(Problem):
            pc.halt_owned(lab, "other" if status == "wrong_plan" else "p", "device")
    else:
        pc.halt_owned(lab, "p", "device")
        pc.halt_owned(lab, "p", "device")
    assert (out / "stop_requested").exists() == (status == "live")


@pytest.mark.parametrize(
    "error", ["none", "last_input", "initial", "tokens", "score", "ledger", "late_loss"]
)
def test_t23_both_full_runs_need_independent_agreement(lab, monkeypatch, error):
    from manual_cuda_plan import quality

    records = {}
    for key in ("a", "b"):
        out = lab.store.root / "runs" / key / "out"
        out.mkdir(parents=True)
        model = {"weights": [0.5, -0.2, 0.7, 1.2], "ema": [0] * 4}
        steps = [
            {
                "optimizer_applied": True,
                "valid_units": 16,
                "shape_bucket": 16,
                "sample_hash": str(i),
                "update": i,
                "loss": 0,
            }
            for i in range(10)
        ]
        if key == "b" and error == "late_loss":
            steps[-1]["loss"] = 0.01
        raw = "".join(encode(s) + "\n" for s in steps).encode()
        (out / "model.json").write_text(encode(model))
        (out / "airm-steps.jsonl").write_bytes(raw)
        report = {
            "initial_hash": "start",
            "input_hashes": [str(i) for i in range(10)],
            "samples": 160,
            "tokens": 160,
            "model_hash": fingerprint(model),
            "steps_hash": digest(raw),
            "actual_config": {"effective_batch": 16},
        }
        records["/runs/" + key] = {
            "gpu_summary": {"details": {"report": report}},
            "metrics": {"value": 0, "denominator": 256},
        }
    target = records["/runs/b"]
    last = target["gpu_summary"]["details"]["report"]
    if error == "last_input":
        last["input_hashes"][-1] = "other"
    if error == "initial":
        last["initial_hash"] = "other"
    if error == "tokens":
        last["tokens"] = 159
    if error == "score":
        target["metrics"]["value"] = 0.01
    records["/compare?baseline_id=a&target_id=b&metric=mse"] = {
        "base": {"run_id": "a"},
        "target": {"run_id": "b", "baseline_id": "other" if error == "ledger" else "a"},
        "hypothesis": "unjudged",
        "comparability": "qualified",
        "delta": 0,
        "reason": None,
    }
    monkeypatch.setattr(lab.pc, "get", records.__getitem__)
    if error == "none":
        quality(lab, "a", "b")
    else:
        with pytest.raises(Problem):
            quality(lab, "a", "b")


@pytest.mark.parametrize("won", [False, True])
def test_t23_revoke_before_rereading_the_slot(lab, monkeypatch, won):
    import manual_cuda_plan as pc

    owner = lab.pc.auth["device_id"]
    match = {
        "project_id": "proj",
        "revision_id": "rev",
        "profile_id": "profile",
        "created_by": owner,
        "accepted_by": owner,
        "gpu_plan_id": "test",
        "grant": {"cuda_trial": "bounded-v1", "gpu_uuid": "gpu"},
    }
    foreign = match | {"project_id": "elsewhere", "gpu_plan_id": "other"}
    calls = []

    out = lab.store.root / "runs" / "mine" / "out"
    out.mkdir(parents=True)

    def write(self, flag=False):
        if not flag:
            assert calls == ["revoke"]
            calls.append("checked")
            return nullcontext(
                SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchone=lambda: True))
            )
        return nullcontext(SimpleNamespace(execute=lambda *_: [foreign, match]))

    def stop(db, row, reason):
        assert row == match and reason == "gpu_trial_stop"
        calls.append("revoke")

    row = {
        "plan": {"gpu": {"cuda_trial": "bounded-v1", "gpu_plan_id": "test"}},
        "actual": {"device": {"uuid": "gpu"}, "invocation": "call"},
        "unit": "mine",
        "cgroup": "/test/mine",
        "invocation": "call",
        "consumed_at": 1 if won else None,
        "ended_ns": None,
    }

    monkeypatch.setattr(type(lab.store), "tx", write)
    monkeypatch.setattr(pc.gpu_plans, "stop", stop)
    monkeypatch.setattr(pc, "slot", lambda db: {"run_id": "mine"})
    monkeypatch.setattr(pc, "run_row", lambda db, current: row)
    pc.abort(lab, "test", "gpu")
    assert calls == ["revoke", "checked"] and (out / "stop_requested").exists() == won
    pc.revoke(lab, "gpu", ids=("proj", "rev", "profile"))
    assert calls[-1] == "revoke" and len(calls) == 3
    with pytest.raises(Problem):
        pc.revoke(lab, "wrong", key="test")
