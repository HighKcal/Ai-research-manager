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
    "error",
    [
        "none",
        "last_input",
        "initial",
        "tokens",
        "score",
        "ledger",
        "late_loss",
        "wrong_delta",
        "wrong_direction",
        "wrong_unit",
        "bool_delta",
        "stale_value",
        "body",
        "rate",
        "peak",
        "basis",
        "shared_clock",
    ],
)
def test_t23_both_full_runs_need_independent_agreement(lab, monkeypatch, error):
    from cuda_evidence import quality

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
                "phase": "update" if i or (key == "b" and error == "basis") else "warmup",
                "elapsed_ms": 10 if key == "a" else 5,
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
            "started_ns": 1,
            "ended_ns": 1 + (140 if key == "a" else 100) * 10**6,
            "gpu_summary": {
                "quality": "partial",
                "details": {"duration_ms": 140 if key == "a" else 100, "report": report},
            },
            "metrics": {
                "value": 0,
                "denominator": 256,
                "metric": "mse",
                "unit": "MSE",
                "direction": "lower",
            },
        }
    target = records["/runs/b"]
    last = target["gpu_summary"]["details"]["report"]
    if error == "shared_clock":
        target["gpu_summary"]["details"]["duration_ms"] = 110
    if error == "last_input":
        last["input_hashes"][-1] = "other"
    if error == "initial":
        last["initial_hash"] = "other"
    if error == "tokens":
        last["tokens"] = 159
    if error == "score":
        target["metrics"]["value"] = 0.01
    records["/compare?baseline_id=a&target_id=b&metric=mse"] = {
        "base": {"run_id": "a", "metrics": records["/runs/a"]["metrics"]},
        "target": {
            "run_id": "b",
            "baseline_id": "other" if error == "ledger" else "a",
            "metrics": target["metrics"] | ({"value": 0.2} if error == "stale_value" else {}),
        },
        "hypothesis": "unjudged",
        "comparability": "qualified",
        "delta": 1 if error == "wrong_delta" else False if error == "bool_delta" else 0,
        "direction": "worse" if error == "wrong_direction" else "equal",
        "unit": "nats" if error == "wrong_unit" else "MSE",
        "resource_delta": {
            "unit": "tokens",
            "run_peak_b": 0 if error == "peak" else None,
            "duration_ms": 40 if error == "body" else -30 if error == "shared_clock" else -40,
            "throughput": -1600 if error == "rate" else 1600,
        },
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


@pytest.mark.parametrize(
    "change",
    [
        "ok",
        "rng",
        "velocity",
        "weights",
        "mismatch",
        "partial",
        "first",
        "unlinked",
        "both",
        "export_ema",
        "export_weight",
        "export_update",
    ],
)
def test_t17_actual_resume_must_match_the_read_only_copy(lab, monkeypatch, change):
    import copy

    from cuda_evidence import prefix

    order = list(range(160))
    reports = {}

    def row(key, n):
        folder = lab.store.root / "runs" / key / "out" / f"checkpoint-{n:06d}"
        folder.mkdir(parents=True)
        state = {
            "weights": [0.1] * 4,
            "ema": [0.0] * 4,
            "optimizer": {"velocity": [0.5] * 4},
            "config": {},
            "sampler": {"order": order, "cursor": 16 * n, "next_sample": 64 if n == 4 else None},
            "tokens": 10 * n,
            "scheduler": {"completed": n, "next_lr": 0.03 / (n + 1)},
            "rng": {k: "present" for k in ("python", "numpy", "cuda", "cpu")},
            "pending_gradients": 0,
            "scaler": None,
            "segments": [],
        }
        if key == "new":
            if change == "rng":
                state["rng"]["cuda"] = "different"
            if change == "velocity":
                state["optimizer"]["velocity"][2] = 0.9
        model = {"weights": [0.1] * 4, "ema": [0.0] * 4, "update": n}
        if n == 10:
            if change == "export_weight" and key == "baseline":
                model["weights"][1] = 1.0
            if change == "export_ema" and key == "new":
                model["ema"][1] = 1.0
            if change == "export_update":
                model["update"] = 9
            (folder.parent / "model.json").write_text(encode(model))
            if change == "both":
                state["weights"][2] = 0.9
        raw = encode(state).encode()
        (folder / "state.json").write_bytes(raw)
        info = {
            "run_id": key,
            "plan_hash": "plan",
            "tokens": 10 * n,
            "files": [{"sha256": digest(raw)}],
            "sampler_hash": fingerprint(state["sampler"]),
            "weights_hash": fingerprint(state["weights"]),
            "ema_hash": fingerprint(state["ema"]),
            "update": n,
            "next_update": n + 1,
        }
        (folder / "manifest.json").write_text(encode(info))
        rep = {
            "checkpoint": {"manifest_hash": fingerprint(info), "state_hash": digest(raw)},
            "updates": n,
            "model_hash": fingerprint(model) if n == 10 else None,
            "tokens": 10 * n,
            "samples": 16 * n,
            "input_hashes": [str(i) for i in (range(4, n) if key == "new" else range(n))],
        }
        r = {"run_id": key, "plan_hash": "plan", "gpu_summary": {"details": {"report": rep}}}
        reports["/runs/" + key] = r
        return folder, rep, r

    row("baseline", 10)
    source, first, early = row("first", 4)
    new, latest, late = row("new", 10)
    prev = [{"optimizer_applied": True, "update": n + 1} for n in range(4)]
    steps = [
        {
            "update": n + 1,
            "sample_hash": fingerprint(order[16 * n : 16 * (n + 1)]),
            "valid_units": 10,
        }
        for n in range(4, 10)
    ]
    raw = "".join(encode(s) + "\n" for s in prev).encode()
    (source.parent / "airm-steps.jsonl").write_bytes(raw)
    first.update(steps_hash=digest(raw), initial_hash="origin", status="checkpoint_exit")
    early.update(exit_code=75, cleaned_at=11)
    latest.update(
        first_update=5,
        restored_state_hash=first["checkpoint"]["state_hash"],
        initial_hash=fingerprint([0.1] * 4),
    )
    target = new.parents[1] / "resume"
    target.mkdir()
    files = {}
    for name in ("manifest.json", "state.json"):
        data = (source / name).read_bytes()
        path = target / name
        if change == "unlinked" and name == "state.json":
            path.hardlink_to(source / name)
        else:
            path.write_bytes(data)
        path.chmod(0o400)
        files[name] = digest(data)
    late.update(retry_of="first", started_at=12, actual={"resume": {"files": files}})
    if change == "weights":
        latest["initial_hash"] = "wrong"
    if change == "partial":
        steps.pop()
    if change == "mismatch":
        files["state.json"] = "replaced"
    if change == "first":
        steps[0]["sample_hash"] = steps[1]["sample_hash"]
    monkeypatch.setattr(lab.pc, "get", lambda path: copy.deepcopy(reports[path]))
    if change != "ok":
        with pytest.raises(Problem):
            prefix(lab, late, "baseline", steps)
        return
    joined, inputs, start = prefix(lab, late, "baseline", steps)
    assert joined == prev + steps and inputs == [str(i) for i in range(10)] and start == "origin"


@pytest.mark.parametrize("action", ["save", "shrink"])
def test_t18_independently_replay_the_command_and_work(lab, monkeypatch, action):
    from cuda_evidence import verify_control

    from tests.test_cuda_flow import Synthetic

    rig = Synthetic(lab, monkeypatch, action)
    plan = rig.run()
    assert plan["state"] == "completed"
    trained = next(a for a in plan["attempts"] if a["purpose"] == "train")
    row = lab.pc.get("/runs/" + trained["run_id"])
    verify_control(lab, row, action == "save")
    row["gpu_summary"]["details"]["report"]["control"]["received_ns"] += 1
    with pytest.raises(Problem):
        verify_control(lab, row, action == "save")


def trial_inputs(monkeypatch, tmp_path):
    import manual_cuda_plan as pc

    from airm import devices

    env = tmp_path / "venv"
    env.mkdir()
    target = {
        "uuid": "GPU-" + "a" * 36,
        "driver": "test",
        "minor": 0,
        "total_bytes": 8192 * pc.MIB,
        "device_count": 1,
        "name": "NVIDIA GeForce RTX 5060 Ti",
    }
    runtime = {"versions": {"torch": "2.16.0+cu132"}, "site_hash": "a" * 64}
    calls = []

    def probe(plan, *, graphics):
        assert graphics and plan == {
            "device": "gpu",
            "gpu_uuid": "GPU-" + "a" * 36,
            "min_vram_mib": 5120,
        }
        return target | {"state": "busy", "compute": {"321": 19}, "graphics": ["321"]}

    def sample(folder, uuid):
        assert not list(folder.iterdir()) and uuid == target["uuid"]
        calls.append("preflight")
        return {"samples": [{"compute_only": 0}] * 5}

    monkeypatch.setattr(devices, "probe", probe)
    monkeypatch.setattr(pc, "idle", lambda: calls.append("idle"))
    monkeypatch.setattr(pc, "preflight", sample)
    monkeypatch.setattr(pc.research, "environment", lambda spec: runtime)
    monkeypatch.setattr(pc, "integration_turn", lambda seconds: nullcontext())
    monkeypatch.setattr(pc, "make_lab", lambda *args: pytest.fail("no services"))
    return pc, env, target, runtime, calls


@pytest.mark.parametrize("mode,starts", [("--check-in", 0), ("--run-in", 3)])
def test_t23_comparison_only_has_one_automatic_plan(tmp_path, monkeypatch, mode, starts):
    """Stop at the preflight record. Never open a browser, use CUDA or send a request."""
    from airm.common import decode

    pc, env, target, runtime, calls = trial_inputs(monkeypatch, tmp_path)
    folder = tmp_path / "new"
    device = tmp_path / "device.json"
    installed = tmp_path / "runtime.json"
    device.write_text(encode(target))
    installed.write_text(encode(runtime))

    def check_inputs(path, uuid):
        assert path == folder and uuid == target["uuid"]
        assert list(path.iterdir()) == [path / "project"]
        assert list((path / "project").iterdir()) == [path / "project/adapter.py"]
        calls.append("preflight")
        return {"samples": [{"compute_only": 0}] * 5}

    monkeypatch.setattr(pc, "preflight", check_inputs)

    def preflight_only(path):
        assert path == folder
        raise StopIteration

    monkeypatch.setattr(pc, "make_lab", preflight_only)
    with pytest.raises(StopIteration):
        pc.main(
            [
                mode,
                str(folder),
                "--scenario",
                "comparison",
                "--venv",
                str(env),
                "--device",
                str(device),
                "--runtime",
                str(installed),
            ]
        )
    start = decode((folder / "start.json").read_bytes())
    assert start["max_attempts"] == starts and start["scenario"] == "comparison"
    assert pc.SCENARIOS["comparison"] == (("automatic", 3),)
    assert pc.SCENARIOS["selection"] == (("fixed", 1), ("automatic", 3))
    assert calls == ["idle", "preflight"]
    assert not (folder / "database").exists()


def test_t23_reject_an_extra_baseline_before_any_device_access(tmp_path, monkeypatch):
    pc, env, target, runtime, calls = trial_inputs(monkeypatch, tmp_path)
    monkeypatch.setitem(pc.SCENARIOS, "comparison", pc.SCENARIOS["selection"])
    with pytest.raises(Problem, match="trial_budget"):
        pc.exercise(tmp_path / "new", True, env, target, runtime, "comparison")
    assert not calls and not (tmp_path / "new").exists()


def test_t23_first_use_captures_only_identity_and_runtime_without_grant(tmp_path, monkeypatch):
    from airm.common import decode

    pc, env, target, runtime, calls = trial_inputs(monkeypatch, tmp_path)
    path = tmp_path / "pins"
    args = ["--freeze-in", str(path), "--gpu-uuid", target["uuid"], "--venv", str(env)]
    pc.main(args)
    assert calls == ["idle", "preflight"]
    assert path.stat().st_mode & 0o777 == 0o700
    assert {f.name for f in path.iterdir()} == {"device.json", "runtime.json", "preflight.json"}
    assert decode((path / "device.json").read_bytes()) == target
    assert decode((path / "runtime.json").read_bytes()) == runtime
    assert len(decode((path / "preflight.json").read_bytes())["samples"]) == 5
    with pytest.raises(Problem, match="trial_paths"):
        pc.main(args)
    assert calls == ["idle", "preflight"]
    # Previously frozen snapshots can contain dynamic fields. Never use them as current headroom.
    older = path / "earlier.json"
    older.write_text(encode(target | {"free_bytes": 0}))
    target["driver"] = "different"
    with pytest.raises(Problem, match="trial_device"):
        pc.main(
            [
                "--run-in",
                str(tmp_path / "trial"),
                "--venv",
                str(env),
                "--device",
                str(older),
                "--runtime",
                str(path / "runtime.json"),
            ]
        )
    assert calls == ["idle", "preflight", "idle"]


@pytest.mark.parametrize(
    "cause", ["symlink", "overlap", "other_device", "extra", "version", "preflight", "missing"]
)
def test_t23_freeze_stops_before_writing_reusable_pins(tmp_path, monkeypatch, cause):
    pc, env, target, runtime, calls = trial_inputs(monkeypatch, tmp_path)
    folder = tmp_path / "new"
    if cause == "symlink":
        (tmp_path / "alias").symlink_to(tmp_path)
        folder = tmp_path / "alias" / "new"
    if cause == "overlap":
        folder = env / "pins"
    if cause == "other_device":
        target["name"] = "another gpu"
    if cause == "extra":
        target["device_count"] = 2
    if cause == "version":
        runtime["versions"]["torch"] = "other"
    if cause == "preflight":

        def reject(*args):
            raise Problem(409, "preflight_load")

        monkeypatch.setattr(pc, "preflight", reject)
    if cause == "missing":
        target.pop("uuid")
    with pytest.raises(Problem):
        pc.main(["--freeze-in", str(folder), "--gpu-uuid", "GPU-" + "a" * 36, "--venv", str(env)])
    assert not folder.exists() or not list(folder.iterdir())
    assert "preflight" not in calls


@pytest.mark.parametrize(
    "extra",
    [["--device", "d"], ["--runtime", "r"], ["--scenario", "allocator"], ["--run-in", "/run"]],
)
def test_t23_freezing_cannot_be_combined_with_an_execution(tmp_path, monkeypatch, extra):
    pc, env, target, _, calls = trial_inputs(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as error:
        pc.main(
            [
                "--freeze-in",
                str(tmp_path / "new"),
                "--gpu-uuid",
                target["uuid"],
                "--venv",
                str(env),
                *extra,
            ]
        )
    assert error.value.code == 2 and not calls


@pytest.mark.parametrize(
    "case",
    ["ok", "early", "late", "at_end", "probe", "absent", "open", "key", "duplicate", "unrelated"],
)
def test_t23_window_closed_within_this_plan_main_training_only(case):
    from cuda_evidence import check_close

    main = {
        "started_ns": 201,
        "ended_ns": 400,
        "run_id": "train",
        "plan": {"gpu": {"purpose": "train", "gpu_plan_id": "this"}},
    }
    probe = {
        "started_ns": 100,
        "ended_ns": 200,
        "run_id": "probe",
        "plan": {"gpu": {"purpose": "probe", "gpu_plan_id": "this"}},
    }
    runs = [probe, main]
    timing = {"plan": "this", "begin_ns": 80, "end_ns": 410, "closed_ns": 205}
    if case in ("early", "late", "at_end", "probe"):
        timing["closed_ns"] = {"early": 200, "late": 401, "at_end": 400, "probe": 140}[case]
    if case == "absent":
        del timing["closed_ns"]
    if case == "key":
        timing["plan"] = "foreign"
    if case == "duplicate":
        runs.append(main)
    if case == "unrelated":
        main["plan"]["gpu"]["gpu_plan_id"] = "foreign"
    if case == "ok":
        check_close(timing, "this", runs, True)
    else:
        with pytest.raises(Problem, match="trial_page"):
            check_close(timing, "this", runs, case != "open")


@pytest.mark.parametrize(
    ("delta", "direction"), [(-1e-7, "improved"), (1e-7, "worse"), (0, "equal")]
)
def test_t13_t23_direction_of_a_small_measured_difference(delta, direction):
    from cuda_evidence import check_delta

    metric = {"metric": "cross_entropy", "unit": "nats", "direction": "lower", "denominator": 7680}
    rows = [{"metrics": metric | {"value": value}} for value in (2.0, 2.0 + delta)]
    result = {
        "base": rows[0],
        "target": rows[1],
        "unit": "nats",
        "delta": delta,
        "direction": direction,
    }
    check_delta(result, rows, "cross_entropy")
    with pytest.raises(Problem, match="trial_comparison"):
        check_delta(result | {"delta": -delta if delta else 1e-7}, rows, "cross_entropy")
