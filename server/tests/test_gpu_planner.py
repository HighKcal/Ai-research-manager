"""Budget examples, scope binding and read-only recommendation behavior."""

import copy

from airm import devices
from airm.catalog import Specification, register_root
from airm.common import fingerprint, uid
from airm.jobs import Batch
from tests.support import API
from tests.test_training import IDLE, UUID

MIB = 1 << 20
MODEL = {
    "total": 100_000_000,
    "trainable": 100_000_000,
    "weights": "fp32",
    "grads": "fp32",
    "master": "none",
    "optimizer": "adamw_fp32",
    "autocast": "bf16",
}
PROFILE = {
    "schema": 1,
    "level": "L1",
    "workload": "transformer",
    "model": MODEL,
    "shape": {"unit": "samples", "tokens_max": 512, "vocab": 32000, "valid_tokens": "loss_mask"},
    "bindings": {"micro": "mb", "accum": "ga", "purpose": "phase"},
    "pairs": [[1, 16], [2, 8], [4, 4], [8, 2]],
    "effective_batch": 16,
    "fixed": ["lr", "seed", "optimizer", "dataset", "split"],
    "loss_reduction": "sum_over_valid_tokens",
    "probe_value": "probe",
    "train_value": "train",
}
POLICY = {
    "mode": "recommend",
    "independent": ["lr"],
    "allow": ["micro_accum_pair"],
    "pairs": [[1, 16], [2, 8], [4, 4]],
    "headroom_mib": 768,
}


def test_t05_resident_state_shared_weights_master_and_logits():
    from airm.gpu_planner import Model, Shape, memory_floor

    m = Model.model_validate(MODEL)
    result = memory_floor(
        m, Shape(unit="tokens", tokens_max=4096, vocab=128000, logit_dtype="fp32"), 1
    )
    assert result["state_b"] == 1_600_000_000
    # 4096 × 128,000 FP32 elements occupy 2,000 MiB. The 1,000 MiB example is 16-bit.
    assert result["logits_b"] == 4096 * 128000 * 4 == 2000 * MIB and result["activation_b"] is None
    assert (
        memory_floor(m, Shape(unit="tokens", tokens_max=4096, vocab=128000, logit_dtype="bf16"))[
            "logits_b"
        ]
        == 1000 * MIB
    )
    assert (
        memory_floor(
            Model.model_validate(MODEL | {"weights": "fp16", "grads": "fp16", "master": "fp32"})
        )["state_b"]
        == 1_600_000_000
    )
    storage = {"name": "shared", "elements": 10_000_000, "dtype": "fp32", "trainable": True}
    frozen = {"name": "backbone", "elements": 7_000_000_000, "dtype": "int4", "trainable": False}
    peft = Model.model_validate(
        MODEL
        | {"total": 7_010_000_000, "trainable": 10_000_000, "storage": [storage, storage, frozen]}
    )
    assert memory_floor(peft)["state_b"] == 3_660_000_000


def test_t06_budget_uncertainty_and_history():
    from airm.gpu_planner import budget, predict

    gpu = IDLE | {
        "state": "busy",
        "utilization_percent": 98,
        "free_bytes": 7000 * MIB,
        "compute": {"100": 200 * MIB},
    }
    plan = {
        "gpu_uuid": UUID,
        "min_vram_mib": 4096,
        "research": {"sharing": "available", "vram_limit_mib": 6000},
    }
    b = budget(gpu, plan, 768)
    assert b["capacity_b"] == 6000 * MIB and b["admitted"]
    assert "gpu_pressure" in b["warnings"]
    assert predict(100, [])["upper_b"] is None
    for measured, expected in [(4900, 5390), (5600, 6160)]:
        rows = [
            {
                "run_id": str(i),
                "peak_b": measured * MIB,
                "reserved_b": 4000 * MIB,
                "allocated_b": 3000 * MIB,
                "valid": True,
                "throughput": 10 + i,
                "source": "measured",
            }
            for i in range(3)
        ]
        estimate = predict(100, rows + rows)
        assert estimate["upper_b"] == expected * MIB
        assert estimate["reusable"] and estimate["throughput"] == 11 and len(estimate["ids"]) == 3
        assert not predict(100, [rows[0]] * 4)["reusable"]
        assert not predict(100, [rows[0] | {"source": "simulated"}])["ids"]
        assert not predict(100, [rows[0] | {"valid": False}, *rows[1:]])["reusable"]
    for bad in (
        gpu | {"free_bytes": 0},
        gpu | {"uuid": "other"},
        {"state": "absent"},
        {"state": "probe_error"},
    ):
        assert not budget(bad, plan, 768)["admitted"]


def project_case(lab, monkeypatch, *, template=None, source=None, simulation=False):
    root = lab.path / "model"
    root.mkdir()
    (root / "train.py").write_text(
        source
        or "raise RuntimeError('never import')\nparser.add_argument('--mb', default=4)\noptimizer.step()\n"
    )
    form = {
        "arguments": template
        or [
            "--mb",
            "{mb}",
            "--ga={ga}",
            "--phase",
            "{phase}",
            "--rate",
            "{lr}",
            "--tag",
            "{tag}",
            "{seed}",
        ],
        "defaults": {"lr": "0.01", "tag": " keep me "},
        "timeout_s": 90,
        "vram_limit_mib": 6000,
    }
    spec = Specification.model_validate(
        {
            "name": "transformer",
            "simulation": simulation,
            "root": str(root),
            "entry": "train.py",
            "files": ["train.py"],
            "research": form,
            "parameters": {"mb": [1, 2, 4, 8], "ga": [2, 4, 8, 16], "phase": ["train", "probe"]},
            "gpu_uuid": UUID,
            "evaluation": {"source": "measured"},
        }
    )
    p = lab.pc.register(register_root(lab.store, spec))
    rev = lab.pc.revision(p)
    project = lab.pc.view(p)["project"]
    row = {
        "device": "gpu",
        "seed": "18446744073709551615",
        "revision_id": rev,
        "name": "trial",
        "form_version": 1,
        "parameters": {"mb": 4, "ga": 4, "phase": "train", "lr": "0.001", "tag": "  exact "},
        "research": {"timeout_s": None},
    }
    monkeypatch.setattr(
        devices,
        "probe",
        lambda *args, **kw: IDLE | {"source": "simulated", "free_bytes": 7000 * MIB},
    )
    return project, row


def register_profile(lab, p, row, profile=PROFILE):
    return lab.pc.post(
        f"/projects/{p['project_id']}/gpu-profiles",
        p["version"],
        scope_hash=p["scope_hash"],
        revision_id=row["revision_id"],
        spec=profile,
        code=201,
    )


def preview(lab, p, row, profile_id=None, policy=POLICY, code=200, **kw):
    reply = lab.phone.client.post(
        API + f"/projects/{p['project_id']}/gpu-preview",
        json={
            "project_version": p["version"],
            "scope_hash": p["scope_hash"],
            "condition": row,
            "profile_id": profile_id,
            "policy": policy,
            **kw,
        },
    )
    assert reply.status_code == code, reply.text
    return reply.json()


def test_t07_only_selected_row_is_bound_and_atomic(lab, monkeypatch):
    p, row = project_case(lab, monkeypatch)
    pid = p["project_id"]
    url = f"/projects/{pid}"
    lab.phone.post(
        url + "/gpu-profiles",
        p["version"],
        scope_hash=p["scope_hash"],
        revision_id=row["revision_id"],
        spec=PROFILE,
        code=403,
    )
    info = register_profile(lab, p, row)
    profile_id = info["profile_id"]
    p = lab.pc.view(pid)["project"]
    assert profile_id == lab.phone.get(url + "/gpu-profiles")["profiles"][0]["profile_id"]
    with lab.store.tx() as db:
        prior = db.execute("SELECT * FROM operations").fetchall()
    assert not preview(lab, p, row)["candidates"]
    result = preview(lab, p, row, profile_id)
    assert result["preview_hash"] == preview(lab, p, row, profile_id)["preview_hash"]
    assert result["static"]["locations"] and result["level"] == "L1"
    selected = next(c for c in result["candidates"] if c["pair"] == [2, 8])
    changed = selected["condition"]
    assert changed["parameters"] == row["parameters"] | {"mb": 2, "ga": 8}
    assert changed["seed"] == row["seed"] and changed["research"] == {"timeout_s": None}
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs").fetchone()
        assert prior == db.execute("SELECT * FROM operations").fetchall()
    body = {
        "version": p["version"],
        "title": "pair",
        "scope_hash": p["scope_hash"],
        "conditions": [row, changed, row],
    }
    choice = {
        "position": 2,
        "original_condition": row,
        "profile_id": profile_id,
        "preview_hash": result["preview_hash"],
        "selected_candidate_id": selected["candidate_id"],
        "policy": POLICY,
    }
    signature = Batch.model_validate(body | {"op_id": uid()}).model_dump(exclude={"op_id"})
    assert "gpu_choices" not in signature
    for patch in ({"position": 4}, {"preview_hash": "a" * 64}, {"selected_candidate_id": "b" * 64}):
        reply = lab.phone.client.post(
            API + url + "/batches", json=body | {"op_id": uid(), "gpu_choices": [choice | patch]}
        )
        assert reply.status_code in (409, 422)
    bad = copy.deepcopy(body)
    bad["conditions"][1]["parameters"]["lr"] = "0.02"
    lab.phone.post(url + "/batches", **bad, gpu_choices=[choice], code=409)
    with lab.store.tx() as db:
        assert not db.execute("SELECT * FROM batches").fetchone()
    receipt = lab.phone.post(url + "/batches", **body, gpu_choices=[choice], code=201)
    keys = receipt["run_ids"]
    with lab.store.tx() as db:
        rows = db.execute("SELECT * FROM gpu_choices").fetchall()
        assert len(rows) == 1 and rows[0]["run_id"] == keys[1]
    details = [lab.pc.get("/runs/" + key) for key in keys]
    assert not details[0].get("gpu_choice") and not details[2].get("gpu_choice")
    assert details[1]["gpu_choice"]["requested"]["parameters"] == row["parameters"]
    assert details[1]["gpu_choice"]["selected_hash"] == fingerprint(details[1]["plan"])
    assert "  exact " in details[1]["plan"]["argv"]
    assert details[1]["plan"]["research"]["timeout_s"] is None
    lab.pc.post("/gpu-profiles/" + profile_id + "/retire", info["version"])
    assert not lab.phone.get(url + "/gpu-profiles")["profiles"]
    assert lab.pc.get("/runs/" + keys[1])["gpu_choice"]["profile_id"] == profile_id


def test_t05_lifetimes_interpolation_and_no_conflicting_storage():
    import pytest

    from airm.common import Problem
    from airm.gpu_planner import Model, Shape, interpolate, memory_floor

    t = {"start": 1, "end": 3, "elements": 100, "dtype": "bf16"}
    shape = Shape.model_validate(
        {"unit": "samples", "tensors": [t, t | {"start": 2}, t | {"start": 3, "end": 5}]}
    )
    assert memory_floor(Model.model_validate(MODEL), shape, 2)["activation_b"] == 800
    store = {"name": "s", "elements": 100_000_000, "dtype": "fp32", "trainable": True}
    with pytest.raises(Problem, match="storage_conflict"):
        Model.model_validate(MODEL | {"storage": [store, store | {"dtype": "fp16"}]})
    assert interpolate({1: 500, 3: 700}, 2, 100) == 600
    assert interpolate({1: 500, 3: 700}, 4, 100) is None
    assert interpolate({1: 500, 3: 700, 4: 600}, 2, 100) is None


def test_t07_policy_and_argument_scope(lab, monkeypatch):
    from airm.gpu_planner import static_hints

    p, row = project_case(lab, monkeypatch, source="import os\nraise OSError('do not run me')\n")
    pid = p["project_id"]
    profile = register_profile(lab, p, row)["profile_id"]
    assert not preview(lab, p, row, profile, POLICY | {"independent": ["mb"]})["candidates"]
    assert not preview(lab, p, row, profile, POLICY | {"pairs": [[16, 1]]})["candidates"]
    assert preview(lab, p, row, profile, {"mode": "reproduce"})["pairs"] == [[4, 4]]
    args = p["spec"]["research"]["arguments"]
    alternate = row | {"research": {"arguments": args + ["--mb=8"]}}
    result = preview(lab, p, alternate, profile)
    assert result["level"] == "L0" and not result["candidates"]
    locked = row | {"parameters": row["parameters"] | {"tag": "--mb=8"}}
    assert not preview(lab, p, locked, profile)["candidates"]
    draft = preview(lab, p, row, profile)
    view = preview(lab, p, row | {"research": {}}, profile)
    assert draft["preview_hash"] != view["preview_hash"]
    monkeypatch.setattr(devices, "probe", lambda *a: {"state": "probe_error"})
    uncertain = preview(lab, p, row, profile)
    assert (
        uncertain["availability"] == "unknown"
        and uncertain["preview_hash"] == draft["preview_hash"]
    )
    preview(lab, p, row, profile, POLICY | {"unsafe": True}, code=422)
    assert static_hints(b"a=(" * 3000 + b")" * 3000)["source"] == "unknown"
    assert static_hints(b"f(\n")["source"] == "unknown"
    (lab.path / "model" / "train.py").write_text("pass")
    assert preview(lab, p, row, profile, code=409)["code"] == "input_drift"
    assert (
        lab.pc.get("/projects/" + pid + "/gpu-profiles?revision_id=" + "f" * 32)["profiles"] == []
    )


def test_t07_rejects_ambiguous_duplicate_flags(lab, monkeypatch):
    p, row = project_case(
        lab,
        monkeypatch,
        template=[
            "--mb",
            "{mb}",
            "--mb=8",
            "--ga={ga}",
            "--phase",
            "{phase}",
            "--rate",
            "{lr}",
            "--tag",
            "{tag}",
        ],
    )
    assert (
        lab.pc.post(
            "/projects/" + p["project_id"] + "/gpu-profiles",
            p["version"],
            scope_hash=p["scope_hash"],
            revision_id=row["revision_id"],
            spec=PROFILE,
            code=422,
        )["code"]
        == "gpu_arguments"
    )


def test_t07_invalid_aliases_cannot_invalidate_legacy_hashes(lab, monkeypatch):
    from airm.gpu_planner import Policy, Profile, variants
    from airm.jobs import Condition, plan_for, runtime
    from airm.research import runtime as selected

    p, row = project_case(lab, monkeypatch)
    spec = p["spec"]
    del spec["parameters"]["mb"]
    spec["research"]["defaults"]["mb"] = "4"
    row["parameters"]["mb"] = "4"
    plan = plan_for(
        p,
        {"content_hash": "hash"},
        Condition.model_validate(row),
        selected(runtime(), spec["research_environment"]),
    )
    candidates, reasons = variants(
        spec, Profile.model_validate(PROFILE), Policy.model_validate(POLICY), row, plan
    )
    assert not reasons and candidates[0]["condition"]["parameters"]["mb"] == "1"
    assert candidates[0]["condition"]["parameters"]["ga"] == 16


def test_t08_controls_and_masked_loss():
    import pytest

    from airm.common import Problem
    from airm.gpu_planner import aggregate_loss
    from airm.results import compare

    assert aggregate_loss([(10, 10), (90, 30)]) == 2.5
    with pytest.raises(Problem):
        aggregate_loss([(0, 0)])
    eval = {
        "metric": "loss",
        "direction": "lower",
        "unit": "loss",
        "source": "measured",
        "denominator": 40,
    }
    config = {
        "successful_updates": 10,
        "scheduler_steps": 10,
        "scaler_skipped": 0,
        "batch_norm": False,
        "partial_batch": "drop",
        "clip": "after_accum",
        "order_hash": "o",
        "effective_batch": 16,
        "denominator": "sum_over_valid_tokens",
        "sample_hash": "s",
        "rng_hash": "r",
        "shape_bucket": "max",
        "unit": "tokens",
        "token_count": 400,
    }
    meta = {
        "purpose": "train",
        "profile_hash": "h",
        "independent": ["lr"],
        "binding": ["mb", "ga"],
        "verified": True,
        "requested": {"parameters": {"mb": 4, "ga": 4}},
        "controls": config,
        "resources": {
            "throughput": 100,
            "unit": "tokens",
            "interval": "post",
            "shape_bucket": "max",
            "run_peak_b": 8000,
        },
        "evidence_ids": ["a"],
    }
    plan = {
        "parameters": {"lr": "0.01", "mb": 4, "ga": 4},
        "seed": 17,
        "evaluation": eval,
        "hypothesis": {"direction": "lower", "threshold": 0.5},
    }
    a = {
        "run_id": "a",
        "project_id": "p",
        "state": "succeeded",
        "metrics": eval | {"value": 1.0},
        "plan": plan,
        "collection": "valid",
        "gpu_comparison": meta,
    }
    b = a | {
        "run_id": "b",
        "baseline_id": "a",
        "metrics": eval | {"value": 0.0},
        "plan": plan | {"parameters": plan["parameters"] | {"lr": "0.02"}},
    }
    result = compare(a, b)
    assert (
        result["comparability"] == "controlled"
        and result["hypothesis"] == "supported"
        and result["delta"] == -1
    )
    assert result["resource_delta"]["throughput"] == 0
    for change in [
        {"batch_norm": True},
        {"partial_batch": "keep"},
        {"scaler_skipped": 1, "successful_updates": 9},
        {"clip": "per_micro"},
    ]:
        trial = b | {"gpu_comparison": meta | {"controls": config | change}}
        c = compare(a, trial)
        assert c["comparability"] == "qualified" and c["hypothesis"] == "unjudged"
        assert set(change) <= set(c["control_differences"])
    changed = b | {"plan": plan | {"parameters": plan["parameters"] | {"mb": 2, "ga": 8}}}
    assert compare(a, changed)["comparability"] == "qualified"
    assert (
        compare(
            a, changed | {"gpu_comparison": meta | {"controls": config | {"effective_batch": 32}}}
        )["comparability"]
        == "new_condition"
    )
    assert compare(a, b | {"gpu_comparison": None})["comparability"] == "qualified"
    for change in (
        {"state": "failed"},
        {"gpu_comparison": meta | {"purpose": "probe"}},
        {"metrics": eval | {"value": 0, "denominator": 30}},
    ):
        bad = compare(a, b | change)
        assert (
            bad["comparability"] == "incompatible"
            and bad["delta"] is None
            and bad["direction"] is None
            and bad["hypothesis"] == "unjudged"
        )
    legacy = compare(a | {"gpu_comparison": None}, b | {"gpu_comparison": None})
    assert "comparability" not in legacy and legacy["delta"] == -1


def test_t07_substitution_does_not_create_an_option(lab, monkeypatch):
    p, row = project_case(
        lab,
        monkeypatch,
        template=[
            "--mb",
            "{mb}",
            "--ga={ga}",
            "--phase",
            "{phase}",
            "--rate",
            "{lr}",
            "{tag}--mb=8",
        ],
    )
    profile = register_profile(lab, p, row)
    result = preview(
        lab, p, row | {"parameters": row["parameters"] | {"tag": ""}}, profile["profile_id"]
    )
    assert result["level"] == "L0" and not result["candidates"]


def test_t06_known_budgets_survive_probe_failure_and_ties(lab, monkeypatch):
    from airm import gpu_profiles

    p, row = project_case(lab, monkeypatch)
    profile = register_profile(lab, p, row)["profile_id"]
    monkeypatch.setattr(devices, "probe", lambda *a: {"state": "probe_error"})
    capped = preview(lab, p, row | {"research": {"vram_limit_mib": 1000}}, profile)
    assert not capped["recommended_id"] and all(not c["eligible"] for c in capped["candidates"])
    for key in ["ram_b", "output_b"]:
        pid = register_profile(lab, p, row, PROFILE | {key: 10 * 1024 * MIB})["profile_id"]
        monkeypatch.setattr(
            gpu_profiles,
            "host_budget",
            lambda *a: {"ram_b": 4 * 1024 * MIB, "disk_b": 3 * 1024 * MIB},
        )
        limited = preview(lab, p, row, pid)
        assert not limited["recommended_id"]
    candidates = preview(lab, p, row, profile)
    assert candidates["recommended_id"] == candidates["candidates"][-1]["candidate_id"]
    from airm.gpu_planner import best_candidate

    for candidate, speed, size in zip(
        candidates["candidates"], [100, 97, 96], [4290, 3630, 3300], strict=True
    ):
        candidate["prediction"].update(throughput=speed, upper_b=size * MIB, reusable=True)
    assert best_candidate(candidates["candidates"], 4, "throughput") == candidates["candidates"][-1]
    candidates["candidates"][-1]["prediction"]["throughput"] = 94
    assert best_candidate(candidates["candidates"], 4, "throughput") == candidates["candidates"][1]


def submitted(lab, p, row, profile):
    result = preview(lab, p, row, profile)
    item = result["candidates"][-1]
    return lab.phone.post(
        f"/projects/{p['project_id']}/batches",
        p["version"],
        scope_hash=p["scope_hash"],
        title="controlled",
        conditions=[item["condition"]],
        gpu_choices=[
            {
                "position": 1,
                "original_condition": row,
                "profile_id": profile,
                "policy": POLICY,
                "preview_hash": result["preview_hash"],
                "selected_candidate_id": item["candidate_id"],
            }
        ],
        code=201,
    )["run_ids"][0]


def test_t07_t21_history_partition_and_archive_evidence(lab, monkeypatch):
    import pytest

    from airm import archive, gpu_profile, gpu_profiles
    from airm.common import Problem, encode
    from airm.jobs import run_row

    p, row = project_case(lab, monkeypatch)
    monkeypatch.setattr(devices, "probe", lambda *a: IDLE | {"free_bytes": 7000 * MIB})
    pid = p["project_id"]
    profile = register_profile(lab, p, row)["profile_id"]
    key = submitted(lab, p, row, profile)
    archive.offline(lab.store, lab.path / "readonly")
    p = lab.pc.view(pid)["project"]
    with lab.store.tx(True) as db:
        saved = run_row(db, key)
        db.execute(
            "UPDATE runs SET state='succeeded',collection='valid',actual_revision_id=revision_id WHERE run_id=?",
            (key,),
        )
        gpu_profile.save(
            db,
            saved,
            gpu_profile.empty("fixture")
            | {
                "quality": "complete",
                "sample_count": 10,
                "source": "measured",
                "run_peak_b": 4900 * MIB,
                "details": {"driver": IDLE["driver"], "uuid": UUID},
            },
        )
    result = preview(lab, p, row, profile)
    pred = result["candidates"][-1]["prediction"]
    assert pred["observation_ids"] == [key] and pred["observed_lower_b"] == 4900 * MIB
    assert not pred["reusable"] and pred["upper_b"] is None
    assert result["candidates"][-1]["reason"] == "observed_lower"
    second = submitted(lab, p, row, profile)
    p = lab.pc.view(pid)["project"]
    comparison = lab.pc.get(f"/compare?baseline_id={second}&target_id={second}&metric=loss")
    assert key in comparison["evidence_ids"]
    assert not result["candidates"][0]["prediction"]["observation_ids"]
    assert not preview(lab, p, row | {"seed": 1}, profile)["candidates"][-1]["prediction"][
        "observation_ids"
    ]
    monkeypatch.setattr(devices, "probe", lambda *a: IDLE | {"driver": "different"})
    assert not preview(lab, p, row, profile)["candidates"][-1]["prediction"]["observation_ids"]
    with lab.store.tx(True) as db:
        basis = db.execute("SELECT * FROM gpu_choices WHERE run_id=?", (key,)).fetchone()["basis"]
        for field, value in [
            ("pair", [99, 99]),
            ("condition", row | {"device": "cpu"}),
            ("candidate_id", "0" * 64),
            ("prediction", {"ids": ["a" * 32]}),
            ("differences", {"mb": [1, 99]}),
        ]:
            changed = basis | {"selected": basis["selected"] | {field: value}}
            db.execute("UPDATE gpu_choices SET basis_json=? WHERE run_id=?", (encode(changed), key))
            with pytest.raises(Problem, match="archive_choice"):
                gpu_profiles.check_records(db)
        db.execute("UPDATE gpu_choices SET basis_json=? WHERE run_id=?", (encode(basis), key))
        gpu_profiles.check_records(db)


def test_t08_changed_trainable_is_new_condition(lab, monkeypatch):
    from airm.common import encode

    p, row = project_case(lab, monkeypatch)
    pid = p["project_id"]
    keys = []
    for size in (100_000_000, 10_000_000):
        p = lab.pc.view(pid)["project"]
        profile = register_profile(lab, p, row, PROFILE | {"model": MODEL | {"trainable": size}})[
            "profile_id"
        ]
        keys.append(submitted(lab, p, row, profile))
    with lab.store.tx(True) as db:
        for i, key in enumerate(keys):
            db.execute(
                "UPDATE runs SET state='succeeded',collection='valid',metrics_json=? WHERE run_id=?",
                (encode({"value": i, "unit": "loss", "direction": "lower"}), key),
            )
    result = lab.pc.get(f"/compare?baseline_id={keys[0]}&target_id={keys[1]}&metric=loss")
    assert result["comparability"] == "new_condition" and result["control_differences"][
        "trainable"
    ] == [100_000_000, 10_000_000]


def test_t07_profile_types_and_replay(lab, monkeypatch):
    p, row = project_case(lab, monkeypatch)
    url = "/projects/" + p["project_id"] + "/gpu-profiles"
    for change in [
        {"schema": True},
        {"schema": 1.0},
        {"pairs": [[True, 16]]},
        {"effective_batch": 16.0},
        {"unknown": True},
    ]:
        lab.pc.post(
            url,
            p["version"],
            scope_hash=p["scope_hash"],
            revision_id=row["revision_id"],
            spec=PROFILE | change,
            code=422,
        )
    key = uid()
    args = {
        "op_id": key,
        "scope_hash": p["scope_hash"],
        "revision_id": row["revision_id"],
        "spec": PROFILE,
    }
    registered = lab.pc.post(url, p["version"], **args, code=201)
    profile = registered["profile_id"]
    assert lab.pc.post(url, p["version"], **args)["profile_id"] == profile
    lab.phone.get("/operations/" + key, 404)
    lab.pc.post("/gpu-profiles/" + profile + "/retire", registered["version"])
    assert lab.pc.post(url, p["version"], **args)["state"] == "retired"
    assert preview(lab, p, row, profile, code=409)["code"] == "profile_changed"


def test_t07_duplicate_choice_and_revalidation_outside_write(lab, monkeypatch):
    from airm import gpu_profiles

    p, row = project_case(lab, monkeypatch)
    pid = p["project_id"]
    profile = register_profile(lab, p, row)["profile_id"]
    data = preview(lab, p, row, profile)
    candidate = data["candidates"][1]
    entry = {
        "original_condition": row,
        "profile_id": profile,
        "policy": POLICY,
        "preview_hash": data["preview_hash"],
        "selected_candidate_id": candidate["candidate_id"],
        "position": 1,
    }
    url = f"/projects/{pid}/batches"
    args = {
        "scope_hash": p["scope_hash"],
        "title": "test",
        "conditions": [candidate["condition"]] * 2,
    }
    lab.phone.post(url, p["version"], **args, gpu_choices=[entry, entry], code=422)
    checked = []
    original = gpu_profiles.verify

    def checked_outside(store, project, revision):
        with store.tx(True):
            checked.append(revision["revision_id"])
        return original(store, project, revision)

    monkeypatch.setattr(gpu_profiles, "verify", checked_outside)
    lab.phone.post(
        url, p["version"], **args, gpu_choices=[entry, entry | {"position": 2}], code=201
    )
    assert checked == [row["revision_id"]]
