"""Synthetic device only. Check a second, immutable adapter with no extra capabilities."""

import shutil

import pytest

from airm import devices, gpu_planner, gpu_plans, gpu_reports, gpu_transformer, research, units
from airm.catalog import Specification, register_root
from airm.common import Problem, decode
from tests.test_gpu_planner import MIB, register_profile
from tests.test_gpu_plans import AUTO, ROOT, decision, draft, enable
from tests.test_training import IDLE, UUID

POLICY = AUTO | {
    "goal": "memory",
    "pairs": [[32, 1], [8, 4]],
    "max_probes": 2,
    "headroom_mib": 1536,
    "probe_timeout_s": 40,
    "valid_for_s": 300,
    "probe_total_s": 200,
}
DEVICE = IDLE | {
    "device_count": 1,
    "graphics": [],
    "temperature_c": 43,
    "utilization_percent": 8,
    "total_bytes": 8192 * MIB,
    "free_bytes": 6800 * MIB,
    "source": "measured",
}


def example(lab, patch, *, edit=None, props=None, **kw):
    root = lab.path / "transformer"
    root.mkdir()
    config = decode((ROOT / "transformer.project.json").read_bytes())
    for name in config["files"]:
        shutil.copyfile(ROOT / name, root / name)
    if edit:
        with (root / edit).open("a") as f:
            f.write("# changed\n")
    config.update(root=str(root), gpu_uuid=UUID)
    config["research"]["venv"] = None
    original = research.environment
    patch.setattr(
        research,
        "environment",
        lambda s: original(s) | {"versions": {"torch": "2.16.0+cu132", "numpy": "2.5.5"}},
    )
    patch.setattr(units, "units", set)
    patch.setattr(units, "start", lambda *a: pytest.fail("no services"))
    patch.setattr(devices, "probe", lambda *a, **kw: DEVICE.copy())
    pid = lab.pc.register(register_root(lab.store, Specification.model_validate(config)))
    rid = lab.pc.revision(pid)
    p = lab.pc.view(pid)["project"]
    cond = {
        "device": "gpu",
        "name": "transformer",
        "revision_id": rid,
        "form_version": 1,
        "seed": "179",
        "parameters": {"mb": 32, "ga": 1, "phase": "train"},
    }
    profile = decode((ROOT / "transformer.profile.json").read_bytes()) | (props or {})
    return p, cond, register_profile(lab, p, cond, profile)["profile_id"]


@pytest.mark.parametrize("auto", [True, False])
def test_t09_t23_exact_transformer_contract(lab, monkeypatch, auto):
    p, c, profile = example(lab, monkeypatch)
    enable(lab)
    d = draft(
        lab,
        p,
        c,
        profile,
        POLICY if auto else {"mode": "reproduce", "valid_for_s": 300, "headroom_mib": 1536},
    )
    g = d["grant"]
    assert g["adapter"] == "t23-transformer-8-v1"
    assert g["max_starts"] == (3 if auto else 1)
    assert g["cuda_trial"] == "bounded-v1"
    assert not {"checkpoint", "allocator_test", "online", "advice"} & g.keys()
    assert d["issued"] == 0
    decision(lab.pc, d, code=202)
    with lab.store.tx() as db:
        assert not db.execute("select 1 from runs").fetchone()


@pytest.mark.parametrize(
    "mutation",
    [
        "t23.py",
        "adapter.py",
        "transformer.py",
        "seed",
        "one_pair_speed",
        "one_probe_speed",
        "restart",
        "profile",
        "timeout",
        "fixed",
        "count",
    ],
)
def test_t07_t11_t23_no_wider_delegation(lab, monkeypatch, mutation):
    props = (
        {
            "model": decode((ROOT / "transformer.profile.json").read_bytes())["model"]
            | {"identity": "other"}
        }
        if mutation == "profile"
        else None
    )
    p, c, profile = example(
        lab, monkeypatch, edit=mutation if mutation.endswith(".py") else None, props=props
    )
    policy = POLICY.copy()
    if mutation == "seed":
        c["seed"] = "42"
    if mutation == "one_pair_speed":
        policy.update(goal="throughput", pairs=[[8, 4]], max_probes=1)
    if mutation == "one_probe_speed":
        policy.update(goal="throughput", max_probes=1)
    if mutation == "restart":
        policy.update(reuse="from_start", max_extra_runs=1)
    if mutation == "timeout":
        c["research"] = {"timeout_s": 41}
    if mutation == "fixed":
        policy.update(independent=["phase"])
    if mutation == "count":
        policy.update(max_probes=3)
    enable(lab)
    draft(lab, p, c, profile, policy, code=422)
    with lab.store.tx() as db:
        assert not db.execute("select 1 from gpu_plans").fetchone()


@pytest.mark.parametrize("purpose", ["train", "probe"])
def test_t13_transformer_entry_does_not_start_as_an_ordinary_batch(lab, monkeypatch, purpose):
    p, c, _ = example(lab, monkeypatch)
    c["parameters"]["phase"] = purpose
    reply = lab.pc.post(
        f"/projects/{p['project_id']}/batches",
        p["version"],
        code=422,
        scope_hash=p["scope_hash"],
        title="manual",
        conditions=[c],
    )
    assert reply["code"] == ("gpu_probe_reserved" if purpose == "probe" else "gpu_transformer")
    with lab.store.tx() as db:
        assert not db.execute("select 1 from runs").fetchone()


def test_t23_check_original_and_staged_manifest_pairs_in_both_directions(lab, monkeypatch):
    p, c, key = example(lab, monkeypatch)
    enable(lab)
    d = draft(lab, p, c, key, POLICY)
    with lab.store.tx() as db:
        ctx = gpu_plans.validate(db, gpu_plans.get(db, d["gpu_plan_id"]), draft=True)
    assert ctx.profile
    current = gpu_planner.Profile.model_validate(ctx.profile["spec"])
    old = current.model_copy(deep=True)
    old.shape.bucket = "tokens96_384"
    # The historical source is identified by its frozen digest, never imported.
    ctx.rev["manifest"]["files"]["code/t23.py"] = gpu_transformer.LEGACY_SOURCE
    gpu_transformer.validate(ctx, old, gpu_reports.ENTRY_HASH)
    with pytest.raises(Problem, match="gpu_transformer"):
        gpu_transformer.validate(ctx, current, gpu_reports.ENTRY_HASH)
    ctx.policy.goal = "throughput"
    with pytest.raises(Problem, match="gpu_transformer"):
        gpu_transformer.validate(ctx, old, gpu_reports.ENTRY_HASH)


def test_t23_speed_requires_a_new_choice_and_a_bound_pair_of_trials(lab, monkeypatch):
    p, c, key = example(lab, monkeypatch)
    enable(lab)
    d = draft(lab, p, c, key, POLICY | {"goal": "throughput"})
    assert d["policy"]["goal"] == "throughput"
    assert d["grant"]["max_starts"] == 3
    assert d["pairs"] == POLICY["pairs"]
    with lab.store.tx() as db:
        saved = gpu_plans.get(db, d["gpu_plan_id"])
        assert saved["consent_hash"] == d["consent_hash"]
        assert (
            gpu_plans.consent(saved | {"policy": saved["policy"] | {"goal": "memory"}})
            != d["consent_hash"]
        )


def test_t23_original_profile_must_not_authorize_a_different_transfer_path(lab, monkeypatch):
    profile = decode((ROOT / "transformer.profile.json").read_bytes())
    shape = profile["shape"] | {"bucket": "tokens96_384"}
    p, c, key = example(lab, monkeypatch, props={"shape": shape})
    enable(lab)
    assert draft(lab, p, c, key, POLICY, code=422)["code"] == "gpu_transformer"
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()


def test_t13_transformer_entry_does_not_authorize_l1_reproduction(lab, monkeypatch):
    p, c, profile = example(lab, monkeypatch, props={"level": "L1", "cuda_trial": None})
    from tests.test_gpu_planner import preview

    enable(lab)
    assert preview(lab, p, c, profile, {"mode": "reproduce"}, code=422)["code"] == "gpu_transformer"
    with lab.store.tx() as db:
        assert not db.execute("select 1 from gpu_plans").fetchone()
        assert not db.execute("select 1 from runs").fetchone()
