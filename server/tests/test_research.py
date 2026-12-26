"""Registration, arbitrary condition sets and GPU policy. Never access a real accelerator."""

import copy
import os
import time
from pathlib import Path

import pytest

from airm import desktop, devices, occupancy, supervisor, units
from airm.catalog import Specification, register_root
from airm.common import Problem, encode, fingerprint, uid
from airm.experiments import recent_samples
from airm.files import root_handle
from airm.jobs import run_row, slot, verify_inputs
from airm.scheduler import Scheduler
from tests.test_experiments import props
from tests.test_training import IDLE, UUID

GPU = {
    **IDLE,
    "state": "busy",
    "device_count": 1,
    "used_bytes": 1900 << 20,
    "utilization_percent": 2,
    "temperature_c": 37,
    "compute": {"303": 120 << 20, "304": 50 << 20},
    "graphics": ["303", "304", "881"],
}
PINS = {
    "303": {"exe": "/usr/bin/sunshine", "start": 5000, "ino": 1, "dev": 1},
    "304": {"exe": "/usr/bin/nautilus", "start": 5010, "ino": 3, "dev": 2},
}


def register(lab, **overrides):
    root = lab.path / "custom"
    root.mkdir()
    (root / "new.py").write_text("print('choose your own program')\n")
    (root / "profiles.bin").write_bytes(b"\x00\xff")
    external = lab.path / "my data"
    external.mkdir()
    (external / "rows.bin").write_bytes(b"\x01\xff")
    spec = Specification.model_validate(
        {
            "name": "research",
            "root": str(root),
            "entry": "new.py",
            "files": ["new.py"],
            "data": ["profiles.bin"],
            "parameters": {"depth": [1, 8, 41]},
            "evaluation": {"source": "measured"},
            "gpu_uuid": UUID,
            "research": {
                "arguments": ["--depth={depth}", "--name", "{model}", "{seed}"],
                "inputs": {"training": str(external)},
                "defaults": {"model": "my net"},
                **overrides,
            },
        }
    )
    return lab.pc.register(register_root(lab.store, spec))


def submit(lab, p, n=1, **kw):
    rev = lab.pc.revision(p)
    project = lab.pc.view(p)["project"]
    return {
        "title": "night",
        "version": project["version"],
        "scope_hash": project["scope_hash"],
        "op_id": uid(),
        "conditions": [
            {
                "name": f"model {i}",
                "parameters": {"depth": 41, "model": "new model"},
                "seed": 2**32 + i,
                "revision_id": rev,
                "device": "gpu",
                "form_version": 1,
                "baseline": 1,
            }
            | kw
            for i in range(n)
        ],
    }


@pytest.fixture
def fake(lab, monkeypatch):
    sample = copy.deepcopy(GPU)
    ids = copy.deepcopy(PINS)

    def identity(pid, *, binaries):
        if pid not in ids or ids[pid]["exe"] not in binaries:
            raise Problem(409, "busy")
        return ids[pid].copy()

    calls = []

    def probe(plan, *, graphics=False):
        assert plan["gpu_uuid"] == UUID
        if plan["research"]["sharing"] == "available":
            assert not graphics
        calls.append("probe")
        return copy.deepcopy(sample)

    starts = []
    monkeypatch.setattr(desktop, "identity", identity)
    monkeypatch.setattr(devices, "probe", probe)
    monkeypatch.setattr(units, "units", set)
    monkeypatch.setattr(units, "start", lambda store, r: starts.append(r["run_id"]))
    return sample, ids, calls, starts


def test_pc_registration_is_the_only_general_grant(lab, fake):
    p = register(lab)
    assert str(lab.path) not in encode(lab.phone.view(p)["project"])
    project = lab.pc.view(p)["project"]
    assert project["spec"]["research"]["inputs"]["training"].endswith("my data")
    endpoint = f"/projects/{p}/batches"
    body = submit(
        lab,
        p,
        seed="18446744073709551615",
        research={
            "arguments": [
                "./config for A.yaml",
                "--depth={depth}",
                "{model}",
                "{seed}",
                " ; $(id) ",
                "",
            ],
            "memory_limit_mib": 30000,
            "vram_limit_mib": 6800,
            "timeout_s": 86400,
            "min_vram_mib": 5500,
        },
    )
    first = lab.phone.post(endpoint, **body)
    assert lab.phone.post(endpoint, **body)["run_ids"] == first["run_ids"]
    key = first["run_ids"][0]
    row = lab.pc.get(f"/runs/{key}")
    plan = row["plan"]
    assert plan["argv"] == [
        "/usr/bin/python3.14",
        "-SBu",
        "/code/new.py",
        "./config for A.yaml",
        "--depth=41",
        "new model",
        "18446744073709551615",
        " ; $(id) ",
        "",
    ]
    assert plan["research"]["timeout_s"] == 86400 and plan["min_vram_mib"] == 5500
    assert not plan.get("training")
    snapshot = lab.store.root / "snapshots" / plan["revision_id"]
    assert (snapshot / "data/training/rows.bin").read_bytes() == b"\x01\xff"
    assert (snapshot / "data/profiles.bin").read_bytes() == b"\0\xff"
    Scheduler(lab.store).tick()
    assert fake[-1] == [key]
    with lab.store.tx() as db:
        assert slot(db)["run_id"] == key
        assert db.execute("SELECT count(*) AS n FROM training_permits").fetchone()["n"] == 0
        assert run_row(db, key)["state"] == "starting"
    # Process-wide CLI flag and a fixture grant are not needed. A forged script
    # (including a recomputed plan hash) is still rejected.
    plan["argv"][2] = "/code/other.py"
    row["plan_hash"] = fingerprint(plan)
    with pytest.raises(Problem, match="research_form"):
        verify_inputs(lab.store, row)


def test_no_pair_ceiling_and_explicit_unlimited_override(lab):
    p = register(lab, timeout_s=7200, vram_limit_mib=4000, memory_limit_mib=12000)
    endpoint = f"/projects/{p}/batches"
    data = submit(lab, p, 103)
    data["conditions"][0].update(
        seed=-1, research={"timeout_s": None, "vram_limit_mib": None, "memory_limit_mib": None}
    )
    keys = lab.pc.post(endpoint, **data)["run_ids"]
    assert len(set(keys)) == 103
    changed = copy.deepcopy(data)
    changed["conditions"][0]["research"].pop("timeout_s")
    lab.pc.post(endpoint, **changed, code=409)
    first = lab.pc.get(f"/runs/{keys[0]}")["plan"]
    last = lab.pc.get(f"/runs/{keys[-1]}")["plan"]
    assert first["seed"] == -1 and last["seed"] == 2**32 + 102
    for key in ("memory_limit_mib", "timeout_s", "vram_limit_mib"):
        assert first["research"][key] is None and last["research"][key]
    assert not first.get("training") and "--depth=41" in first["argv"]


@pytest.mark.parametrize(
    "override",
    [
        {"research": {"venv": "/tmp/elsewhere"}},
        {"research": {"sharing": "desktop"}},
        {"research": {"timeout_s": 0}},
        {"research": {"vram_limit_mib": -1}},
        {"research": {"memory_limit_mib": True}},
        {"research": {"arguments": "run.sh"}},
        {"research": {"arguments": ["ab\0cd"]}},
        {"research": {"arguments": ["--other"]}},
        {"seed": "0; command"},
        {"seed": 1.5},
        {"seed": 2**55},
        {"argv": ["sh", "-c", "test"]},
        {"parameters": {"depth": 3, "model": "else"}},
    ],
)
def test_bad_condition_is_atomic(lab, override):
    p = register(lab)
    data = submit(lab, p, 2)
    data["conditions"][1].update(override)
    lab.pc.post(f"/projects/{p}/batches", **data, code=422)
    with lab.store.tx() as db:
        assert db.execute("SELECT * FROM runs").fetchone() is None


def test_pc_can_lock_arguments_and_mobile_cannot_add_a_program(lab):
    p = register(lab, editable_arguments=False)
    data = submit(lab, p, research={"arguments": ["{depth}", "{model}", "new"]})
    assert lab.phone.post(f"/projects/{p}/batches", **data, code=422)["code"] == "argument_scope"
    project = lab.phone.view(p)["project"]
    assert project["spec"]["research"]["inputs"] == ["training"]
    assert "root" not in project["spec"]


@pytest.mark.parametrize(
    "patch,expected",
    [
        ({"state": "absent"}, "absent"),
        ({"state": "probe_error"}, "probe_error"),
        ({"utilization_percent": None}, "probe_error"),
        ({"temperature_c": None}, "probe_error"),
        ({"utilization_percent": 21}, "gpu_load"),
        ({"free_bytes": 511 << 20}, "insufficient_memory"),
        ({"compute": {"303": None}}, "probe_error"),
        ({"compute": {"303": 100 << 20, "800": 0}, "graphics": ["303", "800"]}, "busy"),
        ({"graphics": ["303"]}, "busy"),
        ({"compute": {}, "state": "idle", "utilization_percent": 90}, "gpu_load"),
        ({"state": "busy", "compute": {}}, "probe_error"),
        ({"uuid": "other"}, "probe_error"),
    ],
)
def test_busy_is_held_and_released_on_fresh_reading(lab, fake, patch, expected):
    sample, _, _, starts = fake
    p = register(lab, sharing="desktop", min_vram_mib=512)
    key = lab.phone.post(f"/projects/{p}/batches", **submit(lab, p))["run_ids"][0]
    sample.update(patch)
    scheduler = Scheduler(lab.store)
    scheduler.tick()
    with lab.store.tx() as db:
        row = run_row(db, key)
        assert row["state"] == "held" and row["reason"] == expected
        assert not starts and slot(db)["run_id"] is None and row["token"] is None
    sample.update(GPU)
    scheduler.next_device = 0
    scheduler.tick()
    assert starts == [key]


def test_strict_registration_and_changed_external_data(lab, fake):
    p = register(lab, sharing="exclusive")
    key = lab.phone.post(f"/projects/{p}/batches", **submit(lab, p))["run_ids"][0]
    Scheduler(lab.store).tick()
    assert lab.pc.get(f"/runs/{key}")["reason"] == "busy"
    (lab.path / "my data/rows.bin").write_text("different")
    fake[0].update(state="idle", compute={})
    Scheduler(lab.store).tick()
    row = lab.pc.get(f"/runs/{key}")
    assert row["reason"] == "input_drift"
    assert row["history"][-1]["drift"][0]["name"] == "data/training/rows.bin"
    assert not fake[-1]


@pytest.mark.parametrize("which", ["env", "inputs", "data"])
def test_never_follow_a_replaced_or_unsafe_scope(lab, which):
    if which == "env":
        with pytest.raises(Problem, match="protected_root"):
            register(lab, venv=str(lab.store.root))
        return
    p = register(lab)
    rev = lab.pc.revision(p)
    selected = lab.path / ("my data/rows.bin" if which == "inputs" else "custom/profiles.bin")
    selected.unlink()
    selected.symlink_to(lab.store.path)
    lab.pc.post(f"/projects/{p}/revisions", 3, code=409)
    assert not (lab.store.root / "snapshots" / rev / "data/airm.sqlite3").exists()


def test_new_external_process_cannot_borrow_the_background_reading(fake):
    sample, ids, _, _ = fake
    plan = {"research": {"sharing": "desktop"}, "gpu_uuid": UUID, "min_vram_mib": 4096}
    admission = occupancy.Admission(plan)
    low = admission.review(sample)
    assert low["admission"] == "shared_desktop" and low["desktop_count"] == 2
    assert all(pid not in low for pid in ids)
    ids["304"]["start"] += 1
    with pytest.raises(Problem, match="busy"):
        admission.review(sample)
    ids["304"]["start"] -= 1
    sample["compute"].pop("303")
    with pytest.raises(Problem, match="busy"):
        admission.review(sample)
    sample["compute"]["900"] = 0
    with pytest.raises(Problem, match="busy"):
        admission.review(sample)
    # Once launched even a conservative desktop start is advisory: another
    # application opening is not permission to terminate an overnight run.
    sample.update(utilization_percent=99, free_bytes=1)
    observed = admission.review(sample, running=True)
    assert observed["external_count"] == 2
    assert set(observed["warnings"]) == {"gpu_coexistence", "low_vram"}


def test_unknown_real_process_never_admitted_by_low_load():
    with pytest.raises(Problem, match="busy"):
        desktop.identity(str(os.getpid()), binaries=occupancy.PROGRAMS)


def test_monitor_distinguishes_service_children_and_user_selected_limits(lab, fake, monkeypatch):
    sample, _, _, _ = fake
    p = register(lab)
    key = lab.phone.post(f"/projects/{p}/batches", **submit(lab, p))["run_ids"][0]
    row = lab.pc.get(f"/runs/{key}")
    plan = row["plan"]
    admission = occupancy.Admission(plan)
    admission.review(sample)
    row.update(pid=101, cgroup="case")
    original = Path.read_text

    def read(path, *args, **kwargs):
        return {
            "cpu.stat": "usage_usec 123\n",
            "memory.current": str(500 << 20),
            "cgroup.procs": "101\n102\n",
        }.get(path.name) or original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    sample["compute"].update({"101": 2350 << 20, "102": 999 << 20})
    sample["utilization_percent"] = 97
    data = supervisor.sample_to(lab.path, row, admission)
    assert not data["errors"] and set(data["gpu"]["run_vram_bytes"]) == {"101", "102"}
    assert "compute" not in data["gpu"] and "graphics" not in data["gpu"]
    assert occupancy.guard(plan, data) is None
    plan["research"]["vram_limit_mib"] = 3348
    assert occupancy.guard(plan, data) == "vram_limit"
    plan["research"]["vram_limit_mib"] = 3349
    assert occupancy.guard(plan, data) is None
    plan["research"]["memory_limit_mib"] = 499
    assert occupancy.guard(plan, data) == "memory_limit"
    plan["research"]["memory_limit_mib"] = None
    sample["compute"]["12345"] = 1
    reading = supervisor.sample_to(lab.path, row, admission)
    assert "gpu_coexistence" in reading["gpu"]["warnings"]
    assert occupancy.guard(plan, reading) is None
    strict = copy.deepcopy(plan)
    strict["research"]["sharing"] = "exclusive"
    isolated = occupancy.Admission(strict)
    isolated.review(sample | {"state": "idle", "compute": {}, "utilization_percent": 1})
    assert (
        occupancy.guard(strict, supervisor.sample_to(lab.path, row, isolated)) == "external_compute"
    )
    sample.update(state="probe_error", compute={})
    assert occupancy.guard(plan, supervisor.sample_to(lab.path, row, admission)) == "monitor_lost"


def test_gpu_evidence_is_fresh_and_only_consumed_once(lab, fake, monkeypatch):
    p = register(lab, sharing="desktop", min_vram_mib=512)
    key = lab.phone.post(f"/projects/{p}/batches", **submit(lab, p))["run_ids"][0]
    Scheduler(lab.store).tick()
    with lab.store.tx(True) as db:
        row = run_row(db, key)
        prop = props(row)
        supervisor.bind(db, key, row["token"], prop)
    plan = row["plan"]
    claim = occupancy.Admission(plan)
    reading = devices.desktop_reading(plan, claim)
    assert reading["state"] == "busy"
    valid = {
        "run_id": key,
        "plan_hash": row["plan_hash"],
        "revision": verify_inputs(lab.store, row),
        "argv": plan["argv"],
        "environment": plan["environment"],
        "cwd": plan["cwd"],
        "device": reading
        | {
            "window": {
                "samples": 21,
                "duration_ms": 10100,
                "peak_percent": 6,
                "min_free_bytes": 4800 << 20,
                "ended_ns": time.monotonic_ns(),
            }
        },
    }
    for patch in ({"duration_ms": 9999}, {"samples": 2}, {"peak_percent": 21}, {"ended_ns": 1}):
        altered = copy.deepcopy(valid)
        altered["device"]["window"].update(patch)
        with pytest.raises(Problem, match="gpu_unverified"), lab.store.tx(True) as db:
            supervisor.consume(db, key, row["token"], prop, altered, claim)
    with lab.store.tx(True) as db:
        supervisor.consume(db, key, row["token"], prop, valid, claim)
    with pytest.raises(Problem, match="not_authorized"), lab.store.tx(True) as db:
        supervisor.consume(db, key, row["token"], prop, valid, claim)


def test_tail_discards_only_incomplete_final_sample(tmp_path):
    data = "".join(
        encode({"mono_ns": i, "run_id": "one", "field": "x" * 218}) + "\n" for i in range(3000)
    )
    (tmp_path / "resources.jsonl").write_text(data + '{"invalid":')
    with root_handle(tmp_path) as root:
        readings = recent_samples(root, "one")
        assert [d["mono_ns"] for d in readings] == list(range(2500, 3000))
        with pytest.raises(Problem, match="resource_mismatch"):
            recent_samples(root, "two")


def test_memory_first_default_allows_compute_and_load_without_identity(lab, fake, monkeypatch):
    sample, _, _, starts = fake
    sample.update(compute={"7711": None}, utilization_percent=98, graphics=[])

    def unexpected(*args, **kwargs):
        pytest.fail("Default sharing must not require a desktop identity or a quiet window")

    monkeypatch.setattr(desktop, "identity", unexpected)
    monkeypatch.setattr(devices, "desktop_window", unexpected)
    p = register(lab)
    key = lab.phone.post(f"/projects/{p}/batches", **submit(lab, p))["run_ids"][0]
    Scheduler(lab.store).tick()
    assert starts == [key]
    with lab.store.tx(True) as db:
        row = run_row(db, key)
        prop = props(row)
        supervisor.bind(db, key, row["token"], prop)
    plan = row["plan"]
    assert plan["min_vram_mib"] == 0 and plan["research"]["sharing"] == "available"
    claim = occupancy.Admission(plan)
    sample.update(compute={"7711": None, "8800": 20}, free_bytes=300 << 20)
    reading = devices.desktop_reading(plan, claim)
    assert reading["state"] == "busy" and reading["admission"] == "available"
    assert "7711" not in encode(reading) and "8800" not in encode(reading)
    assert set(reading["warnings"]) == {"gpu_coexistence", "gpu_pressure", "low_vram"}
    assert "window" not in reading
    actual = {
        "run_id": key,
        "device": reading,
        "plan_hash": row["plan_hash"],
        "revision": verify_inputs(lab.store, row),
        "argv": plan["argv"],
        "environment": plan["environment"],
        "cwd": plan["cwd"],
    }
    with lab.store.tx(True) as db:
        assert supervisor.consume(db, key, row["token"], prop, actual, claim)["consumed_at"]
    assert (
        occupancy.guard(plan, {"gpu": {"state": "probe_error"}, "errors": ["probe_error"]}) is None
    )


@pytest.mark.parametrize(
    "reading,reason",
    [
        ({"state": "probe_error"}, "probe_error"),
        ({"state": "absent"}, "absent"),
        ({"free_bytes": 0}, "insufficient_memory"),
        ({"free_bytes": (1024 << 20) - 1}, "insufficient_memory"),
        ({"free_bytes": None}, "probe_error"),
    ],
)
def test_required_headroom_and_unknown_device_still_hold(lab, fake, reading, reason):
    p = register(lab)
    key = lab.pc.post(f"/projects/{p}/batches", **submit(lab, p, research={"min_vram_mib": 1024}))[
        "run_ids"
    ][0]
    fake[0].update(reading)
    Scheduler(lab.store).tick()
    row = lab.pc.get(f"/runs/{key}")
    assert (
        row["state"] == "held"
        and row["reason"] == reason
        and not row["consumed_at"]
        and not fake[-1]
    )


def test_user_can_opt_in_to_exclusivity_per_condition(lab, fake):
    p = register(lab)
    key = lab.pc.post(f"/projects/{p}/batches", **submit(lab, p, research={"exclusive": True}))[
        "run_ids"
    ][0]
    Scheduler(lab.store).tick()
    row = lab.pc.get(f"/runs/{key}")
    assert row["reason"] == "busy" and row["plan"]["research"]["sharing"] == "exclusive"
    assert not fake[-1]


def test_whitespace_is_part_of_research_values_and_argv(lab):
    p = register(lab)
    endpoint = f"/projects/{p}/batches"
    body = submit(
        lab,
        p,
        parameters={"depth": 1, "model": "  exact argument "},
        research={"arguments": ["{depth}", "a{model}b", " ", "", " --name "]},
    )
    key = lab.pc.post(endpoint, **body)["run_ids"][0]
    plan = lab.pc.get("/runs/" + key)["plan"]
    assert plan["argv"][-5:] == ["1", "a  exact argument b", " ", "", " --name "]
    assert plan["parameters"]["model"] == "  exact argument "
    with lab.store.tx() as db:
        verify_inputs(lab.store, run_row(db, key))


def installed(lab):
    import base64
    import hashlib

    venv = lab.path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to("/usr/bin/python3.14")
    (venv / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
    site = venv / "lib/python3.14/site-packages"
    dist = site / "sample-1.0.dist-info"
    dist.mkdir(parents=True)
    module = lab.path / "cached.py"
    module.write_bytes(b"x = 24\n")
    os.link(module, site / "sample.py")
    sha = (
        base64.urlsafe_b64encode(hashlib.sha256(module.read_bytes()).digest()).decode().rstrip("=")
    )
    (dist / "RECORD").write_text(f"sample.py,sha256={sha},7\n")
    return venv, site, module


def test_read_only_hardlinked_wheel_must_be_inventory_verified(lab, fake):
    venv, site, cache = installed(lab)
    p = register(lab, venv=str(venv))
    key = lab.pc.post(f"/projects/{p}/batches", **submit(lab, p))["run_ids"][0]
    cfg = lab.pc.get("/runs/" + key)["plan"]["environment"]
    assert cfg["research"]["versions"] == {"sample": "1.0"}
    assert cfg["bootstrap"]["python"] == cfg["python"] and cfg["packages"].startswith("/packages")
    cache.write_bytes(b"x = 25\n")
    Scheduler(lab.store).tick()
    detail = lab.pc.get("/runs/" + key)
    assert detail["state"] == "held" and detail["reason"] == "research_environment"
    assert not fake[-1] and (site / "sample.py").read_bytes() == b"x = 25\n"


@pytest.mark.parametrize("path", ["unregistered", "input", "code", "record"])
def test_hardlinks_stay_prohibited_outside_verified_distributions(lab, path):
    venv, site, cache = installed(lab)
    if path in {"unregistered", "record"}:
        if path == "unregistered":
            os.link(cache, site / "unrecorded.py")
        else:
            os.link(site / "sample-1.0.dist-info/RECORD", lab.path / "extra")
        with pytest.raises(Problem, match="unsafe_file"):
            register(lab, venv=str(venv))
    else:
        p = register(lab, venv=str(venv))
        first = lab.pc.view(p)["project"]["version"]
        original = lab.path / ("my data/rows.bin" if path == "input" else "custom/new.py")
        os.link(original, lab.path / "unexpected")
        lab.pc.post(f"/projects/{p}/revisions", first, code=409)


def test_backup_destination_must_not_touch_venv_or_external_input(lab):
    from airm import archive

    venv, _, _ = installed(lab)
    register(lab, venv=str(venv))
    for root in (venv, lab.path / "my data", lab.path / "custom"):
        target = root / "backup"
        with pytest.raises(Problem, match="unsafe_archive"):
            archive.offline(lab.store, target)
        assert not target.exists()


def test_existing_research_revision_checks_external_data_copy(lab):
    p = register(lab)
    rid = lab.pc.revision(p)
    assert lab.pc.revision(p) == rid
    placed = lab.store.root / "snapshots" / rid / "data/training/rows.bin"
    placed.write_bytes(b"\x00\xff")
    assert lab.pc.post(f"/projects/{p}/revisions", 2, code=409)["code"] == "snapshot_changed"
    assert (lab.path / "my data/rows.bin").read_bytes() == b"\x01\xff"
    assert placed.read_bytes() == b"\x00\xff"
