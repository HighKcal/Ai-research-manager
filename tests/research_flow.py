"""Independent observations and CLI-driven setup for a user-defined research project."""

import hashlib
import math
import random
import shutil
from decimal import Decimal

from airm import training
from airm.catalog import Specification, register_root
from airm.common import PLATFORM, decode
from airm.db import one
from airm.jobs import slot

ROOT = PLATFORM / "configs/research"
CASES = [
    (462, 2, "0.084", 31),
    (291, 3, "0.025", 36),
    (291, 3, "0.080", 36),
    (291, 3, "0.155", 36),
]


def project(lab, gpu_uuid=None, *, desktop_apps=None, with_packages=True):
    cfg = decode((ROOT / "project.example.json").read_bytes())
    src = lab.path / "research"
    src.mkdir()
    for name in cfg["files"] + cfg["data"]:
        shutil.copyfile(ROOT / name, src / name)
    cfg["root"] = str(src)
    if gpu_uuid:
        cfg["gpu_uuid"] = gpu_uuid
    if desktop_apps is not None:
        cfg["research"].update(sharing="desktop", desktop_apps=desktop_apps)
    runtime = training.ROOT / (".venv-cuda" if gpu_uuid else ".venv")
    cfg["research"]["venv"] = str(runtime) if with_packages else None
    key = lab.pc.register(register_root(lab.store, Specification.model_validate(cfg)))
    return key, lab.pc.revision(key)


def condition(revision, index, device="cpu"):
    seed, degree, lr, steps = CASES[index]
    options = (
        {"timeout_s": 90, "vram_limit_mib": 2048, "min_vram_mib": 4096} if device == "gpu" else {}
    )
    return {
        "name": f"모형 {index}",
        "parameters": {"degree": degree, "lr": lr, "steps": str(steps)},
        "revision_id": revision,
        "seed": seed,
        "form_version": 1,
        "device": device,
        "baseline": 1,
        "research": options,
    }


def batch(lab, key, rev, indices, device="cpu"):
    p = lab.pc.view(key)["project"]
    return lab.pc.post(
        f"/projects/{key}/batches",
        p["version"],
        title="연구 조건",
        scope_hash=p["scope_hash"],
        conditions=[condition(rev, i, device) for i in indices],
        code=201,
    )["run_ids"]


def verify_curve(model, steps):
    """Recompute the fixture's entire trajectory without importing a training library."""
    fixture = decode((ROOT / "points.json").read_bytes())
    gen = random.Random(fixture["data_seed"])
    target = fixture["target"]
    n = fixture["train"]
    x = [gen.uniform(-1, 1) for _ in range(n + fixture["validation"])]
    y = [sum(w * t**i for i, w in enumerate(target)) for t in x]
    gen = random.Random(model["seed"])
    weights = [gen.uniform(-0.1, 0.1) for _ in range(model["degree"] + 1)]
    assert model["before"] == weights

    def residuals():
        return [
            sum(w * t**i for i, w in enumerate(weights)) - actual
            for t, actual in zip(x, y, strict=True)
        ]

    def close(a, b):
        assert math.isclose(a, b, rel_tol=5e-5, abs_tol=2e-6), (a, b)

    def mse(errors):
        return sum(e**2 for e in errors) / len(errors)

    close(model["initial"], mse(residuals()[n:]))
    for i, step in enumerate(steps, 1):
        errors = residuals()[:n]
        gradient = [
            2 * sum(e * t**j for e, t in zip(errors, x[:n], strict=True)) / n
            for j in range(len(weights))
        ]
        assert step["step"] == i and step["gradient"] > 0
        close(step["train"], mse(errors))
        close(step["gradient"], math.hypot(*gradient))
        weights = [w - model["lr"] * g for w, g in zip(weights, gradient, strict=True)]
        close(step["loss"], mse(residuals()[n:]))
    assert model["before"] != model["after"]
    for a, b in zip(weights, model["after"], strict=True):
        close(a, b)
    close(model["loss"], mse(residuals()[n:]))


def validate(lab, keys, rev, backend, indices):
    previous = 0
    losses = []
    invocations = set()
    for key, case in zip(keys, indices, strict=True):
        seed, degree, rate, count = CASES[case]
        r = lab.pc.get("/runs/" + key)
        plan = r["plan"]
        assert r["state"] == "succeeded" and r["exit_code"] == 0 and r["collection"] == "valid"
        assert r["boot"] and r["consumed_at"] and r["released_at"] and r["cleaned_at"]
        assert (
            r["invocation"] == r["unit_result"]["InvocationID"]
            and r["invocation"] not in invocations
        )
        invocations.add(r["invocation"])
        assert r["metrics"]["source"] == "measured" and r["actual_revision_id"] == rev
        assert r["actual"]["env"]["AIRM_BACKEND"] == backend
        assert (
            r["actual"]["argv"] == plan["argv"]
            and r["actual"]["environment"] == plan["environment"]
        )
        assert not plan.get("training") and plan["research"]
        assert plan["parameters"] == {"degree": degree, "steps": str(count), "lr": rate}
        assert int(plan["seed"]) == seed and r["training"] is None
        root = lab.store.root / "runs" / key
        out = root / "out"
        trace = [decode(line) for line in (out / "observations.jsonl").read_bytes().splitlines()]
        assert trace == [decode(line) for line in (root / "stdout").read_bytes().splitlines()]
        assert [x["event"] for x in trace] == ["start", *(["step"] * count), "end"]
        model = decode((out / "checkpoint.json").read_bytes())
        assert model["seed"] == seed and model["steps"] == count and model["degree"] == degree
        assert model["lr"] == float(rate) and model["run_id"] == key
        assert all(
            x["run_id"] == key
            and x["boot"] == r["boot"]
            and x["pid"] == r["ns_pid"]
            and x["device"] == model["device"] == backend
            for x in trace
        )
        assert model["torch"] == plan["environment"]["research"]["versions"]["torch"]
        assert model["loss"] == r["metrics"]["value"] == trace[-1]["loss"] == trace[-2]["loss"]
        assert previous <= r["started_ns"] <= trace[0]["ns"] < trace[-1]["ns"] <= r["ended_ns"]
        previous = r["ended_ns"]
        verify_curve(model, trace[1:-1])
        for file in ("start", "end", "supervisor"):
            proof = decode((root / (file + ".json")).read_bytes())
            assert proof["run_id"] == key and proof["invocation"] == r["invocation"]
        assert len(r["artifacts"]) == 3
        for item in r["artifacts"]:
            assert hashlib.sha256((out / item["name"]).read_bytes()).hexdigest() == item["sha256"]
        readings = [decode(line) for line in (root / "resources.jsonl").read_bytes().splitlines()]
        assert readings and all(x["run_id"] == key and not x["errors"] for x in readings)
        if backend == "cuda":
            assert r["device"] == "gpu" and model["peak_bytes"] > 0
            assert r["ended_ns"] - r["started_ns"] <= 90 * 10**9
            assert (
                plan["research"]["timeout_s"] == 90 and plan["research"]["vram_limit_mib"] == 2048
            )
            start = r["actual"]["device"]
            window = start["window"]
            assert (
                window["duration_ms"] >= 10000
                and window["peak_percent"] <= 20
                and window["min_free_bytes"] >= 4096 << 20
            )
            assert start["uuid"] == plan["gpu_uuid"] and start.get("source") is None
            assert start["admission"] in ("shared_desktop", "exclusive")
            assert "compute" not in start and "graphics" not in start
            assert all(
                x["gpu"]["uuid"] == start["uuid"] and not x["gpu"].get("source") for x in readings
            )
            allocations = [sum(x["gpu"]["run_vram_bytes"].values()) for x in readings]
            assert 0 < max(allocations) <= 2048 << 20
            assert any(x["gpu"]["run_vram_bytes"].get(str(r["pid"])) for x in readings)
        else:
            assert (
                r["device"] == "cpu"
                and all(x["gpu"] is None for x in readings)
                and model["peak_bytes"] is None
            )
        losses.append(model["loss"])
    with lab.store.tx() as db:
        assert (
            not slot(db)["run_id"] and not one(db, "SELECT count(*) n FROM training_permits")["n"]
        )
    for key, value in zip(keys[1:], losses[1:], strict=True):
        comp = lab.pc.get(f"/compare?baseline_id={keys[0]}&target_id={key}&metric=mse")
        assert comp["delta"] == float(Decimal(str(value)) - Decimal(str(losses[0])))
        assert "parameters.lr" in comp["changed"]
    return losses


def browser_submit(
    lab, services, page, key, indices, *, gpu: bool, trial=False, exclusive=False, mobile=False
):
    """Exercise the actual web controls. Do not start a worker in this function."""
    from playwright.sync_api import expect
    from test_queue import sign

    page.set_default_timeout(20000)
    sign(page, services.origin, lab.mobile_secret if mobile else lab.admin_secret)
    page.get_by_label("프로젝트 선택").select_option(key)
    page.get_by_role("button", name="실험", exact=True).click()
    page.get_by_role("button", name="새 묶음").click()
    page.get_by_label("묶음 이름").fill("단일 실행" if len(indices) == 1 else "학습률과 기준")
    for i, idx in enumerate(indices):
        seed, degree, lr, steps = CASES[idx]
        if i:
            page.get_by_role("button", name="복제", exact=True).last.click()

        def field(name, index=i):
            if name == "장치":
                return page.get_by_role("combobox", name=name, exact=True).nth(index)
            return page.get_by_label(name, exact=True).nth(index)

        expect(field("장치")).to_have_value("gpu" if gpu else "cpu")
        if gpu:
            strict = page.get_by_role("checkbox", name="엄격한 단독 실행").nth(i)
            if i == 0:
                expect(strict).not_to_be_checked()
            strict.set_checked(exclusive)
            if not trial:
                expect(field("시작 시 여유 VRAM (MiB)")).to_have_value("0")
                expect(field("VRAM 한도 (MiB)")).to_have_value("")
        field("시드").fill(str(seed))
        field("degree").select_option(str(degree))
        field("lr").fill(lr)
        field("steps").fill(str(steps))
        if trial:
            field("시간 한도 (초)").fill("90")
            if gpu:
                field("시작 시 여유 VRAM (MiB)").fill("4096")
                field("VRAM 한도 (MiB)").fill("2048")
        if not i:
            page.get_by_text("명령 인자 ·", exact=False).first.click()
            for arg in ("--label", "직접 선택한 조건 · 실험 A"):
                page.get_by_role("button", name="인자 추가", exact=True).first.click()
                page.locator(".literal-arg").get_by_role("textbox").last.fill(arg)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    expect(page.get_by_label("시드", exact=True)).to_have_count(len(indices))
    page.get_by_role("button", name="순서와 명령 확인").click()
    expect(page.get_by_text("직접 선택한 조건 · 실험 A", exact=False)).to_have_count(len(indices))
    if not trial:
        expect(page.get_by_text("시간 제한 없음", exact=False)).to_have_count(len(indices))
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    url = services.origin + f"/api/v1/projects/{key}/batches"
    with page.expect_response(lambda r: r.request.method == "POST" and r.url == url) as result:
        page.get_by_role("button", name=f"{len(indices)}건 등록", exact=True).click()
    assert result.value.status == 201
    keys = result.value.json()["run_ids"]
    assert len(keys) == len(indices)
    with lab.store.tx() as db:
        rows = db.execute(
            "SELECT run_id, device_id FROM runs WHERE batch_id=? ORDER BY position",
            (result.value.json()["batch_id"],),
        ).fetchall()
    assert [r["run_id"] for r in rows] == keys
    assert {r["device_id"] for r in rows} == {(lab.phone if mobile else lab.pc).auth["device_id"]}
    for k, index in zip(keys, indices, strict=True):
        r = lab.pc.get("/runs/" + k)
        plan = r["plan"]
        assert plan["argv"][-2:] == ["--label", "직접 선택한 조건 · 실험 A"]
        assert plan["research"]["timeout_s"] == (90 if trial else None)
        assert plan["research"]["vram_limit_mib"] == (2048 if trial and gpu else None)
        assert plan["research"]["exclusive"] is exclusive
        assert plan["device"] == ("gpu" if gpu else "cpu")
        assert plan["parameters"]["lr"] == CASES[index][2] and plan["seed"] == CASES[index][0]
        assert r["baseline_id"] == keys[0] and not r["dependency_id"]
        if gpu and trial:
            assert plan["min_vram_mib"] == 4096
    return keys
