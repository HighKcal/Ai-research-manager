"""Shared browser and independent evidence checks. This module never starts a worker."""

import hashlib
import itertools
import math
import shutil
import statistics

from playwright.sync_api import expect
from test_queue import sign

from airm import training
from airm.catalog import Specification, register_root
from airm.common import decode
from airm.db import one
from airm.jobs import slot


def example(lab, uuid=None):
    config = decode((training.ROOT / "project.example.json").read_bytes())
    src = lab.path / "training"
    src.mkdir()
    for name in ("train.py", "synthetic.json"):
        shutil.copyfile(training.ROOT / name, src / name)
    config["root"] = str(src)
    if uuid:
        config.update(training="cuda", gpu_uuid=uuid)
    pid = lab.pc.register(register_root(lab.store, Specification.model_validate(config)))
    rid = lab.pc.revision(pid)
    return pid, rid


def browser_batch(lab, services, page, pid, backend):
    page.set_default_timeout(20000)
    sign(page, services.origin, lab.admin_secret)
    page.get_by_label("프로젝트 선택").select_option(pid)
    page.get_by_role("button", name="실험", exact=True).click()
    page.get_by_role("button", name="새 묶음").click()
    page.get_by_label("묶음 이름").fill("학습률 A/B")
    for i, lr in enumerate(training.LEARNING_RATES):
        selector = page.get_by_label("lr", exact=True).nth(i)
        expect(selector).to_have_value('"' + lr + '"')
        expect(page.get_by_label("시드", exact=True).nth(i)).to_have_value("17")
        if backend == "cuda":
            expect(selector).to_be_disabled()
    page.get_by_role("button", name="순서와 명령 확인").click()
    expect(
        page.get_by_text("PyTorch 2.16.0+" + ("cu132" if backend == "cuda" else "cpu"), exact=False)
    ).to_be_visible()
    for lr in training.LEARNING_RATES:
        expect(page.get_by_text("/code/train.py --seed 17 --lr " + lr, exact=False)).to_be_visible()
    # Hashing the full CUDA runtime may outlast a DOM assertion. First verify that the
    # actual batch POST committed, then apply the normal rendering deadline to its result.
    path = services.origin + "/api/v1/projects/" + pid + "/batches"
    with page.expect_response(
        lambda response: response.url == path and response.request.method == "POST"
    ) as submission:
        page.get_by_role("button", name="2건 등록").click()
    assert submission.value.status == 201
    expect(page.locator(".run-row")).to_have_count(2)
    batch = lab.pc.view(pid)["batches"][0]
    assert [x["device"] for x in batch["runs"]] == ["gpu" if backend == "cuda" else "cpu"] * 2
    return batch["batch_id"], [r["run_id"] for r in batch["runs"]]


def check_pair(lab, page, keys, revision, backend, *, simulated=False, desktop=False):
    prev = 0
    losses = []
    samples = []
    for i, key in enumerate(keys):
        r = lab.pc.get("/runs/" + key)
        assert r["state"] == "succeeded" and r["exit_code"] == 0
        assert r["collection"] == "valid" and r["training"]["backend"] == backend
        assert r["plan"]["training"] == backend and r["device"] == (
            "cpu" if backend == "cpu" else "gpu"
        )
        assert (
            r["actual_revision_id"] == revision
            and r["actual"]["revision"]["files"] == training.allowed_inputs()
        )
        assert r["actual"]["env"]["AIRM_BACKEND"] == backend
        assert r["actual"]["environment"] == r["plan"]["environment"]
        if desktop:
            assert backend == "cuda" and not simulated
            assert (
                r["actual"]["device"]["state"] == "busy"
                and r["actual"]["device"]["desktop_count"] == 3
            )
        else:
            assert r["actual"]["device"]["state"] == "idle"
        assert r["actual"]["run_id"] == key
        assert r["unit_result"]["InvocationID"] == r["invocation"]
        assert r["consumed_at"] and r["released_at"] and r["resources"]
        assert len([h for h in r["history"] if h["state"] == "running"]) >= 1
        assert r["metrics"]["source"] == ("simulated" if simulated else "measured")
        assert (r["actual"]["device"].get("source") == "simulated") == simulated
        root = lab.store.root / "runs" / key
        out = root / "out"
        checkpoint = decode((out / "checkpoint.json").read_bytes())
        rows = [decode(line) for line in (out / "observations.jsonl").read_bytes().splitlines()]
        assert [decode(line) for line in (root / "stdout").read_bytes().splitlines()] == rows
        assert [x["event"] for x in rows] == ["start"] + ["step"] * 24 + ["end"]
        assert all(
            x["run_id"] == key
            and x["boot"] == r["boot"]
            and x["backend"] == backend
            and x["pid"] == r["ns_pid"]
            for x in rows
        )
        start = decode((root / "start.json").read_bytes())
        end = decode((root / "end.json").read_bytes())
        assert start["pid"] == r["pid"] and start["invocation"] == r["invocation"]
        assert prev <= r["started_ns"] <= rows[0]["ns"] < rows[-1]["ns"] <= r["ended_ns"]
        assert r["ended_ns"] - r["started_ns"] < 60 * 10**9 and end["exit_code"] == 0
        prev = r["ended_ns"]
        assert checkpoint["seed"] == 17 and checkpoint["lr"] == training.LEARNING_RATES[i]
        assert checkpoint["after"] != checkpoint["before"]
        assert all(x["gradient"] > 0 for x in rows[1:-1])
        assert checkpoint["loss"] == rows[-1]["loss"] == r["metrics"]["value"]
        assert math.isclose(training.score(checkpoint["after"]), checkpoint["loss"], rel_tol=1e-5)
        assert len(r["artifacts"]) == 3
        for artifact in r["artifacts"]:
            assert (
                hashlib.sha256((out / artifact["name"]).read_bytes()).hexdigest()
                == artifact["sha256"]
            )
        assert all(s["run_id"] == key and not s["errors"] for s in r["resources"])
        if backend == "cuda":
            assert all(x["gpu"] for x in r["resources"])
            assert any(s["gpu"]["run_vram_bytes"].get(str(r["pid"])) for s in r["resources"])
            assert 0 < checkpoint["peak_bytes"] < training.PEAK
        else:
            assert (
                all(x["gpu"] is None for x in r["resources"]) and checkpoint["peak_bytes"] is None
            )
        samples.append(len(r["resources"]))
        losses.append(checkpoint["loss"])
    with lab.store.tx() as db:
        assert slot(db)["run_id"] is None
        assert one(db, "SELECT count(*) n FROM runs WHERE consumed_at IS NOT NULL")["n"] == 2
    change = lab.pc.get("/compare?baseline_id=" + keys[0] + "&target_id=" + keys[1] + "&metric=mse")
    assert change["changed"] == {"parameters.lr": ["0.01", "0.05"]}
    assert (
        math.isclose(change["delta"], losses[1] - losses[0], abs_tol=1e-12)
        and change["direction"] == "improved"
    )
    page.locator(".run-row").nth(1).click()
    expect(page.get_by_text("검증 손실", exact=True)).to_be_visible()
    expect(page.get_by_text("개선", exact=True)).to_be_visible()
    # The final observation can come early. The refresh delay is not a measurement.
    readings = lab.pc.get("/runs/" + keys[1])["resources"]
    stamps = [s["mono_ns"] for s in readings]
    median_ns = statistics.median(b - a for a, b in itertools.pairwise(stamps))
    spacing = "1 ms 미만" if median_ns < 10**6 else f"{math.floor(median_ns / 10**6 + 0.5)} ms"
    expect(page.locator("#resources")).to_contain_text(
        f"최근 표본 {len(stamps)}개 · 간격 중앙값 {spacing}"
    )
    if simulated:
        expect(
            page.get_by_text("실행 VRAM · 표본 최대 64.0 MiB · 24/24개 관측 · 모의", exact=True)
        ).to_be_visible()
        expect(page.get_by_text("모의 장치 · PyTorch", exact=False)).to_be_visible()
    expect(page.locator(".console").first).to_contain_text(keys[1])
    slider = page.get_by_label("손실 조회 단계")
    slider.press("Home")
    expect(page.get_by_text("0단계 · ", exact=False)).to_be_visible()
    slider.press("End")
    expect(page.get_by_text("24단계 · ", exact=False)).to_be_visible()
    page.get_by_text("가중치 갱신과 체크포인트 대조").click()
    expect(page.get_by_text("마지막 기울기 크기")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(
        "train",
        "simulated" if simulated else "measured",
        backend,
        [k[:8] for k in keys],
        losses,
        change["delta"],
        samples,
        flush=True,
    )
