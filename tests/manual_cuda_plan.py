"""Opt-in PC exercise. Never autocollected. Even --check-in reads the real device.

The browser registers the project, revision and recipe, inspects the immutable
grant and accepts it once. Only the normal worker can select or issue runs.
No interception, replay of a lost acceptance or writes to the experiment ledger.
"""

import argparse
import itertools
import math
import os
import shutil
import time
from contextlib import suppress
from pathlib import Path

import pynvml
from conftest import Services
from manual_cuda import finish
from manual_t23 import idle, save
from playwright.sync_api import expect, sync_playwright
from t23_observer import preflight, read_gpu, safe
from t23_workloads import MIB, MIN_FREE, RAM, VRAM
from test_browser import sign_in

from airm import gpu_meter, gpu_reports, research
from airm.catalog import Specification, register_root
from airm.common import PLATFORM, Record, decode, digest, encode, fingerprint, require
from airm.db import overlaps
from airm.files import root_handle
from airm.jobs import run_row, slot
from tests.support import API, TEST_WAIT_SECONDS, Lab, integration_turn, make_lab

EXAMPLE = PLATFORM / "configs/gpu"
TIMEOUT = 40
WINDOW = 300
PAIRS = [[1, 16], [16, 1]]
SEED = 123


def recipe(root: Path, venv: Path, uuid: str) -> tuple[Specification, Record]:
    spec = decode((EXAMPLE / "project.example.json").read_bytes())
    spec.update(root=str(root), gpu_uuid=uuid)
    spec["research"].update(
        venv=str(venv),
        min_vram_mib=MIN_FREE,
        memory_limit_mib=RAM,
        vram_limit_mib=VRAM,
        timeout_s=TIMEOUT,
        seed=SEED,
    )
    profile = decode((EXAMPLE / "profile.example.json").read_bytes())
    profile.update(pairs=PAIRS, cuda_trial=gpu_meter.TRIAL, ram_b=3072 * MIB)
    return Specification.model_validate(spec), profile


def post(page, ending: str, action) -> Record:
    with page.expect_response(
        lambda r: r.request.method == "POST" and r.url.endswith(ending), timeout=45000
    ) as result:
        action.click()
    response = result.value
    if not response.ok:
        raise RuntimeError(f"{ending}: {response.status} {response.json().get('code')}")
    return response.json()


def button(parent, label):
    return parent.get_by_role("button", name=label, exact=True)


def pc_session(browser, lab: Lab, services: Services):
    page = browser.new_page(viewport={"width": 1280, "height": 900}, service_workers="block")
    page.set_default_timeout(25000)
    sign_in(page, services.origin, lab.admin_secret)
    return page


def register(page, profile: Record) -> tuple[str, str, str]:
    button(page, "PC 관리 열기").click()
    project = post(page, API + "/projects", button(page, "지침과 범위 확인 후 등록"))
    pid = project["project_id"]
    button(page, "코드 버전 0개").click()
    rev = post(page, "/revisions", button(page, "현재 코드 등록"))
    page.get_by_label("프로젝트 선택").select_option(pid)
    button(page, "실험").click()
    page.get_by_text("GPU 학습 프로필", exact=True).click()
    post(page, "/gpu-control", button(page, "GPU 계획 켜기"))
    expect(page.locator("body")).to_contain_text("이 서버의 GPU 계획 · 켜짐")
    if not page.get_by_label("프로필 JSON").is_visible():
        page.get_by_text("GPU 학습 프로필", exact=True).click()
    page.get_by_label("프로필 JSON").fill(encode(profile))
    saved = post(page, "/gpu-profiles", button(page, "프로필 등록"))
    expect(page.get_by_text(profile["level"] + " · regression", exact=True).first).to_be_visible()
    return pid, rev["revision_id"], saved["profile_id"]


def proposal(
    page, lab: Lab, ids: tuple[str, str, str], name: str, baseline: str | None, cap: int, uuid: str
):
    pid, rid, profile = ids
    page.get_by_label("프로젝트 선택").select_option(pid)
    button(page, "실험").click()
    page.get_by_role("button", name="새 묶음").click()
    page.get_by_label("묶음 이름").fill(name)
    page.get_by_label("조건 이름", exact=True).fill(name)
    page.get_by_role("combobox", name="장치", exact=True).select_option("gpu")
    page.get_by_label("mb", exact=True).select_option("1")
    page.get_by_label("ga", exact=True).select_option("16")
    page.get_by_label("시드", exact=True).fill(str(SEED))
    page.get_by_role("combobox", name="비교 기준", exact=True).select_option(baseline or "")
    page.get_by_text("GPU 설정 검토", exact=True).click()
    page.get_by_label("남길 여유 (MiB)").fill("1536")
    auto = cap > 1
    page.get_by_role("combobox", name="실행 방식", exact=True).select_option(
        "auto" if auto else "reproduce"
    )
    page.get_by_label("시작 권한 유효 시간 (초)").fill("300")
    if auto:
        page.get_by_label("시험 횟수 상한").fill("2")
        page.get_by_label("시험 한 건 (초)").fill(str(TIMEOUT))
        page.get_by_label("시험 전체 (초)").fill("200")
        page.get_by_label("미측정 후보 시험 허용").check()
        for m, a in PAIRS:
            expect(page.get_by_label(f"{m}×{a}", exact=True)).to_be_checked()
    preview = post(page, "/gpu-preview", button(page, "계획 미리보기"))
    save(lab.path / (name + ".preview.json"), preview)
    require(
        preview["level"] == "L2"
        and preview["budget"]["source"] == "measured"
        and preview["availability"] == "available"
        and preview["budget"]["capacity_b"] == VRAM * MIB
        and all(c["eligible"] for c in preview["candidates"]),
        "trial_preview",
    )
    draft = post(page, "/gpu-plans", button(page, "GPU 계획 초안 만들기"))
    key = draft["gpu_plan_id"]
    grant = draft["grant"]
    policy = draft["policy"]
    original = draft["requested"]
    require(
        draft["project_id"] == pid
        and draft["profile_id"] == profile
        and draft["revision_id"] == rid
        and draft["state"] == "draft"
        and not draft["issued"]
        and draft["max_starts"] == cap
        and grant["gpu_uuid"] == uuid
        and grant["preview_hash"] == preview["preview_hash"]
        and grant["cuda_trial"] == gpu_meter.TRIAL
        and grant["level"] == "L2"
        and grant["pairs"] == (PAIRS if auto else PAIRS[:1])
        and grant["limits"]["memory_limit_mib"] == RAM
        and grant["limits"]["timeout_s"] == TIMEOUT
        and grant["limits"]["min_vram_mib"] == MIN_FREE
        and grant["limits"]["vram_limit_mib"] == VRAM
        and grant["limits"]["sharing"] == "available"
        and original["name"] == name
        and original["baseline"] == baseline
        and int(original["seed"]) == SEED
        and original["parameters"] == {"mb": 1, "ga": 16, "phase": "train"}
        and policy["mode"] == ("auto" if auto else "reproduce")
        and policy["allow"] == (["micro_accum_pair"] if auto else [])
        and policy["headroom_mib"] == 1536
        and policy["valid_for_s"] == 300
        and policy["max_probes"] == cap - 1
        and policy["allow_unmeasured_probe"] == auto
        and (not auto or (policy["probe_timeout_s"] == TIMEOUT and policy["probe_total_s"] == 200))
        and not policy["online_change"]
        and not policy["max_extra_runs"]
        and policy["advice"] == "off"
        and policy["reuse"] == "none"
        and policy["goal"] == "throughput",
        "trial_scope",
    )
    save(lab.path / (name + ".draft.json"), draft)
    card = page.locator(".gpu-plan").filter(has=page.locator("summary b", has_text=name))
    if not card.locator("xpath=self::*[@open]").count():
        card.locator(":scope > summary").click()
    card.get_by_text("원안 명령·변경 전후·승인 범위").click()
    for s in ("adapter.py", "시작 기한", f"0 / {cap}건", f"VRAM {VRAM} MiB", "1 × 16"):
        expect(card).to_contain_text(s)
    card.screenshot(path=lab.path / (name + ".grant.png"))
    accepted = post(page, f"/gpu-plans/{key}/accept", button(card, "GPU 계획 수락"))
    require(
        accepted["state"] == "pending"
        and accepted["issued"] == 0
        and accepted["consent_hash"] == draft["consent_hash"]
        and accepted["grant"] == grant,
        "trial_accept",
    )
    save(lab.path / (name + ".accepted.json"), accepted)
    expect(card).to_contain_text("배정 준비")
    return key, card


def observation_loop(
    lab: Lab, services: Services, page, key: str, uuid: str, cap: int, start: int, timing: Record
):
    """Observe one accepted plan, without choosing any candidate or submitting another job."""
    seen: dict[str, set[str]] = {}
    while time.monotonic_ns() - start < WINDOW * 10**9:
        require(services.active["worker"].poll() is None, "worker_exit")
        with lab.store.tx() as db:
            p = db.execute(
                "SELECT state,reason FROM gpu_plans WHERE gpu_plan_id=?", (key,)
            ).fetchone()
            current = slot(db)["run_id"]
            r = run_row(db, current) if current else None
            attempts = list(
                db.execute(
                    "SELECT a.run_id,r.state,r.reason FROM gpu_attempts a JOIN runs r USING(run_id) WHERE gpu_plan_id=?",
                    (key,),
                )
            )
        require(
            len(attempts) <= cap and (not r or current in {a["run_id"] for a in attempts}),
            "trial_slot",
        )
        for a in attempts:
            if a["state"] == "held":
                raise RuntimeError(f"held {a['reason']}")
        if p["state"] in ("review", "completed", "stopped") and not current:
            print("terminal", p["state"], p["reason"], len(attempts), flush=True)
            return
        if not r or not r["started_ns"] or r["ended_ns"]:
            time.sleep(0.05)
            continue
        require(
            r["actual"]["device"]["uuid"] == uuid
            and r["plan"]["gpu"]["gpu_plan_id"] == key
            and r["cgroup"].startswith("/")
            and ".." not in Path(r["cgroup"]).parts
            and Path(r["cgroup"]).name == r["unit"],
            "trial_service",
        )
        folder = lab.store.root / "runs" / current
        if (folder / "end.json").exists():
            time.sleep(0.05)
            continue
        if not page.is_closed() and r["plan"]["gpu"]["purpose"] == "train":
            page.close()
            timing["closed_ns"] = time.monotonic_ns()
        service = Path("/sys/fs/cgroup" + r["cgroup"])
        if current not in seen:
            print(
                "started",
                r["plan"]["gpu"]["ordinal"],
                r["plan"]["gpu"]["purpose"],
                r["plan"]["parameters"],
                flush=True,
            )
        ids = seen.setdefault(current, set())
        until = time.monotonic() + 0.22
        with (lab.path / (current + ".samples.jsonl")).open("a") as f:
            while time.monotonic() < until and not (folder / "end.json").exists():
                value = read_gpu(uuid, service, ids)
                f.write(encode(value) + "\n")
                require(safe(value) and not value["compute_only"], "trial_stop")
                time.sleep(0.005)
    raise TimeoutError("trial deadline")


def stop_open(lab: Lab):
    with lab.store.tx() as db:
        pending = list(
            db.execute(
                "SELECT * FROM gpu_plans WHERE state IN ('pending','waiting','active','draft')"
            )
        )
    for p in pending:
        lab.pc.post(
            "/gpu-plans/" + p["gpu_plan_id"] + "/stop", p["version"], consent_hash=p["consent_hash"]
        )


def verify(lab: Lab, key: str, name: str, cap: int, site: str, uuid: str) -> str:
    plan = lab.pc.get("/gpu-plans/" + key)
    save(lab.path / (name + ".result.json"), plan)
    require(plan["state"] == "completed" and plan["issued"] == cap, "trial_incomplete")
    require(
        len([h for h in plan["history"] if h["actor_kind"] == "user" and h["state"] == "pending"])
        == 1,
        "trial_accept",
    )
    runs = []
    for a in plan["attempts"]:
        r = lab.pc.get("/runs/" + a["run_id"])
        runs.append(r)
        p, actual = r["plan"], r["actual"]
        folder = lab.store.root / "runs" / r["run_id"]
        tag = p["gpu"]
        phase = "probe" if a["purpose"] == "probe" else "train"
        g = r["gpu_summary"]
        report = g["details"]["report"]
        pair = a["selection"]["pair"]
        m, ga = pair
        require(
            a["verdict"] == ("passed" if phase == "probe" else "completed")
            and r["state"] == "succeeded"
            and r["exit_code"] == 0
            and r["collection"] == (None if phase == "probe" else "valid")
            and not r["retry_of"]
            and r["released_at"]
            and r["cleaned_at"]
            and r["actual_revision_id"] == r["revision_id"] == plan["revision_id"]
            and tag["gpu_plan_id"] == key
            and tag["ordinal"] == a["ordinal"]
            and tag["candidate_hash"] == a["candidate_hash"] == a["selection"]["candidate_id"]
            and tag["consent_hash"] == plan["consent_hash"]
            and fingerprint(a["selection"]) == tag["prediction_hash"] == a["prediction_hash"]
            and r["invocation"] == r["unit_result"]["InvocationID"]
            and p["parameters"] == {"mb": m, "ga": ga, "phase": phase}
            and pair in plan["pairs"]
            and int(p["seed"]) == SEED
            and actual["argv"]
            == p["argv"]
            == [
                p["environment"]["research"]["python"],
                "-SBu",
                "/code/adapter.py",
                "--mb",
                str(m),
                "--ga",
                str(ga),
                "--phase",
                phase,
            ]
            and actual["environment"] == p["environment"]
            and actual["environment"]["research"]["site_hash"] == site
            and actual["env"]["AIRM_BACKEND"] == "cuda"
            and actual["device"]["uuid"] == uuid
            and len(actual["cuda_preflight"]["readings"]) == 5
            and g["source"] == "measured"
            and g["run_peak_b"] > 0
            and g["details"]["cuda_window"]["quality"] == "complete"
            and report["actual_config"]["pair"] == pair
            and report["updates"] == (3 if phase == "probe" else 10)
            and report["status"] == "verified"
            and report["throughput"] > 0
            and 0 < r["ended_ns"] - r["started_ns"] <= TIMEOUT * 10**9
            and digest((folder / "resources.jsonl").read_bytes()) == g["trace_hash"]
            and all(
                digest((folder / n).read_bytes()) == h
                for n, h in gpu_meter.execution_hashes(r).items()
            )
            and decode((folder / "start.json").read_bytes())["started_ns"] == r["started_ns"]
            and decode((folder / "end.json").read_bytes())["ended_ns"] == r["ended_ns"],
            "trial_evidence",
        )
    main = runs[-1]
    chosen = plan["attempts"][-1]["selection"]
    require(
        main["plan"]["gpu"]["purpose"] == "train"
        and main["metrics"]["source"] == "measured"
        and len({r["invocation"] for r in runs}) == len({r["batch_id"] for r in runs}) == cap
        and all(a["ended_ns"] <= b["started_ns"] for a, b in itertools.pairwise(runs))
        and (
            cap == 1
            or any(
                r["run_id"] == chosen["prediction"]["probe_id"]
                and r["plan"]["gpu"]["candidate_hash"] == chosen["candidate_id"]
                for r in runs[:-1]
            )
        ),
        "trial_choice",
    )
    return main["run_id"]


def quality(lab: Lab, baseline: str, selected: str):
    """Check both full programs independently of eligibility and product grading."""
    comparison = lab.pc.get(f"/compare?baseline_id={baseline}&target_id={selected}&metric=mse")
    save(lab.path / "comparison.json", comparison)
    require(
        comparison["base"]["run_id"] == baseline
        and comparison["target"]["run_id"] == selected
        and comparison["target"]["baseline_id"] == baseline
        and comparison["hypothesis"] == "unjudged"
        and comparison["comparability"] in ("controlled", "qualified")
        and comparison["delta"] is not None
        and comparison["reason"] is None,
        "trial_comparison",
    )
    values = []
    for key in (baseline, selected):
        row = lab.pc.get("/runs/" + key)
        report = row["gpu_summary"]["details"]["report"]
        out = lab.store.root / "runs" / key / "out"
        stages = (out / "airm-steps.jsonl").read_bytes()
        model = decode((out / "model.json").read_bytes())
        steps = [s for s in map(decode, stages.splitlines()) if s["optimizer_applied"]]
        # A separate implementation of the fixed validation set in double precision.
        error = [v - t for v, t in zip(model["weights"], [0.5, -0.2, 0.7, 1.2], strict=True)]
        score = (
            math.fsum(
                math.fsum(w * math.sin(i * 4 + j) for j, w in enumerate(error)) ** 2
                for i in range(256)
            )
            / 256
        )
        require(
            digest(stages) == report["steps_hash"]
            and fingerprint(model) == report["model_hash"]
            and len(steps) == len(report["input_hashes"]) == 10
            and report["initial_hash"]
            and report["samples"] == 160
            and report["tokens"] == sum(s["valid_units"] for s in steps)
            and report["actual_config"]["effective_batch"] == 16
            and row["metrics"]["denominator"] == 256
            and close(score, row["metrics"]["value"]),
            "trial_measure",
        )
        values.append(
            {
                "initial": report["initial_hash"],
                "inputs": report["input_hashes"],
                "work": [
                    [s["update"], s["sample_hash"], s["valid_units"], s["shape_bucket"]]
                    for s in steps
                ],
                "config": {k: v for k, v in report["actual_config"].items() if k != "pair"},
                "weights": model["weights"],
                "ema": model["ema"],
                "mse": [row["metrics"]["value"]],
                "reference_mse": [score],
                "loss": [s["loss"] for s in steps],
            }
        )
    save(lab.path / "quality.json", {"values": values, "abs": 1e-5, "rel": 1e-5})
    left, right = values
    require(
        all(left[k] == right[k] for k in ("initial", "inputs", "work", "config"))
        and all(
            close(a, b)
            for k in ("weights", "ema", "mse", "reference_mse", "loss")
            for a, b in zip(left[k], right[k], strict=True)
        ),
        "trial_quality",
    )


def close(a: float, b: float):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-5)


def halt_owned(lab: Lab, key: str, uuid: str):
    """Signal only the disposable adapter tied to this slot. No host PID signals."""
    with lab.store.tx() as db:
        current = slot(db)["run_id"]
        if not current:
            return
        r = run_row(db, current)
        if r["ended_ns"] or not r["consumed_at"]:
            return
        require(
            gpu_meter.active(r["plan"])
            and r["plan"]["gpu"]["gpu_plan_id"] == key
            and (r["actual"] or {}).get("device", {}).get("uuid") == uuid
            and r["unit"]
            and Path(r["cgroup"]).name == r["unit"]
            and r["invocation"] == r["actual"].get("invocation")
            and db.execute(
                "SELECT 1 FROM gpu_attempts WHERE gpu_plan_id=? AND run_id=? AND processed_at IS NULL",
                (key, current),
            ).fetchone(),
            "trial_service",
        )
    folder = lab.store.root / "runs" / current
    if (folder / "out").is_dir() and not (folder / "end.json").exists():
        with root_handle(folder / "out") as fd, suppress(FileExistsError):
            os.close(
                os.open(
                    "stop_requested",
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=fd,
                )
            )


def run_case(
    lab: Lab,
    services: Services,
    page,
    key: str,
    cap: int,
    name: str,
    uuid: str,
    site: str,
    start: int,
):
    idle()
    timing = {"begin_ns": time.monotonic_ns(), "plan": key}
    require(timing["begin_ns"] - start < (WINDOW - cap * TIMEOUT) * 10**9, "trial_budget")
    timing["preflight"] = preflight(lab.path, uuid)
    pynvml.nvmlInit()
    try:
        services.start("worker")
        observation_loop(lab, services, page, key, uuid, cap, start, timing)
    except BaseException:
        halt_owned(lab, key, uuid)
        raise
    finally:
        try:
            if "worker" in services.active:
                services.stop("worker")
        finally:
            pynvml.nvmlShutdown()
            save(lab.path / (name + ".timing.json"), timing | {"end_ns": time.monotonic_ns()})
    idle()
    return verify(lab, key, name, cap, site, uuid)


def revisit(browser, lab: Lab, services: Services, ids, name: str, cap: int):
    page = pc_session(browser, lab, services)
    page.get_by_label("프로젝트 선택").select_option(ids[0])
    button(page, "실험").click()
    card = page.locator(".gpu-plan").filter(has=page.locator("summary b", has_text=name))
    expect(card).to_contain_text("완료")
    if not card.locator("xpath=self::*[@open]").count():
        card.locator(":scope > summary").click()
    expect(card.get_by_role("button", name="실행 상세")).to_have_count(cap)
    button(card, "상태 이력 조회").click()
    expect(card.locator("ol li").first).to_be_visible()
    card.screenshot(path=lab.path / (name + ".result.png"))
    return page


def exercise(folder: Path, live: bool, venv: Path, device: Record, runtime: Record):
    require(
        __debug__
        and folder.is_absolute()
        and not folder.exists()
        and folder.resolve() == folder
        and not overlaps(folder, PLATFORM)
        and not overlaps(folder, venv)
        and venv.resolve() == venv
        and venv.is_dir(),
        "trial_paths",
    )
    idle()
    start = time.monotonic_ns()
    folder.mkdir(mode=0o700)
    source = folder / "project"
    source.mkdir(mode=0o700)
    shutil.copyfile(EXAMPLE / "adapter.py", source / "adapter.py")
    uuid = device["uuid"]
    config, profile = recipe(source, venv, uuid)
    require(
        research.environment(config.model_dump()) == runtime
        and runtime["versions"]["torch"] == "2.16.0+cu132"
        and digest((source / "adapter.py").read_bytes()) == gpu_reports.ENTRY_HASH,
        "trial_inputs",
    )
    from airm import devices

    current = devices.probe(
        {"device": "gpu", "gpu_uuid": uuid, "min_vram_mib": MIN_FREE}, graphics=True
    )
    require(
        all(
            current.get(k) == device[k]
            for k in ("uuid", "driver", "name", "minor", "total_bytes", "device_count")
        ),
        "trial_device",
    )
    save(
        folder / "start.json",
        {
            "mono_ns": start,
            "time_ns": time.time_ns(),
            "live": live,
            "site": runtime["site_hash"],
            "source": gpu_reports.ENTRY_HASH,
            "preflight": preflight(folder, uuid),
            "max_attempts": 4 if live else 0,
        },
    )
    lab = make_lab(folder)
    register_root(lab.store, config)
    services = Services(lab.store.root)
    baseline = None
    try:
        services.start("api")
        with (
            sync_playwright() as tool,
            tool.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                chromium_sandbox=True,
                args=[
                    "--disable-background-networking",
                    "--disable-gpu",
                    "--no-first-run",
                    "--disable-sync",
                ],
            ) as browser,
        ):
            page = pc_session(browser, lab, services)
            try:
                ids = register(page, profile)
                for name, cap in (("fixed", 1), ("automatic", 3)):
                    key, card = proposal(page, lab, ids, name, baseline, cap, uuid)
                    print(name, "accepted", key[:8], "limit", cap, flush=True)
                    if live:
                        rid = run_case(
                            lab, services, page, key, cap, name, uuid, runtime["site_hash"], start
                        )
                        if baseline is None:
                            baseline = rid
                        else:
                            quality(lab, baseline, rid)
                        page = revisit(browser, lab, services, ids, name, cap)
                    else:
                        if not card.locator("xpath=self::*[@open]").count():
                            card.locator(":scope > summary").click()
                        stopped = post(
                            page, f"/gpu-plans/{key}/stop", button(card, "추가 실행 중지")
                        )
                        require(
                            stopped["state"] == "stopped" and stopped["issued"] == 0, "trial_stop"
                        )
                        page.reload()
                        expect(
                            page.locator(".gpu-plan > summary").filter(has_text=name)
                        ).to_contain_text("추가 실행 중지")
            except BaseException:
                if not page.is_closed():
                    page.screenshot(path=folder / "failure.png")
                raise
    finally:
        if "api" in services.active:
            services.stop("api")
        stop_open(lab)
        finish(lab)
    idle()
    with lab.store.tx() as db:
        all_runs = list(db.execute("SELECT * FROM runs ORDER BY started_ns"))
        require(
            not slot(db)["run_id"]
            and len(all_runs) == (4 if live else 0)
            and all(r["cleaned_at"] and r["ended_at"] for r in all_runs)
            and all(a["ended_ns"] <= b["started_ns"] for a, b in itertools.pairwise(all_runs)),
            "trial_slot",
        )
    save(folder / "end.json", {"end_ns": time.monotonic_ns(), "starts": len(all_runs)})
    print("confirmed", len(all_runs), "starts, cleaned", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-in", type=Path, help="real PC acceptance and stop, no worker")
    mode.add_argument("--run-in", type=Path, help="actual CUDA jobs on a disposable project")
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    # Lock waiting is outside the trial. Recheck worker, services, device and environment inside.
    with integration_turn(TEST_WAIT_SECONDS):
        exercise(
            args.check_in or args.run_in,
            bool(args.run_in),
            args.venv,
            decode(args.device.read_bytes()),
            decode(args.runtime.read_bytes()),
        )
