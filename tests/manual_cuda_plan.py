"""Opt-in PC exercise. Never autocollected. Even --check-in reads the real device.

The browser registers the project, revision and recipe, inspects the immutable
grant and accepts it once. Only the normal worker can select or issue runs.
No interception, replay of a lost acceptance or writes to the experiment ledger.
"""

import argparse
import itertools
import os
import shutil
import time
from contextlib import suppress
from pathlib import Path

import pynvml
from conftest import Services
from cuda_evidence import PAIRS, SEED, TIMEOUT, TRANSFORMER, quality, verify
from manual_cuda import finish
from manual_t23 import idle, save
from playwright.sync_api import expect, sync_playwright
from t23_observer import check_target, preflight, read_gpu, safe
from t23_workloads import MIB, MIN_FREE, RAM, VRAM
from test_browser import sign_in

from airm import devices, gpu_meter, gpu_plans, gpu_quota, gpu_reports, gpu_transformer, research
from airm.catalog import Specification, register_root
from airm.common import PLATFORM, Record, boot_id, decode, digest, encode, now, require
from airm.db import Store, overlaps, private_directory
from airm.files import root_handle
from airm.jobs import run_row, slot
from airm.secrets import create_secret
from tests.support import API, TEST_WAIT_SECONDS, Lab, integration_turn, make_lab

EXAMPLE = PLATFORM / "configs/gpu"
WINDOW = 300


def recipe(
    root: Path, venv: Path, uuid: str, *, transformer: bool = False
) -> tuple[Specification, Record]:
    if transformer:
        spec = decode((EXAMPLE / "transformer.project.json").read_bytes())
        spec.update(root=str(root), gpu_uuid=uuid)
        spec["research"]["venv"] = str(venv)
        profile = decode((EXAMPLE / "transformer.profile.json").read_bytes())
        return Specification.model_validate(spec), profile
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
    expect(
        page.get_by_text(profile["level"] + " · " + profile["workload"], exact=True).first
    ).to_be_visible()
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
    transformer = name in TRANSFORMER
    available = gpu_transformer.PAIRS if transformer else PAIRS
    mb, ga = available[0]
    seed = 179 if transformer else SEED
    page.get_by_label("mb", exact=True).select_option(str(mb))
    page.get_by_label("ga", exact=True).select_option(str(ga))
    page.get_by_label("시드", exact=True).fill(str(seed))
    page.get_by_role("combobox", name="비교 기준", exact=True).select_option(baseline or "")
    page.get_by_text("GPU 설정 검토", exact=True).click()
    page.get_by_label("남길 여유 (MiB)").fill("1536")
    auto = cap > 1
    allocation = name == "allocator"
    restore = name in ("checkpoint", "save")
    control = name in ("save", "shrink")
    level = "L3" if restore or control or name == "continuous" else "L2"
    pairs = available if auto and not restore else available[:1]
    extra = int(restore or allocation)
    page.get_by_role("combobox", name="실행 방식", exact=True).select_option(
        "auto" if auto else "reproduce"
    )
    page.get_by_label("시작 권한 유효 시간 (초)").fill("300")
    if auto:
        if transformer:
            goal = page.get_by_label("선택 목표")
            expect(goal).to_have_value("memory")
            if name == "transformer-speed":
                goal.select_option("throughput")
        page.get_by_label("시험 횟수 상한").fill(str(len(pairs)))
        page.get_by_label("시험 한 건 (초)").fill(str(TIMEOUT))
        page.get_by_label("시험 전체 (초)").fill("200")
        if allocation:
            page.get_by_label("CUDA 메모리 부족 시 처음부터 1회 재시도").check()
        if name == "checkpoint":
            page.get_by_label("4회 갱신 후 저장하고 한 번 재개").check()
        page.get_by_label("미측정 후보 시험 허용").check()
        for m, a in pairs:
            expect(page.get_by_label(f"{m}×{a}", exact=True)).to_be_checked()
    preview = post(page, "/gpu-preview", button(page, "계획 미리보기"))
    if control:
        require(
            preview["budget"]["source"] == "measured" and preview["level"] == "L3", "trial_preview"
        )
        action = page.get_by_role("combobox", name="실제 CUDA 실행 중 조절", exact=True)
        expect(action).to_have_value("off")
        action.select_option("save_and_exit" if restore else "shrink_next")
        reserve = page.get_by_label("시험용 여유 기준 8,192 MiB 적용")
        expect(reserve).not_to_be_checked()
        reserve.check()
        preview = post(page, "/gpu-preview", button(page, "계획 미리보기"))
    save(lab.path / (name + ".preview.json"), preview)
    require(
        preview["level"] == level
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
        and grant.get("allocator_test") == (gpu_quota.NAME if allocation else None)
        and grant["level"] == level
        and grant["pairs"] == pairs
        and (not restore or grant["checkpoint"]["pause_at"] == 4)
        and grant["limits"]["memory_limit_mib"] == RAM
        and grant["limits"]["timeout_s"] == TIMEOUT
        and grant["limits"]["min_vram_mib"] == MIN_FREE
        and grant["limits"]["vram_limit_mib"] == VRAM
        and grant["limits"]["sharing"] == "available"
        and original["name"] == name
        and original["baseline"] == baseline
        and grant.get("adapter") == (gpu_transformer.NAME if transformer else None)
        and int(original["seed"]) == seed
        and original["parameters"] == {"mb": mb, "ga": ga, "phase": "train"}
        and policy["mode"] == ("auto" if auto else "reproduce")
        and policy["allow"] == (["micro_accum_pair"] if auto else [])
        and policy["headroom_mib"] == 1536
        and policy["valid_for_s"] == 300
        and policy["max_probes"] == cap - 1 - extra
        and policy["allow_unmeasured_probe"] == auto
        and (not auto or (policy["probe_timeout_s"] == TIMEOUT and policy["probe_total_s"] == 200))
        and policy["online_change"] == control
        and policy.get("cuda_control") == ("trial_reserve" if control else None)
        and grant.get("online")
        == (
            {
                "source": "measured",
                "cuda_control": "trial_reserve",
                "action": "save_and_exit" if restore else "shrink_next",
                "valid_until_update": 4 if restore else 9,
                "headroom_b": 8192 * MIB,
            }
            if control
            else None
        )
        and policy["max_extra_runs"] == extra
        and policy["advice"] == "off"
        and policy["reuse"] == ("from_start" if allocation else "checkpoint" if restore else "none")
        and policy["goal"] == ("memory" if name == "transformer-auto" else "throughput"),
        "trial_scope",
    )
    save(lab.path / (name + ".draft.json"), draft)
    card = page.locator(".gpu-plan").filter(has=page.locator("summary b", has_text=name))
    if not card.locator("xpath=self::*[@open]").count():
        card.locator(":scope > summary").click()
    card.get_by_text("원안 명령·변경 전후·승인 범위").click()
    entry = "transformer.py" if transformer else "adapter.py"
    for s in (entry, "시작 기한", f"0 / {cap}건", f"VRAM {VRAM} MiB", f"{mb} × {ga}"):
        expect(card).to_contain_text(s)
    if transformer:
        expect(card).to_contain_text("본 학습 8회 갱신")
        expect(card).to_contain_text("64,512토큰")
        if auto:
            expect(card).to_contain_text(
                "처리량이 최고치의 95%" if name == "transformer-speed" else "여유가 큰 조합"
            )
    if allocation:
        expect(card).to_contain_text("할당기 제한 시험")
        expect(card).to_contain_text("128 MiB")
    if restore:
        expect(card).to_contain_text("5회차부터")
    if control:
        expect(card).to_contain_text("실제 CUDA 도중 조절 최대 1회")
        expect(card).to_contain_text("시험용 여유 기준 8,192 MiB")
    if control or transformer:
        for width in (390, 375, 320):
            page.set_viewport_size({"width": width, "height": 840})
            expect(card.get_by_role("button", name="GPU 계획 수락")).to_be_visible()
            expect(card.get_by_role("button", name="추가 실행 중지")).to_be_visible()
            require(
                card.evaluate(
                    "(e)=>e.scrollWidth<=e.clientWidth+1 && document.documentElement.scrollWidth<=innerWidth+1"
                ),
                "trial_layout",
            )
        page.set_viewport_size({"width": 1280, "height": 900})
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


def revoke(lab: Lab, uuid: str, *, key: str | None = None, ids: tuple[str, str, str] | None = None):
    """Serialize the product system stop against its final start check.

    A lost PC response can leave a draft or a pending grant. Scope that case to
    the new project's exact profile and creator, never another operator's plan.
    """
    require((key is None) != (ids is None), "trial_service")
    with lab.store.tx(True) as db:
        for p in list(db.execute("SELECT * FROM gpu_plans WHERE " + gpu_plans.OPEN)):
            if key is not None and p["gpu_plan_id"] != key:
                continue
            if ids and (p["project_id"], p["revision_id"], p["profile_id"]) != ids:
                continue
            require(
                p["created_by"] == lab.pc.auth["device_id"]
                and p["accepted_by"] in (None, p["created_by"])
                and p["grant"].get("cuda_trial") == gpu_meter.TRIAL
                and p["grant"]["gpu_uuid"] == uuid,
                "trial_service",
            )
            gpu_plans.stop(db, p, "gpu_trial_stop")


def finish_owned(lab: Lab, uuid: str, ids: tuple[str, str, str] | None):
    """The ordinary teardown may only see runs belonging to this isolated project."""
    with lab.store.tx() as db:
        for row in db.execute(
            "SELECT r.plan_json,r.device_id,p.project_id,p.revision_id,p.profile_id,p.created_by "
            "FROM runs r LEFT JOIN gpu_attempts a USING(run_id,project_id) "
            "LEFT JOIN gpu_plans p USING(gpu_plan_id,project_id)"
        ):
            require(
                ids
                and (row["project_id"], row["revision_id"], row["profile_id"]) == ids
                and row["device_id"] == row["created_by"] == lab.pc.auth["device_id"]
                and gpu_meter.active(row["plan"])
                and row["plan"]["gpu_uuid"] == uuid,
                "trial_service",
            )
    finish(lab)


def abort(lab: Lab, key: str, uuid: str):
    # If consumption won the writer race, re-read the slot after revocation.
    try:
        revoke(lab, uuid, key=key)
    finally:
        halt_owned(lab, key, uuid)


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
    timing["preflight"] = preflight(lab.path, uuid)
    needed = gpu_quota.remaining_s(0) if name == "allocator" else cap * TIMEOUT
    require(time.monotonic_ns() - start < (WINDOW - needed) * 10**9, "trial_budget")
    pynvml.nvmlInit()
    try:
        services.start("worker")
        observation_loop(lab, services, page, key, uuid, cap, start, timing)
    except BaseException:
        abort(lab, key, uuid)
        raise
    finally:
        try:
            if "worker" in services.active:
                services.stop("worker")
        finally:
            pynvml.nvmlShutdown()
            save(lab.path / (name + ".timing.json"), timing | {"end_ns": time.monotonic_ns()})
    idle()
    return verify(lab, key, name, cap, site, uuid, closed=page.is_closed())


def revisit(browser, lab: Lab, services: Services, ids, name: str, cap: int):
    page = pc_session(browser, lab, services)
    page.get_by_label("프로젝트 선택").select_option(ids[0])
    button(page, "실험").click()
    card = page.locator(".gpu-plan").filter(has=page.locator("summary b", has_text=name))
    expect(card).to_contain_text("완료")
    if not card.locator("xpath=self::*[@open]").count():
        card.locator(":scope > summary").click()
    expect(card.get_by_role("button", name="실행 상세")).to_have_count(cap)
    if name == "allocator":
        expect(card).to_contain_text("시험용 CUDA 할당기 한도 초과")
    if name in ("checkpoint", "save"):
        expect(card).to_contain_text("연속 10회 갱신")
    if name in ("save", "shrink"):
        expect(card).to_contain_text("실제 CUDA 도중 조절")
        expect(card).to_contain_text("4회 갱신 직후 저장" if name == "save" else "회차부터 축소")
    button(card, "상태 이력 조회").click()
    expect(card.locator("ol li").first).to_be_visible()
    card.screenshot(path=lab.path / (name + ".result.png"))
    return page


def prepare(folder: Path, venv: Path, uuid: str) -> tuple[Specification, Record, Record, Record]:
    """Freeze or re-check the same identity. Occupancy is always sampled anew."""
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
    config, profile = recipe(folder / "project", venv, uuid)
    spec = config.model_dump()
    research.check_locations(Store(folder), spec)
    idle()
    runtime = research.environment(spec)
    require(
        runtime["versions"].get("torch") == "2.16.0+cu132"
        and digest((EXAMPLE / "adapter.py").read_bytes()) == gpu_reports.ENTRY_HASH,
        "trial_inputs",
    )
    current = devices.probe(
        {"device": "gpu", "gpu_uuid": uuid, "min_vram_mib": MIN_FREE}, graphics=True
    )
    check_target(current, uuid)
    identity = {
        k: current[k] for k in ("uuid", "driver", "name", "minor", "total_bytes", "device_count")
    }
    folder.mkdir(mode=0o700)
    private_directory(folder)
    return config, profile, identity, runtime


def freeze(folder: Path, venv: Path, uuid: str):
    _, _, identity, runtime = prepare(folder, venv, uuid)
    save(folder / "preflight.json", preflight(folder, uuid))
    save(folder / "runtime.json", runtime)
    save(folder / "device.json", identity)
    print("device and runtime pinned, no services or training", flush=True)


def exercise(folder: Path, live: bool, venv: Path, device: Record, runtime: Record, scenario: str):
    start = time.monotonic_ns()
    uuid = device["uuid"]
    config, profile, current, installed = prepare(folder, venv, uuid)
    require(all(device.get(k) == v for k, v in current.items()), "trial_device")
    require(runtime == installed, "trial_inputs")
    source = folder / "project"
    source.mkdir(mode=0o700)
    hashes = {"adapter.py": gpu_reports.ENTRY_HASH}
    transformer = scenario in ("transformer", "transformer-speed")
    if transformer:
        config, profile = recipe(source, venv, uuid, transformer=True)
        require(research.environment(config.model_dump()) == runtime, "trial_inputs")
        hashes.update(
            {"t23.py": gpu_transformer.SOURCE_HASH, "transformer.py": gpu_transformer.ENTRY_HASH}
        )
    entry = "transformer.py" if transformer else "adapter.py"
    require(config.entry == entry and set(config.files) == set(hashes), "trial_inputs")
    for filename, expected_hash in hashes.items():
        shutil.copyfile(EXAMPLE / filename, source / filename)
        require(digest((source / filename).read_bytes()) == expected_hash, "trial_inputs")
    expected = 3 if scenario == "shrink" else 4
    if scenario in ("checkpoint", "save", "shrink"):
        profile.update(
            level="L3", restart="checkpoint", pairs=PAIRS if scenario == "shrink" else PAIRS[:1]
        )
    if scenario == "allocator":
        profile.update(allocator_test=gpu_quota.NAME)
    save(
        folder / "start.json",
        {
            "mono_ns": start,
            "time_ns": time.time_ns(),
            "live": live,
            "scenario": scenario,
            "site": runtime["site_hash"],
            "source": hashes[entry],
            "sources": hashes,
            "preflight": preflight(folder, uuid),
            "max_attempts": expected if live else 0,
        },
    )
    lab = make_lab(folder)
    register_root(lab.store, config)
    services = Services(lab.store.root)
    baseline = None
    ids = None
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
                cases = (("fixed", 1), ("automatic", 3))
                if transformer:
                    choice = TRANSFORMER[2] if scenario == "transformer-speed" else TRANSFORMER[1]
                    cases = ((TRANSFORMER[0], 1), (choice, 3))
                if scenario in ("checkpoint", "save"):
                    cases = (("continuous", 1), (scenario, 3))
                if scenario == "shrink":
                    cases = (("shrink", 3),)
                if scenario == "allocator":
                    cases = (("allocator", 4),)
                    create_secret(
                        lab.store.root / "secrets" / "gpu-allocation-trial.json",
                        encode(
                            {
                                "enabled": True,
                                "test": gpu_quota.NAME,
                                "boot": boot_id(),
                                "project_id": ids[0],
                                "revision_id": ids[1],
                                "profile_id": ids[2],
                                "expires_at": now()
                                + (start + WINDOW * 10**9 - time.monotonic_ns()) // 10**6,
                                "until_ns": start + WINDOW * 10**9,
                            }
                        ).encode(),
                    )
                require(sum(cap for _, cap in cases) == expected, "trial_budget")
                for name, cap in cases:
                    key, card = proposal(page, lab, ids, name, baseline, cap, uuid)
                    print(name, "accepted", key[:8], "limit", cap, flush=True)
                    if live:
                        rid = run_case(
                            lab, services, page, key, cap, name, uuid, runtime["site_hash"], start
                        )
                        if baseline is None:
                            baseline = rid
                        else:
                            quality(lab, baseline, rid, transformer=transformer)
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
        try:
            if ids is not None:
                revoke(lab, uuid, ids=ids)
        finally:
            try:
                if "api" in services.active:
                    services.stop("api")
            finally:
                finish_owned(lab, uuid, ids)
    idle()
    with lab.store.tx() as db:
        all_runs = list(db.execute("SELECT * FROM runs ORDER BY started_ns"))
        require(
            not slot(db)["run_id"]
            and len(all_runs) == (expected if live else 0)
            and all(r["cleaned_at"] and r["ended_at"] for r in all_runs)
            and all(a["ended_ns"] <= b["started_ns"] for a, b in itertools.pairwise(all_runs)),
            "trial_slot",
        )
    save(folder / "end.json", {"end_ns": time.monotonic_ns(), "starts": len(all_runs)})
    print("confirmed", len(all_runs), "starts, cleaned", flush=True)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--freeze-in", type=Path, help="pin local device and runtime, no project or worker"
    )
    mode.add_argument("--check-in", type=Path, help="real PC acceptance and stop, no worker")
    mode.add_argument("--run-in", type=Path, help="actual CUDA jobs on a disposable project")
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--gpu-uuid", help="required only for --freeze-in")
    parser.add_argument("--device", type=Path, help="pinned device.json")
    parser.add_argument("--runtime", type=Path, help="pinned runtime.json")
    parser.add_argument(
        "--scenario",
        choices=[
            "selection",
            "allocator",
            "checkpoint",
            "save",
            "shrink",
            "transformer",
            "transformer-speed",
        ],
        help="allocator requires specific permission for one deliberate per-process OOM",
    )
    args = parser.parse_args(argv)
    if args.freeze_in:
        if not args.gpu_uuid or args.device or args.runtime or args.scenario:
            parser.error("--freeze-in needs --venv and --gpu-uuid only")
    elif not args.device or not args.runtime or args.gpu_uuid is not None:
        parser.error("--check-in and --run-in need --venv, --device and --runtime")
    # Lock waiting is outside the trial. Recheck worker, services, device and environment inside.
    with integration_turn(TEST_WAIT_SECONDS):
        if args.gpu_uuid:
            freeze(args.freeze_in, args.venv, args.gpu_uuid)
            return
        exercise(
            args.check_in or args.run_in,
            bool(args.run_in),
            args.venv,
            decode(args.device.read_bytes()),
            decode(args.runtime.read_bytes()),
            args.scenario or "selection",
        )


if __name__ == "__main__":
    os.umask(0o077)
    main()
