"""A new PC project, a live service interruption and a two-role paper round trip."""

import shutil
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import expect
from test_evidence_flow import link_from_browsers
from test_queue import clean_exit, observations, sign, wait_for
from test_reconnect import button

from airm import units
from airm.common import decode, digest, encode
from tests.test_evidence import proof

ENTRY = "src/측정 실험.py"
SEED = "9007199254740993"
LABEL = "  실험 A  "
ROWS = b"0 4\n1 6\n2 8\n3 10\n"


def allow_study(lab, services):
    root = lab.path / "study"
    (root / "src").mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("fixtures") / "measure.py", root / ENTRY)
    data = lab.path / "data"
    data.mkdir()
    rows = data / "rows.txt"
    rows.write_bytes(ROWS)
    form = lab.path / "form.json"
    form.write_text(
        encode(
            {
                "name": "개인 연구",
                "root": str(root),
                "cwd": "src",
                "files": [ENTRY],
                "entry": ENTRY,
                "dataset": "points-v1",
                "split": "holdout",
                "required_outputs": ["result.txt"],
                "evaluation": {
                    "source": "measured",
                    "metric": "mae",
                    "definition": "mean absolute error",
                    "denominator": 4,
                    "direction": "lower",
                    "unit": "MAE",
                },
                "research": {
                    "arguments": ["{offset}", "{seed}", "{label}"],
                    "seed": SEED,
                    "defaults": {"offset": "3.60", "label": LABEL},
                    "inputs": {"validation": str(data)},
                },
            }
        )
    )
    assert services.spawn("allow", str(form)).wait(10) == 0
    return root / ENTRY, rows


def submit(lab, services, pc):
    sign(pc, services.origin, lab.admin_secret)
    button(pc, "PC 관리 열기").click()
    button(pc, "지침과 범위 확인 후 등록").click()
    button(pc, "코드 버전 0개").click()
    button(pc, "현재 코드 등록").click()
    expect(pc.get_by_text("로컬 사본", exact=True)).to_be_visible()
    project = lab.pc.get("/projects")["projects"][0]["project_id"]
    revision = lab.pc.view(project)["revisions"][0]["revision_id"]
    button(pc, "실험").click()
    button(pc, "새 묶음").click()
    pc.get_by_label("묶음 이름").fill("측정과 복구")
    offsets = ["3.60", "fail", "4", "3.65"]
    for i, offset in enumerate(offsets):
        if i:
            button(pc, "복제").last.click()
        pc.get_by_label("offset", exact=True).nth(i).fill(offset)
        expect(pc.get_by_label("시드", exact=True).nth(i)).to_have_value(SEED)
        pc.get_by_role("combobox", name="실행 의존성", exact=True).nth(i).select_option(
            "2" if i == 2 else ""
        )
    button(pc, "순서와 명령 확인").click()
    previews = pc.locator(".entry pre")
    expect(previews).to_have_count(4)
    commands = [decode(text) for text in previews.all_text_contents()]
    for command, offset in zip(commands, offsets, strict=True):
        assert command[1:] == ["-SBu", "/code/" + ENTRY, offset, SEED, LABEL]
    with pc.expect_response(
        lambda r: r.request.method == "POST" and r.url.endswith("/batches")
    ) as sent:
        button(pc, "4건 등록").click()
    assert sent.value.status == 201
    batch = sent.value.json()
    with lab.store.tx() as db:
        owners = db.execute(
            "SELECT device_id FROM runs WHERE batch_id=? ORDER BY position", (batch["batch_id"],)
        ).fetchall()
    assert [o["device_id"] for o in owners] == [lab.pc.auth["device_id"]] * len(commands)
    for key, command in zip(batch["run_ids"], commands, strict=True):
        r = lab.pc.get("/runs/" + key)
        assert r["plan"]["argv"] == command and r["revision_id"] == revision
        assert r["plan"]["cwd"] == "/code/src"
    return project, revision, batch


def interrupted(lab, services, rows, keys):
    services.start("worker")
    first = wait_for(lab, keys[0], {"running"})
    services.stop("worker", abrupt=True)
    assert units.inspect(first["unit"])["InvocationID"] == first["invocation"]
    services.start("worker")
    second = wait_for(lab, keys[1], {"running"})
    rows.write_bytes(ROWS + b"4 12\n")
    services.stop("api")
    services.start("api")
    assert units.inspect(second["unit"])["InvocationID"] == second["invocation"]
    held = wait_for(lab, keys[-1], {"held"})
    assert held["reason"] == "input_drift" and held["reserved_at"] is None
    last = lab.pc.get("/runs/" + keys[-1])["history"][-1]
    assert last["drift"] == [
        {
            "name": "data/validation/rows.txt",
            "expected": digest(ROWS),
            "observed": digest(rows.read_bytes()),
        }
    ]
    clean_exit(lab, keys)
    lab.phone.post("/runs/" + keys[-1] + "/reconcile", held["version"], code=403)
    services.stop("worker")
    services.start("worker")
    return held


def compare_and_read(lab, page, key):
    expect(page.get_by_text("−0.05", exact=True)).to_be_visible(timeout=12000)
    expect(page.get_by_text("개선", exact=True)).to_be_visible()
    log = page.get_by_label("stdout 로그", exact=True)
    expect(log).to_contain_text("기록 끝")
    tail = log.text_content()
    button(page, "이전 구간").click()
    expect(log).to_contain_text(key)
    assert log.text_content() + tail == (lab.store.root / "runs" / key / "stdout").read_text()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    button(page, "논문").click()


def test_pc_research_workbench(lab, services, browser):
    entry, rows = allow_study(lab, services)
    original = digest(entry.read_bytes())
    info = proof(lab)
    desktop = {"width": 1280, "height": 840}
    errors = []
    with browser.new_context(viewport=desktop) as start:
        pc = start.new_page()
        pc.set_default_timeout(8000)
        pc.on("pageerror", lambda e: errors.append(str(e)))
        project, revision, batch = submit(lab, services, pc)
    keys = batch["run_ids"]
    key = keys[-1]
    held = interrupted(lab, services, rows, keys)
    with (
        browser.new_context(viewport=desktop) as new_pc,
        browser.new_context(
            viewport={"width": 375, "height": 740}, is_mobile=True, has_touch=True
        ) as mobile,
    ):
        pc, phone = new_pc.new_page(), mobile.new_page()
        for page, secret in [(pc, lab.admin_secret), (phone, lab.mobile_secret)]:
            page.set_default_timeout(8000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            sign(page, services.origin, secret)
            page.get_by_label("프로젝트 선택").select_option(project)
            button(page, "실험").click()
            expect(page.locator(".run-row")).to_have_count(4)
            page.locator(".run-row").last.click()
            expect(page.get_by_text("입력 차이 ·", exact=False)).to_be_visible()
        expect(button(phone, "근거 재검사")).to_have_count(0)
        rows.write_bytes(ROWS)
        assert lab.pc.get("/runs/" + key)["version"] == held["version"]
        button(pc, "근거 재검사").click()
        wait_for(lab, key, {"succeeded"})
        clean_exit(lab, keys)
        detail = lab.pc.get("/batches/" + batch["batch_id"])
        assert detail["counts"] == {"succeeded": 2, "failed": 1, "skipped": 1}
        assert [r["run_id"] for r in detail["runs"]] == keys
        assert [r["exit_code"] for r in detail["runs"]] == [0, 7, None, 0]
        assert detail["runs"][2]["reason"] == "dependency_failed"
        assert not (lab.store.root / "runs" / keys[2] / "start.json").exists()
        assert observations(lab, [keys[0], keys[1], key]) == 1
        assert (lab.store.root / "runs" / key / "out/result.txt").read_text() == key + " 0.35"
        comparison = lab.phone.get(f"/compare?baseline_id={keys[0]}&target_id={key}&metric=mae")
        assert comparison["delta"] == -0.05 and comparison["direction"] == "improved"
        assert comparison["changed"] == {"parameters.offset": ["3.60", "3.65"]}
        for page in (pc, phone):
            compare_and_read(lab, page, key)
        link_from_browsers(lab, pc, phone, info, ENTRY, revision, key, "measure", "0.35")
        run = lab.phone.get("/runs/" + key)
        query = urlencode({"path": ENTRY, "project_id": project})
        evidence = lab.pc.get(f"/revisions/{revision}/evidence?" + query)
        for link in (run["citations"][0], evidence["citations"][0]):
            assert link["edition"]["sha256"] == info["sha256"]
            app = link["applications"][0]
            assert app["path"] == ENTRY
            result = app["results"][0]["run"]
            assert result["run_id"] == key and result["metrics"]["value"] == 0.35
    assert not errors
    assert digest(entry.read_bytes()) == original and rows.read_bytes() == ROWS
    assert digest((lab.store.root / "papers" / info["original"]).read_bytes()) == info["sha256"]
