"""Real CPU-only systemd services for general research, with a separately chosen model."""

import hashlib
from pathlib import Path

import pytest
import research_flow as flow
from test_queue import clean_exit, wait_for

from airm.catalog import Specification, register_root
from airm.common import decode
from airm.jobs import slot
from tests.support import API


def test_general_cpu_model_and_read_only_venv(lab, services):
    p, rev = flow.project(lab)
    keys = flow.batch(lab, p, rev, [0])
    services.start("worker")
    wait_for(lab, keys[0], {"succeeded"}, 45)
    clean_exit(lab, keys)
    assert flow.validate(lab, keys, rev, "cpu", [0])[0] > 0
    r = lab.pc.get("/runs/" + keys[0])
    assert r["plan"]["research"]["timeout_s"] is None
    assert r["plan"]["research"]["memory_limit_mib"] is None
    assert r["plan"]["environment"]["research"]["versions"]["torch"].endswith("+cpu")


def program(lab, source, settings=None, *, parameters=None):
    root = lab.path / "script"
    root.mkdir()
    (root / "driver.py").write_text(source)
    data = lab.path / "datasets"
    data.mkdir()
    (data / "values.txt").write_text("0.25")
    spec = Specification.model_validate(
        {
            "root": str(root),
            "files": ["driver.py"],
            "entry": "driver.py",
            "name": "custom",
            "dataset": "release-4",
            "evaluation": {"source": "measured"},
            "parameters": parameters or {},
            "research": {"inputs": {"data": str(data)}, **(settings or {})},
        }
    )
    p = lab.pc.register(register_root(lab.store, spec))
    rev = lab.pc.revision(p)
    return lab.pc.view(p)["project"], rev


def launch(lab, p, rev, **overrides):
    return lab.pc.post(
        f"/projects/{p['project_id']}/batches",
        p["version"],
        title="custom",
        scope_hash=p["scope_hash"],
        conditions=[
            {
                "name": "one",
                "parameters": {},
                "revision_id": rev,
                "form_version": 1,
                "seed": 0,
                "device": "cpu",
                "research": overrides,
            }
        ],
    )["run_ids"][0]


@pytest.mark.parametrize(
    "limit,reason", [({"timeout_s": 1}, "time_limit"), ({"memory_limit_mib": 1}, "memory_limit")]
)
def test_optional_caps_apply_to_our_payload_only(lab, services, limit, reason):
    p, rev = program(lab, "import os,time\nos.fork()\ntime.sleep(30)\n")
    key = launch(lab, p, rev, **limit)
    services.start("worker")
    r = wait_for(lab, key, {"failed"}, 15)
    clean_exit(lab, [key])
    assert r["signal"] == 9 and r["reason"] == reason and r["released_at"]
    assert r["ended_ns"] - r["started_ns"] < 8 * 10**9
    assert decode((lab.store.root / "runs" / key / "end.json").read_bytes())["guard"] == reason


def test_large_input_checkpoint_and_literal_command(lab, services):
    script = """import json,os,socket,sys
from pathlib import Path
assert sys.argv[1:]==['two words', '; touch /out/other', '', '0']
assert not Path('/home').exists() and not Path('/dev/nvidiactl').exists()
assert not Path('/run').exists() and socket.if_nameindex()==[(1,'lo')]
assert not os.access('/code/driver.py',os.W_OK) and not os.access('/data/data/values.txt',os.W_OK)
assert not os.access('/data/data/tensor',os.W_OK)
assert Path('/data/data/tensor').stat().st_size==129*1024**2
with open('/out/model.bin','wb') as f:
    f.truncate(129*1024**2)
    f.seek(-4,2)
    f.write(b'DONE')
evaluation=json.loads(os.environ['AIRM_EVALUATION'])
Path('/out/metrics.json').write_text(json.dumps({'schema':1,'run_id':os.environ['AIRM_RUN_ID'],
 'observations':[dict(evaluation,value=float(Path('/data/data/values.txt').read_text()))]}))
"""
    p, _ = program(lab, script)
    with (lab.path / "datasets/tensor").open("wb") as f:
        f.truncate(129 * 1024**2)
    rev = lab.pc.revision(p["project_id"])
    p = lab.pc.view(p["project_id"])["project"]
    key = launch(lab, p, rev, arguments=["two words", "; touch /out/other", "", "{seed}"])
    services.start("worker")
    row = wait_for(lab, key, {"succeeded"}, 40)
    clean_exit(lab, [key])
    assert row["metrics"]["value"] == 0.25 and row["collection"] == "valid"
    files = lab.pc.get("/runs/" + key)["artifacts"]
    assert {x["name"] for x in files} == {"model.bin", "metrics.json"}
    item = next(x for x in files if x["name"] == "model.bin")
    url = f"/runs/{key}/artifacts/{item['artifact_id']}"
    reply = lab.phone.client.get(API + url)
    assert reply.status_code == 200 and len(reply.content) == 129 * 1024**2
    assert (
        reply.content.endswith(b"DONE")
        and hashlib.sha256(reply.content).hexdigest() == item["sha256"]
    )
    assert (lab.path / "datasets/values.txt").read_text() == "0.25"
    assert (lab.path / "script/driver.py").read_text() == script
    with lab.store.tx() as db:
        assert slot(db)["run_id"] is None
    artifact = Path(lab.store.root, "runs", key, "out", "model.bin")
    artifact.chmod(0o600)
    artifact.write_bytes(b"tamper")
    assert lab.phone.get(url, 409)["code"] == "artifact_changed"


def test_mobile_batch_pc_comparison_and_restart(lab, services, browser):
    from playwright.sync_api import expect
    from test_queue import sign

    pid, rev = flow.project(lab)
    with browser.new_context(
        viewport={"width": 375, "height": 780}, is_mobile=True, has_touch=True
    ) as mobile:
        page = mobile.new_page()
        keys = flow.browser_submit(lab, services, page, pid, [1, 2, 3], gpu=False, mobile=True)
    services.start("worker")
    wait_for(lab, keys[0], {"running", "succeeded"}, 45)
    services.stop("api")
    services.stop("worker", abrupt=True)
    services.start("worker")
    services.start("api")
    for key in keys:
        wait_for(lab, key, {"succeeded"}, 45)
    clean_exit(lab, keys)
    losses = flow.validate(lab, keys, rev, "cpu", [1, 2, 3])
    assert losses[0] > losses[1] > losses[2]
    with browser.new_context(viewport={"width": 1280, "height": 880}) as desktop:
        page = desktop.new_page()
        sign(page, services.origin, lab.admin_secret)
        page.get_by_label("프로젝트 선택").select_option(pid)
        page.get_by_role("button", name="실험", exact=True).click()
        expect(page.locator(".run-row")).to_have_count(3)
        page.locator(".run-row").last.click()
        expect(page.get_by_role("heading", name="기준과 비교")).to_be_visible()
        page.get_by_text("두 실행의 전체 평가 조건", exact=True).click()
        expect(page.get_by_text("직접 선택한 조건 · 실험 A", exact=False).first).to_be_visible()
        expect(page.get_by_text("시간 제한 없음", exact=False).first).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")


ARGV_SCRIPT = """import json, sys
from pathlib import Path
Path('/out/argv.json').write_text(json.dumps(sys.argv[1:]))
"""


def test_browser_preserves_multiline_research_args(lab, services, browser):
    from playwright.sync_api import expect
    from test_queue import sign
    from test_reconnect import button

    literal = " 첫 줄\n둘째 줄  "
    p, _ = program(
        lab,
        ARGV_SCRIPT,
        {
            "defaults": {"constructor": literal},
            "arguments": ["{constructor}", "first\nsecond", "{seed}"],
            "seed": "-7111",
        },
    )
    with browser.new_context(
        viewport={"width": 375, "height": 740}, is_mobile=True, has_touch=True
    ) as mobile:
        page = mobile.new_page()
        page.set_default_timeout(7000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        sign(page, services.origin, lab.mobile_secret)
        page.get_by_label("프로젝트 선택").select_option(p["project_id"])
        button(page, "실험").click()
        button(page, "새 묶음").click()
        page.get_by_label("묶음 이름").fill("다중행 인자")
        parameter = page.get_by_label("constructor", exact=True)
        expect(parameter).to_be_visible()
        assert parameter.input_value() == literal
        parameter.fill(literal + "\n마지막 줄")
        page.get_by_text("명령 인자 ·", exact=False).click()
        option = page.get_by_label("인자 2", exact=True)
        assert option.input_value() == "first\nsecond"
        option.fill("one\ntwo\n")
        expected = [literal + "\n마지막 줄", "one\ntwo\n", "-7111"]
        button(page, "순서와 명령 확인").click()
        expect(page.locator(".entry pre")).to_have_count(1)
        assert decode(page.locator(".entry pre").inner_text())[3:] == expected
        assert not errors and page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/batches")
        ) as submitted:
            button(page, "1건 등록").click()
        assert submitted.value.status == 201
        (key,) = submitted.value.json()["run_ids"]
    services.start("worker")
    wait_for(lab, key, {"succeeded"})
    clean_exit(lab, [key])
    assert lab.pc.get("/runs/" + key)["actual"]["argv"][3:] == expected
    assert decode((lab.store.root / "runs" / key / "out/argv.json").read_bytes()) == expected


def test_distinct_research_options_and_comparison(lab, services, browser):
    from playwright.sync_api import expect
    from test_queue import sign
    from test_reconnect import button

    values = ["", " ", "a  b", "a b", "a\nb", "a\tb", 1.0, "1", "a\u00a0b", "train", "probe"]
    p, _ = program(lab, ARGV_SCRIPT, {"arguments": ["{mode}"]}, parameters={"mode": values})
    with browser.new_context(viewport={"width": 375, "height": 740}, has_touch=True) as context:
        page = context.new_page()
        page.set_default_timeout(8500)
        sign(page, services.origin, lab.admin_secret)
        page.get_by_label("프로젝트 선택").select_option(p["project_id"])
        button(page, "실험").click()
        button(page, "새 묶음").click()
        page.get_by_label("묶음 이름").fill("비슷한 선택지")
        options = page.get_by_label("mode", exact=True)
        labels = options.locator("option").evaluate_all("opts => opts.map(o => o.label)")
        assert len(set(labels)) == len(values) and [decode(x) for x in labels] == values
        assert labels[6] == "1.0"
        # The native value is the exact registered argv, even if its label is quoted.
        native = options.locator("option").evaluate_all("opts => opts.map(o => o.value)")
        assert native == [str(x) for x in values]
        for index in reversed(range(len(values))):
            options.select_option(value=native[index])
            assert options.evaluate("e => e.selectedIndex") == index
            assert options.input_value() == native[index]
        options.first.select_option(label=labels[3])
        button(page, "복제").click()
        options.last.select_option(label=labels[4])
        button(page, "순서와 명령 확인").click()
        assert [decode(x)[3:] for x in page.locator(".entry pre").all_inner_texts()] == [
            ["a b"],
            ["a\nb"],
        ]
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.endswith("/batches")
        ) as request:
            button(page, "2건 등록").click()
        assert request.value.status == 201
        keys = request.value.json()["run_ids"]
        services.start("worker")
        wait_for(lab, keys[-1], {"succeeded"})
        clean_exit(lab, keys)
        for key, arg in zip(keys, values[3:5], strict=True):
            assert decode((lab.store.root / "runs" / key / "out/argv.json").read_bytes()) == [arg]
        page.locator(".run-row").nth(1).click()
        change = page.locator(".pair .change > span")
        expect(change).to_have_count(2)
        assert change.all_inner_texts() == labels[3:5]
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
