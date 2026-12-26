"""Scenario B uses actual temporary user units. Payload, supervisor and ledger are independent."""

import hashlib
import shutil
import time
from collections import Counter

from airm import units
from airm.catalog import Specification, register_root
from airm.common import PLATFORM, boot_id, decode, uid
from airm.db import one
from airm.jobs import TERMINAL, run_row
from tests.support import API


def example(lab, name="night"):
    root = lab.path / name
    root.mkdir()
    (root / "line.txt").write_text("first\n")
    shutil.copy(PLATFORM / "configs/cpu_example.py", root)
    config = decode((PLATFORM / "configs/project.example.json").read_text())
    config.update(name=name, root=str(root))
    project = lab.pc.register(register_root(lab.store, Specification.model_validate(config)))
    return project, lab.pc.revision(project)


def conditions(version, indices):
    return [
        {
            "name": f"case {i}",
            "parameters": {"case": i},
            "seed": 17,
            "baseline": 1,
            "revision_id": version,
            "device": "cpu",
            "form_version": 1,
        }
        for i in indices
    ]


def batch_body(lab, project, version, indices):
    p = lab.pc.view(project)["project"]
    return {
        "title": "밤샘 시험",
        "version": p["version"],
        "op_id": uid(),
        "scope_hash": p["scope_hash"],
        "conditions": conditions(version, indices),
    }


def wait_for(lab, key, states, seconds=20):
    until = time.monotonic() + seconds
    while True:
        with lab.store.tx() as db:
            row = run_row(db, key)
        if row["state"] in states:
            return row
        if row["state"] in TERMINAL or time.monotonic() > until:
            raise AssertionError((key, row["state"], row["reason"], row["version"]))
        time.sleep(0.045)


def clean_exit(lab, keys):
    until = time.monotonic() + 10
    names = {"airm-run-" + k + ".service" for k in keys}
    while units.units() & names:
        assert time.monotonic() < until
        time.sleep(0.1)
    with lab.store.tx() as db:
        assert one(db, "SELECT * FROM slot")["run_id"] is None


def sign(page, origin, secret):
    page.goto(origin)
    page.get_by_label("로그인 비밀", exact=True).fill(secret)
    page.get_by_role("button", name="로그인", exact=True).click()
    page.get_by_role("heading", name="작업실", exact=True).wait_for()


def observations(lab, keys):
    events = []
    boot = boot_id()
    for key in keys:
        root = lab.store.root / "runs" / key
        data = [
            decode(line) for line in (root / "out/observations.jsonl").read_bytes().splitlines()
        ]
        assert [e["event"] for e in data] == ["start", "end"]
        r = lab.pc.get("/runs/" + key)
        assert r["boot"] == boot
        assert r["invocation"] == r["unit_result"]["InvocationID"]
        assert r["unit_result"]["SubState"] == "exited"
        assert r["actual"]["run_id"] == key
        assert r["revision_id"] == r["actual_revision_id"]
        start = decode((root / "start.json").read_bytes())
        end = decode((root / "end.json").read_bytes())
        assert start["run_id"] == key == end["run_id"]
        assert start["pid"] == r["pid"] and start["pid_ticks"] == r["pid_ticks"]
        assert start["started_ns"] <= data[0]["ns"] < data[1]["ns"] <= end["ended_ns"]
        assert end["exit_code"] == r["exit_code"]
        assert r["resources"] and all(
            x["run_id"] == key and not x["errors"] for x in r["resources"]
        )
        assert r["plan"] == decode((root / "plan.json").read_bytes())["plan"]
        assert r["actual"] == decode((root / "actual.json").read_bytes())
        for file in r["artifacts"]:
            data_bytes = (root / "out" / file["name"]).read_bytes()
            assert file["sha256"] == hashlib.sha256(data_bytes).hexdigest()
            got = lab.pc.client.get(API + "/runs/" + key + "/artifacts/" + file["artifact_id"])
            assert got.status_code == 200 and got.content == data_bytes
            assert got.headers["cache-control"] == "no-store"
        for entry in data:
            assert entry["run_id"] == key and entry["boot"] == boot and entry["pid"] == r["ns_pid"]
            events.append((entry["ns"], 1 if entry["event"] == "start" else -1, entry["run_id"]))
    assert Counter(e[2] for e in events if e[1] == 1) == Counter(keys)
    level = peak = 0
    for _, change, _ in sorted(events):
        level += change
        peak = max(level, peak)
    assert level == 0 and peak == 1
    return peak


def test_integration_suites_serialize_even_without_a_worker():
    import pytest

    from tests.support import integration_turn

    with pytest.raises(TimeoutError, match="another AIRM integration suite"), integration_turn(0):
        pytest.fail("second integration suite entered")


def test_competing_worker_rejected_before_service_creation(lab, services):
    """A different data directory still uses the same host worker boundary."""
    import pytest

    from airm.common import Problem
    from airm.worker import exclusive_worker

    with exclusive_worker():
        with pytest.raises(AssertionError, match="worker exited"):
            services.start("worker")
        with pytest.raises(Problem, match="already_running"), exclusive_worker():
            pytest.fail("worker lock was bypassed")
    assert not (lab.store.root / "gate").exists()
    assert lab.pc.get("/me")["worker"] == "stopped"


def test_orderly_worker_exit_immediately_after_last_release(lab, services):
    project, revision = example(lab)
    for options in ((), ("--user-service",)):
        body = batch_body(lab, project, revision, [1])
        (key,) = lab.pc.post(f"/projects/{project}/batches", **body)["run_ids"]
        services.start("worker", *options)
        row = wait_for(lab, key, {"succeeded"})
        assert row["released_at"]
        services.stop("worker")
        # No replacement worker or recovery helper should be needed here.
        with lab.store.tx() as db:
            assert run_row(db, key)["cleaned_at"]
            assert one(db, "SELECT * FROM slot")["run_id"] is None
        assert row["unit"] not in units.units()
        observations(lab, [key])


def test_workerless_cleanup_reconciles_only_the_started_trial(lab, services):
    from conftest import reconcile_test_services

    from airm.scheduler import Scheduler
    from airm.worker import exclusive_worker

    p, version = example(lab)
    body = batch_body(lab, p, version, [1, 2])
    first, second = lab.pc.post(f"/projects/{p}/batches", **body)["run_ids"]
    with exclusive_worker():
        assert not units.units()
        Scheduler(lab.store).tick()
        wait_for(lab, first, {"running"})
        assert reconcile_test_services(lab.store, 20)
        clean_exit(lab, [first])
        with lab.store.tx() as db:
            started, waiting = run_row(db, first), run_row(db, second)
            assert started["state"] == "succeeded" and started["cleaned_at"]
            assert waiting["state"] == "queued" and not waiting["token"]
        observations(lab, [first])


def test_unattributed_service_reported_on_both_screens(lab, services, browser, monkeypatch):
    from playwright.sync_api import expect

    from airm.scheduler import Scheduler

    p, version = example(lab)
    body = batch_body(lab, p, version, [1])
    key = lab.pc.post(f"/projects/{p}/batches", **body)["run_ids"][0]
    foreign = f"airm-run-{uid()}.service"
    monkeypatch.setattr(units, "units", lambda: {foreign})

    def forbidden(*args):
        raise AssertionError("may not inspect, stop or launch any service")

    for operation in ("inspect", "cleanup", "start"):
        monkeypatch.setattr(units, operation, forbidden)
    Scheduler(lab.store).tick()
    for width, credential in ((1280, lab.admin_secret), (375, lab.mobile_secret)):
        with browser.new_context(viewport={"width": width, "height": 760}) as context:
            page = context.new_page()
            sign(page, services.origin, credential)
            if width == 1280:
                page.get_by_role("button", name="설정", exact=True).click()
                page.get_by_role("button", name="PC 관리 열기").click()
            else:
                page.get_by_label("프로젝트 선택").select_option(p)
                page.get_by_role("button", name="실험", exact=True).click()
            expect(
                page.get_by_text("소속을 확인할 수 없는 실행 서비스", exact=False)
            ).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert foreign not in page.content()
    with lab.store.tx() as db:
        assert not run_row(db, key)["token"] and not one(db, "SELECT * FROM slot")["run_id"]


def test_conflicting_supervisor_record_holds_the_queue_across_restart(lab, services, browser):
    from playwright.sync_api import expect

    from airm import supervisor
    from airm.files import atomic
    from airm.scheduler import Scheduler
    from airm.worker import exclusive_worker

    p, version = example(lab)
    body = batch_body(lab, p, version, [1, 2])
    keys = lab.pc.post(f"/projects/{p}/batches", **body)["run_ids"]
    with exclusive_worker():
        assert not units.units()
        Scheduler(lab.store).tick()
        first = wait_for(lab, keys[0], {"finalizing"})
        until = time.monotonic() + 10
        while not units.finished(first, units.inspect(first["unit"])):
            assert time.monotonic() < until
            time.sleep(0.05)
    # Only change this synthetic run's receipt after its real writer has exited.
    root = lab.store.root / "runs" / keys[0]
    path = root / "supervisor.json"
    original = path.read_bytes()
    assert decode(original)["invocation"] == first["invocation"]
    try:
        supervisor.save(root, path.name, decode(original) | {"invocation": uid()})
        for width, credential in ((1280, lab.admin_secret), (375, lab.mobile_secret)):
            services.start("worker")
            assert wait_for(lab, keys[0], {"unknown"})["reason"] == "evidence_conflict"
            with browser.new_context(viewport={"width": width, "height": 760}) as context:
                page = context.new_page()
                sign(page, services.origin, credential)
                page.get_by_label("프로젝트 선택").select_option(p)
                page.get_by_role("button", name="실험", exact=True).click()
                expect(page.locator(".run-row").first).to_contain_text("다음 배정을 보류")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            services.stop("worker")
            with lab.store.tx() as db:
                assert one(db, "SELECT * FROM slot")["run_id"] == keys[0]
                assert not run_row(db, keys[0])["released_at"]
                assert not run_row(db, keys[1])["token"]
    finally:
        atomic(path, original)
    services.start("worker")
    wait_for(lab, keys[1], {"succeeded"})
    clean_exit(lab, keys)
    assert lab.pc.get("/runs/" + keys[0])["state"] == "succeeded"
    observations(lab, keys)


def test_b_overnight(lab, services, browser):
    project, version = example(lab)
    body = batch_body(lab, project, version, range(1, 7))
    body["conditions"][1]["hypothesis"] = {
        "direction": "lower",
        "threshold": 0.05,
        "statement": "감소폭 0.05 이상",
    }
    origin = services.origin
    with browser.new_context() as context:
        page = context.new_page()
        sign(page, origin, lab.mobile_secret)
        me = page.request.get(origin + API + "/me").json()
        response = page.request.post(
            origin + API + "/projects/" + project + "/batches",
            data=body,
            headers={"Origin": origin, "X-CSRF-Token": me["csrf"]},
        )
        assert response.status == 201, response.text()
        batch = response.json()
        keys = batch["run_ids"]
        assert len(set(keys)) == 6
        services.start("worker")
        first = wait_for(lab, keys[0], {"running"})
        page.close()
        assert not context.pages
    assert units.inspect(first["unit"])["SubState"] == "running"
    competitor = services.spawn("worker")
    assert competitor.wait(8) != 0
    second = wait_for(lab, keys[1], {"running"})
    services.stop("api")
    services.start("api")
    assert units.inspect(second["unit"])["SubState"] == "running"
    wait_for(lab, keys[-1], TERMINAL, seconds=45)
    clean_exit(lab, keys)
    detail = lab.pc.get("/batches/" + batch["batch_id"])
    assert detail["counts"] == {"succeeded": 5, "failed": 1}
    assert [r["exit_code"] for r in detail["runs"]] == [0, 0, 3, 0, 0, 0]
    assert [r["run_id"] for r in detail["runs"]] == keys
    assert detail["runs"][2]["partial"] and detail["runs"][3]["metrics"]["value"] == 0
    assert detail["runs"][2]["reason"] == "exit_3"
    for n, key in enumerate(keys, 1):
        r = lab.pc.get("/runs/" + key)
        assert r["collection"] == "valid" and r["plan"]["parameters"] == {"case": n}
        assert r["plan"]["seed"] == 17 and r["plan"]["evaluation"]["dataset"] == "fixture-v1"
        assert r["plan"]["revision_id"] == version
        assert r["history"][-1]["state"] == r["state"]
        assert all(entry["gpu"] is None for entry in r["resources"])
        assert lab.phone.get("/runs/" + key + "/log")["text"] == f"run {key} seed 17\n"
        assert bool(lab.pc.get("/runs/" + key + "/log?stream=stderr")["text"]) == (n == 3)
        assert (lab.store.root / "runs" / key / "out/result.txt").read_text() == key
    peak = observations(lab, keys)
    for client in (lab.pc, lab.phone):
        comparison = client.get(f"/compare?baseline_id={keys[0]}&target_id={keys[1]}&metric=loss")
        assert comparison["delta"] == -0.05 and comparison["direction"] == "improved"
        assert comparison["hypothesis"] == "supported"
        assert comparison["changed"] == {"parameters.case": [1, 2]}
    with browser.new_context() as fresh:
        page = fresh.new_page()
        sign(page, origin, lab.admin_secret)
        snapshot = page.request.get(
            origin + API + "/snapshot?view=project&project_id=" + project
        ).json()
        assert snapshot["batches"][0]["runs"] == detail["runs"]
    print("B", batch["batch_id"][:8], [k[:8] for k in keys], peak, detail["counts"])


def test_live_job_survives_worker_replacement(lab, services):
    assert lab.pc.get("/me")["worker"] == "stopped"
    p, rev = example(lab)
    body = batch_body(lab, p, rev, [1, 2])
    keys = lab.pc.post(f"/projects/{p}/batches", **body)["run_ids"]
    services.start("worker")
    row = wait_for(lab, keys[0], {"running"})
    assert lab.phone.get("/me")["worker"] == "present"
    services.stop("worker", abrupt=True)
    assert lab.pc.get("/me")["worker"] == "stopped"
    assert units.inspect(row["unit"])["InvocationID"] == row["invocation"]
    services.start("worker")
    wait_for(lab, keys[1], {"succeeded"})
    clean_exit(lab, keys)
    assert lab.phone.get("/me")["worker"] == "present"
    observations(lab, keys)


def test_late_writers_and_isolation(lab, services):
    src = PLATFORM / "tests/fixtures/late_writer.py"
    p, _ = example(lab)
    shutil.copy(src, lab.path / "night/cpu_example.py")
    rev = lab.pc.revision(p)
    body = batch_body(lab, p, rev, [1, 2, 3, 4])
    body["conditions"][3]["depends_on"] = 2
    keys = lab.pc.post(f"/projects/{p}/batches", **body)["run_ids"]
    services.start("worker")
    row = wait_for(lab, keys[0], {"finalizing"})
    assert row["provisional"] and row["metrics"] is None
    assert units.inspect(row["unit"])["populated"] == 1
    services.stop("worker", abrupt=True)
    with lab.store.tx() as db:
        assert one(db, "SELECT * FROM slot")["run_id"] == keys[0]
        assert run_row(db, keys[1])["token"] is None
    services.start("worker")
    wait_for(lab, keys[-1], {"skipped"})
    clean_exit(lab, keys)
    a, b, c, d = (lab.pc.get("/runs/" + key) for key in keys)
    assert a["state"] == b["state"] == c["state"] == "succeeded"
    assert a["metrics"]["value"] == 0.3 and a["collection"] == "valid"
    assert (
        a["observations"]["metrics.json"]["provisional"]["sha256"]
        != a["observations"]["metrics.json"]["final"]["sha256"]
    )
    assert b["collection"] == c["collection"] == "invalid"
    assert b["collection_reason"] == "wrong_run" and c["collection_reason"] == "output_replaced"
    assert not d["consumed_at"] and d["reason"] == "dependency_failed"


def test_restart_at_binding_and_consumption(lab, services, browser):
    import subprocess

    from playwright.sync_api import expect

    from airm.jobs import reserve
    from airm.worker import exclusive_worker

    p, rev = example(lab)
    for stage in ("invocation", "consumed_at"):
        body = batch_body(lab, p, rev, [1])
        key = lab.pc.post(f"/projects/{p}/batches", **body)["run_ids"][0]
        gate = lab.store.root / "gate"
        resume = lab.store.root / "resume"
        try:
            # The test creates its own supervisor before handing it to a real
            # worker. Observe the same host exclusion as ordinary dispatch.
            with exclusive_worker():
                assert not units.units(), "other AIRM service"
                with lab.store.tx(True) as db:
                    row = reserve(db, run_row(db, key))
                command = units.invocation_command(lab.store, row)
                command[command.index("airm.supervisor")] = "tests.gate_service"
                subprocess.run([*command, stage], check=True, timeout=5)
                until = time.monotonic() + 5
                while not gate.exists():
                    assert time.monotonic() < until
                    time.sleep(0.05)
            services.start("worker")
            first = units.inspect(row["unit"])
            assert first["ActiveState"] == "active" and first["SubState"] == "running"
            if stage == "invocation":
                time.sleep(0.75)
                current = wait_for(lab, key, {"starting"})
                assert current["consumed_at"] is None
            else:
                current = wait_for(lab, key, {"unknown"})
                assert current["consumed_at"] and not current["started_at"]
                assert current["reason"] == "launch_unconfirmed"
            services.stop("worker", abrupt=True)
            services.start("worker")
            time.sleep(0.7)
            assert units.inspect(row["unit"])["InvocationID"] == first["InvocationID"]
            with lab.store.tx() as db:
                assert one(db, "SELECT run_id FROM slot")["run_id"] == key
                assert run_row(db, key)["pid"] is None
        finally:
            resume.touch()
        wait_for(lab, key, {"succeeded"})
        clean_exit(lab, [key])
        observations(lab, [key])
        history = lab.pc.get("/runs/" + key)["history"]
        if stage == "consumed_at":
            assert any(
                h["state"] == "unknown" and h["reason"] == "launch_unconfirmed" for h in history
            )
        assert [h["reason"] for h in history if h["state"] == "running"] == [None]
        services.stop("worker")
        gate.unlink()
        resume.unlink()

    # A transient unknown is useful in the history even after the same run succeeds.
    for width, secret in [(1280, lab.admin_secret), (375, lab.mobile_secret)]:
        with browser.new_context(viewport={"width": width, "height": 760}) as context:
            page = context.new_page()
            sign(page, services.origin, secret)
            page.get_by_label("프로젝트 선택").select_option(p)
            page.get_by_role("button", name="실험", exact=True).click()
            page.locator(".run-row").filter(has_text=key[:8]).click()
            page.get_by_text("상태 변경 이력", exact=True).click()
            expect(page.get_by_text("시작 권한은 사용됐지만", exact=False)).to_be_visible()
            expect(page.get_by_role("button", name="근거 재검사")).to_have_count(0)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")


def test_exit_evidence_lost_after_supervisor_death(lab, services):
    import os
    import signal

    p, v = example(lab)
    body = batch_body(lab, p, v, [1, 2])
    body["conditions"][1]["depends_on"] = 1
    keys = lab.pc.post(f"/projects/{p}/batches", **body)["run_ids"]
    services.start("worker")
    r = wait_for(lab, keys[0], {"running"})
    unit = units.inspect(r["unit"])
    assert r["invocation"] == unit["InvocationID"]
    pid = int(unit["MainPID"])
    fd = os.pidfd_open(pid)
    try:
        check = units.inspect(r["unit"])
        assert check["InvocationID"] == r["invocation"] and int(check["MainPID"]) == pid > 1
        signal.pidfd_send_signal(fd, signal.SIGKILL)
    finally:
        os.close(fd)
    time.sleep(0.25)
    with lab.store.tx() as db:
        assert one(db, "SELECT run_id FROM slot")["run_id"] == keys[0]
        assert not run_row(db, keys[1])["consumed_at"]
    final = wait_for(lab, keys[0], {"interrupted"}, seconds=10)
    assert final["ended_at"] is None and final["reason"] == "missing_exit"
    wait_for(lab, keys[1], {"skipped"})
    clean_exit(lab, keys)


def test_pc_and_mobile_submit_and_follow_changes(lab, services, browser):
    from playwright.sync_api import expect

    p, _ = example(lab)
    services.start("worker")
    with (
        browser.new_context(viewport={"width": 1440, "height": 960}) as desktop,
        browser.new_context(
            viewport={"width": 375, "height": 740}, has_touch=True, is_mobile=True
        ) as mobile,
    ):
        pc = desktop.new_page()
        phone = mobile.new_page()
        errors = []
        for page, secret in [(pc, lab.admin_secret), (phone, lab.mobile_secret)]:
            page.set_default_timeout(10000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            sign(page, services.origin, secret)
            page.get_by_label("프로젝트 선택").select_option(p)
            page.get_by_role("button", name="실험", exact=True).click()
        all_ids = []
        for i, page in enumerate([pc, phone]):
            page.get_by_role("button", name="새 묶음").click()
            page.get_by_label("묶음 이름").fill(f"batch {i}")
            page.get_by_role("button", name="복제").click()
            page.get_by_label("case", exact=True).last.select_option("2")
            page.get_by_role("button", name="순서와 명령 확인").click()
            expect(page.get_by_text("--case 2", exact=False)).to_be_visible()
            page.get_by_role("button", name="2건 등록").click()
            expect(page.get_by_role("heading", name=f"batch {i}")).to_be_visible()
            expect(page.locator(".run-row")).to_have_count(2 * (i + 1))
            batch = lab.pc.view(p)["batches"][0]
            keys = [r["run_id"] for r in batch["runs"]]
            all_ids.extend(keys)
            for client in (phone, pc):
                expect(client.get_by_role("heading", name=f"batch {i}")).to_be_visible(timeout=8000)
                client.locator(".run-row").nth(1).click()
                expect(client.get_by_text("기준과 비교", exact=True)).to_be_visible()
            wait_for(lab, keys[-1], {"succeeded"})
            clean_exit(lab, keys)
            for client in (phone, pc):
                expect(client.get_by_text("−0.05", exact=True)).to_be_visible(timeout=10000)
                expect(client.get_by_text("개선", exact=True)).to_be_visible()
                expect(client.locator(".console").first).to_contain_text(keys[1])
                assert client.evaluate("document.documentElement.scrollWidth<=innerWidth")
                client.reload()
                expect(client.get_by_text("−0.05", exact=True)).to_be_visible()
                client.get_by_role("button", name="전체 실험").click()
        assert len(set(all_ids)) == 4
        observations(lab, all_ids)
        assert not errors
