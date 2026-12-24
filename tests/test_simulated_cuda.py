"""Full registration-to-comparison contract with an in-process, explicitly simulated device."""

import math
import random
import time

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect
from train_flow import browser_batch, check_pair, example

from airm import devices, supervisor, training, units
from airm.access import Boundary
from airm.api import build
from airm.common import Problem, Record, decode, encode, now, uid
from airm.jobs import run_row, slot, update
from airm.results import collect, compare
from airm.scheduler import Scheduler
from tests.test_experiments import props
from tests.test_training import ENV, IDLE, UUID


def test_manual_checks_do_not_enter_a_busy_suite(tmp_path, monkeypatch, capsys):
    import manual_cuda

    from tests import live_gpu
    from tests.support import TEST_WAIT_SECONDS, integration_turn

    def forbidden(*args, **kwargs):
        pytest.fail("a concurrent suite must stop this exercise before worker or device use")

    waits = []

    def bounded(timeout):
        waits.append(timeout)
        # The fixture holds the real session lock. Avoid a ten-minute wait in the test.
        return integration_turn(0)

    monkeypatch.setattr(manual_cuda, "integration_turn", bounded)
    monkeypatch.setattr(manual_cuda, "exercise", forbidden)
    monkeypatch.setattr(live_gpu, "target", lambda: UUID)
    monkeypatch.setattr(live_gpu.devices, "probe", lambda plan: IDLE.copy())
    monkeypatch.setattr(live_gpu, "exclusive_worker", forbidden)
    for offline in (True, False):
        with pytest.raises(TimeoutError, match="another AIRM integration suite"):
            manual_cuda.main(tmp_path / "training", offline=offline)
    assert waits == [TEST_WAIT_SECONDS, 0] and TEST_WAIT_SECONDS > 0
    assert live_gpu.check(None) == 0  # A read-only probe is independent.
    with pytest.raises(TimeoutError, match="another AIRM integration suite"):
        live_gpu.check(tmp_path / "diagnostic")
    # Keep the simulated idle device out of the operator's real probe output.
    assert capsys.readouterr().out.count("compute 0 idle") == 2
    assert not (tmp_path / "training").exists() and not (tmp_path / "diagnostic").exists()


def test_manual_cuda_low_usage_does_not_create_a_batch(tmp_path, monkeypatch):
    import manual_cuda

    def forbidden(*args):
        pytest.fail("no worker, service or project may be created while the device is occupied")

    reading = IDLE | {"state": "busy", "compute": {"101": 2**20}, "utilization_percent": 0}
    monkeypatch.setattr(manual_cuda, "target", lambda: UUID)
    monkeypatch.setattr(devices, "probe", lambda _: reading)
    monkeypatch.setattr(manual_cuda, "exclusive_worker", forbidden)
    monkeypatch.setattr(manual_cuda, "make_lab", forbidden)
    destination = tmp_path / "training"
    with pytest.raises(Problem, match="busy"):
        manual_cuda.exercise(destination, offline=False)
    assert not destination.exists()


def scalar_updates(lr):
    """Independent scalar calculation on the same split, without a CUDA or torch import."""
    gen = random.Random(17)
    samples = [[gen.uniform(-1, 1), gen.uniform(-1, 1), 1] for _ in range(128)]
    weights = [0.125, -0.125, 0.0]
    for i in range(24):
        diff = [a - b for a, b in zip(weights, [1.75, -0.5, 0.25], strict=True)]
        residuals = [sum(a * b for a, b in zip(diff, x, strict=True)) for x in samples]
        gradient = [
            sum(2 * r * x[j] for r, x in zip(residuals, samples, strict=True)) / 128
            for j in range(3)
        ]
        weights = [a - lr * g for a, g in zip(weights, gradient, strict=True)]
        yield (
            weights,
            {
                "step": i + 1,
                "train_loss": sum(v * v for v in residuals) / 128,
                "gradient": math.hypot(*gradient),
                "loss": training.score(weights),
            },
        )


def simulated_payload(store, row, service, root, actual):
    key = row["run_id"]
    assert actual["device"]["source"] == "simulated"
    with store.tx(True) as db:
        assert slot(db)["run_id"] == key
        claim = supervisor.consume(db, key, row["token"], service, actual)
        started: Record = {
            "pid": 301,
            "pid_ticks": 441,
            "ns_pid": 3,
            "started_at": now(),
            "started_ns": time.monotonic_ns(),
        }
        update(db, claim, "running", **started)
    ids = {"run_id": key, "boot": row["boot"], "invocation": row["invocation"]}
    supervisor.save(root, "start.json", ids | started)
    entries = []

    def emit(event, **fields):
        entries.append(
            encode(
                dict(
                    run_id=key,
                    boot=row["boot"],
                    backend="cuda",
                    pid=3,
                    ns=time.monotonic_ns(),
                    event=event,
                    **fields,
                )
            )
            + "\n"
        )

    lr = row["plan"]["parameters"]["lr"]
    emit("start", seed=17, lr=lr)
    readings = []
    final = []
    for final, step in scalar_updates(float(lr)):
        readings.append(
            encode(
                {
                    "run_id": key,
                    "mono_ns": time.monotonic_ns(),
                    "at": now(),
                    "errors": [],
                    "scope": "service_cgroup",
                    "cpu_usec": 100,
                    "memory_bytes": 4096,
                    "gpu": {
                        **actual["device"],
                        "state": "busy",
                        "run_vram_bytes": {"301": 2**26},
                        "temperature_c": 33,
                        "utilization_percent": 1,
                    },
                }
            )
            + "\n"
        )
        emit("step", **step)
    out = root / "out"
    loss = training.score(final)
    end = {"steps": 24, "loss": loss, "torch": ENV["torch"], "peak_bytes": 8192}
    emit("end", **end)
    before = [0.125, -0.125, 0.0]
    supervisor.save(
        out,
        "checkpoint.json",
        dict(
            schema=1,
            run_id=key,
            backend="cuda",
            lr=lr,
            seed=17,
            before=before,
            after=final,
            initial=training.score(before),
            **end,
        ),
    )
    evaluation = decode(actual["env"]["AIRM_EVALUATION"])
    assert evaluation["source"] == "simulated"
    supervisor.save(
        out,
        "metrics.json",
        {"schema": 1, "run_id": key, "observations": [{**evaluation, "value": loss}]},
    )
    (root / "resources.jsonl").write_text("".join(readings))
    (out / "observations.jsonl").write_text("".join(entries))
    (root / "stdout").write_text("".join(entries))
    (root / "stderr").touch()
    supervisor.save(
        root,
        "end.json",
        ids | {"ended_at": now(), "ended_ns": time.monotonic_ns(), "exit_code": 0, "signal": None},
    )
    # Exercise recovery after writing the durable exit but before updating the database.


def fake_units(monkeypatch, payload):
    observed = {}

    def start(store, row):
        assert not observed
        observed[row["unit"]] = props(row) | {"InvocationID": uid()}
        supervisor.supervise(store, row["run_id"], row["token"])
        observed[row["unit"]].update(
            SubState="exited", MainPID="0", populated=0, ExecMainExitTimestampMonotonic="1234"
        )

    monkeypatch.setattr(units, "units", lambda: set(observed))
    monkeypatch.setattr(units, "start", start)
    monkeypatch.setattr(units, "self_unit", lambda row: observed[row["unit"]])
    monkeypatch.setattr(units, "inspect", observed.__getitem__)
    monkeypatch.setattr(units, "cleanup", lambda r: observed.pop(r["unit"]))
    monkeypatch.setattr(supervisor, "enter", payload)
    return observed


def test_simulated_cuda_pair_browser_and_recovery(lab, services, browser, monkeypatch):
    observed = fake_units(monkeypatch, simulated_payload)
    monkeypatch.setattr(training, "runtime", lambda _: ENV)
    monkeypatch.setattr(devices, "probe", lambda _: {**IDLE, "source": "simulated"})
    pid, revision = example(lab, UUID)
    with (
        browser.new_context() as context,
        TestClient(build(Boundary(lab.store, services.origin)), base_url=services.origin) as api,
    ):
        page = context.new_page()
        path = "/api/v1/projects/" + pid + "/batches"

        def submit(route):
            # Run just the batch POST inside this process to substitute the local runtime probe.
            request = route.request
            assert request.method == "POST"
            headers = {
                k: v
                for k, v in request.all_headers().items()
                if k in ("origin", "cookie", "x-csrf-token", "content-type")
            }
            response = api.post(path, content=request.post_data_buffer, headers=headers)
            assert response.status_code == 201
            route.fulfill(json=response.json(), status=201)

        page.route(services.origin + path, submit)
        batch, keys = browser_batch(lab, services, page, pid, "cuda")
        training.grant_pair(lab.store, batch)
        with monkeypatch.context() as busy:
            busy.setattr(
                devices,
                "probe",
                lambda _: (
                    IDLE | {"state": "busy", "compute": {"123": 2**20}, "utilization_percent": 0}
                ),
            )
            Scheduler(lab.store, cuda_batch=batch).tick()
            assert not observed
            with lab.store.tx() as db:
                assert slot(db)["run_id"] is None
                assert all(run_row(db, k)["reason"] == "busy" for k in keys)
            page.locator(".run-row").first.click()
            message = page.get_by_text("GPU 사용률이 낮아도", exact=False)
            expect(message).to_contain_text("계산 프로세스가 0개")
            expect(message).to_contain_text("1536 MiB")
            page.set_viewport_size({"width": 375, "height": 800})
            expect(message).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.get_by_role("button", name="전체 실험").click()
            expect(page.locator(".run-row")).to_have_count(2)
            page.set_viewport_size({"width": 1280, "height": 720})
        for key in keys:
            Scheduler(lab.store, cuda_batch=batch).tick()
            with lab.store.tx() as db:
                assert slot(db)["run_id"] == key and run_row(db, key)["state"] == "running"
            # A new worker can reconcile an old invocation without a new grant or start.
            Scheduler(lab.store).tick()
            with lab.store.tx() as db:
                assert slot(db)["run_id"] is None and run_row(db, key)["state"] == "succeeded"
        Scheduler(lab.store).tick()
        assert not observed
        check_pair(lab, page, keys, revision, "cuda", simulated=True)
    with lab.store.tx() as db:
        a, b = [run_row(db, k) for k in keys]
    mixed = {**b, "metrics": {**b["metrics"], "source": "measured"}}
    assert compare(a, mixed)["incompatible"] == ["source"]
    # One good sample cannot hide another run's PID, device, timestamp or invalid VRAM data.
    root = lab.store.root / "runs" / keys[0]
    file = root / "resources.jsonl"
    logs = [decode(line) for line in file.read_bytes().splitlines()]
    record = logs[1]
    for patch in [
        {"run_id": keys[1]},
        {"mono_ns": 0},
        {"gpu": record["gpu"] | {"uuid": "other"}},
        {"gpu": record["gpu"] | {"run_vram_bytes": {"302": 1024}}},
        {"gpu": record["gpu"] | {"run_vram_bytes": {"301": -1}}},
    ]:
        logs[1] = record | patch
        file.write_text("".join(encode(x) + "\n" for x in logs))
        assert collect(a, root / "out")["collection_reason"] == "cuda_evidence"


def test_manual_cleanup_after_browser_loses_batch_receipt(lab, monkeypatch):
    from manual_cuda import finish

    def forbidden(*args):
        raise AssertionError("no device, slot or service may be used")

    monkeypatch.setattr(training, "runtime", lambda _: ENV)
    monkeypatch.setattr(devices, "probe", forbidden)
    monkeypatch.setattr(units, "start", forbidden)
    monkeypatch.setattr(units, "units", set)
    pid, revision = example(lab, UUID)
    project = lab.pc.view(pid)["project"]
    # Submit once, discard the response before passing any identifiers to cleanup.
    lab.pc.post(
        f"/projects/{pid}/batches",
        project["version"],
        scope_hash=project["scope_hash"],
        title="lost browser response",
        conditions=[
            {
                "revision_id": revision,
                "seed": 17,
                "name": lr,
                "device": "gpu",
                "parameters": {"lr": lr},
                "form_version": 1,
                "baseline": 1,
            }
            for lr in training.LEARNING_RATES
        ],
        code=201,
    )
    finish(lab)
    finish(lab)
    with lab.store.tx() as db:
        rows = db.execute("SELECT state,token,consumed_at FROM runs").fetchall()
        assert rows == [{"state": "cancelled", "token": None, "consumed_at": None}] * 2
        assert not slot(db)["run_id"]
        assert not db.execute("SELECT 1 FROM training_permits").fetchone()


def test_general_memory_first_ui_and_recovery_do_not_use_demo_permission(
    lab, services, browser, monkeypatch
):
    import research_flow as flow

    from airm import occupancy

    starts = []
    background = {
        **IDLE,
        "source": "simulated",
        "state": "busy",
        "device_count": 1,
        "utilization_percent": 98,
        "temperature_c": 61,
        "compute": {"700": 27 << 20},
        "graphics": [],
        "free_bytes": 4500 << 20,
    }

    def simulated(store, row, service, root, actual, trial):
        key = row["run_id"]
        assert trial.available and actual["device"]["source"] == "simulated"
        assert set(actual["device"]["warnings"]) == {"gpu_coexistence", "gpu_pressure"}
        assert actual["device"]["external_count"] == 1
        assert not actual["env"]["AIRM_MONITOR_REQUIRED"]
        assert not actual["env"]["AIRM_TIMEOUT_S"]
        assert actual["env"]["AIRM_BACKEND"] == "cuda" and "window" not in actual["device"]
        assert key not in starts
        with store.tx(True) as db:
            assert slot(db)["run_id"] == key
            claim = supervisor.consume(db, key, row["token"], service, actual, trial)
            started: Record = {
                "pid": 301,
                "pid_ticks": 441,
                "ns_pid": 3,
                "started_at": now(),
                "started_ns": time.monotonic_ns(),
            }
            update(db, claim, "running", **started)
        starts.append(key)
        ids = {"run_id": key, "boot": row["boot"], "invocation": row["invocation"]}
        supervisor.save(root, "start.json", ids | started)
        # A new external process and remaining VRAM below the warning level
        # change the reading, never the already-granted execution.
        sample = background | {"free_bytes": 280 << 20, "compute": {"702": None, "703": 27 << 20}}
        gpu = {k: v for k, v in sample.items() if k not in ("compute", "graphics")}
        gpu.update(trial.review(sample, running=True), run_vram_bytes={"301": 123 << 20})
        assert gpu["external_count"] == 2 and "low_vram" in gpu["warnings"]
        reading = {
            "run_id": key,
            "mono_ns": time.monotonic_ns(),
            "at": now(),
            "errors": [],
            "cpu_usec": 100,
            "memory_bytes": 8192,
            "gpu": gpu,
        }
        assert occupancy.guard(row["plan"], reading) is None
        (root / "resources.jsonl").write_text(encode(reading) + "\n")
        (root / "stdout").write_text("simulated\n")
        (root / "stderr").touch()
        out = root / "out"
        for name in row["plan"]["required_outputs"]:
            (out / name).write_text(encode({"run_id": key, "source": "simulated"}))
        value = decode(actual["env"]["AIRM_EVALUATION"])
        assert value["source"] == "simulated"
        supervisor.save(
            out,
            "metrics.json",
            {"schema": 1, "run_id": key, "observations": [value | {"value": 1 / len(starts)}]},
        )
        supervisor.save(
            root,
            "end.json",
            ids
            | {"ended_at": now(), "ended_ns": time.monotonic_ns(), "exit_code": 0, "signal": None},
        )

    def no_quiet_window(*args):
        pytest.fail("default research policy unexpectedly requested 10 seconds of idle time")

    monkeypatch.setattr(devices, "desktop_window", no_quiet_window)
    monkeypatch.setattr(devices, "probe", lambda *args, **kwargs: background.copy())
    observed = fake_units(monkeypatch, simulated)
    pid, _ = flow.project(lab, UUID, with_packages=False)
    with (
        browser.new_context(viewport={"width": 375, "height": 780}) as first,
        browser.new_context() as second,
    ):
        a, b = first.new_page(), second.new_page()
        pending = flow.browser_submit(lab, services, a, pid, [0], gpu=True, exclusive=True)[0]
        Scheduler(lab.store).tick()
        assert not observed and not starts
        held = lab.pc.get("/runs/" + pending)
        assert held["reason"] == "gpu_load" and held["plan"]["research"]["sharing"] == "exclusive"
        a.locator(".run-row").first.click()
        expect(a.get_by_text("다시 등록할 필요가 없습니다.", exact=False)).to_contain_text(
            "외부 계산"
        )
        keys = flow.browser_submit(lab, services, b, pid, [1, 2, 3], gpu=True)
        for key in keys:
            Scheduler(lab.store).tick()
            with lab.store.tx() as db:
                assert slot(db)["run_id"] == key
            Scheduler(lab.store).tick()
            r = lab.pc.get("/runs/" + key)
            assert (
                r["collection"] == "valid"
                and r["state"] == "succeeded"
                and r["metrics"]["source"] == "simulated"
            )
        Scheduler(lab.store).tick()
        assert starts == keys and not observed
        with lab.store.tx() as db:
            assert not slot(db)["run_id"] and not run_row(db, pending)["consumed_at"]
            assert db.execute("SELECT * FROM training_permits").fetchone() is None
        b.reload()
        expect(b.locator(".run-row")).to_have_count(4)
        b.locator(".run-row").filter(has_text="조건 3").first.click()
        expect(b.get_by_text("시작 시 참고", exact=False)).to_contain_text("다른 프로그램")
        expect(b.get_by_text("여유 VRAM 기준", exact=False)).to_contain_text("4500 MiB")
        b.set_viewport_size({"width": 375, "height": 760})
        expect(
            b.get_by_text("메모리 할당이 실패할 수 있습니다.", exact=False).first
        ).to_be_visible()
        assert b.evaluate("document.documentElement.scrollWidth<=innerWidth")
        same = lab.pc.get(f"/compare?baseline_id={keys[0]}&target_id={keys[1]}&metric=mse")
        assert same["delta"] == -0.5
