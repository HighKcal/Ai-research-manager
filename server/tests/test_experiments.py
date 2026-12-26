"""Fault injection at the DB ↔ service boundary. Does not start a service or access a GPU."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from airm import archive, devices, units
from airm.common import Problem, encode, fingerprint, uid
from airm.jobs import block, reserve, run_row, slot, update
from airm.results import collect, compare
from airm.scheduler import Scheduler, boot_check, finalize, mark_unknown
from airm.supervisor import bind, consume

from .support import Lab


@pytest.fixture
def queue(lab: Lab, monkeypatch):
    monkeypatch.setattr(units, "units", set)

    def never(*args):
        raise AssertionError("unexpected service")

    monkeypatch.setattr(units, "start", never)
    src = lab.path / "P"
    src.mkdir()
    (src / "main.py").write_text("print('local')\n")
    from airm.catalog import Specification, register_root

    root = register_root(
        lab.store,
        Specification(
            name="P",
            root=str(src),
            files=["main.py"],
            entry="main.py",
            parameters={"case": [1, 2, 3, 4]},
            gpu_uuid="GPU-" + "0" * 36,
        ),
    )
    key = lab.pc.register(root)
    revision = lab.pc.revision(key)

    def create(n=2, gpu=False):
        p = lab.phone.view(key)["project"]
        return {
            "version": p["version"],
            "op_id": uid(),
            "title": "test",
            "scope_hash": p["scope_hash"],
            "conditions": [
                {
                    "name": "run",
                    "parameters": {"case": i},
                    "seed": 7,
                    "revision_id": revision,
                    "form_version": 1,
                    "device": "gpu" if gpu else "cpu",
                    "baseline": 1,
                }
                for i in range(1, n + 1)
            ],
        }

    return "/projects/" + key + "/batches", create


def props(row):
    return {
        "InvocationID": "fixture",
        "Id": row["unit"],
        "ControlGroup": "/test/" + row["unit"],
        "ActiveState": "active",
        "SubState": "running",
        "MainPID": "100",
        "populated": 1,
    }


def claim(db, row):
    return consume(
        db,
        row["run_id"],
        row["token"],
        props(row),
        {"run_id": row["run_id"], "plan_hash": row["plan_hash"], "device": {"state": "idle"}},
    )


def reserve_one(lab, key):
    with lab.store.tx(True) as db:
        return reserve(db, run_row(db, key))


@pytest.mark.parametrize("damage", ["manifest", "seed", "revision", "device", "scope", "content"])
def test_backup_checks_records_before_allocation(lab, queue, damage):
    url, create = queue
    (key,) = lab.pc.post(url, **create(1))["run_ids"]
    assert archive.offline(lab.store, lab.path / "intact")["read_only"]
    with lab.store.tx(True) as db:
        row = run_row(db, key)
        assert row["state"] == "queued" and row["token"] is None
        if damage == "manifest":
            db.execute(
                "UPDATE revisions SET manifest_json=json_set(manifest_json,'$.branch','other') "
                "WHERE revision_id=?",
                (row["revision_id"],),
            )
        elif damage == "seed":
            db.execute("UPDATE runs SET plan_json=json_set(plan_json,'$.seed',91)")
        else:
            # A valid hash for a different registration must not certify this run.
            column = {
                "revision": "revision_id",
                "scope": "scope_hash",
                "content": "content_hash",
                "device": "device",
            }[damage]
            plan = row["plan"] | {column: "gpu" if damage == "device" else uid()}
            db.execute("UPDATE runs SET plan_json=?,plan_hash=?", (encode(plan), fingerprint(plan)))
    error = "archive_revision" if damage == "manifest" else "archive_plan"
    with pytest.raises(Problem, match=error):
        archive.offline(lab.store, lab.path / "after")
    assert archive.verify(lab.path / "intact")["read_only"]
    with lab.store.tx() as db:
        assert run_row(db, key)["state"] == "queued" and not slot(db)["run_id"]


def test_batch_input_all_or_nothing_and_replay(lab, queue):
    url, create = queue
    body = create()
    body["conditions"][1]["depends_on"] = 2
    lab.pc.post(url, **body, code=422)
    del body["conditions"][1]["depends_on"]
    body["conditions"][1]["parameters"] = {"case": "1; echo never"}
    lab.pc.post(url, **body, code=422)
    body["conditions"][1]["parameters"] = {"case": 2}
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM batches").fetchone()
    original = lab.pc.post(url, **body)
    replay = lab.pc.post(url, **body)
    assert original["run_ids"] == replay["run_ids"] and len(replay["runs"]) == 2
    lab.phone.post(url, **{**body, "op_id": uid()}, code=409)
    lab.pc.post("/projects/" + original["project_id"] + "/archive", body["version"] + 1, code=409)
    for key in original["run_ids"]:
        lab.pc.post(f"/runs/{key}/cancel")
    for receipt in [lab.pc.get("/operations/" + body["op_id"]), lab.pc.post(url, **body)]:
        assert receipt["run_ids"] == original["run_ids"]
        assert receipt["state"] == "completed"
        assert receipt["counts"] == {"cancelled": 2}
        assert [r["version"] for r in receipt["runs"]] == [2, 2]


def test_withdraw_after_root_moves_does_not_read_or_accept_a_replacement(lab, queue):
    from airm.catalog import Specification, register_root

    url, create = queue
    body = create(1)
    pid = url.split("/")[2]
    saved = lab.pc.post(url, **body)
    (key,) = saved["run_ids"]
    version = lab.pc.view(pid)["project"]["version"]
    original = lab.path / "P"
    moved = original.rename(lab.path / "moved")
    # An unrelated directory now has the old name and identical file names.
    original.mkdir()
    (original / "main.py").write_text("unrelated")
    replacement = Specification(name="new", root=str(original), files=["main.py"])
    with pytest.raises(Problem, match="root_overlap"):
        register_root(lab.store, replacement)
    Scheduler(lab.store).tick()
    admin = lab.pc.get("/snapshot?view=admin")
    (row,) = admin["queue"]
    assert (row["run_id"], row["state"], row["reserved_at"]) == (key, "held", None)
    for client in lab.pc, lab.phone:
        assert client.get("/projects")["projects"][0]["name"] == "등록 확인 필요"
        client.get("/runs/" + key, 409)
        client.post("/runs/" + key + "/cancel", row["version"], code=409)
    lab.pc.post(url, **body, code=409)
    lab.phone.get("/operations/" + body["op_id"], 404)
    receipt = lab.pc.get("/operations/" + body["op_id"])
    assert receipt["operation"] == "recorded" and receipt["kind"] == "restricted"
    assert not receipt.keys() & {"project_id", "batch_id", "run_ids", "counts"}
    (blocked,) = admin["recovery"]
    assert blocked["name"] == "P" and blocked["project_id"] == pid
    assert blocked["version"] == version and blocked["reason"] == "registration_changed"
    assert "recovery" not in lab.phone.get("/snapshot")
    lab.pc.post(f"/projects/{pid}/archive", version, code=409)
    cancel = f"/runs/{key}/cancel"
    args = {
        "project_id": pid,
        "version": row["version"],
        "registration_version": version,
        "op_id": uid(),
    }
    lab.phone.post(cancel, **args, code=403)
    for wrong, status in (
        ({"project_id": uid()}, 404),
        ({"registration_version": version + 1}, 409),
        ({"version": 0}, 409),
    ):
        lab.pc.post(cancel, **(args | wrong), code=status)
    for _ in range(2):
        assert lab.pc.post(cancel, **args)["state"] == "cancelled"
    assert lab.pc.get("/operations/" + args["op_id"])["state"] == "cancelled"
    lab.pc.post(f"/projects/{pid}/archive", version)
    assert not lab.pc.get("/snapshot?view=admin")["recovery"]
    past = lab.pc.get("/runs/" + key + "?history=true")
    assert past["state"] == "cancelled" and past["started_at"] is None
    assert lab.pc.get("/operations/" + body["op_id"])["counts"] == {"cancelled": 1}
    fresh = lab.pc.register(register_root(lab.store, replacement))
    assert fresh != pid and not lab.pc.view(fresh)["batches"]
    lab.pc.get(f"/runs/{key}?project_id={fresh}&history=true", 404)
    assert (moved / "main.py").read_text() == "print('local')\n"
    assert (original / "main.py").read_text() == "unrelated"


def test_pc_withdraw_cannot_release_reserved_or_unknown_run(lab, queue):
    url, create = queue
    pid = url.split("/")[2]
    (key,) = lab.pc.post(url, **create(1))["run_ids"]
    version = lab.pc.view(pid)["project"]["version"]
    row = reserve_one(lab, key)
    (lab.path / "P").rename(lab.path / "moved")
    for state in ("starting", "unknown"):
        with lab.store.tx(True) as db:
            if state == "unknown":
                mark_unknown(db, row, "creation_uncertain")
            current = run_row(db, key)
            assert current["state"] == state
        result = lab.pc.post(
            f"/runs/{key}/cancel",
            current["version"],
            project_id=pid,
            registration_version=version,
            code=409,
        )
        assert result["code"] == "already_reserved"
        assert lab.pc.get("/snapshot?view=admin")["slot"] == key
        lab.pc.post(f"/projects/{pid}/archive", version, code=409)


@pytest.mark.parametrize("limit", [4, 5, 7, 16384])
def test_utf8_log_pages_reassemble_in_both_directions(lab, queue, limit):
    url, create = queue
    (key,) = lab.pc.post(url, **create(1))["run_ids"]
    folder = lab.store.root / "runs" / key
    folder.mkdir(exist_ok=True)
    sample = "측정🌱μ=둘\n"
    text = "0" + sample * (2 * limit // len(sample.encode()) + 3) + "끝"
    data = text.encode()
    (folder / "stdout").write_bytes(data)
    path = f"/runs/{key}/log?"

    def read(client, offset=None, length=limit):
        request = f"limit={length}"
        if offset is not None:
            request += f"&offset={offset}"
        result = client.get(path + request)
        start, end = result["offset"], result["next"]
        assert 0 < end - start <= length
        assert result["size"] == len(data)
        assert result["text"].encode() == data[start:end]
        return start, end, result["text"]

    start, end, assembled = read(lab.phone)
    assert end == len(data)
    while start:
        length = min(start, limit)
        earlier, boundary, part = read(lab.phone, start - length, length)
        assert boundary == start
        assembled = part + assembled
        start = earlier
    assert assembled == text
    assembled = ""
    cursor = 0
    while cursor < len(data):
        begin, end, part = read(lab.pc, cursor)
        assert begin == cursor
        assembled += part
        cursor = end
    assert assembled == text and (folder / "stdout").read_bytes() == data


def test_malformed_log_and_tiny_byte_requests_always_advance(lab, queue):
    url, create = queue
    (key,) = lab.pc.post(url, **create(1))["run_ids"]
    folder = lab.store.root / "runs" / key
    folder.mkdir(exist_ok=True)
    data = b"a\x80\x81\xc0\xaf" + "끝".encode() + b"\xc2"
    (folder / "stderr").write_bytes(data)
    path = f"/runs/{key}/log?stream=stderr"
    assert lab.pc.get(path)["text"] == data.decode("utf8", errors="replace")
    for position in range(len(data)):
        row = lab.pc.get(path + f"&offset={position}&limit=1")
        assert (row["offset"], row["next"]) == (position, position + 1)
    tail = lab.pc.get(path + "&offset=10000")
    assert tail["offset"] == tail["next"] == len(data)
    assert tail["text"] == "" and tail["truncated"]


def test_log_page_respects_size_observed_before_append_and_rejects_shrink(tmp_path):
    from airm.experiments import log_slice

    data = "이미 수집한 부분".encode()
    with (tmp_path / "stdout").open("w+b", buffering=0) as f:
        f.write(data)
        size = f.tell()
        f.write(b"later")
        assert log_slice(f.fileno(), size, 0, 65536) == (0, data)
        f.truncate(1)
        with pytest.raises(Problem, match="file_changed"):
            log_slice(f.fileno(), size, 0, 65536)


def test_pc_argument_text_survives_browser_number_roundtrip(lab):
    from airm.catalog import Specification, register_root

    src = lab.path / "numeric"
    src.mkdir()
    (src / "script.py").write_text("pass\n")

    def spec(values):
        return Specification(
            name="parameters",
            root=str(src),
            files=["script.py"],
            entry="script.py",
            parameters={"scale": values, "rate": [1e-5]},
        )

    for values in ([1, 1.0], [1, "1"], [2**53]):
        with pytest.raises(Problem, match="invalid_parameters"):
            spec(values)
    p = lab.pc.register(register_root(lab.store, spec([1.0])))
    rev = lab.pc.revision(p)
    item = lab.phone.view(p)["project"]
    assert item["arguments"] == {"scale": ["1.0"], "rate": ["1e-05"]}
    condition = {
        "name": "test",
        "revision_id": rev,
        "parameters": {"scale": 1, "rate": 0.00001},
        "form_version": 1,
        "device": "cpu",
        "seed": 0,
    }
    run = lab.phone.post(
        f"/projects/{p}/batches",
        item["version"],
        title="test",
        conditions=[condition],
        scope_hash=item["scope_hash"],
    )["run_ids"][0]
    assert lab.pc.get(f"/runs/{run}")["plan"]["argv"][-4:] == ["--rate", "1e-05", "--scale", "1.0"]


def test_slot_and_start_claim_are_single_winner_even_without_worker_lock(lab, queue):
    url, create = queue
    keys = lab.pc.post(url, **create())["run_ids"]
    barrier = Barrier(2)

    def attempt(key):
        barrier.wait()
        try:
            return reserve_one(lab, key)
        except Problem as exc:
            assert exc.status == 409

    with ThreadPoolExecutor(2) as pool:
        winners = [r for r in pool.map(attempt, keys) if r]
    assert len(winners) == 1
    r = winners[0]
    with lab.store.tx(True) as db:
        bind(db, r["run_id"], r["token"], props(r))

    def obtain(_):
        barrier.wait()
        try:
            with lab.store.tx(True) as db:
                return bool(claim(db, r)["consumed_at"])
        except Problem as exc:
            assert exc.status == 409
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(obtain, [0, 1])) == [False, True]
    with lab.store.tx(True) as db:
        mark_unknown(db, run_row(db, r["run_id"]), "post_commit_failure")
    with pytest.raises(Problem):
        reserve_one(lab, next(k for k in keys if k != r["run_id"]))


@pytest.mark.parametrize("reason", ["device_revoked", "preflight_failed", "creator_missing"])
@pytest.mark.parametrize("reboot", [True, False])
def test_preentry_first_block_survives_recovery(lab, queue, reason, reboot, monkeypatch):
    url, create = queue
    batch = lab.phone.post(url, **create(1))
    key = batch["run_ids"][0]
    row = reserve_one(lab, key)
    with lab.store.tx(True) as db:
        bound = bind(db, key, row["token"], props(row))
        if reason != "device_revoked":
            block(db, bound, reason)
    lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
    with lab.store.tx(True) as db:
        denied = block(db, run_row(db, key), "preflight_failed")
    assert denied["blocked_reason"] == reason and not denied["consumed_at"]
    with pytest.raises(Problem), lab.store.tx(True) as db:
        claim(db, denied)
    if reboot:
        with lab.store.tx(True) as db:
            db.execute("UPDATE runs SET boot='old'")
            db.execute("UPDATE control SET boot='old'")
        boot_check(lab.store)
        lab.phone.get("/me", 401)
    else:
        monkeypatch.setattr(
            units,
            "inspect",
            lambda name: {
                **props(row),
                "SubState": "exited",
                "ControlGroup": "",
                "MainPID": "0",
                "ExecMainExitTimestampMonotonic": "12",
            },
        )
    Scheduler(lab.store).tick()
    final = lab.pc.get("/runs/" + key)
    assert final["state"] == ("cancelled" if reason == "device_revoked" else "failed")
    assert not final["consumed_at"] and not final["started_at"] and final["reason"] == reason
    assert lab.pc.get("/batches/" + batch["batch_id"])["counts"] == {final["state"]: 1}
    with lab.store.tx() as db:
        assert not slot(db)["run_id"]
    with pytest.raises(Problem):
        finalize(lab.store, denied, {"confirmed": "repeat"})
    if reboot:
        view = lab.pc.get("/snapshot?view=admin")
        assert view["paused"]
        lab.pc.post("/queue/resume", view["queue_version"], boot_id="bad", code=409)
        lab.pc.post("/queue/resume", view["queue_version"], boot_id=view["boot_id"])


@pytest.mark.parametrize("when", ["queued", "logout", "expired", "after_consume"])
def test_device_rules(lab, queue, when):
    url, create = queue
    keys = lab.phone.post(url, **create())["run_ids"]
    if when == "after_consume":
        row = reserve_one(lab, keys[0])
        with lab.store.tx(True) as db:
            bind(db, keys[0], row["token"], props(row))
            claim(db, row)
    if when in ("logout", "expired"):
        if when == "logout":
            lab.phone.post("/logout")
        else:
            with lab.store.tx(True) as db:
                db.execute(
                    "UPDATE sessions SET expires_at=1 WHERE session_id=?",
                    (lab.phone.auth["session_id"],),
                )
        lab.phone.get("/me", 401)
        assert reserve_one(lab, keys[0])["state"] == "starting"
        return
    lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
    first = lab.pc.get("/runs/" + keys[0])
    assert lab.pc.get("/runs/" + keys[1])["state"] == "cancelled"
    if when == "after_consume":
        assert first["consumed_at"] and not first["blocked_at"]
    else:
        assert first["state"] == "cancelled" and not first["consumed_at"]


def blocked_service(lab, queue, monkeypatch):
    url, create = queue
    first, second = lab.pc.post(url, **create())["run_ids"]
    row = reserve_one(lab, first)
    with lab.store.tx(True) as db:
        bound = bind(db, first, row["token"], props(row))
        block(db, bound, "preflight_failed")
    exited = {
        **props(row),
        "SubState": "exited",
        "ControlGroup": "",
        "MainPID": "0",
        "ExecMainExitTimestampMonotonic": "12",
    }
    monkeypatch.setattr(units, "inspect", lambda name: exited)
    return first, second, row, exited


@pytest.mark.parametrize("scenario", ["released", "occupied", "changed", "probe_failed"])
def test_worker_exit_only_collects_its_verified_released_service(lab, queue, monkeypatch, scenario):
    from threading import Event

    from airm.worker import dispatch

    first, second, row, exited = blocked_service(lab, queue, monkeypatch)
    if scenario != "occupied":
        Scheduler(lab.store).tick()
    if scenario == "changed":
        exited["InvocationID"] = "different"
    foreign = f"airm-run-{uid()}.service"
    calls = []

    def visible():
        if scenario == "probe_failed":
            raise Problem(503, "service_query")
        return {foreign, row["unit"]}

    monkeypatch.setattr(units, "units", visible)
    monkeypatch.setattr(units, "systemctl", lambda *args: calls.append(args))
    stopped = Event()
    stopped.set()  # SIGINT after release, before the next scheduler iteration
    dispatch(lab.store, stopped)
    assert calls == ([("stop", row["unit"])] if scenario == "released" else [])
    with lab.store.tx() as db:
        assert bool(run_row(db, first)["cleaned_at"]) == (scenario == "released")
        assert slot(db)["run_id"] == (first if scenario == "occupied" else None)
        assert not run_row(db, second)["token"]


def test_foreign_unit_holds_dispatch_but_not_our_verified_cleanup(lab, queue, monkeypatch):
    first, second, row, _ = blocked_service(lab, queue, monkeypatch)
    scheduler = Scheduler(lab.store)
    scheduler.tick()
    # Reproduce discovery of another data directory's unit before ours.
    external = f"airm-run-{uid()}.service"
    remaining = [external, row["unit"]]
    commands = []

    def systemctl(*args):
        commands.append(args)
        assert args == ("stop", row["unit"])
        remaining.remove(row["unit"])

    monkeypatch.setattr(units, "units", lambda: list(remaining))
    monkeypatch.setattr(units, "systemctl", systemctl)
    scheduler.tick()
    scheduler.tick()
    assert commands == [("stop", row["unit"])] and remaining == [external]
    with lab.store.tx() as db:
        prior = run_row(db, first)
        assert prior["released_at"] and prior["cleaned_at"] and not prior["consumed_at"]
        assert not slot(db)["run_id"] and not run_row(db, second)["token"]
        held = run_row(db, second)
        assert held["state"] == "held" and held["reason"] == "unattributed_service"
    launches = []
    monkeypatch.setattr(units, "start", lambda store, r: launches.append(r["run_id"]))
    remaining.clear()
    scheduler.tick()
    assert launches == [second]


def test_failed_service_query_holds_only_unreserved_queue(lab, queue, monkeypatch):
    url, create = queue
    first, second = lab.pc.post(url, **create())["run_ids"]
    with lab.store.tx(True) as db:
        update(db, run_row(db, second), "held", reason="input_drift")
    launches = []
    monkeypatch.setattr(units, "start", lambda store, r: launches.append(r["run_id"]))

    def unavailable():
        raise Problem(503, "service_query")

    monkeypatch.setattr(units, "units", unavailable)
    scheduler = Scheduler(lab.store)
    scheduler.tick()
    snapshot = lab.phone.get("/runs/" + first)
    assert snapshot["state"] == "held" and snapshot["reason"] == "service_query"
    scheduler.tick()
    assert not launches and lab.pc.get("/runs/" + first)["version"] == snapshot["version"]
    assert lab.pc.get("/runs/" + second)["reason"] == "input_drift"
    monkeypatch.setattr(units, "units", set)
    scheduler.tick()
    assert launches == [first]
    assert lab.pc.get("/runs/" + second)["reason"] == "input_drift"


def test_stale_or_missing_invocation_holds_slot(lab, queue, monkeypatch):
    url, create = queue
    keys = lab.pc.post(url, **create())["run_ids"]
    row = reserve_one(lab, keys[0])

    def unavailable(name):
        raise Problem(503, "service_query")

    monkeypatch.setattr(units, "inspect", unavailable)
    Scheduler(lab.store).tick()
    with lab.store.tx(True) as db:
        current = run_row(db, keys[0])
        assert current["state"] == "unknown" and current["blocked_at"]
        assert not run_row(db, keys[1])["token"] and slot(db)["run_id"] == keys[0]
        late = bind(db, keys[0], row["token"], props(row))
        with pytest.raises(Problem):
            claim(db, late)
    monkeypatch.setattr(units, "inspect", lambda name: {**props(row), "InvocationID": "unrelated"})
    Scheduler(lab.store).tick()
    with lab.store.tx() as db:
        assert slot(db)["run_id"] == keys[0] and not run_row(db, keys[1])["token"]


def test_without_browser_gpu_auto_revisit(lab, queue, monkeypatch):
    url, create = queue
    keys = lab.pc.post(url, **create(2, True))["run_ids"]
    launches = []
    monkeypatch.setattr(units, "start", lambda store, r: launches.append(r["run_id"]))
    monkeypatch.setattr(devices, "require_gpu_scope", lambda *args: None)
    q = Scheduler(lab.store)
    for state in ("busy", "probe_error", "absent", "insufficient_memory", "idle"):
        monkeypatch.setattr(devices, "probe", lambda plan, state=state: {"state": state})
        q.next_device = 0
        q.tick()
        if state != "idle":
            assert launches == []
            assert all(lab.pc.get("/runs/" + k)["reason"] == state for k in keys)
    assert launches == [keys[0]]


def test_low_utilization_keeps_gpu_held_but_independent_cpu_can_start(lab, queue, monkeypatch):
    from tests.live_gpu import create_pair

    uuid = "GPU-" + "0" * 36
    keys = create_pair(lab, uuid)
    url, create = queue
    cpu = lab.pc.post(url, **create(1))["run_ids"][0]
    starts = []
    observed = {
        "state": "busy",
        "compute": {"100": 2**20},
        "utilization_percent": 0,
        "free_bytes": 6996 * 2**20,
    }
    monkeypatch.setattr(
        devices, "probe", lambda plan: observed if plan["device"] == "gpu" else {"state": "idle"}
    )
    monkeypatch.setattr(units, "start", lambda store, row: starts.append(row["run_id"]))
    Scheduler(lab.store).tick()
    assert starts == [cpu]
    with lab.store.tx() as db:
        assert slot(db)["run_id"] == cpu
        for key in keys:
            r = run_row(db, key)
            assert r["reason"] == "busy" and not r["token"] and not r["consumed_at"]


def test_storage_contention_is_not_an_nvml_observation(lab, queue, monkeypatch):
    url, create = queue
    key = lab.pc.post(url, **create(1))["run_ids"][0]

    def conflict(*_):
        raise Problem(503, "busy")

    monkeypatch.setattr("airm.jobs.project", conflict)
    with pytest.raises(Problem, match="busy"):
        Scheduler(lab.store).tick()
    with lab.store.tx() as db:
        r = run_row(db, key)
        assert r["state"] == "queued" and r["reason"] is None and not slot(db)["run_id"]


@pytest.mark.parametrize("phase", ["supervisor", "recovery"])
def test_storage_contention_after_reservation_preserves_slot(lab, queue, monkeypatch, phase):
    from airm import supervisor

    url, create = queue
    key, other = lab.pc.post(url, **create())["run_ids"]
    row = reserve_one(lab, key)

    def conflict(*_):
        raise Problem(503, "busy")

    if phase == "supervisor":
        monkeypatch.setattr(units, "self_unit", props)
        monkeypatch.setattr(supervisor, "verify_inputs", conflict)
        supervisor.supervise(lab.store, key, row["token"])
    else:
        monkeypatch.setattr("airm.scheduler.observe_current", conflict)
        Scheduler(lab.store).recover(row)
    with lab.store.tx() as db:
        r = run_row(db, key)
        assert slot(db)["run_id"] == key and not run_row(db, other)["token"]
        assert r["blocked_at"] and not r["consumed_at"]
        assert r["reason"] == r["blocked_reason"] == "storage_busy"


def test_low_device_utilization_never_clears_compute_contexts(tmp_path, monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    from tests import live_gpu

    uuid = "GPU-" + "0" * 36
    contexts = [SimpleNamespace(pid=i, usedGpuMemory=2**20) for i in (11101, 11102, 11103)]
    memory = SimpleNamespace(total=8151 << 20, free=6996 << 20, used=1155 << 20)
    load = SimpleNamespace(gpu=0)
    nv = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetUUID=lambda _: uuid,
        nvmlDeviceGetName=lambda _: "NVIDIA GeForce RTX 5060 Ti",
        nvmlDeviceGetMemoryInfo=lambda _: memory,
        nvmlDeviceGetComputeRunningProcesses=lambda _: contexts,
        nvmlSystemGetDriverVersion=lambda: "620.73.04",
        nvmlDeviceGetMinorNumber=lambda _: 0,
        nvmlDeviceGetUtilizationRates=lambda _: load,
        nvmlDeviceGetTemperature=lambda *_: 38,
        NVML_TEMPERATURE_GPU=0,
        NVMLError=RuntimeError,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nv)

    def probe(plan):
        snapshot = devices.nvml_snapshot(plan["gpu_uuid"], plan["min_vram_mib"])
        devices.validate_snapshot(snapshot, plan)
        return snapshot

    monkeypatch.setattr(devices, "probe", probe)
    target = tmp_path / "diagnostic"
    monkeypatch.setattr(live_gpu, "exclusive_worker", lambda: pytest.fail("no worker allowed"))
    for percent in [0, 4, 10]:
        load.gpu = percent
        assert live_gpu.check(target) == 2 and not target.exists()
        report = capsys.readouterr().out
        assert f"GPU 전체 사용률 {percent}%" in report
        assert "free MiB 6996 compute 3 busy" in report
        assert all(str(p.pid) not in report for p in contexts)
    contexts.clear()
    assert live_gpu.check(None) == 0
    assert "compute 0 idle" in capsys.readouterr().out
    memory.free = 511 << 20
    assert live_gpu.check(target) == 2 and not target.exists()
    assert "insufficient_memory" in capsys.readouterr().out


def test_failed_device_observation_never_reports_zero_compute(tmp_path, monkeypatch, capsys):
    import pynvml as nv

    from tests import live_gpu

    def unavailable():
        raise nv.NVMLError(nv.NVML_ERROR_UNKNOWN)

    target = tmp_path / "diagnostic"
    for lookup in (unavailable, lambda: "fixture"):
        monkeypatch.setattr(live_gpu, "target", lookup)
        monkeypatch.setattr(devices, "probe", lambda _: {"state": "probe_error"})
        assert live_gpu.check(target) == 2 and not target.exists()
        report = capsys.readouterr().out
        assert "probe_error" in report and "compute 0" not in report


def test_nvml_incomplete_reply_cannot_look_idle(monkeypatch):
    from subprocess import CompletedProcess

    plan = {"device": "gpu", "gpu_uuid": "fixture", "min_vram_mib": 64}
    idle = {
        "name": "gpu",
        "driver": "test",
        "uuid": "fixture",
        "minor": 0,
        "free_bytes": 100 * 1024**2,
        "total_bytes": 128 * 1024**2,
        "used_bytes": 28 * 1024**2,
        "state": "idle",
        "compute": {},
    }

    def check(data):
        def reply(*args, **kw):
            return CompletedProcess(args, 0, stdout=encode(data).encode())

        monkeypatch.setattr("airm.devices.subprocess.run", reply)
        return devices.probe(plan)["state"]

    assert check(idle) == "idle"
    assert check({"state": "absent", "uuid": "fixture"}) == "absent"
    assert check({**idle, "state": "busy", "compute": {"10": None}}) == "busy"
    for field in idle:
        assert check({k: v for k, v in idle.items() if k != field}) == "probe_error"
    for invalid in (
        {"free_bytes": 2**40},
        {"compute": {"10": 1024}},
        {"compute": None},
        {"minor": True},
        {"free_bytes": 0},
        {"uuid": "other"},
        {"state": "busy"},
    ):
        assert check(idle | invalid) == "probe_error"


@pytest.mark.parametrize("reason", ["input_drift", "low_space", "snapshot_changed"])
def test_input_drift_manual_restore(lab, queue, monkeypatch, reason):
    url, create = queue
    key = lab.pc.post(url, **create(1))["run_ids"][0]
    original = lab.pc.get("/runs/" + key)
    file = (
        lab.path / "P/main.py"
        if reason == "input_drift"
        else (lab.store.root / "snapshots" / original["revision_id"] / "code/main.py")
    )
    old = file.read_bytes()
    launches = []
    monkeypatch.setattr(units, "start", lambda store, r: launches.append(r["run_id"]))
    q = Scheduler(lab.store)
    with monkeypatch.context() as m:
        if reason == "low_space":

            def fail(path):
                raise Problem(503, "low_space")

            m.setattr("airm.scheduler.available", fail)
        else:
            file.write_bytes(old + b"# changed")
        q.tick()
    file.write_bytes(old)
    row = lab.pc.get("/runs/" + key)
    assert row["state"] == "held" and row["reason"] == reason
    if reason != "low_space":
        from airm.common import digest

        assert row["history"][-1]["drift"] == [
            {
                "name": "code/main.py",
                "expected": digest(old),
                "observed": digest(old + b"# changed"),
            }
        ]
    q.tick()
    assert not launches
    lab.pc.post("/runs/" + key + "/reconcile", row["version"])
    q.tick()
    assert launches == [key]


@pytest.mark.parametrize("state", ["failed", "interrupted", "cancelled", "skipped", "succeeded"])
def test_dependency_failure_propagates_only_to_dependents(lab, queue, monkeypatch, state):
    url, create = queue
    body = create(4)
    body["conditions"][1]["depends_on"] = 1
    body["conditions"][2]["depends_on"] = 2
    keys = lab.pc.post(url, **body)["run_ids"]
    with lab.store.tx(True) as db:
        update(db, run_row(db, keys[0]), state, collection="missing")
    launches = []
    monkeypatch.setattr(units, "start", lambda store, r: launches.append(r["run_id"]))
    Scheduler(lab.store).tick()
    assert launches == [keys[-1]]
    assert [lab.pc.get("/runs/" + k)["state"] for k in keys[1:3]] == ["skipped", "skipped"]


def test_cancel_and_explicit_retry(lab, queue):
    url, create = queue
    key = lab.pc.post(url, **create(1))["run_ids"][0]
    lab.pc.post("/runs/" + key + "/cancel")
    r = lab.pc.get("/runs/" + key)
    version = lab.pc.view(r["project_id"])["project"]["version"]
    retry = {"project_version": version, "plan_hash": r["plan_hash"]}
    lab.phone.post("/runs/" + key + "/retry", r["version"], **retry, code=403)
    new = lab.pc.post("/runs/" + key + "/retry", r["version"], **retry)
    assert new["run_ids"][0] != key
    assert lab.pc.get("/runs/" + new["run_ids"][0])["retry_of"] == key


@pytest.mark.parametrize(
    "mode", ["normal", "missing", "wrong", "nan", "empty", "symlink", "other_denominator"]
)
def test_final_metrics_only(lab, queue, mode):
    url, create = queue
    key = lab.pc.post(url, **create(1))["run_ids"][0]
    r = lab.pc.get("/runs/" + key)
    out = lab.path / "out"
    out.mkdir()
    file = out / "metrics.json"
    value = {**r["plan"]["evaluation"], "value": 0}
    if mode == "other_denominator":
        value["denominator"] += 1
    data = encode(
        {"schema": 1, "run_id": key if mode != "wrong" else uid(), "observations": [value]}
    )
    foreign = lab.path / "metrics.json"
    foreign.write_text(data)
    if mode == "symlink":
        file.symlink_to(foreign)
    elif mode != "missing":
        file.write_text(
            ""
            if mode == "empty"
            else data.replace('"value":0', '"value":NaN')
            if mode == "nan"
            else data
        )
    collected = collect(r, out)
    assert collected["collection"] == (
        "valid" if mode == "normal" else "missing" if mode == "missing" else "invalid"
    )
    if mode == "normal":
        assert collected["metrics"]["value"] == 0
        complete = {**r, **collected, "state": "succeeded"}
        measured = {**complete, "metrics": {**value, "source": "measured"}}
        for k, v in (
            ("denominator", 300),
            ("source", "measured"),
            ("interval", "other"),
            ("split", "test"),
            ("unit", "%"),
            ("direction", "higher"),
        ):
            b = {**complete, "metrics": {**value, k: v}}
            assert (
                compare(complete, b)["incompatible"] == [k]
                and compare(complete, b)["delta"] is None
            )
        assert compare(complete, {**complete, "state": "failed"})["reason"] == "partial"
        assert compare(measured, measured)["delta"] == 0


def test_two_id_gpu_permit_rejects_retries_and_replacements(lab):
    from airm.catalog import capture, project
    from airm.common import Problem
    from tests.live_gpu import create_pair

    keys = create_pair(lab, "GPU-" + "a" * 36)
    with lab.store.tx() as db:
        r = run_row(db, keys[0])
        p = project(db, r["project_id"])
    manifest = capture(p["spec"], p["proof"])[1]
    devices.require_gpu_scope(lab.store, r, manifest)
    for extra in ({"run_id": "0" * 32}, {"plan": {**r["plan"], "gpu_uuid": "GPU-" + "b" * 36}}):
        with pytest.raises(Problem, match="gpu_unverified"):
            devices.require_gpu_scope(lab.store, r | extra, manifest)
    with pytest.raises(Problem, match="gpu_unverified"):
        devices.require_gpu_scope(lab.store, r, manifest | {"files": {}})
    (lab.store.root / "secrets/gpu-test").unlink()
    with pytest.raises(Problem, match="gpu_unverified"):
        devices.require_gpu_scope(lab.store, r, manifest)


def test_exit_committed_during_liveness_lookup(lab, queue, monkeypatch):
    from airm import scheduler

    url, create = queue
    key = lab.pc.post(url, **create(1))["run_ids"][0]
    reserved = reserve_one(lab, key)
    with lab.store.tx(True) as db:
        bound = bind(db, key, reserved["token"], props(reserved))
        running = update(db, claim(db, bound), "running", pid=123, started_at=10, started_ns=10)

    def race(store, row):
        with store.tx(True) as db:
            update(db, row, "finalizing", ended_at=11, ended_ns=11, exit_code=0)
        raise Problem(503, "child_unconfirmed")

    monkeypatch.setattr(scheduler, "observe_current", race)
    Scheduler(lab.store).recover(running)
    with lab.store.tx() as db:
        current = run_row(db, key)
        assert current["state"] == "finalizing" and current["exit_code"] == 0
        assert slot(db)["run_id"] == key and not current["blocked_at"]
