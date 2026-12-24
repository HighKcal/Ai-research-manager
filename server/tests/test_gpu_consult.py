"""T19. The advisory conversation has neither a worktree nor a route to the live actor."""

import pytest

from airm import gpu_advice, jobs
from airm.common import encode, fingerprint, uid
from tests.test_gpu_advice import PRIVATE, SOURCE
from tests.test_gpu_planner import POLICY, preview, project_case, register_profile

POL = POLICY | {"advice": "agent"}
MODE = "gpu_simulation"
LIMITS = {
    "account": "simulation",
    "model": "airm-gpu-mock-v1",
    "max_tasks": 1,
    "max_requests": 1,
    "valid_for_s": 300,
}


def setup(lab, patch, *, enabled=True):
    p, c = project_case(lab, patch, source=SOURCE, simulation=enabled)
    profile = register_profile(lab, p, c)["profile_id"]
    c["parameters"]["tag"] = PRIVATE
    return p, c, profile


def opener(p, c, profile, view, policy=POL):
    return {
        "scope_hash": p["scope_hash"],
        "condition": c,
        "profile_id": profile,
        "policy": policy,
        "preview_hash": view["preview_hash"],
        "mode": MODE,
        "input_hash": view["advisory"]["input_hash"],
        "limits": LIMITS,
        "source_run_id": view["advisory"].get("source_run_id"),
    }


def send(client, p, data, **kw):
    return client.post(f"/projects/{p['project_id']}/conversations", p["version"], **data, **kw)


def task(c):
    return {
        "project_id": c["project_id"],
        "mode": MODE,
        "input_hash": c["input_hash"],
        "epoch": c["epoch"],
        "consent_hash": c["consent_hash"],
    }


def start(client, c, code=202, **kw):
    return client.post(
        "/conversations/" + c["conversation_id"] + "/tasks",
        c["version"],
        code=code,
        **(task(c) | kw),
    )


def read(client, c, code=200):
    return client.get(
        "/conversations/"
        + c["conversation_id"]
        + "?mode="
        + MODE
        + "&project_id="
        + c["project_id"],
        code,
    )


def opened(lab, patch):
    p, c, profile = setup(lab, patch)
    view = preview(lab, p, c, profile, POL)
    conversation = send(lab.phone, p, opener(p, c, profile, view), code=201)
    return p, c, profile, conversation


def unchanged(lab):
    assert (lab.path / "model/train.py").read_text() == SOURCE
    with lab.store.tx() as db:
        for tbl in (
            "conversations",
            "tasks",
            "requests",
            "intents",
            "account_checks",
            "model_requests",
            "gpu_plans",
            "batches",
            "runs",
        ):
            assert not db.execute(f"SELECT 1 FROM {tbl}").fetchone()
        assert not jobs.slot(db)["run_id"]


def test_t19_explicit_mock_only_after_preview_and_separate_task(lab, monkeypatch):
    p, c, profile = setup(lab, monkeypatch)
    calls = []
    simulate = gpu_advice.simulate

    def answer(raw):
        calls.append(raw)
        assert PRIVATE.encode() not in raw
        with lab.store.tx(True) as db:
            assert db.execute("SELECT state FROM gpu_advice").fetchone()["state"] == "requested"
        return simulate(raw)

    monkeypatch.setattr(gpu_advice, "simulate", answer)
    normal = preview(lab, p, c, profile)
    assert "advisory" not in normal
    view = preview(lab, p, c, profile, POL)
    assert (
        view["recommended_id"] == normal["recommended_id"]
        and view["candidates"] == normal["candidates"]
    )
    advice = view["advisory"]
    assert advice["state"] == "available" and advice["limits"] == LIMITS
    assert PRIVATE not in encode(advice)
    assert advice["input_hash"] == fingerprint(advice["summary"])
    assert 0 < advice["bytes"] == len(encode(advice["summary"]).encode()) <= 16384
    assert not calls
    data = opener(p, c, profile, view)
    conv = send(lab.phone, p, data, code=201)
    assert conv["state"] == "ready" and conv["kind"] == "gpu_advice" and not calls
    assert conv["expires_at"] - conv["created_at"] == 300000
    assert conv["input_hash"] == advice["input_hash"]
    unchanged(lab)
    assert conv["epoch"] and conv["thread_id"]
    start(lab.pc, conv, 404)
    receipt = start(lab.phone, conv)
    assert receipt["state"] == "requested" and receipt["requests_left"] == 0
    assert calls == [encode(advice["summary"]).encode()]
    latest = read(lab.pc, conv)
    assert latest["state"] == "verified" and latest["task_id"] == receipt["task_id"]
    assert latest["turn_id"] and latest["item_id"] and latest["epoch"] == conv["epoch"]
    assert latest["result"]["input_hash"] == conv["input_hash"]
    assert latest["result"]["candidate_ids"] == [normal["recommended_id"]]
    assert PRIVATE not in encode(latest)
    assert lab.pc.view(p["project_id"])["project"]["version"] == p["version"]
    for key in (conv["op_id"], receipt["op_id"]):
        lab.pc.get("/operations/" + key, 404)
        current = lab.phone.get("/operations/" + key)
        assert current["state"] == "verified" and current["task_id"] == latest["task_id"]
        assert PRIVATE not in encode(current)
    assert send(lab.phone, p, data, op_id=conv["op_id"], code=200)["state"] == "verified"
    assert start(lab.phone, conv, 200, op_id=receipt["op_id"])["state"] == "verified"
    start(lab.phone, conv, 409, op_id=receipt["op_id"], input_hash="0" * 64)
    assert preview(lab, p, c, profile, POL)["advisory"]["state"] == "verified"
    assert send(lab.pc, p, data, code=201)["state"] == "verified"
    assert len(calls) == 1
    unchanged(lab)
    with lab.store.tx() as db:
        assert PRIVATE not in encode(db.execute("SELECT * FROM gpu_advice").fetchall())
        assert PRIVATE not in encode(
            db.execute(
                "SELECT * FROM operations WHERE json_extract(result_json,'$.kind')='gpu_advice'"
            ).fetchall()
        )


def test_t19_disabled_profile_keeps_local_deterministic_view(lab, monkeypatch):
    p, c, profile = setup(lab, monkeypatch, enabled=False)
    regular = preview(lab, p, c, profile)
    optional = preview(lab, p, c, profile, POL)
    assert optional["advisory"] == {"state": "disabled"}
    assert regular["recommended_id"] == optional["recommended_id"]
    send(
        lab.phone,
        p,
        opener(p, c, profile, optional | {"advisory": {"input_hash": "0" * 64}}),
        code=403,
    )
    unchanged(lab)


@pytest.mark.parametrize(
    "case",
    [
        "offline",
        "delayed",
        "limit",
        "injection",
        "different",
        "size",
        "malformed",
        "unexpected",
        "other_error",
        "disconnect",
        "no_response",
    ],
)
def test_t19_unavailable_never_retries_and_never_prevents_local_choice(
    lab, monkeypatch, case, caplog
):
    from airm.common import Problem, decode

    p, c, profile, conv = opened(lab, monkeypatch)
    calls = []
    simulate = gpu_advice.simulate

    def broken(raw):
        calls.append(raw)
        match case:
            case "offline":
                raise ConnectionRefusedError(PRIVATE)
            case "delayed":
                raise TimeoutError(PRIVATE)
            case "limit":
                raise Problem(429, "mock_limit")
            case "injection":
                return encode(decode(simulate(raw)) | {"shell": PRIVATE}).encode()
            case "different":
                return encode(decode(simulate(raw)) | {"revision_id": uid()}).encode()
            case "size":
                return b" " * 16385
            case "malformed":
                return PRIVATE.encode()
            case "other_error":
                raise AttributeError(PRIVATE)
            case "unexpected":
                raise RuntimeError(PRIVATE)
            case "disconnect":
                raise ConnectionResetError(PRIVATE)
            case "no_response":
                return None

    monkeypatch.setattr(gpu_advice, "simulate", broken)
    receipt = start(lab.phone, conv)
    state = (
        "invalid"
        if case in {"injection", "different", "size", "malformed"}
        else "limited"
        if case == "limit"
        else "unknown"
    )
    result = read(lab.phone, conv)
    assert result["state"] == state and "result" not in result
    assert result["requests_left"] == 0
    assert PRIVATE not in encode(result) and PRIVATE not in caplog.text
    with lab.store.tx() as db:
        assert PRIVATE not in encode(db.execute("SELECT * FROM gpu_advice").fetchone())
    assert lab.phone.get("/operations/" + receipt["op_id"])["state"] == state
    assert start(lab.phone, conv, 200, op_id=receipt["op_id"])["state"] == state
    start(lab.phone, conv, 409)
    view = preview(lab, p, c, profile, POL)
    assert view["advisory"]["state"] == state
    assert send(lab.pc, p, opener(p, c, profile, view), code=201)["state"] == state
    assert len(calls) == 1
    unchanged(lab)
    picked = next(x for x in view["candidates"] if x["candidate_id"] == view["recommended_id"])
    b = lab.pc.post(
        f"/projects/{p['project_id']}/batches",
        p["version"],
        scope_hash=p["scope_hash"],
        title="manual",
        conditions=[picked["condition"]],
        gpu_choices=[
            {
                "position": 1,
                "profile_id": profile,
                "original_condition": c,
                "preview_hash": view["preview_hash"],
                "selected_candidate_id": picked["candidate_id"],
                "policy": POL,
            }
        ],
        code=201,
    )
    assert len(b["run_ids"]) == 1 and len(calls) == 1


@pytest.mark.parametrize(
    "key",
    [
        "account",
        "model",
        "max_tasks",
        "max_requests",
        "valid_for_s",
        "file",
        "shell",
        "permission",
        "source_files",
        "code",
        "text",
        "automatic",
        "device_id",
        "permit",
        "preview_hash",
        "input_hash",
        "scope_hash",
        "off",
    ],
)
def test_t19_instructions_and_excess_permissions_rejected(lab, monkeypatch, key):
    p, c, profile = setup(lab, monkeypatch)
    view = preview(lab, p, c, profile, POL)
    data = opener(p, c, profile, view)
    if key in LIMITS:
        data["limits"] = LIMITS | {key: PRIVATE if key in ("account", "model") else 500}
    elif key == "off":
        data["policy"] = POLICY
    else:
        data[key] = "0" * 64 if key.endswith("_hash") else PRIVATE
    code = 409 if key.endswith("_hash") else 403 if key == "off" else 422
    from tests.support import API

    reply = lab.phone.client.post(
        API + f"/projects/{p['project_id']}/conversations",
        json=data | {"version": p["version"], "op_id": uid()},
    )
    assert reply.status_code == code and PRIVATE not in reply.text
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_advice").fetchone()
    unchanged(lab)


@pytest.mark.parametrize(
    "issue",
    [
        "credential",
        "shell",
        "instructions",
        "file",
        "agent",
        "record",
        "project",
        "epoch",
        "hash",
        "scope",
        "other",
        "revoked",
        "reboot",
        "expired",
        "backwards",
        "version",
        "source",
        "profile",
        "disagree",
    ],
)
def test_t19_no_dispatch_outside_explicit_scope(lab, monkeypatch, issue):
    from airm import gpu_consult

    p, _, profile, conv = opened(lab, monkeypatch)
    monkeypatch.setattr(gpu_advice, "simulate", lambda raw: pytest.fail("unexpected delivery"))
    key = conv["conversation_id"]
    path = "/conversations/" + key + "/tasks"
    response = 409
    changes = {}
    match issue:
        case "credential" | "shell" | "instructions" | "file" | "agent" | "record":
            changes[issue] = PRIVATE
            response = 422
        case "project":
            changes["project_id"] = uid()
            response = 404
        case "epoch":
            changes["epoch"] = uid()
        case "hash":
            changes["input_hash"] = "0" * 64
        case "scope":
            changes["consent_hash"] = "0" * 64
        case "other":
            lab.pc.post(path, conv["version"], code=404, **task(conv))
            assert read(lab.pc, conv)["requests_left"] == 0
            lab.pc.post(path, conv["version"], project_id=p["project_id"], text=PRIVATE, code=404)
            read(lab.pc, conv | {"project_id": uid()}, 404)
            unchanged(lab)
            return
        case "revoked":
            lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
            response = 401
        case "reboot":
            monkeypatch.setattr(gpu_consult, "boot_id", lambda: "other")
        case "expired":
            monkeypatch.setattr(gpu_consult, "now", lambda: conv["expires_at"])
        case "backwards":
            monkeypatch.setattr(gpu_consult, "now", lambda: conv["created_at"] - 1)
        case "version":
            conv["version"] += 1
        case "source":
            (lab.path / "model/train.py").write_text(SOURCE + "# next")
        case "profile":
            lab.pc.post("/gpu-profiles/" + profile + "/retire")
        case "disagree":
            with lab.store.tx(True) as db:
                db.execute(
                    "UPDATE gpu_advice SET summary_json=json_set(summary_json,'$.level','L2')"
                )
    assert PRIVATE not in encode(start(lab.phone, conv, response, **changes))
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_advice WHERE task_id IS NOT NULL").fetchone()
        assert not db.execute("SELECT 1 FROM intents").fetchone()


@pytest.mark.parametrize("with_text", [False, True])
def test_t19_source_file_selection_cannot_cross_into_advice(lab, monkeypatch, with_text):
    from airm.common import digest

    _, _, _, conv = opened(lab, monkeypatch)
    monkeypatch.setattr(gpu_advice, "simulate", lambda _: pytest.fail("unexpected delivery"))
    # Even a valid selection for an ordinary task must not reach either actor
    # through the GPU route, including when all ordinary task fields are present.
    selection = {"train.py": digest(SOURCE.encode())}
    operation = uid()
    reply = start(
        lab.phone,
        conv,
        422,
        op_id=operation,
        source_files=selection,
        **({"text": PRIVATE} if with_text else {}),
    )
    assert PRIVATE not in encode(reply) and selection["train.py"] not in encode(reply)
    current = read(lab.phone, conv)
    assert current["state"] == "ready" and current["requests_left"] == 1
    assert current["consent_hash"] == conv["consent_hash"]
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM operations WHERE op_id=?", (operation,)).fetchone()
        assert not db.execute("SELECT 1 FROM gpu_advice WHERE task_id IS NOT NULL").fetchone()
    unchanged(lab)


def test_t19_competing_devices_and_duplicate_delivery(lab, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from airm import gpu_consult
    from tests.support import API

    p, c, profile, conv = opened(lab, monkeypatch)
    pc = send(lab.pc, p, opener(p, c, profile, preview(lab, p, c, profile, POL)), code=201)
    assert pc["conversation_id"] != conv["conversation_id"]
    calls = []
    simulate = gpu_advice.simulate

    def answer(raw):
        calls.append(raw)
        return simulate(raw)

    monkeypatch.setattr(gpu_advice, "simulate", answer)

    def submit(args):
        client, info = args
        return client.client.post(
            API + "/conversations/" + info["conversation_id"] + "/tasks",
            json=task(info) | {"version": 1, "op_id": uid()},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(submit, [(lab.pc, pc), (lab.phone, conv)]))
    assert sorted(r.status_code for r in replies) == [202, 409]
    winner, other = (pc, conv) if replies[0].is_success else (conv, pc)
    latest = read(lab.pc, winner)
    assert latest["state"] == "verified" and read(lab.pc, other)["state"] == "expired"
    ticket = gpu_consult.bound(latest)
    gpu_consult.deliver(lab.store, ticket)
    gpu_consult.settle(lab.store, ticket, b"{}")
    assert len(calls) == 1
    assert latest["result"] == read(lab.phone, winner)["result"]
    unchanged(lab)


@pytest.mark.parametrize(
    "change",
    [
        "revision",
        "source",
        "registered",
        "revoke",
        "retire",
        "boot",
        "delay",
        "normal",
        "wrong_ids",
    ],
)
def test_t19_slow_reply_never_blocks_local_work(lab, monkeypatch, change):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from airm import gpu_consult

    p, c, profile, conv = opened(lab, monkeypatch)
    started, send_back = Event(), Event()
    simulate = gpu_advice.simulate
    calls = []

    def slow(raw):
        calls.append(raw)
        started.set()
        assert send_back.wait(15)
        return simulate(raw)

    monkeypatch.setattr(gpu_advice, "simulate", slow)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(start, lab.phone, conv)
        try:
            assert started.wait(10)
            live = read(lab.pc, conv)
            assert live["state"] == "requested" and live["requests_left"] == 0
            with lab.store.tx(True) as db:
                assert not jobs.slot(db)["run_id"]
            view = preview(lab, p, c, profile, POL)
            assert view["recommended_id"] and view["advisory"]["state"] == "requested"
            start(lab.phone, conv, 409)
            match change:
                case "revision" | "source":
                    (lab.path / "model/train.py").write_text(SOURCE + "# replace")
                    if change == "revision":
                        assert lab.pc.revision(p["project_id"]) != c["revision_id"]
                case "registered":
                    lab.pc.post(
                        f"/projects/{p['project_id']}/batches",
                        p["version"],
                        title="free",
                        scope_hash=p["scope_hash"],
                        conditions=[c],
                        code=201,
                    )
                case "revoke":
                    lab.pc.post("/devices/" + lab.phone.auth["device_id"] + "/revoke")
                case "retire":
                    lab.pc.post("/gpu-profiles/" + profile + "/retire")
                case "boot":
                    monkeypatch.setattr(gpu_consult, "boot_id", lambda: "other")
                case "delay":
                    monkeypatch.setattr(gpu_consult, "now", lambda: conv["expires_at"])
                case "wrong_ids":
                    token = gpu_consult.bound(live)
                    for key in (
                        "thread_id",
                        "turn_id",
                        "item_id",
                        "epoch",
                        "task_id",
                        "input_hash",
                    ):
                        gpu_consult.settle(lab.store, token | {key: uid()}, simulate(calls[0]))
                    assert read(lab.pc, conv)["state"] == "requested"
        finally:
            send_back.set()
        future.result(timeout=10)
    latest = read(lab.pc, conv)
    assert len(calls) == 1
    if change in ("normal", "wrong_ids"):
        assert latest["state"] == "verified"
    else:
        assert latest["state"] in ("stale", "unknown") and "result" not in latest
        with lab.store.tx() as db:
            assert not db.execute(
                "SELECT 1 FROM gpu_advice WHERE result_json IS NOT NULL"
            ).fetchone()


@pytest.mark.parametrize("state", ["ready", "requested", "verified", "unknown", "invalid"])
def test_t19_t21_offline_has_no_transfer_permit(lab, monkeypatch, state):
    from airm import archive, gpu_consult

    _, _, _, conv = opened(lab, monkeypatch)
    if state == "requested":
        monkeypatch.setattr(gpu_consult, "deliver", lambda *a: None)
    if state in ("unknown", "invalid"):
        monkeypatch.setattr(
            gpu_advice, "simulate", lambda raw: None if state == "unknown" else b"{}"
        )
    if state != "ready":
        start(lab.phone, conv)
    assert read(lab.pc, conv)["state"] == state
    dest = lab.path / "archive"
    assert archive.offline(lab.store, dest)["read_only"]
    with archive.readonly(dest) as db:
        copy = gpu_consult.get(db, conv["conversation_id"])
        assert copy["state"] == {"ready": "expired", "requested": "unknown"}.get(state, state)
        assert bool(copy["result"]) == (state == "verified")
        assert not db.execute(
            "SELECT 1 FROM gpu_advice WHERE state IN ('ready','requested')"
        ).fetchone()
    assert read(lab.pc, conv)["state"] == state


@pytest.mark.parametrize(
    "damage",
    [
        "result",
        "summary",
        "input",
        "open_op",
        "requests_left",
        "extra",
        "orphan",
        "task_op",
        "epoch",
        "turn",
        "project_version",
        "task_id",
        "time",
        "owner",
    ],
)
def test_t19_t21_archive_checks_reply_references(lab, monkeypatch, damage):
    from airm import archive
    from airm.common import Problem

    p, c, profile, conv = opened(lab, monkeypatch)
    data = opener(p, c, profile, preview(lab, p, c, profile, POL))
    request = start(lab.phone, conv)
    with lab.store.tx(True) as db:
        match damage:
            case "result" | "summary":
                db.execute(
                    f"UPDATE gpu_advice SET {damage}_json=json_set({damage}_json,'$.shell',?)",
                    (PRIVATE,),
                )
            case "input":
                db.execute("UPDATE gpu_advice SET input_hash=?", ("a" * 64,))
            case "orphan":
                db.execute("DELETE FROM gpu_advice")
            case "requests_left" | "extra":
                db.execute(
                    "UPDATE operations SET result_json=json_set(result_json,?,?) WHERE op_id=?",
                    ("$." + damage, 1 if damage == "requests_left" else PRIVATE, request["op_id"]),
                )
            case "open_op" | "task_op":
                op = conv["op_id"] if damage == "open_op" else request["op_id"]
                db.execute(
                    "UPDATE operations SET result_json=json_set(result_json,'$.consent_hash','changed') WHERE op_id=?",
                    (op,),
                )
            case "epoch":
                db.execute("UPDATE gpu_advice SET epoch=?", (uid(),))
            case "turn":
                db.execute("UPDATE gpu_advice SET turn_id=?", (uid(),))
            case "project_version":
                db.execute("UPDATE gpu_advice SET project_version=project_version+1")
            case "task_id":
                db.execute("UPDATE gpu_advice SET task_id=?", (uid(),))
            case "time":
                db.execute("UPDATE gpu_advice SET attempted_at=created_at-1")
            case "owner":
                db.execute("UPDATE gpu_advice SET device_id=?", (lab.pc.auth["device_id"],))
    with pytest.raises(Problem, match="gpu_advice_integrity"):
        archive.offline(lab.store, lab.path / "altered")
    op = lab.phone.get("/operations/" + request["op_id"])
    assert op["state"] != "verified" and PRIVATE not in encode(op)
    if damage == "orphan":
        assert preview(lab, p, c, profile, POL)["advisory"]["state"] == "unavailable"
        send(lab.pc, p, data, code=409)


def test_t19_before_background_start_lost_response_spends_request(lab, monkeypatch):
    from airm import gpu_consult

    p, c, profile, conv = opened(lab, monkeypatch)
    with monkeypatch.context() as no_delivery:
        no_delivery.setattr(gpu_consult, "deliver", lambda *a: None)
        op = start(lab.phone, conv)
    monkeypatch.setattr(gpu_advice, "simulate", lambda raw: pytest.fail("no re-delivery"))
    assert start(lab.phone, conv, 200, op_id=op["op_id"])["state"] == "requested"
    assert read(lab.pc, conv)["requests_left"] == 0
    monkeypatch.setattr(gpu_consult, "now", lambda: conv["expires_at"])
    assert lab.phone.get("/operations/" + op["op_id"])["state"] == "unknown"
    assert (
        send(lab.pc, p, opener(p, c, profile, preview(lab, p, c, profile, POL)), code=201)["state"]
        == "unknown"
    )
    start(lab.phone, conv, 409)
    unchanged(lab)


def test_t19_same_device_other_active_session_has_no_ready_permit(lab, monkeypatch):
    from tests.support import Client

    _, _, _, conv = opened(lab, monkeypatch)
    second = Client(lab.app, lab.mobile_secret)
    op = second.get("/operations/" + conv["op_id"])
    info = read(second, conv)
    assert op["requests_left"] == info["requests_left"] == 0
    assert "consent_hash" not in op and "consent_hash" not in info
    start(second, conv, 404)
    assert read(lab.phone, conv)["requests_left"] == 1
    assert start(lab.phone, conv)["state"] == "requested"


@pytest.mark.parametrize(
    "phase", ["submit", "event", "provision", "settle", "backwards", "source", "archive"]
)
def test_t19_t21_deadline_at_mutation_does_not_corrupt_receipts(lab, monkeypatch, phase):
    from airm import archive
    from airm import gpu_consult as consult

    _, _, _, conv = opened(lab, monkeypatch)
    calls = []
    simulate = gpu_advice.simulate

    def answer(raw):
        calls.append(raw)
        return simulate(raw)

    monkeypatch.setattr(gpu_advice, "simulate", answer)

    def shift():
        monkeypatch.setattr(
            consult,
            "now",
            lambda: conv["created_at"] - 1 if phase == "backwards" else conv["expires_at"],
        )

    if phase == "submit":
        initial = consult.check_record
        checks = 0

        def slow(db, r):
            nonlocal checks
            out = initial(db, r)
            checks += 1
            if checks == 2:  # After preparation, inside the write transaction.
                shift()
            return out

        with monkeypatch.context() as submit:
            submit.setattr(consult, "check_record", slow)
            start(lab.phone, conv, 409)
        assert read(lab.phone, conv)["state"] == "expired"
        assert not calls
    else:
        if phase == "event":
            event = consult.event

            def late(*a):
                result = event(*a)
                shift()
                return result

            monkeypatch.setattr(consult, "event", late)
        with monkeypatch.context() as no_delivery:
            no_delivery.setattr(consult, "deliver", lambda *a: None)
            op = start(lab.phone, conv)
        assert op["state"] == "requested"
        ticket = consult.bound(op)
        if phase == "source":
            (lab.path / "model/train.py").write_text(SOURCE + "# changed")
        if phase == "provision":
            original = consult.provision

            def delay(*args):
                out = original(*args)
                shift()
                return out

            monkeypatch.setattr(consult, "provision", delay)
        if phase in ("settle", "backwards"):
            validate = gpu_advice.validate

            def late_check(data, raw):
                out = validate(data, raw)
                shift()
                return out

            monkeypatch.setattr(gpu_advice, "validate", late_check)
        if phase == "archive":
            monkeypatch.setattr(archive, "now", lambda: conv["created_at"] - 1)
        else:
            consult.deliver(lab.store, ticket)
            assert len(calls) == int(phase in ("settle", "backwards"))
            expected = "stale" if phase == "source" else "unknown"
            assert read(lab.phone, conv)["state"] == expected
            assert lab.phone.get("/operations/" + op["op_id"])["state"] == expected
            with lab.store.tx() as db:
                r = consult.get(db, conv["conversation_id"])
                assert not r["result"] and r["state"] == expected
                assert bool(r["attempted_at"]) == bool(calls)
    assert archive.offline(lab.store, lab.path / "copy")["read_only"]


@pytest.mark.parametrize(
    "damage",
    [
        "rollback",
        "rollback_different_session",
        "reuse_extra",
        "reuse_left",
        "reuse_task",
        "reuse_time",
        "reuse_input",
        "reuse_id",
        "none",
    ],
)
def test_t19_t21_all_receipts_preserve_the_single_spend(lab, monkeypatch, damage):
    from airm import archive
    from airm.common import Problem

    p, c, profile, conv = opened(lab, monkeypatch)
    data = opener(p, c, profile, preview(lab, p, c, profile, POL))
    other = send(lab.pc, p, data)
    again = send(lab.phone, p, data)
    assert again["conversation_id"] == conv["conversation_id"]
    calls = []
    simulate = gpu_advice.simulate

    def count(raw):
        calls.append(raw)
        return simulate(raw)

    monkeypatch.setattr(gpu_advice, "simulate", count)
    task_receipt = start(lab.phone, conv)
    if damage.startswith("rollback"):
        with lab.store.tx(True) as db:
            db.execute(
                "UPDATE gpu_advice SET state='ready',version=1,task_op=NULL,task_id=NULL,turn_id=NULL,"
                "item_id=NULL,requested_at=NULL,attempted_at=NULL,ended_at=NULL,result_json=NULL,result_hash=NULL"
            )
        if damage == "rollback":
            start(lab.phone, conv, 409)
        else:
            start(lab.pc, other, 409)
        assert len(calls) == 1
        assert lab.phone.get("/operations/" + task_receipt["op_id"])["state"] == "invalid"
        assert preview(lab, p, c, profile, POL)["advisory"]["state"] == "unavailable"
    else:
        reuse = send(lab.pc, p, data)
        assert reuse["task_id"] == task_receipt["task_id"]
        if damage == "none":
            assert archive.offline(lab.store, lab.path / "intact")["read_only"]
            return
        key, value = {
            "reuse_left": ("requests_left", 1),
            "reuse_extra": ("shell", PRIVATE),
            "reuse_task": ("task_id", uid()),
            "reuse_time": ("created_at", 0),
            "reuse_input": ("input_hash", "0" * 64),
            "reuse_id": ("conversation_id", PRIVATE),
        }[damage]
        with lab.store.tx(True) as db:
            db.execute(
                "UPDATE operations SET result_json=json_set(result_json,?,?) WHERE op_id=?",
                ("$." + key, value, reuse["op_id"]),
            )
        info = lab.pc.get("/operations/" + reuse["op_id"])
        assert info["state"] == "invalid" and PRIVATE not in encode(info)
    with pytest.raises(Problem, match="gpu_advice_integrity"):
        archive.offline(lab.store, lab.path / "broken")


@pytest.mark.parametrize("complete", [False, True])
def test_t19_t21_reverted_attempt_does_not_deliver_twice(lab, monkeypatch, complete):
    from airm import archive, gpu_consult
    from airm.common import Problem

    _, _, _, conv = opened(lab, monkeypatch)
    simulate = gpu_advice.simulate
    calls = []

    def send_once(wire):
        calls.append(wire)
        return simulate(wire)

    monkeypatch.setattr(gpu_advice, "simulate", send_once)
    with monkeypatch.context() as patch:
        if not complete:
            patch.setattr(gpu_consult, "settle", lambda *a: None)
        request = start(lab.phone, conv)
    assert read(lab.pc, conv)["state"] == ("verified" if complete else "requested")
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE gpu_advice SET state='requested',version=2,attempted_at=NULL,ended_at=NULL,"
            "result_json=NULL,result_hash=NULL"
        )
    gpu_consult.deliver(lab.store, gpu_consult.bound(request))
    assert len(calls) == 1
    assert lab.phone.get("/operations/" + request["op_id"])["state"] == "invalid"
    with pytest.raises(Problem, match="gpu_advice_integrity"):
        archive.offline(lab.store, lab.path / "broken")
