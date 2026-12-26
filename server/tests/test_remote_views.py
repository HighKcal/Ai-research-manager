"""Two projects, one permitted. Shared evidence never expands project grants."""

import pytest

from airm.common import Record, boot_id, encode, now, uid
from airm.db import control, event, one, seq
from tests.remote_support import Phone, batch, experiment
from tests.test_conversations import Demo
from tests.test_evidence import DRAFT, confirm, initial, proof


def read(phone, action, code=200, **body) -> Record:
    result = phone.call(action, body, code)
    return result if code == 200 else {"code": result["code"]}


def test_inbox_and_review_authorize_the_parent_not_the_submitted_id(lab, remote, monkeypatch):
    hidden = lab.project("private")
    demo = Demo(lab)
    try:
        demo.begin()
        raw = demo.waiting()
        phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, hidden)
        inbox = read(phone, "inbox.read")
        assert [p["project_id"] for p in inbox["projects"]] == [hidden] and not inbox["rows"]
        assert demo.p not in encode(inbox)
        for action, body in (
            ("project.snapshot", {"project_id": demo.p}),
            ("task.read", {"project_id": hidden, "task_id": demo.tid}),
            ("review.read", {"project_id": hidden, "request_id": demo.rid}),
            ("review.read", {"project_id": demo.p, "request_id": demo.rid}),
            ("review.read", {"project_id": hidden, "request_id": uid()}),
        ):
            assert read(phone, action, 404, **body) == {"code": "not_found"}
        lab.pc.post(
            "/remote/devices/" + phone.device + "/grants",
            phone.status()["version"],
            projects=phone.grants(demo.p),
        )
        phone.reconnect()
        phone.mock_login(monkeypatch)
        assert read(phone, "inbox.read")["rows"][0]["request_id"] == demo.rid
        task = read(phone, "task.read", project_id=demo.p, task_id=demo.tid)
        assert task["requests"]["rows"][0]["request_id"] == demo.rid
        result = read(phone, "review.read", project_id=demo.p, request_id=demo.rid)
        assert result["target"]["files"] == raw["target"]["files"]
        assert not result["can_accept"] and not result["can_decline"]
        assert (
            not {"session_id", "decision_by", "rpc_key", "response", "callback_hash"}
            & result.keys()
        )
        with lab.store.tx(True) as db:
            db.execute(
                "UPDATE conversations SET account='trial-synthetic' WHERE conversation_id=?",
                (demo.cid,),
            )
        assert not read(phone, "inbox.read")["rows"]
        read(phone, "review.read", 404, project_id=demo.p, request_id=demo.rid)
    finally:
        demo.stop()


def test_citation_code_project_and_archived_views(lab, remote, monkeypatch):
    visible, other = lab.project("public"), lab.project("private")
    rev = lab.pc.revision(visible)
    data = initial(lab, visible)
    key, edition = data["citation_id"], data["edition_id"]
    lab.pc.post("/editions/" + edition + "/verify", **proof(lab))
    confirm(lab, key)
    item = lab.pc.get("/citations/" + key)
    lab.pc.post(
        "/citations/" + key + "/applications",
        item["version"],
        edition_version=2,
        revision_id=rev,
        path="line.txt",
        symbol="main",
    )
    secret = "hidden-project-note"
    hidden = lab.pc.post(
        "/projects/" + other + "/citations",
        1,
        edition_id=edition,
        edition_version=2,
        citation={**DRAFT, "notes": [{"body": secret, "kind": "personal"}]},
    )["citation_id"]
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, visible)
    snapshot = read(phone, "project.snapshot", project_id=visible)
    evidence = read(phone, "citation.read", project_id=visible, citation_id=key)
    code = read(phone, "code.read", project_id=visible, revision_id=rev, path="line.txt")
    assert (
        code["rows"][0]["citation_id"] == key and evidence["code"]["rows"][0]["revision_id"] == rev
    )
    assert len(evidence["notes"]["rows"]) == 2
    for token in (secret, other, hidden, "첫 번역", "one.txt", str(lab.path)):
        assert token not in encode([snapshot, evidence, code])
    read(phone, "citation.read", 404, project_id=visible, citation_id=hidden)
    read(phone, "code.read", 404, project_id=other, revision_id=rev)
    with lab.store.tx() as db:
        after, generation = seq(db), control(db)["generation"]
    lab.pc.post("/citations/" + hidden + "/notes", 1, note={"body": secret, "kind": "personal"})
    feed = read(phone, "changes.read", generation=generation, after=after, limit=1)
    assert feed["next"] > after and feed["changes"] == []
    lab.pc.post(
        "/citations/" + key + "/notes",
        lab.pc.get("/citations/" + key)["version"],
        note={"body": "visible", "kind": "personal"},
    )
    feed = read(phone, "changes.read", generation=generation, after=after)
    assert [r["entity_id"] for r in feed["changes"]] == [key]
    assert read(phone, "changes.read", generation=uid(), after=after)["reset"]
    version = lab.pc.view(visible)["project"]["version"]
    lab.pc.post("/projects/" + visible + "/archive", version)
    assert not read(phone, "inbox.read")["projects"]
    read(phone, "project.snapshot", 404, project_id=visible)
    assert (
        read(phone, "project.snapshot", project_id=visible, history=True)["project"]["state"]
        == "archived"
    )


def test_comparison_logs_and_receipt_boundaries(lab, remote, monkeypatch):
    p, rev = experiment(lab)
    h, h_rev = experiment(lab, "other")
    ids = lab.pc.post("/projects/" + p + "/batches", **batch(lab, p, rev, 1, 2))
    a, b = ids["run_ids"]
    other = lab.pc.post("/projects/" + h + "/batches", **batch(lab, h, h_rev, 1))
    hidden = other["run_ids"][0]
    with lab.store.tx(True) as db:
        for key, value in ((a, 0.4), (b, 0.35)):
            row = one(db, "SELECT plan_json FROM runs WHERE run_id=?", key)
            db.execute(
                "UPDATE runs SET state='succeeded',collection='valid',metrics_json=? WHERE run_id=?",
                (encode({**row["plan"]["evaluation"], "value": value}), key),
            )
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, p)
    compare = {"project_id": p, "baseline_id": a, "target_id": b, "metric": "loss"}
    result = read(phone, "run.compare", **compare)
    assert result["delta"] == -0.05 and result["direction"] == "improved"
    with lab.store.tx(True) as db:
        db.execute(
            "UPDATE runs SET metrics_json=json_set(metrics_json,'$.value',0) WHERE run_id=?", (a,)
        )
    result = read(phone, "run.compare", **compare)
    assert result["base"]["metrics"]["value"] == 0 and result["delta"] == 0.35
    assert result["direction"] == "worse"
    with lab.store.tx(True) as db:
        db.execute("UPDATE runs SET metrics_json=NULL,collection=NULL WHERE run_id=?", (b,))
    result = read(phone, "run.compare", **compare)
    assert result["delta"] is None and result["direction"] is None
    assert result["reason"] == "missing_or_invalid" and result["target"]["metrics"] is None
    listing = read(phone, "project.snapshot", section="runs", project_id=p, limit=1)["runs"]
    assert listing["next"] == 1 and listing["rows"][0]["run_id"] == b
    assert hidden not in encode(listing)
    for field in ("baseline_id", "target_id"):
        read(phone, "run.compare", 404, **{**compare, field: hidden})
    for action in ("run.read", "log.read"):
        read(phone, action, 404, project_id=h, run_id=hidden)
    read(phone, "log.read", 403, project_id=p, run_id=a)
    for key in (ids["op_id"], other["op_id"], uid()):
        assert read(phone, "operation.read", 404, op_id=key) == {"code": "not_recorded"}
    lab.pc.post(
        "/remote/devices/" + phone.device + "/grants",
        phone.status()["version"],
        projects=phone.grants(p, logs=True),
    )
    phone.reconnect()
    phone.mock_login(monkeypatch)
    assert read(phone, "log.read", project_id=p, run_id=a)["missing"]
    folder = lab.store.root / "runs" / a
    folder.mkdir()
    (folder / "stdout").write_text("epoch 2 loss=0.35\nPRIVATE=synthetic\npath /tmp/private\n")
    result = read(phone, "log.read", project_id=p, run_id=a)
    assert result["text"] == "epoch 2 loss=0.35\n[가림]\n[가림]"
    read(phone, "log.read", 404, project_id=p, run_id=hidden)
    assert read(phone, "run.read", project_id=p, run_id=b)["baseline_id"] == a


def test_action_list_scoped_hints_and_session_end(lab, remote, monkeypatch):
    from airm.db import event

    visible, hidden = lab.project("permitted"), lab.project("unrelated")
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, visible)
    for action in (
        "admin.read",
        "backup.run",
        "gpu.read",
        "gpu.delegate",
        "device.register",
        "operation.write",
        "paper.read",
        "path.open",
        "port.connect",
        "queue.resume",
    ):
        assert phone.call(action, code=403)["code"] == "action_denied"
    phone.call("inbox.read", {"role": "admin"}, 422)
    phone.call("project.snapshot", {"project_id": visible, "url": "/api/v1/devices"}, 422)
    phone.call("inbox.read", confirmation="no", code=403)
    request = {"protocol_version": 2, "request_ref": uid(), "action": "session.me", "input": {}}
    assert (
        phone.app.handle(phone.peer, {**request, "protocol_version": 1})["error"]["status"] == 422
    )
    assert phone.app.handle(phone.peer, {**request, "role": "admin"})["error"]["status"] == 422
    assert phone.app.changed(phone.peer) is None
    first = phone.app.handle(phone.peer, request)
    with lab.store.tx(True) as db:
        assert first["generation"] == control(db)["generation"] and first["as_of_seq"] == seq(db)
        event(db, "project", hidden, 2, hidden)
    assert phone.app.changed(phone.peer) is None and phone.peer.cursor == first["as_of_seq"] + 1
    with lab.store.tx(True) as db:
        event(db, "project", visible, 2, visible)
    hint = phone.app.changed(phone.peer)
    assert hint is not None
    assert hint["type"] == "changed" and hint["as_of_seq"] == first["as_of_seq"] + 2
    assert hidden not in encode(hint) and visible not in encode(hint)
    assert phone.app.changed(phone.peer) is None
    assert (
        phone.app.handle(phone.peer, {**request, "action": "inbox.read"})["as_of_seq"]
        == hint["as_of_seq"]
    )
    result = phone.app.handle(phone.peer, {**request, "action": "device.read"})
    assert result["error"]["status"] == 403 and result["as_of_seq"] == hint["as_of_seq"]
    key = uid()
    phone.call("session.logout", {"op_id": key, "version": first["result"]["version"] + 1}, 409)
    assert (
        phone.call("session.logout", {"op_id": key, "version": first["result"]["version"]})["state"]
        == "revoked"
    )
    phone.call("inbox.read", code=401)
    phone.reconnect()
    phone.call("session.me", code=401)
    phone.mock_login(monkeypatch)
    assert phone.call("operation.read", {"op_id": key})["state"] == "revoked"


def test_close_only_after_explicit_missing_on_current_channel(lab, remote, monkeypatch):
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, lab.project("permitted"))
    original = uid()
    close = {"op_id": uid(), "original_op_id": original, "version": 0}
    assert phone.call("operation.close", close, 409)["code"] == "read_original_first"
    assert phone.call("operation.read", {"op_id": original}, 404)["code"] == "not_recorded"
    phone.call("operation.close", {**close, "original_op_id": uid()}, 409)
    phone.reconnect()
    phone.call("operation.close", close, 409)
    phone.call("operation.read", {"op_id": original}, 404)
    phone.call("operation.close", {**close, "version": 1}, 422)
    assert phone.call("operation.close", close)["state"] == "closed"
    assert phone.call("operation.read", {"op_id": original})["operation"] == "closed"
    assert phone.call("operation.close", close)["state"] == "closed"
    phone.call("session.logout", {"op_id": original, "version": 1}, 410)


def test_scope_revocation_after_snapshot_discards_response(lab, remote, monkeypatch):
    from airm.remote.gateway import Relay

    p = lab.project("permitted")
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, p, codex=True, notes=True)
    original = Relay.read

    def shrinking(*args):
        result = original(*args)
        lab.pc.post(
            "/remote/devices/" + phone.device + "/grants",
            phone.status()["version"],
            projects=phone.grants(p, notes=True),
        )
        return result

    monkeypatch.setattr(Relay, "read", shrinking)
    assert phone.call("project.snapshot", {"project_id": p}, 403)["code"] == "installation_required"


@pytest.mark.parametrize("automatic", [False, True])
def test_gpu_choices_and_attempts_are_not_mobile_runs(lab, remote, monkeypatch, automatic):
    # Mirror the two distinct GPU relationships without dispatching the GPU worker.
    p, revision = experiment(lab)
    reference = initial(lab, p)
    citation = reference["citation_id"]
    lab.pc.post("/editions/" + reference["edition_id"] + "/verify", **proof(lab))
    confirm(lab, citation)
    relation = lab.pc.post(
        "/citations/" + citation + "/applications",
        lab.pc.get("/citations/" + citation)["version"],
        edition_version=2,
        revision_id=revision,
        path="line.txt",
        symbol="main",
    )
    group = lab.pc.post("/projects/" + p + "/batches", **batch(lab, p, revision, 1, 2))
    hidden, visible = group["run_ids"]
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, p, experiments=True, logs=True)
    key = uid()
    sha = "a" * 64
    stamp = now()
    pc = lab.pc.auth["device_id"]
    with lab.store.tx(True) as db:
        db.execute(
            "INSERT INTO gpu_profiles(profile_id,project_id,revision_id,scope_hash,profile_hash,spec_json,created_by,created_at)"
            " VALUES (?,?,?,?,?,'{}',?,?)",
            (key, p, revision, sha, sha, pc, stamp),
        )
        if automatic:
            plan = uid()
            db.execute(
                "INSERT INTO gpu_plans(gpu_plan_id,project_id,revision_id,profile_id,created_by,created_at,created_boot,created_mono_ns,"
                "expires_at,state,requested_json,policy_json,grant_json,scope_hash,consent_hash)"
                " VALUES(?,?,?,?,?,?,?,1,?,'draft','{}','{}','{}',?,?)",
                (plan, p, revision, key, pc, stamp, boot_id(), stamp + 50000, sha, sha),
            )
            db.execute(
                "INSERT INTO gpu_attempts(gpu_plan_id,ordinal,project_id,run_id,purpose,candidate_hash,prediction_hash,selection_json,issued_at,issued_mono_ns)"
                " VALUES(?,1,?,?,'probe',?,?,'{}',?,1)",
                (plan, p, hidden, sha, sha, stamp),
            )
        else:
            db.execute(
                "INSERT INTO gpu_choices VALUES (?,?,?,'{}',?,?,'{}',?)",
                (hidden, p, key, sha, sha, stamp),
            )
        db.execute("UPDATE runs SET actual_revision_id=? WHERE run_id=?", (revision, hidden))
        db.execute(
            "INSERT INTO application_runs VALUES(?,?,?,?,?,'GPU_PRIVATE','GPU_PRIVATE',?)",
            (uid(), p, relation["application_id"], revision, hidden, stamp),
        )
        after, generation = seq(db), control(db)["generation"]
        event(db, "run", hidden, 2, p)
        event(db, "batch", group["batch_id"], 2, p)
    item = read(phone, "project.snapshot", project_id=p, section="runs", limit=1)["runs"]
    assert [r["run_id"] for r in item["rows"]] == [visible]
    assert item["next"] is None and item["rows"][0]["baseline_id"] is None
    evidence = read(phone, "citation.read", project_id=p, citation_id=citation)
    assert evidence["code"]["rows"][0]["path"] == "line.txt"
    assert hidden not in encode([evidence, item]) and "GPU_PRIVATE" not in encode(evidence)
    assert not read(phone, "changes.read", generation=generation, after=after)["changes"]
    for name in ("run.read", "log.read"):
        assert read(phone, name, 404, project_id=p, run_id=hidden) == {"code": "not_found"}
    read(
        phone,
        "run.compare",
        404,
        project_id=p,
        baseline_id=hidden,
        target_id=visible,
        metric="loss",
    )
    phone.call("run.cancel", {"project_id": p, "run_id": hidden, "op_id": uid(), "version": 1}, 404)
    retry = {
        "project_id": p,
        "run_id": hidden,
        "version": 1,
        "op_id": uid(),
        "project_version": 1,
        "plan_hash": sha,
    }
    phone.call("confirm.options", {"action": "run.retry", "input": retry}, 404)
    phone.call("gpu.accept", {}, 403)
    with lab.store.tx() as db:
        assert one(db, "SELECT state FROM runs WHERE run_id=?", hidden)["state"] == "queued"


def test_pc_overrides_do_not_return_in_summaries_or_comparisons(lab, remote, monkeypatch):
    from tests.test_research import register, submit

    private = "PC_ONLY_OVERRIDE"
    executable = "/usr/bin/git"
    p = register(lab, desktop_apps=[executable])
    body = submit(lab, p, 2, device="cpu")
    for condition in body["conditions"]:
        condition["parameters"]["model"] = "my net"
    body["conditions"][1]["research"] = {"arguments": ["{depth}", "{model}", "{seed}", private]}
    a, b = lab.pc.post("/projects/" + p + "/batches", **body)["run_ids"]
    phone = Phone(lab, remote, monkeypatch).connect(monkeypatch, p)
    assert read(phone, "run.read", project_id=p, run_id=a)["plan"] is None
    lab.pc.post(
        "/remote/devices/" + phone.device + "/grants",
        phone.status()["version"],
        projects=phone.grants(p, experiments=True),
    )
    phone.reconnect()
    phone.mock_login(monkeypatch)
    fixed = read(phone, "run.read", project_id=p, run_id=a)
    changed = read(phone, "run.read", project_id=p, run_id=b)
    assert fixed["plan"]["cwd"] == "/code" and changed["plan"] is None and not changed["can_retry"]
    equal = read(
        phone,
        "run.compare",
        project_id=p,
        baseline_id=a,
        target_id=b,
        metric=fixed["evaluation"]["metric"],
    )
    assert equal["private_changes"] == ["research.arguments"]
    output = encode([read(phone, "project.snapshot", project_id=p), equal, changed, fixed])
    assert private not in output and executable not in output
