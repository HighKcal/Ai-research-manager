"""T19. Only an explicit choice attaches verified evidence. Selection stays local."""

from functools import partial

import pytest

from airm import archive, gpu_advice, gpu_consult, jobs
from airm.common import Problem, decode, encode, fingerprint
from tests import test_gpu_queue as queue
from tests.test_gpu_consult import POL, opener, read, send, setup, start
from tests.test_gpu_planner import MIB, preview
from tests.test_gpu_plans import AUTO, draft, enable, example

GUIDED = AUTO | {"advice": "agent"}


def analyze(lab, p, c, profile, policy):
    view = preview(lab, p, c, profile, policy)
    conv = send(lab.phone, p, opener(p, c, profile, view, policy))
    start(lab.phone, conv)
    return read(lab.pc, conv)


def ref(result):
    return {
        "conversation_id": result["conversation_id"],
        "task_id": result["task_id"],
        "input_hash": result["input_hash"],
        "result_hash": result["result_hash"],
        "source_run_id": result["source_run_id"],
        "candidate_ids": result["result"]["candidate_ids"],
        "evidence_ids": [f["evidence_id"] for f in result["result"]["findings"]],
    }


@pytest.mark.parametrize(
    "case", ["disabled", "skipped", "pending", "unknown", "limited", "invalid", "ignore", "include"]
)
def test_t19_local_dispatch_is_independent_of_mock_advice(lab, monkeypatch, case):
    calls = []
    reference = {}
    simulate = gpu_advice.simulate

    def response(wire):
        calls.append(wire)
        if case == "unknown":
            raise TimeoutError
        if case == "limited":
            raise Problem(429, "limited")
        if case == "invalid":
            return b'{"action":"start"}'
        summary = decode(wire)
        first = next(c["candidate_id"] for c in summary["candidates"] if c["pair"] == [1, 16])
        return encode(decode(simulate(wire)) | {"candidate_ids": [first]}).encode()

    def local(lab, p, c, profile, policy):
        view = preview(lab, p, c, profile, policy)
        assert view["draft_blocked"] is None
        assert view["advisory"]["state"] == ("disabled" if case == "disabled" else "available")
        if case not in ("disabled", "skipped"):
            result = analyze(lab, p, c, profile, policy)
            expected = {"ignore": "verified", "include": "verified", "pending": "requested"}.get(
                case, case
            )
            assert result["state"] == expected
            if case == "include":
                reference.update(ref(result))
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()
            assert not db.execute("SELECT 1 FROM runs").fetchone()
            assert not jobs.slot(db)["run_id"]
        extras = {"advice_hash": reference["result_hash"]} if reference else {}
        d = draft(lab, p, c, profile, policy, **extras)
        assert d["state"] == "draft" and not d["issued"]
        assert d["grant"].get("advice") == (reference or None)
        assert d["max_starts"] == 4 and d["pairs"] == GUIDED["pairs"]
        return d

    monkeypatch.setattr(gpu_advice, "simulate", response)
    if case == "pending":
        monkeypatch.setattr(gpu_consult, "deliver", lambda *a: None)
    monkeypatch.setattr(queue, "example", partial(example, simulation=case != "disabled"))
    monkeypatch.setattr(queue, "draft", local)
    rig = queue.Rig(lab, monkeypatch, GUIDED)
    assert not rig.starts
    plan = rig.run()
    assert plan["state"] == "completed"
    assert plan["history"][0]["detail"].get("advice") == (reference or None)
    assert [a["selection"]["pair"] for a in plan["attempts"]] == [[1, 16], [2, 8], [4, 4], [4, 4]]
    assert len(calls) == int(case not in ("disabled", "skipped", "pending"))
    assert len(rig.starts) == 4 and plan["remaining"] == 0
    if reference:
        assert reference["candidate_ids"] == [
            next(c["candidate_id"] for c in plan["grant"]["candidates"] if c["pair"] == [1, 16])
        ]
        p = lab.pc.view(rig.p["project_id"])["project"]
        fresh = preview(lab, p, rig.row, rig.profile, GUIDED)["advisory"]
        assert fresh["state"] == "available" and fresh["source_run_id"] == rig.starts[-1]
        data = fresh["summary"]
        assert all(
            key not in encode(data) for key in [*rig.starts, "seed", p["project_id"], "adapter.py"]
        )
        obs = data["observation"]
        assert (
            obs["source"] == "simulated"
            and obs["quality"] == "complete"
            and obs["peak_b"] == 2048 * MIB
        )
        assert obs["missing"] == 0 and obs["gap_ns"] is not None
        assert fresh["input_hash"] != reference["input_hash"]
        assert archive.offline(lab.store, lab.path / "copy")["read_only"]
        with lab.store.tx(True) as db:
            db.execute("UPDATE gpu_plan_history SET detail_json='{}' WHERE version=1")
        with pytest.raises(Problem):
            archive.offline(lab.store, lab.path / "broken")


@pytest.mark.parametrize("damage", ["candidates", "add", "delete", "extra", "receipt", "run_ids"])
def test_t19_verified_choice_requires_an_explicit_current_reference(lab, monkeypatch, damage):
    p, c, profile = setup(lab, monkeypatch)
    answer = analyze(lab, p, c, profile, POL)
    view = preview(lab, p, c, profile, POL)
    choice = next(
        x
        for x in view["candidates"]
        if x["eligible"] and x["candidate_id"] not in answer["result"]["candidate_ids"]
    )
    row = {
        "position": 1,
        "profile_id": profile,
        "original_condition": c,
        "preview_hash": view["preview_hash"],
        "selected_candidate_id": choice["candidate_id"],
        "policy": POL,
    }

    def submit(item, code):
        return lab.pc.post(
            f"/projects/{p['project_id']}/batches",
            p["version"],
            code=code,
            title="manual",
            scope_hash=p["scope_hash"],
            conditions=[choice["condition"]],
            gpu_choices=[item],
        )

    assert "advice_hash" not in jobs.Choice.model_validate(row).model_dump()
    submit(row | {"advice_hash": "f" * 64}, 409)
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM runs").fetchone()
    response = submit(row if damage == "add" else row | {"advice_hash": answer["result_hash"]}, 201)
    run = response["run_ids"][0]
    replay = lab.pc.get("/operations/" + response["op_id"])
    if damage == "add":
        assert "gpu_advice" not in replay and "gpu_advice" not in response
    else:
        assert replay["gpu_advice"] == response["gpu_advice"] == {run: answer["result_hash"]}
    detail = lab.pc.get("/runs/" + run)["gpu_choice"]["basis"]
    if damage == "add":
        assert "advice" not in detail
    else:
        assert detail["advice"] == ref(answer)
    assert detail["selected"]["condition"] == choice["condition"]
    assert archive.offline(lab.store, lab.path / "copy")["read_only"]
    with lab.store.tx(True) as db:
        rec = db.execute(
            "SELECT plan_json,basis_json FROM gpu_choices JOIN runs USING(run_id)"
        ).fetchone()
        original = rec["basis"]
        original.pop("evidence_hash")
        match damage:
            case "add":
                original["advice"] = ref(answer)
                original["advice_op_id"] = response["op_id"]
            case "delete":
                original.pop("advice")
                original.pop("advice_op_id")
            case "extra":
                original["advice"]["shell"] = "NEVER_PUBLIC"
            case "candidates":
                original["advice"]["candidate_ids"] = []
            case "run_ids":
                db.execute(
                    "UPDATE operations SET result_json=json_set(result_json,'$.run_ids',json('[]')) WHERE op_id=?",
                    (response["op_id"],),
                )
            case "receipt":
                db.execute(
                    "UPDATE operations SET result_json=json_remove(result_json,'$.gpu_advice') WHERE op_id=?",
                    (response["op_id"],),
                )
        original["evidence_hash"] = fingerprint([run, rec["plan"], original])
        db.execute("UPDATE gpu_choices SET basis_json=?", (encode(original),))
    shown = lab.pc.get("/runs/" + run)["gpu_choice"]["basis"]
    assert "NEVER_PUBLIC" not in encode(shown) and "advice" not in shown
    assert "gpu_advice" not in lab.pc.get("/operations/" + response["op_id"])
    with pytest.raises(Problem):
        archive.offline(lab.store, lab.path / "altered")


@pytest.mark.parametrize(
    "issue", ["unknown", "input", "off", "tamper", "condition", "policy", "prior"]
)
def test_t19_advice_must_match_the_exact_sealed_proposal(lab, monkeypatch, issue):
    p, c, profile = example(lab, monkeypatch, simulation=True)
    enable(lab)
    result = analyze(lab, p, c, profile, GUIDED)
    signature = result["result_hash"]
    policy = GUIDED
    match issue:
        case "unknown":
            signature = "f" * 64
        case "input":
            signature = result["input_hash"]
        case "off":
            policy = AUTO
        case "condition":
            c["seed"] = "777"
        case "policy":
            policy = GUIDED | {"headroom_mib": 1024}
        case "prior":
            lab.pc.post(
                f"/projects/{p['project_id']}/batches",
                p["version"],
                scope_hash=p["scope_hash"],
                title="other",
                conditions=[c],
            )
            p = lab.pc.view(p["project_id"])["project"]
        case "tamper":
            with lab.store.tx(True) as db:
                db.execute(
                    "UPDATE gpu_advice SET result_json=json_set(result_json,'$.shell','run')"
                )
    draft(lab, p, c, profile, policy, code=409, advice_hash=signature)
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM gpu_plans").fetchone()
    assert draft(lab, p, c, profile, policy)["state"] == "draft"


@pytest.mark.parametrize("issue", ["missing", "after_exit", "partial", "oom", "probe"])
def test_t19_derive_advice_from_train_observations_only(lab, monkeypatch, issue):
    from tests.test_gpu_failures import failed

    monkeypatch.setattr(queue, "example", partial(example, simulation=True))
    rig = queue.Rig(lab, monkeypatch)

    def damage(row, out, end, samples):
        if row["plan"]["gpu"]["purpose"] == "probe":
            if issue == "probe":
                failed(out, end)
            return
        if issue == "oom":
            failed(out, end)
        elif issue == "partial":
            samples[2]["gpu"]["run_vram_bytes"] = {}
        elif issue in ("missing", "after_exit"):
            # The rig normally stops at sample five. Only the first case
            # deliberately keeps all six missing readings in the run window.
            if issue == "missing":
                end["ended_ns"] = samples[-1]["mono_ns"]
            for s in samples:
                s["gpu"]["run_vram_bytes"] = {}

    rig.damage = damage
    plan = rig.run()
    assert plan["attempts"][-1]["purpose"] == ("probe" if issue == "probe" else "train")
    p = lab.pc.view(rig.p["project_id"])["project"]
    a = analyze(lab, p, rig.row, rig.profile, GUIDED)
    assert a["state"] == "verified"
    prior = a["summary"]["observation"]
    if issue == "probe":
        assert prior is None and a["source_run_id"] is None
    else:
        assert a["source_run_id"] == rig.starts[-1]
        risks = a["result"]["risks"]
        if issue == "oom":
            assert prior["failure"] == "cuda_oom_confirmed"
            assert "memory_pressure" in risks
        elif issue == "after_exit":
            assert "missing_samples" in risks and prior["missing"] == 5 and prior["peak_b"] is None
        else:
            assert "missing_samples" in risks and prior["missing"] == (
                1 if issue == "partial" else 6
            )
            assert prior["peak_b"] == (None if issue == "missing" else 2048 * MIB)
        assert archive.offline(lab.store, lab.path / "copy")["read_only"]


def test_t19_changed_result_before_accept_is_not_revived(lab, monkeypatch):
    from tests.test_gpu_plans import decision

    p, c, profile = example(lab, monkeypatch, simulation=True)
    enable(lab)
    key = analyze(lab, p, c, profile, GUIDED)["result_hash"]
    d = draft(lab, p, c, profile, GUIDED, advice_hash=key)
    with lab.store.tx(True) as db:
        db.execute("UPDATE gpu_advice SET result_hash=?", ("e" * 64,))
    decision(lab.pc, d, code=409)
    assert not lab.pc.get("/gpu-plans/" + d["gpu_plan_id"])["issued"]
    local = draft(lab, p, c, profile, GUIDED)
    assert "advice" not in local["grant"] and local["state"] == "draft"
    decision(lab.pc, local, code=202)


@pytest.mark.parametrize("phase", ["before", "ready", "delivery", "reuse"])
def test_t19_two_equal_summaries_keep_the_exact_approved_run(lab, monkeypatch, phase):
    from airm.common import uid

    p, c, profile = example(lab, monkeypatch, simulation=True)
    enable(lab)
    batch = lab.pc.post(
        f"/projects/{p['project_id']}/batches",
        p["version"],
        title="no telemetry",
        scope_hash=p["scope_hash"],
        conditions=[c, c | {"name": "other"}],
    )
    p = lab.pc.view(p["project_id"])["project"]

    def interrupted(i):
        with lab.store.tx(True) as db:
            db.execute(
                "UPDATE runs SET token=?,consumed_at=1,started_at=2,actual_revision_id=revision_id,"
                "state='interrupted',released_at=? WHERE run_id=?",
                (uid(), 3 + i, batch["run_ids"][i]),
            )

    interrupted(0)
    view = preview(lab, p, c, profile, GUIDED)
    assert view["advisory"]["source_run_id"] == batch["run_ids"][0]
    if phase == "before":
        interrupted(1)
        send(lab.phone, p, opener(p, c, profile, view, GUIDED), code=409)
        return
    if phase in ("ready", "delivery"):

        def nothing(raw):
            pytest.fail("source changed before dispatch")

        monkeypatch.setattr(gpu_advice, "simulate", nothing)
        conv = send(lab.phone, p, opener(p, c, profile, view, GUIDED))
        if phase == "ready":
            interrupted(1)
            start(lab.phone, conv, 409)
            assert read(lab.phone, conv)["state"] == "expired"
            assert (
                preview(lab, p, c, profile, GUIDED)["advisory"]["source_run_id"]
                == batch["run_ids"][1]
            )
        else:
            with monkeypatch.context() as patch:
                patch.setattr(gpu_consult, "deliver", lambda *a: None)
                task = start(lab.phone, conv)
            interrupted(1)
            gpu_consult.deliver(lab.store, gpu_consult.bound(task))
            assert read(lab.phone, conv)["state"] == "stale"
        return
    approved = analyze(lab, p, c, profile, GUIDED)
    interrupted(1)
    later = preview(lab, p, c, profile, GUIDED)["advisory"]
    assert later["state"] == "verified" and later["conversation_id"] == approved["conversation_id"]
    assert later["source_run_id"] == batch["run_ids"][0]
    assert all(k not in encode(later["summary"]) for k in batch["run_ids"])
    d = draft(lab, p, c, profile, GUIDED, advice_hash=later["result_hash"])
    assert d["grant"]["advice"]["source_run_id"] == batch["run_ids"][0]


@pytest.mark.parametrize("damage", ["history", "grant"])
def test_t19_integrity_failure_is_not_a_public_suggestion(lab, monkeypatch, damage):
    from tests.test_gpu_plans import decision

    p, c, profile = example(lab, monkeypatch, simulation=True)
    enable(lab)
    key = analyze(lab, p, c, profile, GUIDED)["result_hash"]
    d = draft(lab, p, c, profile, GUIDED, advice_hash=key)
    with lab.store.tx(True) as db:
        if damage == "grant":
            db.execute(
                "UPDATE gpu_plans SET grant_json=json_set(grant_json,'$.advice.shell','NEVER_PUBLIC')"
            )
        else:
            db.execute(
                "UPDATE gpu_plan_history SET detail_json=json_set(detail_json,'$.advice.shell','NEVER_PUBLIC')"
            )
    for response in [
        lab.pc.get("/gpu-plans/" + d["gpu_plan_id"]),
        lab.pc.get(f"/projects/{p['project_id']}/gpu-plans"),
        lab.phone.get("/operations/" + d["op_id"]),
    ]:
        assert "NEVER_PUBLIC" not in encode(response)
    decision(lab.pc, d, code=409)
