from contextlib import contextmanager

import pytest

from airm import private
from airm.access import Boundary, create_device, login
from airm.common import Problem, digest, now, uid
from airm.db import one
from airm.remote import operator, provision, trial
from airm.remote.config import configured
from airm.remote.deployment import Journal
from airm.remote.provider import Credentials
from airm.remote.service import delivery_policy

from .remote_cloud import TARGET, Services
from .remote_support import Phone
from .test_conversations import Demo
from .test_remote_push import subscription


def test_operator_example_is_local_signed_and_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(operator, "login", lambda *_: pytest.fail("no provider in example"))
    out = tmp_path / "preview"
    files = operator.example(out)
    assert {x.name for x in out.iterdir()} == {"release", "publisher.pub"}
    assert files == operator.verify(out, digest((out / "publisher.pub").read_bytes()))
    assert operator.example(tmp_path / "again") == files
    with pytest.raises(Problem, match="untrusted_release"):
        operator.verify(out, "f" * 64)
    bundle = out / "release"
    assert not list(bundle.rglob("*.key"))
    assert not any("trial" in p.name for p in bundle.iterdir())


@pytest.fixture
def wizard(lab, tmp_path, monkeypatch):
    monkeypatch.setenv("AIRM_HOME", str(lab.store.root))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "settings"))
    cloud = Services()
    cloud.api(monkeypatch)
    auth = Credentials("a" * 32, "b" * 32)
    events = []

    @contextmanager
    def login(_):
        events.append("start")
        try:
            yield auth
        finally:
            events.append("logout")

    monkeypatch.setattr(operator, "login", login)
    monkeypatch.setattr(
        provision.probe, "static", lambda cfg, bundle: bundle.inventory()["public_bytes"]
    )
    monkeypatch.setattr(provision.probe, "relay", lambda cfg: None)
    monkeypatch.setattr(operator, "print", lambda *_a, **_k: None, raising=False)
    monkeypatch.setattr(operator, "choose", lambda *_: 0)
    return cloud, events


@pytest.mark.parametrize("existing", [False, True])
def test_address_reservation_neither_publishes_nor_reuses_other_workers(
    wizard, monkeypatch, existing
):
    cloud, events = wizard
    cloud.sites.clear()
    if existing:
        cloud.worker = {"id": "unrelated"}
    answers = iter([True, True, True, False])
    monkeypatch.setattr(operator, "consent", lambda _: next(answers))
    error = "dedicated_worker_required" if existing else "publication_declined"
    with Journal(operator.journal_path(True)).lock() as journal:
        with pytest.raises(Problem, match=error):
            operator.operate(journal, "trial")
        assert journal.read() is None
    assert events == ["start", "logout"]
    assert len(cloud.changes) == len(cloud.sites) == (0 if existing else 1)
    assert not cloud.versions and not cloud.release and not cloud.enabled


@pytest.mark.parametrize("action", ["trial", "trial-resume"])
def test_trial_rejects_multi_account_login_before_any_change(wizard, monkeypatch, action):
    cloud, events = wizard
    handle = cloud.handle
    monkeypatch.setattr(operator, "consent", lambda _: True)
    monkeypatch.setattr(operator, "choose", lambda *_: pytest.fail("account selection"))

    def multiple(host, method, path, data, mime):
        response = handle(host, method, path, data, mime)
        if path == "/client/v4/accounts?per_page=50":
            response["result"].append({"id": "e" * 32})
        return response

    with Journal(operator.journal_path(True)).lock() as journal:
        if action == "trial-resume":
            store, scope = trial.prepare(journal.folder)
            plan = journal.prepare(store, TARGET, trial=scope)
            journal.publish(store, cloud.api(monkeypatch), plan, lambda *_: True)
            assert cloud.enabled
        prior = journal.read()
        cloud.history.clear()
        monkeypatch.setattr(cloud, "handle", multiple)
        with pytest.raises(Problem, match="trial_account_scope"):
            operator.operate(journal, action)
        assert events == ["start", "logout"] and journal.read() == prior
        assert len(cloud.history) == 1 and not cloud.changes
        if action == "trial":
            assert not (journal.folder.parent / "airm-test-pcs").exists()
        else:
            operator.operate(journal, "trial-withdraw")
            assert not cloud.enabled and not cloud.worker
            assert events == ["start", "logout"] * 2


@pytest.mark.parametrize("approved", [False, True])
def test_trial_approval_distinct_from_login(lab, wizard, approved, monkeypatch):
    own = lab.project("Personal")
    cloud, events = wizard
    output = []
    monkeypatch.setattr(operator, "print", lambda *a, **_k: output.append(" ".join(map(str, a))))
    answers = [True, True, approved]

    def consent(message):
        if len(answers) == 1:
            assert "공개·PC 등록" in message
            assert "시험 종료 시 회수" in message and "상시" not in message
            assert any("패스키 RP " + TARGET.origin in line for line in output)
            assert any(f"https://{TARGET.project}.firebaseapp.com" in line for line in output)
            assert any("패스키는 위의 web.app 주소에서만" in line for line in output)
        return answers.pop(0)

    monkeypatch.setattr(operator, "consent", consent)
    started = []

    def start(store, *, until, port):
        assert port == 0 and store.root != lab.store.root
        assert now() < until <= now() + 45 * 60_000
        info = configured(store)
        assert info.options.trial and info.options.trial.project_id != own
        assert info.options.trial.until == until
        with store.tx() as db:
            assert one(db, "SELECT count(*) n FROM projects")["n"] == 1
            assert one(db, "SELECT name FROM projects")["name"] == "AIRM 연결 시험"
        started.append(store)

    monkeypatch.setattr(operator.desktop, "start", start)
    with Journal(operator.journal_path(True)).lock() as journal:
        if approved:
            operator.operate(journal, "trial")
            plan = journal.read()
            assert plan and plan.phase == "retired" and plan.trial
            assert len(started) == 1 and trial.existing(journal.folder, plan.trial) == started[0]
            assert not list((started[0].root / "secrets").glob("remote*"))
            assert cloud.release and cloud.release["type"] == "SITE_DISABLE" and not cloud.worker
        else:
            with pytest.raises(Problem, match="publication_declined"):
                operator.operate(journal, "trial")
            assert not cloud.changes and not started and journal.read() is None
        assert not (journal.folder / "secrets" / "publisher.key").exists()
        pcs = list((journal.folder.parent / "airm-test-pcs").glob("*/pc"))
        assert len(pcs) == 1
        with operator.Store(pcs[0]).tx() as db:
            assert not db.execute(
                "SELECT 1 FROM devices WHERE revoked_at IS NULL OR secret_hash IS NOT NULL"
            ).fetchone()
    assert events == ["start", "logout"] and not answers
    assert lab.pc.get("/me")["role"] == "admin" and lab.pc.view(own)
    assert not provision.active(lab.store)


@pytest.mark.parametrize("interrupt", [False, True])
def test_synthetic_check_keeps_login_in_memory_and_withdraws(lab, wizard, monkeypatch, interrupt):
    cloud, events = wizard
    output = []
    issued = []
    answers = iter([True, True, True])
    monkeypatch.setattr(operator, "consent", lambda _: next(answers))
    monkeypatch.setattr(operator, "print", lambda *a, **k: output.extend(map(str, a)))
    monkeypatch.setattr(operator.desktop, "start", lambda *_a, **_k: pytest.fail("manual console"))

    def exercise(store, scope, password):
        events.append("verify")
        assert configured(store).options.trial == scope and store.root != lab.store.root
        with store.tx() as db:
            admin = one(db, "SELECT secret_hash FROM devices WHERE role='admin'")
            assert admin["secret_hash"] == digest(password.encode())
        issued.append(password)
        assert all(password not in msg for msg in output)
        if interrupt:
            raise TimeoutError("test connection interrupted")

    with Journal(operator.journal_path(True)).lock() as journal:
        for action in ("install", "resume", "trial-resume", "withdraw"):
            with pytest.raises(Problem, match="trial_only"):
                operator.operate(journal, action, trial_check=exercise)
        assert not events
        if interrupt:
            with pytest.raises(TimeoutError):
                operator.operate(journal, "trial", trial_check=exercise)
        else:
            operator.operate(journal, "trial", trial_check=exercise)
        plan = journal.read()
        assert plan and plan.phase == "retired" and plan.trial
        store = trial.existing(journal.folder, plan.trial)
        with store.tx() as db:
            assert not db.execute(
                "SELECT 1 FROM devices WHERE revoked_at IS NULL OR secret_hash IS NOT NULL"
            ).fetchone()
        assert not list((store.root / "secrets").glob("remote*"))
        assert not (journal.folder / "secrets" / "publisher.key").exists()
    assert cloud.release and cloud.release["type"] == "SITE_DISABLE" and not cloud.worker
    assert events == ["start", "verify", "logout"]
    assert len(issued) == 1 and issued[0] not in " ".join(output)
    assert not any("시험 PC 로그인 비밀 (이번 한 번만 표시)" in msg for msg in output)


def test_attended_check_cannot_renew_time_change_target_or_repeat_registration(wizard, monkeypatch):
    cloud, events = wizard
    monkeypatch.setattr(operator, "consent", lambda _: True)
    observed = []

    def exercise(_store, scope, _password):
        observed.append(scope)

    with Journal(operator.journal_path(True)).lock() as journal:
        cloud.fail_after = ":populateFiles"
        with pytest.raises(Problem, match="provider_unconfirmed"):
            operator.operate(journal, "trial", trial_check=exercise)
        prior = journal.read()
        assert prior and prior.trial and prior.phase == "retired" and not prior.tag
        assert not cloud.worker and not cloud.release and not observed
        with monkeypatch.context() as changed:
            other = TARGET.model_copy(update={"account": "e" * 32})
            changed.setattr(operator, "select", lambda *_, **__: other)
            with pytest.raises(Problem, match="different_service"):
                operator.operate(journal, "trial", trial_check=exercise)
        with monkeypatch.context() as elapsed:
            cutoff = prior.trial.until
            elapsed.setattr(trial, "now", lambda: cutoff)
            with pytest.raises(Problem, match="trial_expired"):
                operator.operate(journal, "trial", trial_check=exercise)
            assert not trial.folder(journal.folder, cutoff).exists()
            elapsed.setattr("airm.remote.config.now", lambda: cutoff)
            with pytest.raises(Problem, match="trial_expired"):
                operator.operate(journal, "trial", trial_check=exercise)
        assert journal.read() == prior and events == ["start", "logout"] * 3
        operator.operate(journal, "trial", trial_check=exercise)
        completed = journal.read()
        assert completed and completed.phase == "retired" and completed.tag
        assert completed.trial and observed == [completed.trial]
        assert (
            prior.trial.start < completed.trial.start < prior.trial.until == completed.trial.until
        )
        assert prior.database != completed.database and prior.signer != completed.signer
        with pytest.raises(Problem, match="trial_closed"):
            operator.operate(journal, "trial", trial_check=exercise)
        assert events == ["start", "logout"] * 4
        assert not cloud.worker and cloud.release and cloud.release["type"] == "SITE_DISABLE"


def test_real_service_flow_never_changes_unrelated_user_settings(wizard, lab, monkeypatch):
    cloud, events = wizard
    records = []

    def consent(msg):
        records.append(msg)
        return True

    monkeypatch.setattr(operator, "consent", consent)
    monkeypatch.setattr(operator.desktop, "start", lambda *_a, **_k: pytest.fail("no browser"))
    with Journal(operator.journal_path(False)).lock() as journal:
        operator.operate(journal, "install")
        initial = configured(lab.store)
        assert initial.options.trial is None and not initial.options.allow_apple_push
        assert len(records) == 3 and cloud.enabled
        assert "상시 공개" in records[-1] and "시험" not in records[-1]
        operator.operate(journal, "rotate")
        assert not initial.current()
        operator.operate(journal, "rollback")
        assert configured(lab.store).app == initial.app and not initial.current()
        operator.operate(journal, "withdraw")
        latest = journal.read()
        assert latest and latest.phase == "retired" and not cloud.worker and not cloud.enabled
    assert events == ["start", "logout"] * 4
    assert lab.pc.get("/me")["role"] == "admin" and not provision.active(lab.store)


def test_declining_persistent_publication_after_login_leaves_pc_unlinked(wizard, lab, monkeypatch):
    cloud, events = wizard
    questions = []

    def consent(message):
        questions.append(message)
        return len(questions) < 3

    monkeypatch.setattr(operator, "consent", consent)
    with Journal(operator.journal_path(False)).lock() as journal:
        with pytest.raises(Problem, match="publication_declined"):
            operator.operate(journal, "install")
        assert journal.read() is None
    assert len(questions) == 3 and "결제 미연결" in questions[1]
    assert "회수할 때까지" in questions[-1] and "상시 공개" in questions[-1]
    assert events == ["start", "logout"] and not cloud.changes
    assert not provision.active(lab.store) and not provision.pending(lab.store)


def test_no_provider_without_specific_consent(wizard, monkeypatch):
    cloud, events = wizard
    monkeypatch.setattr(operator, "consent", lambda _: False)
    with Journal(operator.journal_path(False)).lock() as journal:
        with pytest.raises(Problem, match="publication_declined"):
            operator.operate(journal, "install")
        assert not events and not cloud.history and not journal.read()


@pytest.mark.parametrize("issued", [False, True])
def test_interrupted_trial_resumes_the_same_pc_with_one_console_login(
    lab, wizard, monkeypatch, issued
):
    cloud, events = wizard
    auth = cloud.api(monkeypatch)
    monkeypatch.setattr(operator, "consent", lambda _: True)
    with Journal(operator.journal_path(True)).lock() as journal:
        store, scope = trial.prepare(journal.folder)
        plan = journal.prepare(store, TARGET, trial=scope)
        with store.tx() as db:
            assert not db.execute("SELECT 1 FROM devices").fetchone()
        journal.publish(store, auth, plan, lambda *_: True)
        boundary = Boundary(store, "http://127.0.0.1:18741")
        previous = None
        device = None
        if issued:
            previous = trial.console(journal.folder, scope)
            assert login(boundary, previous, "").status_code == 201
            with store.tx() as db:
                device = one(db, "SELECT device_id FROM devices")["device_id"]
        printed = []

        def notice(*args, **kwargs):
            if args and str(args[0]).startswith("시험 PC 로그인 비밀"):
                printed.append(args[1])

        def start(pc, *, until, port):
            assert port == 0 and pc == store and until == scope.until
            assert len(printed) == 1 and configured(store).options.trial == scope
            assert printed[0].encode() not in journal.path.read_bytes()
            with pc.tx() as db:
                assert one(db, "SELECT count(*) n FROM devices")["n"] == 1
                assert not db.execute(
                    "SELECT 1 FROM sessions WHERE revoked_at IS NULL OR token_hash IS NOT NULL"
                ).fetchone()
                if device:
                    assert one(db, "SELECT device_id FROM devices")["device_id"] == device
            if previous:
                with pytest.raises(Problem, match="invalid_login"):
                    login(boundary, previous, "")
            assert login(boundary, printed[0], "").status_code == 201

        monkeypatch.setattr(operator, "print", notice)
        monkeypatch.setattr(operator.desktop, "start", start)
        operator.operate(journal, "trial-resume")
        assert len(printed) == 1
        with pytest.raises(Problem, match="invalid_login"):
            login(boundary, printed[0], "")
        saved = journal.read()
        assert saved and saved.phase == "retired" and saved.trial == scope
        assert len(cloud.versions) == 1 and not cloud.worker
        assert sum(c.startswith("PUT ") for c in cloud.changes) == 1
    assert events == ["start", "logout"]
    assert lab.pc.get("/me")["role"] == "admin" and not provision.active(lab.store)


def test_trial_withdrawal_cannot_reopen_a_console(wizard, monkeypatch):
    cloud, events = wizard
    monkeypatch.setattr(operator, "consent", lambda _: True)
    with Journal(operator.journal_path(True)).lock() as journal:
        store, scope = trial.prepare(journal.folder)
        plan = journal.prepare(store, TARGET, trial=scope)
        journal.publish(store, cloud.api(monkeypatch), plan, lambda *_: True)
        journal.stop(store, plan)
        with pytest.raises(Problem, match="remote_disabled"):
            trial.console(journal.folder, scope)
        with pytest.raises(Problem, match="deployment_closed"):
            operator.operate(journal, "trial-resume")
        assert not events
        operator.operate(journal, "trial-withdraw")
        with store.tx() as db:
            assert not db.execute("SELECT 1 FROM devices").fetchone()
        assert events == ["start", "logout"] and not cloud.worker


@pytest.fixture
def study(lab):
    task = Demo(lab)
    try:
        yield task
    finally:
        task.stop()


def test_separate_apple_decision_retracts_only_remote_subscriptions(
    lab, wizard, monkeypatch, study
):
    cloud, events = wizard
    project = study.p
    contact = "mailto:example@example.invalid"
    monkeypatch.setattr(operator, "consent", lambda _: True)
    monkeypatch.setattr(operator.getpass, "getpass", lambda _: contact)
    with Journal(operator.journal_path(False)).lock() as journal:
        operator.operate(journal, "install")
        initial = configured(lab.store)
        with pytest.raises(Problem, match="push_keys_invalid"):
            operator.operate(journal, "push-allow")
        private.generate_keys(lab.store)
        calls = cloud.changes
        monkeypatch.setattr(operator, "consent", lambda _: False)
        with pytest.raises(Problem, match="push_declined"):
            operator.operate(journal, "push-allow")
        assert initial.current() and not initial.options.allow_apple_push
        monkeypatch.setattr(operator, "consent", lambda _: True)
        with lab.store.lock("private"), pytest.raises(Problem, match="already_running"):
            operator.operate(journal, "push-allow")
        operator.operate(journal, "push-allow")
        enabled = configured(lab.store)
        assert enabled.options.allow_apple_push and enabled.options.vapid_contact == contact
        assert enabled.credential == initial.credential and enabled.secret == initial.secret
        assert delivery_policy(enabled, False)[1] is None
        assert contact.encode() not in journal.path.read_bytes()
        phone = Phone(lab, enabled, monkeypatch, send_push=True).connect(monkeypatch, project)
        info = phone.call("session.me")
        assert not info["subscription"]
        phone.call("push.subscribe", subscription(info["push_key"]))
        with lab.store.tx(True) as db:
            other, _ = create_device(db, "mobile", "VPN")
            db.execute(
                "INSERT INTO subscriptions(subscription_id,device_id,origin,key_hash,endpoint_hash,secret,created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (uid(), other, private.TEST_ORIGIN, uid(), uid(), b"test", now()),
            )
        with pytest.raises(Problem, match="push_revoke_first"):
            operator.operate(journal, "push-allow")
        study.begin()
        study.waiting()

        def reservations():
            with lab.store.tx() as db:
                return {
                    r["device_id"]: r["state"]
                    for r in db.execute(
                        "SELECT device_id,state FROM notices WHERE request_id=?", (study.rid,)
                    )
                }

        assert reservations() == {other: "reserved", phone.device: "reserved"}
        operator.operate(journal, "push-revoke")
        assert reservations() == {other: "reserved", phone.device: "discarded"}
        assert study.req()["state"] == "pending"
        assert initial.current() and not enabled.current()
        with pytest.raises(Problem, match="push_disabled"):
            delivery_policy(configured(lab.store), True)
        with lab.store.tx() as db:
            revoked = one(db, "SELECT * FROM subscriptions WHERE device_id=?", phone.device)
            assert (
                revoked["state"] == "revoked"
                and not revoked["secret"]
                and not revoked["endpoint_hash"]
            )
            assert (
                one(db, "SELECT * FROM subscriptions WHERE device_id=?", other)["state"] == "active"
            )
        assert events == ["start", "logout"] and calls == cloud.changes


def test_apple_opt_in_cannot_follow_emergency_stop_or_reuse_a_trial(lab, wizard, monkeypatch):
    cloud, events = wizard
    monkeypatch.setattr(operator, "consent", lambda _: True)
    with Journal(operator.journal_path(True)).lock() as journal:
        store, scope = trial.prepare(journal.folder)
        plan = journal.prepare(store, TARGET, trial=scope)
        journal.publish(store, cloud.api(monkeypatch), plan, lambda *_: True)
        with pytest.raises(Problem, match="not_installed"):
            operator.push_policy(journal, plan, allow=True)
        assert not configured(store).options.allow_apple_push
        journal.stop(store, plan)
        journal.withdraw(store, cloud.api(monkeypatch), plan)
    assert not events
    with Journal(operator.journal_path(False)).lock() as journal:
        operator.operate(journal, "install")
        private.generate_keys(lab.store)

        def interrupt(_):
            provision.block(lab.store)
            return "mailto:user@example.invalid"

        monkeypatch.setattr(operator.getpass, "getpass", interrupt)
        with pytest.raises(Problem, match="remote_disabled"):
            operator.operate(journal, "push-allow")
        assert not configured(lab.store).options.allow_apple_push
        assert lab.pc.get("/remote/status")["state"] == "disabled"
        assert events == ["start", "logout"]
