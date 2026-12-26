"""An interrupted operation never invents the missing outcome or repeats a creation."""

import socket

import pytest

from airm.common import Problem, now
from airm.remote import deployment
from airm.remote import provision as pc
from airm.remote.config import Trial, configured
from airm.remote.deployment import Journal

from .remote_cloud import TARGET, Services


def yes(plan, inventory, billing_read):
    assert plan.target == TARGET and plan.release == inventory["app"]["release"]
    assert not inventory["rehearsal"]
    return billing_read


@pytest.fixture
def setup(lab, tmp_path, monkeypatch):
    services = Services()
    auth = services.api(monkeypatch)
    monkeypatch.setattr(pc.probe, "static", lambda cfg, bundle: bundle.inventory()["public_bytes"])
    monkeypatch.setattr(pc.probe, "relay", lambda cfg: None)
    with Journal(tmp_path / "operator").lock() as journal:
        yield lab.store, journal, services, auth


def test_rotation_prior_release_and_final_cleanup(setup):
    store, journal, services, auth = setup
    plan = journal.prepare(store, TARGET)
    result = journal.publish(store, auth, plan, yes)
    first = configured(store)
    assert result["release"] == first.app.release == plan.release
    assert services.enabled and plan.phase == "ready"
    old = services.changes
    journal.publish(store, auth, plan, yes)
    assert old == services.changes
    next_plan = journal.prepare(store, TARGET, action="rotate")
    journal.publish(store, auth, next_plan, yes)
    second = configured(store)
    assert first.options.pin == second.options.pin and first.credential != second.credential
    assert first.app.release != second.app.release
    rollback = journal.prepare(store, TARGET, action="rollback")
    journal.publish(store, auth, rollback, yes)
    final = configured(store)
    assert final.app == first.app and final.credential not in (first.credential, second.credential)
    assert len(services.versions) == 2
    assert services.changes.count("POST /v1beta1/" + TARGET.site + "/versions") == 2
    assert sum(c.startswith("PUT ") for c in services.changes) == 3
    assert all(
        k.encode() not in journal.path.read_bytes()
        for k in [
            auth.cloudflare,
            auth.google,
            first.credential,
            final.credential,
            final.options.pin,
        ]
    )
    journal.stop(store, rollback)
    journal.withdraw(store, auth, rollback)
    assert rollback.phase == "retired" and not services.enabled and not services.worker
    assert not (store.root / "secrets" / "remote.json").exists()
    assert all(v["status"] == "DELETED" for v in services.versions.values())
    assert services.release and services.release["type"] == "SITE_DISABLE"
    with pytest.raises(Problem, match="deployment_closed"):
        journal.publish(store, auth, rollback, yes)
    with pytest.raises(Problem, match="deployment_changed"):
        journal.stop(store, plan)


@pytest.mark.parametrize(
    "trigger",
    [
        "POST /v1beta1/" + TARGET.site + "/versions",
        "POST /upload/",
        "PATCH /v1beta1/",
        "POST /v1beta1/" + TARGET.site + "/releases?versionName",
        "PUT /client/",
        "POST /client/",
    ],
)
def test_reopen_interrupted_publication_without_repeating_it(setup, trigger):
    store, journal, services, auth = setup
    services.fail_after = trigger
    plan = journal.prepare(store, TARGET)
    with pytest.raises(Problem, match="provider_unconfirmed"):
        journal.publish(store, auth, plan, yes)
    assert not services.fail_after
    pending = pc.pending(store)
    assert pending and not pc.active(store)
    fresh = Journal(journal.folder)
    original = fresh.read()
    assert original and original == plan
    with pytest.raises(Problem, match="already_configured"):
        fresh.prepare(store, TARGET)
    request_count = len(services.changes)
    with pytest.raises(Problem, match="publication_declined"):
        fresh.publish(store, auth, original, lambda *_: False)
    assert request_count == len(services.changes)
    fresh.publish(store, auth, original, yes)
    assert configured(store).credential == pending.token and services.enabled
    assert len(services.versions) == 1
    for prefix in [
        "POST /v1beta1/" + TARGET.site + "/versions",
        "PATCH ",
        "PUT ",
        "POST /client/",
        "POST /v1beta1/" + TARGET.site + "/releases",
    ]:
        assert (
            sum(
                c == prefix if prefix.endswith("versions") else c.startswith(prefix)
                for c in services.changes
            )
            == 1
        )


def test_ambiguous_creation_never_automatically_repeated(setup):
    store, journal, services, auth = setup
    plan = journal.prepare(store, TARGET)
    services.fail_after = "POST /v1beta1/" + TARGET.site + "/versions"
    with pytest.raises(Problem, match="provider_unconfirmed"):
        journal.publish(store, auth, plan, yes)
    services.versions.clear()
    prior = services.changes
    with pytest.raises(Problem, match="provider_unconfirmed"):
        journal.publish(store, auth, plan, yes)
    assert services.changes == prior
    journal.stop(store, plan)
    journal.withdraw(store, auth, plan)
    assert plan.phase == "retired"


def test_explicit_consent_and_free_status_are_both_required(setup):
    store, journal, services, auth = setup
    plan = journal.prepare(store, TARGET)
    with pytest.raises(Problem, match="publication_declined"):
        journal.publish(store, auth, plan, lambda *_: False)
    services.missing_billing_read = True
    with pytest.raises(Problem, match="publication_declined"):
        journal.publish(store, auth, plan, yes)
    services.missing_billing_read = False

    def changed(*args):
        services.billing["billingEnabled"] = True
        return True

    with pytest.raises(Problem, match="spark_required"):
        journal.publish(store, auth, plan, changed)
    assert not services.changes and not journal.read() and not pc.pending(store)


def test_partial_withdrawal_attempts_other_provider_without_free_gate(setup, lab):
    store, journal, services, auth = setup
    trial = Trial(project_id=lab.project(), start=now(), until=now() + 240_000)
    plan = journal.prepare(store, TARGET, trial=trial)
    journal.publish(store, auth, plan, yes)
    assert configured(store).options.trial == trial
    services.plans.append({"foreign": True})
    services.fail_after = "POST /client/"
    journal.stop(store, plan)
    assert lab.pc.get("/remote/status")["state"] == "disabled"
    with pytest.raises(Problem, match="withdrawal_unconfirmed"):
        journal.withdraw(store, auth, plan)
    assert not pc.active(store) and not pc.pending(store)
    assert not services.enabled and services.worker
    assert services.release and services.release["type"] == "SITE_DISABLE"
    assert plan.phase == "withdraw"
    journal.withdraw(store, auth, plan)
    assert plan.phase == "retired" and not services.worker
    assert not (journal.folder / "secrets" / "publisher.key").exists()


@pytest.mark.parametrize("after", ["ready", "down", "swapped", "quota", "headers", "stop"])
def test_connection_propagation_does_not_publish_again(setup, monkeypatch, after):
    store, journal, services, auth = setup
    plan = journal.prepare(store, TARGET)
    waits = []
    probes = []

    def check(cfg):
        probes.append(cfg.options.credential_hash)
        if after == "quota":
            raise Problem(429, "remote_quota")
        if after == "headers":
            raise Problem(409, "hosting_headers")
        if len(probes) == 1 or after == "down":
            raise socket.gaierror()

    def delay(seconds):
        waits.append(seconds)
        if after == "stop":
            pc.block(store)
        if after == "swapped":
            assert services.worker
            services.worker["tag"] = "b" * 32

    monkeypatch.setattr(pc.probe, "relay", check)
    monkeypatch.setattr(deployment, "sleep", delay)
    if after == "ready":
        journal.publish(store, auth, plan, yes)
        assert waits == [2] and plan.phase == "ready" and len(probes) == 2
    elif after == "down":
        with pytest.raises(socket.gaierror):
            journal.publish(store, auth, plan, yes)
        assert sum(waits) == 60 and len(probes) == 6
    else:
        code = {
            "quota": "remote_quota",
            "headers": "hosting_headers",
            "stop": "installation_cancelled",
            "swapped": "foreign_worker",
        }[after]
        with pytest.raises(Problem, match=code):
            journal.publish(store, auth, plan, yes)
        assert len(probes) == 1
        assert waits == ([] if after in ("quota", "headers") else [2])
    assert len(set(probes)) == 1
    assert sum(c.startswith("PUT ") for c in services.changes) == 1
    assert len(services.versions) == 1
    assert sum("/releases?versionName=" in c for c in services.changes) == 1


@pytest.mark.parametrize("case", ["headers", "stop", "propagate", "change"])
def test_check_hosted_app_before_registering_worker_and_again_at_activation(
    setup, monkeypatch, case
):
    store, journal, services, auth = setup
    plan = journal.prepare(store, TARGET)
    calls = []
    waits = []

    def static(cfg, bundle):
        calls.append(services.worker is not None)
        assert services.release and cfg.app == bundle.app
        if case == "headers":
            raise Problem(409, "hosting_headers")
        if case == "stop":
            pc.block(store)
        if case == "propagate" and len(calls) == 1:
            raise Problem(503, "remote_unavailable")
        if case == "change" and services.worker:
            raise Problem(409, "release_changed")
        return bundle.inventory()["public_bytes"]

    monkeypatch.setattr(pc.probe, "static", static)
    monkeypatch.setattr(deployment, "sleep", waits.append)
    if case == "propagate":
        journal.publish(store, auth, plan, yes)
        assert calls == [False, False, True] and waits == [2] and plan.phase == "ready"
    else:
        code = {
            "headers": "hosting_headers",
            "stop": "installation_cancelled",
            "change": "release_changed",
        }
        with pytest.raises(Problem, match=code[case]):
            journal.publish(store, auth, plan, yes)
        assert not waits and not pc.active(store)
        assert calls == ([False, True] if case == "change" else [False])
    assert sum(c.startswith("PUT ") for c in services.changes) == int(
        case in ("propagate", "change")
    )
    assert sum("/releases?versionName=" in c for c in services.changes) == 1
    journal.stop(store, plan)
    journal.withdraw(store, auth, plan)
    assert plan.phase == "retired" and not services.worker and not pc.pending(store)


@pytest.mark.parametrize("phase", ["upload", "hosted", "worker"])
def test_deadline_during_last_provider_read_prevents_public_change(setup, lab, monkeypatch, phase):
    store, journal, services, auth = setup
    start = now()
    trial = Trial(project_id=lab.project(), start=start, until=start + 240_000)
    plan = journal.prepare(store, TARGET, trial=trial)
    handle = services.handle

    def slow(host, method, path, data, mime):
        reply = handle(host, method, path, data, mime)
        if phase == plan.phase and method == "GET":
            if phase == "worker":
                final = path.endswith("/workers/scripts")
            else:
                final = path.endswith("/releases?pageSize=1") and all(
                    version["status"] == "FINALIZED" for version in services.versions.values()
                )
            if final:
                monkeypatch.setattr("airm.remote.config.now", lambda: trial.until)
        return reply

    monkeypatch.setattr(services, "handle", slow)
    with pytest.raises(Problem, match="trial_expired"):
        journal.publish(store, auth, plan, yes)
    assert plan.phase == phase and not services.enabled and not pc.active(store)
    assert bool(services.release) == (phase != "upload")
    assert bool(services.worker) == (phase == "worker")
    journal.stop(store, plan)
    journal.withdraw(store, auth, plan)
    assert plan.phase == "retired" and not services.worker and not pc.pending(store)


def test_pc_stop_during_upload_cancels_remaining_changes(setup, monkeypatch):
    store, journal, services, auth = setup
    plan = journal.prepare(store, TARGET)
    handle = services.handle

    def interrupt(host, method, path, data, mime):
        result = handle(host, method, path, data, mime)
        if path.startswith("/upload/"):
            pc.block(store)
        return result

    monkeypatch.setattr(services, "handle", interrupt)
    with pytest.raises(Problem, match="installation_cancelled"):
        journal.publish(store, auth, plan, yes)
    assert len(services.objects) == 1 and not services.release and not services.worker
    with pytest.raises(Problem, match="installation_cancelled"):
        journal.publish(store, auth, plan, yes)
    journal.stop(store, plan)
    journal.withdraw(store, auth, plan)
    assert plan.phase == "retired"
