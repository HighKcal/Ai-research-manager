import gzip

import pytest

from airm.common import Problem, now, uid
from airm.remote import targets
from airm.remote.bundle import build, headers
from airm.remote.config import Trial
from airm.remote.hosting import INITIALIZERS, Hosting, serving
from airm.remote.provider import BILLING, HOSTING, ProviderFailure
from airm.remote.targets import one_page, select
from airm.remote.workers import Worker

from .remote_cloud import TARGET, Services


@pytest.fixture(scope="module")
def release():
    return build(TARGET.origin, TARGET.relay, "1" * 32, local=False)


def test_discovery_no_copied_keys_or_names(monkeypatch):
    service = Services()
    auth = service.api(monkeypatch)
    choices = []

    def first(title, items):
        choices.append(items)
        return 0

    assert select(auth, first) == TARGET
    assert choices == [[TARGET.project], [TARGET.account]]
    assert TARGET.free(auth)
    service.missing_billing_read = True
    assert not TARGET.free(auth)
    assert not service.changes
    for reply in ({"result_info": {"total_count": 1}}, {"nextPageToken": "more"}):
        with pytest.raises(Problem, match="operator_listing"):
            one_page(reply, "items")


@pytest.mark.parametrize(
    "override,code",
    [
        ({"billing": {"projectId": TARGET.project}}, "spark_required"),
        (
            {
                "billing": {
                    "projectId": TARGET.project,
                    "billingEnabled": False,
                    "billingAccountName": "linked",
                }
            },
            "spark_required",
        ),
        ({"billing": {"projectId": TARGET.project, "billingEnabled": True}}, "spark_required"),
        ({"plans": [{"current_period_end": 1}]}, "free_required"),
        ({"sites": []}, "dedicated_site_required"),
        ({"zone": "elsewhere"}, "different_service"),
    ],
)
def test_unknown_or_paid_accounts_do_not_change_resources(monkeypatch, override, code):
    service = Services(**override)
    with pytest.raises(Problem, match=code):
        TARGET.free(service.api(monkeypatch))
    assert not service.changes


@pytest.mark.parametrize(
    "case, expected, error",
    [
        ("limit", [30, 60, 90], "remote_quota"),
        ("plan", [30], "spark_required"),
        ("recover", [49], None),
        ("later", [], "remote_quota"),
        ("invalid", [], "remote_quota"),
        ("permission", [], "operator_permission"),
        ("hosting", [], "remote_quota"),
    ],
)
def test_only_recheck_billing_read_with_bounded_delay(monkeypatch, case, expected, error):
    service = Services()
    auth = service.api(monkeypatch)
    handle = service.handle
    waited = []

    def request(host, method, path, data, mime):
        if host == BILLING and case != "hosting":
            assert path == f"/v1/projects/{TARGET.project}/billingInfo" and method == "GET"
            if case == "limit" or not waited:
                hint = {"recover": "49", "later": "240", "invalid": "unknown"}.get(case)
                raise ProviderFailure(host, method, 403 if case == "permission" else 429, hint)
            if case == "plan":
                service.billing["billingEnabled"] = True
        if host == HOSTING and case == "hosting":
            raise ProviderFailure(HOSTING, method, 429)
        return handle(host, method, path, data, mime)

    monkeypatch.setattr(service, "handle", request)
    monkeypatch.setattr(targets, "sleep", waited.append)
    if error:
        with pytest.raises(Problem, match=error):
            TARGET.free(auth)
    else:
        assert TARGET.free(auth)
    assert [int(delay) for delay in waited] == expected
    assert sum(host == BILLING for host, _, _ in service.history) == len(expected) + 1
    assert not service.changes


def test_on_demand_site_is_explicit_and_a_lost_response_is_not_repeated(monkeypatch):
    service = Services(sites=[])
    auth = service.api(monkeypatch)
    with pytest.raises(Problem, match="publication_declined"):
        TARGET.initial(auth, lambda: False)
    with pytest.raises(Problem, match="dedicated_site_required"):
        Hosting(auth, TARGET).withdraw({})
    assert not service.changes
    service.fail_after = "POST /v1beta1/projects/"
    with pytest.raises(Problem, match="provider_unconfirmed"):
        TARGET.initial(auth, lambda: True)
    TARGET.initial(auth, lambda: pytest.fail("already reserved"))
    assert TARGET.free(auth) and not service.release and not service.versions
    assert service.changes == [
        f"POST /v1beta1/projects/{TARGET.number}/sites?siteId={TARGET.project}"
    ]


@pytest.mark.parametrize("change", ["billing", "worker", "sites", "other", "malformed"])
def test_site_reservation_fails_closed_on_target_or_plan_change(monkeypatch, change):
    service = Services(sites=[])
    auth = service.api(monkeypatch)

    def allow():
        if change == "billing":
            service.billing["billingEnabled"] = True
        if change == "worker":
            service.zone = "different"
        if change == "sites":
            service.sites = Services().sites
        return True

    if change == "other":
        service.sites = [{"type": "USER_SITE"}]
    if change == "malformed":
        original = service.handle

        def invalid(host, method, path, data, mime):
            if path.endswith("/sites"):
                return {"unknown": []}
            return original(host, method, path, data, mime)

        monkeypatch.setattr(service, "handle", invalid)
    with pytest.raises(Problem):
        TARGET.initial(auth, allow)
    assert not service.changes


def test_verify_all_public_bytes_and_avoid_wrong_upload(monkeypatch, release):
    service = Services(invalid_upload=True)
    host = Hosting(service.api(monkeypatch), TARGET)
    assert not host.live({}) and not host.inventory({})
    name = host.create(release)
    key = release.app.release
    known = {key: name}
    row = host.inventory(known)[key]
    rule = serving(release)["headers"][0]
    assert rule == {"glob": "**", "headers": headers(release.app)}
    with pytest.raises(Problem, match="hosting_upload"):
        host.populate(release, row, lambda: None)
    assert not service.objects and not service.release
    service.invalid_upload = False
    host.populate(release, row, lambda: None)
    assert len(service.objects) == len(release.public)
    assert {k: gzip.decompress(service.objects[v]) for k, v in service.hashes[name].items()} == {
        "/" + k: v for k, v in release.public.items()
    }
    host.release(name, key)
    assert host.live(host.inventory(known)) == key
    with pytest.raises(Problem, match="foreign_version"):
        host.withdraw({})
    assert service.release and service.release["type"] == "DEPLOY"
    host.withdraw(known)
    assert not host.inventory(known)
    host.withdraw(known)
    assert service.changes.count("POST /v1beta1/" + TARGET.site + "/releases") == 1


@pytest.mark.parametrize("case", ["pair", "one", "other", "changed", "returns", "lost"])
def test_only_strip_stock_sdk_files_from_matching_unpublished_version(monkeypatch, release, case):
    service = Services()
    host = Hosting(service.api(monkeypatch), TARGET)
    name = host.create(release)
    key = release.app.release
    version = host.inventory({key: name})[key]
    files = service.hashes[name] = {}
    for path in ["/__/firebase/init.js"] if case == "one" else INITIALIZERS:
        files[path] = "a" * 64
    if case == "other":
        files["/__/firebase/unknown.js"] = "a" * 64
    service.objects["a" * 64] = b"generated"
    events = []
    handle = service.handle

    def capture(host, method, path, data, mime):
        result = handle(host, method, path, data, mime)
        if method == "POST" and path.endswith(":populateFiles"):
            if "" in data["files"].values():
                assert data["files"] == {"/__/firebase/init.js": "", "/__/firebase/init.json": ""}
                events.append("remove")
                if case == "lost":
                    raise Problem(503, "provider_unconfirmed")
            elif case == "changed":
                files["/sw.js"] = "a" * 64
        if method == "PATCH" and case == "returns":
            files["/__/firebase/init.js"] = "a" * 64
        return result

    monkeypatch.setattr(service, "handle", capture)
    if case == "lost":
        with pytest.raises(Problem, match="provider_unconfirmed"):
            host.populate(release, version, lambda: None)
    if case in ("pair", "lost"):
        host.populate(release, version, lambda: None)
        assert service.versions[name]["status"] == "FINALIZED"
        assert set(files) == {"/" + path for path in release.public}
    else:
        with pytest.raises(Problem, match="hosting_files"):
            host.populate(release, version, lambda: None)
    assert events == (["remove"] if case in ("pair", "lost", "returns") else [])
    assert not service.release


def test_signed_module_and_one_worker_body(monkeypatch, release):
    service = Services()
    worker = Worker(service.api(monkeypatch), TARGET)
    trial = Trial(project_id=uid(), start=now(), until=now() + 60_000)
    verifier = "1" * 64
    worker.upload(release, verifier, trial, None, "")
    assert service.script == release.room and service.metadata
    assert service.metadata["observability"] == {"enabled": False}
    bindings = {item["name"]: item for item in service.metadata["bindings"]}
    assert set(bindings) == {"PC_SHA256", "TRIAL_UNTIL", "ROOM", "APP_ORIGIN", "RELEASE"}
    assert bindings["PC_SHA256"] == {"type": "secret_text", "name": "PC_SHA256", "text": verifier}
    assert bindings["TRIAL_UNTIL"]["text"] == str(trial.until)
    assert trial.project_id not in str(service.metadata)
    worker.switch(True)
    key = release.app.release
    assert worker.current({key}, "") == (key, "d" * 32)
    for allowed, tag in [({key}, "e" * 32), (set(), "")]:
        with pytest.raises(Problem, match="foreign_worker"):
            worker.withdraw(allowed, tag)
        assert service.enabled
    worker.withdraw({key}, "d" * 32)
    worker.withdraw({key}, "d" * 32)
    assert not service.worker and not service.enabled
    assert sum(c.startswith("DELETE") for c in service.changes) == 1


@pytest.mark.parametrize("extra", ["pending", "active", "changed", "missing"])
def test_resuming_checks_both_file_lists_before_rollback(monkeypatch, release, extra):
    service = Services()
    host = Hosting(service.api(monkeypatch), TARGET)
    name = host.create(release)
    key = release.app.release
    row = host.inventory({key: name})[key]
    host.populate(release, row, lambda: None)
    assert service.versions[name]["status"] == "FINALIZED"
    files = service.hashes[name]
    old = next(iter(files.values()))
    if extra == "pending":
        files["/pending"] = "0" * 64
    elif extra == "active":
        files["/extra"] = old
    elif extra == "missing":
        files.popitem()
    else:
        files["/index.html"] = files["/sw.js"]
    writes = service.changes
    with pytest.raises(Problem, match="hosting_files"):
        host.populate(release, host.inventory({key: name})[key], lambda: None)
    assert not service.release and service.changes == writes
