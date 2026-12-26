"""In-memory copies of the API contracts. Exposes no listeners or account configuration."""

from copy import deepcopy
from dataclasses import dataclass, field

from airm.common import Problem, Record, decode, digest
from airm.remote.provider import BILLING, CLOUDFLARE, HOSTING, PROJECTS, UPLOAD, Credentials
from airm.remote.targets import Target

TARGET = Target(project="airm-sample", number="123456789", account="c" * 32, zone="user-example")


@dataclass
class Services:
    billing: Record = field(
        default_factory=lambda: {"projectId": TARGET.project, "billingEnabled": False}
    )
    plans: list[Record] = field(default_factory=list)
    sites: list[Record] = field(
        default_factory=lambda: [
            {
                "name": f"projects/{TARGET.number}/{TARGET.site}",
                "type": "DEFAULT_SITE",
                "defaultUrl": TARGET.origin,
            }
        ]
    )
    zone: str = TARGET.zone
    versions: dict[str, Record] = field(default_factory=dict)
    hashes: dict[str, dict[str, str]] = field(default_factory=dict)
    objects: dict[str, bytes] = field(default_factory=dict)
    release: Record | None = None
    worker: Record | None = None
    metadata: Record | None = None
    script: bytes | None = None
    enabled: bool = False
    previews: bool = False
    history: list[tuple[str, str, str]] = field(default_factory=list)
    fail_after: str = ""
    missing_billing_read: bool = False
    invalid_upload: bool = False

    def api(self, monkeypatch):
        def fake(client, host, method, path, data=None, content_type="application/json"):
            if host in (HOSTING, UPLOAD):
                assert client.quota_project == TARGET.project
            self.history.append((host, method, path))
            result = self.handle(host, method, path, data, content_type)
            if self.fail_after and self.fail_after in method + " " + path:
                self.fail_after = ""
                raise Problem(503, "provider_unconfirmed")
            return deepcopy(result)

        monkeypatch.setattr(Credentials, "request", fake)
        return Credentials("a" * 32, "b" * 32).for_project(TARGET.project)

    @property
    def changes(self):
        return [m + " " + p for _, m, p in self.history if m != "GET"]

    def handle(self, host, method, path, data, mime):
        site = "/v1beta1/" + TARGET.site
        if (
            host == PROJECTS
            and method == "GET"
            and path == "/v1/projects?filter=labels.firebase%3Aenabled&pageSize=100"
        ):
            return {
                "projects": [
                    {"projectId": "unrelated", "lifecycleState": "ACTIVE"},
                    {
                        "projectId": "inactive",
                        "lifecycleState": "DELETE_REQUESTED",
                        "labels": {"firebase": "enabled"},
                    },
                    {
                        "projectId": TARGET.project,
                        "projectNumber": TARGET.number,
                        "lifecycleState": "ACTIVE",
                        "labels": {"firebase": "enabled"},
                    },
                ]
            }
        if (
            host == BILLING
            and method == "GET"
            and path == f"/v1/projects/{TARGET.project}/billingInfo"
        ):
            return self.billing
        if host == HOSTING:
            if method == "GET" and path == f"/v1beta1/projects/{TARGET.number}/sites":
                return {"sites": self.sites}
            if (
                method == "POST"
                and path == f"/v1beta1/projects/{TARGET.number}/sites?siteId={TARGET.project}"
            ):
                assert data == {} and not self.sites
                self.sites = Services().sites
                return self.sites[0]
            if method == "GET" and path == site + "/versions?pageSize=100":
                return {"versions": list(self.versions.values())}
            if method == "GET" and path == site + "/releases?pageSize=1":
                return {"releases": [self.release] if self.release else []}
            if method == "POST" and path == site + "/versions":
                name = TARGET.site + "/versions/" + str(len(self.versions) + 1)
                self.versions[name] = {**data, "name": name, "status": "CREATED"}
                return self.versions[name]
            if method == "POST" and path == site + "/releases":
                assert data == {"type": "SITE_DISABLE"}
                self.release = data
                return data
            if method == "POST" and path.startswith(site + "/releases?versionName="):
                row = self.versions[path.split("=", 1)[1]]
                assert row["status"] == "FINALIZED"
                self.release = {**data, "type": "DEPLOY", "version": row}
                return self.release
            for name, row in self.versions.items():
                base = "/v1beta1/" + name
                if method == "GET" and path == base:
                    return row
                if method == "DELETE" and path == base:
                    assert not self.release or self.release.get("version") != row
                    row["status"] = "DELETED"
                    return {}
                if method == "POST" and path == base + ":populateFiles":
                    paths = self.hashes.setdefault(name, {})
                    for route, sha in data["files"].items():
                        if sha:
                            paths[route] = sha
                        else:
                            paths.pop(route, None)
                    return {
                        "uploadUrl": "https://"
                        + ("example.invalid" if self.invalid_upload else UPLOAD)
                        + "/upload/"
                        + name
                        + "/files",
                        "uploadRequiredHashes": sorted(
                            set(data["files"].values()) - self.objects.keys() - {""}
                        ),
                    }
                filters = base + "/files?pageSize=100&status="
                if method == "GET" and path.startswith(filters):
                    status = path.removeprefix(filters)
                    assert status in ("EXPECTED", "ACTIVE")
                    return {
                        "files": [
                            {"path": k, "hash": v, "status": status}
                            for k, v in self.hashes[name].items()
                            if (v in self.objects) == (status == "ACTIVE")
                        ]
                    }
                if method == "PATCH" and path == base + "?updateMask=status":
                    assert data == {"status": "FINALIZED"}
                    row.update(data)
                    return row
        if host == UPLOAD and method == "POST":
            key = digest(data)
            assert mime == "application/octet-stream" and path.endswith("/files/" + key)
            assert key not in self.objects
            self.objects[key] = data
            return {}
        if host == CLOUDFLARE:
            script = TARGET.api + "/workers/scripts/" + TARGET.worker
            if method == "GET":
                if path == "/client/v4/accounts?per_page=50":
                    return {"result": [{"id": TARGET.account}]}
                if path == TARGET.api + "/subscriptions":
                    if self.missing_billing_read:
                        raise Problem(403, "operator_permission")
                    return {"result": self.plans}
                if path == TARGET.api + "/workers/subdomain":
                    return {"result": {"subdomain": self.zone}}
                if path == TARGET.api + "/workers/scripts":
                    return {"result": [self.worker] if self.worker else []}
                if self.worker and path == script + "/subdomain":
                    return {"result": {"enabled": self.enabled, "previews_enabled": self.previews}}
            if method == "PUT" and path == script:
                boundary = mime.split("boundary=")[1].encode()
                _, meta, body, _ = data.split(b"--" + boundary)
                self.metadata = decode(meta.split(b"\r\n\r\n", 1)[1])
                assert isinstance(self.metadata, dict)
                self.script = body.split(b"\r\n\r\n", 1)[1][:-2]
                if not self.worker:
                    assert self.metadata["migrations"] == {
                        "new_tag": "v1",
                        "steps": [{"new_sqlite_classes": ["PersonalRoom"]}],
                    }
                else:
                    assert "migrations" not in self.metadata
                self.worker = {
                    "id": TARGET.worker,
                    "tag": "d" * 32,
                    "migration_tag": "v1",
                    "tags": self.metadata["tags"],
                }
                return {"result": self.worker}
            if self.worker and method == "POST" and path == script + "/subdomain":
                assert data["previews_enabled"] is False
                self.previews = False
                self.enabled = data["enabled"]
                return {"result": data}
            if self.worker and method == "DELETE" and path == script:
                assert not self.enabled
                self.worker = self.metadata = self.script = None
                return {"result": {}}
        raise AssertionError((host, method, path))
