"""One Firebase Hosting site. Content hashes and metadata come only from a verified Bundle."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from ..common import Record, decode, digest, require
from .bundle import Bundle, config, gzip
from .provider import HOSTING, UPLOAD, Credentials
from .targets import Target, one_page

# Hosting prepopulates both files even on an otherwise blank version. AIRM has no Firebase SDK.
INITIALIZERS = frozenset({"/__/firebase/init.js", "/__/firebase/init.json"})


def serving(bundle: Bundle) -> Record:
    rules = decode(config(bundle.app)["firebase.json"])["hosting"]["headers"]
    return {
        "headers": [
            {"glob": rule["source"], "headers": {h["key"]: h["value"] for h in rule["headers"]}}
            for rule in rules
        ]
    }


@dataclass(frozen=True)
class Hosting:
    auth: Credentials
    target: Target

    def _get(self, path: str) -> Record:
        return self.auth.request(HOSTING, "GET", "/v1beta1/" + path)

    def _name(self, row: Record):
        name = row.get("name", "")
        require(
            re.fullmatch(self.target.site + "/versions/[A-Za-z0-9_-]{1,128}", name),
            "hosting_version",
            409,
        )
        return name

    def inventory(self, known: dict[str, str]) -> dict[str, Record]:
        entries = one_page(self._get(self.target.site + "/versions?pageSize=100"), "versions")
        result = {}
        for row in entries:
            if row.get("status") == "DELETED":
                continue
            name = self._name(row)
            identifier = row.get("labels", {}).get("airm_release")
            require(
                identifier in known
                and identifier not in result
                and (not known[identifier] or name == known[identifier]),
                "foreign_version",
                409,
            )
            result[identifier] = row
        return result

    def live(self, versions: dict[str, Record]) -> str | None:
        reply = self._get(self.target.site + "/releases?pageSize=1")
        rows = reply.get("releases", [])
        require(len(rows) <= 1, "hosting_state", 409)
        if not rows or rows[0].get("type") == "SITE_DISABLE":
            return None
        row = rows[0]
        name = self._name(row.get("version", {}))
        identifier = next((i for i, v in versions.items() if v["name"] == name), None)
        require(
            identifier and row.get("message") == "airm-" + str(identifier), "foreign_release", 409
        )
        return identifier

    def create(self, bundle: Bundle) -> str:
        require(
            not bundle.local and bundle.app.origin == self.target.origin, "different_service", 409
        )
        reply = self.auth.request(
            HOSTING,
            "POST",
            f"/v1beta1/{self.target.site}/versions",
            {"config": serving(bundle), "labels": {"airm_release": bundle.app.release}},
        )
        return self._name(reply)

    def _files(self, name: str) -> dict[str, str]:
        base = name + "/files?pageSize=100&status="
        require(not one_page(self._get(base + "EXPECTED"), "files"), "hosting_files", 409)
        entries = one_page(self._get(base + "ACTIVE"), "files")
        active = {r["path"]: r["hash"] for r in entries}
        require(
            len(active) == len(entries) and all(r.get("status") == "ACTIVE" for r in entries),
            "hosting_files",
            409,
        )
        return active

    def populate(self, bundle: Bundle, row: Record, guard: Callable[[], None]):
        name = self._name(row)
        require(
            row.get("status") in ("CREATED", "FINALIZED")
            and row.get("labels", {}).get("airm_release") == bundle.app.release
            and bundle.app.origin == self.target.origin
            and not bundle.local,
            "hosting_state",
            409,
        )
        version = self._get(name)
        require(
            self._name(version) == name
            and version.get("config") == serving(bundle)
            and version.get("status") == row["status"]
            and version.get("labels") == row["labels"],
            "hosting_changed",
            409,
        )
        packed = {path: gzip(data) for path, data in bundle.public.items()}
        files = {"/" + p: digest(data) for p, data in packed.items()}
        if row["status"] == "CREATED":
            guard()
            plan = self.auth.request(
                HOSTING, "POST", f"/v1beta1/{name}:populateFiles", {"files": files}
            )
            url = f"/upload/{name}/files"
            known = {digest(data): data for data in packed.values()}
            hashes = plan.get("uploadRequiredHashes", [])
            require(
                isinstance(hashes, list)
                and set(hashes) <= known.keys()
                and len(hashes) == len(set(hashes))
                and (not hashes or plan.get("uploadUrl") == "https://" + UPLOAD + url),
                "hosting_upload",
                409,
            )
            for sha in hashes:
                guard()
                self.auth.request(
                    UPLOAD, "POST", url + "/" + sha, known[sha], "application/octet-stream"
                )
        active = self._files(name)
        if row["status"] == "CREATED" and active.keys() - files.keys() == INITIALIZERS:
            # Never ignore reserved paths. Remove exactly the built-in pair from our own
            # unpublished draft only when every signed file is already present and exact.
            require(files.items() <= active.items(), "hosting_files", 409)
            guard()
            changed = self.auth.request(
                HOSTING,
                "POST",
                f"/v1beta1/{name}:populateFiles",
                {"files": {path: "" for path in sorted(INITIALIZERS)}},
            )
            require(not changed.get("uploadRequiredHashes"), "hosting_files", 409)
            active = self._files(name)
        require(active == files, "hosting_files", 409)
        if row["status"] == "CREATED":
            guard()
            reply = self.auth.request(
                HOSTING, "PATCH", f"/v1beta1/{name}?updateMask=status", {"status": "FINALIZED"}
            )
            require(
                self._name(reply) == name and reply.get("status") == "FINALIZED",
                "hosting_state",
                409,
            )
            require(self._files(name) == files, "hosting_files", 409)

    def release(self, name: str, identifier: str):
        self._name({"name": name})
        self.auth.request(
            HOSTING,
            "POST",
            f"/v1beta1/{self.target.site}/releases?versionName={name}",
            {"message": "airm-" + identifier},
        )

    def withdraw(self, known: dict[str, str]):
        self.target.check_site(self.auth)
        versions = self.inventory(known)
        if self.live(versions):
            self.auth.request(
                HOSTING, "POST", f"/v1beta1/{self.target.site}/releases", {"type": "SITE_DISABLE"}
            )
            require(self.live(versions) is None, "withdrawal_unconfirmed", 409)
        for row in versions.values():
            require(self.live(versions) is None, "hosting_changed", 409)
            self.auth.request(HOSTING, "DELETE", "/v1beta1/" + self._name(row))
        require(not self.inventory(known) and self.live({}) is None, "withdrawal_unconfirmed", 409)
