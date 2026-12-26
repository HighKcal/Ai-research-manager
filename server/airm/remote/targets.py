"""Resolve dedicated free resources. Never enable billing or create accounts or projects."""

import secrets
from collections.abc import Callable
from time import sleep

from pydantic import Field

from ..catalog import Input
from ..common import Problem, Record, require
from .provider import BILLING, CLOUDFLARE, HOSTING, PROJECTS, Credentials, ProviderFailure


class Target(Input):
    project: str = Field(pattern="^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
    number: str = Field(pattern="^[0-9]{1,20}$")
    account: str = Field(pattern="^[a-f0-9]{32}$")
    zone: str = Field(pattern="^[a-z0-9][a-z0-9-]{0,61}[a-z0-9]$")

    @property
    def origin(self):
        return f"https://{self.project}.web.app"

    @property
    def worker(self):
        return "airm-" + self.project

    @property
    def relay(self):
        return f"wss://{self.worker}.{self.zone}.workers.dev"

    @property
    def api(self):
        return "/client/v4/accounts/" + self.account

    @property
    def site(self):
        return "sites/" + self.project

    @property
    def _sites(self):
        return f"/v1beta1/projects/{self.number}/sites"

    def _listing(self, auth: Credentials):
        response = auth.request(HOSTING, "GET", self._sites)
        require("sites" in response or not response, "operator_listing", 409)
        return one_page(response, "sites")

    def _verify(self, sites: list[Record]):
        require(
            len(sites) == 1
            and sites[0].get("name")
            in {f"projects/{key}/{self.site}" for key in (self.project, self.number)}
            and sites[0].get("type") == "DEFAULT_SITE"
            and sites[0].get("defaultUrl") == self.origin,
            "dedicated_site_required",
            409,
        )

    def check_site(self, auth: Credentials):
        self._verify(self._listing(auth))

    def check_worker(self, auth: Credentials):
        sub = auth.request(CLOUDFLARE, "GET", self.api + "/workers/subdomain")["result"]
        require(sub.get("subdomain") == self.zone, "different_service", 409)

    def _billing(self, auth: Credentials):
        # A rate limit on this management GET is not a Hosting transfer or Worker quota.
        # Never use a stale plan, retry a write, or request a different account's quota.
        backoff = iter((30, 60, 90))
        while True:
            try:
                return auth.request(BILLING, "GET", f"/v1/projects/{self.project}/billingInfo")
            except ProviderFailure as exc:
                delay = next(backoff, None)
                if (
                    exc.status != 429
                    or delay is None
                    or exc.retry_after is None
                    or exc.retry_after > 90
                ):
                    raise
                sleep(max(delay, exc.retry_after) + secrets.randbelow(1000) / 1000)

    def _plans(self, auth: Credentials) -> bool:
        """True means subscriptions API confirmed empty. Both accounts still need operator checks."""
        billing = self._billing(auth)
        require(
            billing.get("projectId") == self.project
            and billing.get("billingEnabled") is False
            and billing.get("billingAccountName", "") == "",
            "spark_required",
            403,
        )
        self.check_worker(auth)
        try:
            subscriptions = auth.request(CLOUDFLARE, "GET", self.api + "/subscriptions")
        except Problem as exc:
            # Wrangler scopes need not include Billing Read. Only an independent,
            # explicit dashboard check can authorize this case. Never request Billing Write.
            if exc.code == "operator_permission" and exc.status == 403:
                return False
            raise
        require(not one_page(subscriptions, "result"), "free_required", 403)
        return True

    def free(self, auth: Credentials) -> bool:
        checked = self._plans(auth)
        self.check_site(auth)
        return checked

    def initial(self, auth: Credentials, allow_site: Callable[[], bool]):
        """Only an explicit first setup may reserve a missing default site, without a release."""
        checked = self._plans(auth)
        sites = self._listing(auth)
        if sites:
            self._verify(sites)
            return
        require(allow_site() is True, "publication_declined", 403)
        require(self._plans(auth) == checked and not self._listing(auth), "deployment_changed", 409)
        # A lost response ends this attempt. Never try another ID or POST twice.
        created = auth.request(HOSTING, "POST", self._sites + "?siteId=" + self.project, {})
        self._verify([created])
        self.check_site(auth)


def one_page(reply: Record, key: str) -> list[Record]:
    info = reply.get("result_info", {})
    values = reply.get(key, [])
    require(
        isinstance(values, list)
        and all(isinstance(v, dict) for v in values)
        and not reply.get("nextPageToken")
        and info.get("total_pages", 1) <= 1
        and info.get("total_count", len(values)) == len(values),
        "operator_listing",
        409,
    )
    return values


def worker_accounts(auth: Credentials, *, trial: bool) -> list[str]:
    rows = one_page(auth.request(CLOUDFLARE, "GET", "/client/v4/accounts?per_page=50"), "result")
    require(rows, "no_workers_account", 409)
    require(not trial or len(rows) == 1, "trial_account_scope", 403)
    return [row["id"] for row in rows]


def select(
    auth: Credentials, choose: Callable[[str, list[str]], int], *, trial: bool = False
) -> Target:
    accounts = worker_accounts(auth, trial=trial)
    # A fresh gcloud login has no Firebase quota project. Discover only Firebase-labelled
    # candidates before using the selected project's own Hosting API quota.
    projects = one_page(
        auth.request(PROJECTS, "GET", "/v1/projects?filter=labels.firebase%3Aenabled&pageSize=100"),
        "projects",
    )
    projects = [
        p
        for p in projects
        if p.get("lifecycleState") == "ACTIVE" and p.get("labels", {}).get("firebase") == "enabled"
    ]
    require(projects, "no_firebase_project", 409)
    project = projects[choose("Firebase Hosting", [p["projectId"] for p in projects])]
    account = accounts[choose("Cloudflare", accounts)]
    candidate = Target(
        project=project["projectId"],
        number=project["projectNumber"],
        account=account,
        zone="unknown",
    )
    domain = auth.request(CLOUDFLARE, "GET", candidate.api + "/workers/subdomain")["result"]
    return Target(
        project=candidate.project,
        number=candidate.number,
        account=candidate.account,
        zone=domain.get("subdomain", ""),
    )
