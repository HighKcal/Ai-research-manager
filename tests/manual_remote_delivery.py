"""Full trial with synthetic provider responses, a sandboxed browser and no external network."""

import gzip
import http.client
import socket
import sys
from contextlib import contextmanager
from itertools import pairwise
from time import monotonic
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from manual_remote_trial import check, verify_absence
from private_tls import require_delivery_network
from remote_lab import LocalSite, offline_checks, serving

from airm.common import decode, digest, encode
from airm.remote import operator, provider, trial
from airm.remote.config import Release
from airm.remote.deployment import Journal
from airm.remote.hosting import INITIALIZERS
from airm.remote.provider import BILLING, CLOUDFLARE, HOSTING, UPLOAD, Credentials, ProviderFailure
from tests.remote_cloud import TARGET, Services


class Delivery(Services):
    """Serve only bytes published through the simulated APIs, on their own loopback ports."""

    def __init__(self, site, limited):
        super().__init__()
        self.site = site
        self.openings = 0
        self.limited = limited
        self.throttled = 0
        self.reads = []

    def connection(self, host, *, timeout):
        # Replace only the operator's control plane. PC HTTPS and WSS remain real sockets.
        def request(method, path, body, headers):
            self.history.append((host, method, path))
            mime = headers["Content-Type"]
            data = decode(body) if body and mime == "application/json" else body
            assert ("X-Goog-User-Project" in headers) == (host in (HOSTING, UPLOAD))
            if host == BILLING:
                assert method == "GET"
                self.reads.append(monotonic())
                if self.worker and not self.enabled and self.throttled < self.limited:
                    self.throttled += 1
                    response.status = 429
                    return
            result = self.handle(host, method, path, data, mime)
            if host == CLOUDFLARE:
                result = {"success": True, **result}
            payload = encode(result).encode()
            response.read = lambda n: payload[:n]

        response = SimpleNamespace(status=200, getheader=lambda _: None)
        return SimpleNamespace(request=request, getresponse=lambda: response, close=lambda: None)

    def handle(self, host, method, path, data, mime):
        reply = super().handle(host, method, path, data, mime)
        if method != "POST":
            return reply
        site = self.site
        if host == HOSTING and path.endswith("/versions"):
            # Reproduce the two SDK defaults inserted into the unpublished draft.
            self.hashes[reply["name"]] = {}
            for name in INITIALIZERS:
                body = gzip.compress(b"synthetic SDK initializer")
                self.objects[digest(body)] = body
                self.hashes[reply["name"]][name] = digest(body)
        if host == HOSTING and "/releases" in path:
            assert self.release
            if self.release["type"] == "SITE_DISABLE":
                site.files.clear()
            else:
                version = self.release["version"]["name"]
                files = {
                    route: gzip.decompress(self.objects[key])
                    for route, key in self.hashes[version].items()
                }
                assert len(files) == 11
                site.app = Release.model_validate(decode(files["/release.json"]))
                site.app.check(False)
                site.files = {**files, "/": files["/index.html"]}
        if host == CLOUDFLARE and path.endswith("/subdomain"):
            if not self.enabled:
                site.stop()
            else:
                assert self.script and self.metadata and not self.previews
                variables = {v["name"]: v.get("text") for v in self.metadata["bindings"]}
                assert variables["APP_ORIGIN"] == site.app.origin == site.origin
                assert variables["RELEASE"] == site.app.release
                assert site.relay == site.app.relay and site.proc is None
                site.verifier = variables["PC_SHA256"]
                site.until = int(variables["TRIAL_UNTIL"])
                (site.root / "room.js").write_bytes(self.script)
                site.packaged = True
                site.start()
                self.openings += 1
        return reply


@pytest.mark.parametrize("limited", [1, 4], ids=["recover", "withdraw"])
def test_full_trial_with_mock_providers_and_real_packaged_endpoints(
    tmp_path, browser, monkeypatch, limited
):
    require_delivery_network()
    hosts = (urlsplit(TARGET.origin).netloc, urlsplit(TARGET.relay).netloc)
    site = LocalSite(tmp_path, browser, domains=hosts)
    site.origin, site.relay = TARGET.origin, TARGET.relay
    ports = dict(zip(hosts, (site.site.server_port, site.port), strict=True))
    getaddrinfo = socket.getaddrinfo

    def resolve(host, port, *args, **kwargs):
        if host in ports:
            assert port == 443
            return getaddrinfo("127.0.0.1", ports[host], *args, **kwargs)
        assert host in ("127.0.0.1", "localhost", "::1", None)
        return getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "test.pem"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("AIRM_HOME", str(tmp_path / "unused"))
    cloud = Delivery(site, limited)
    client = SimpleNamespace(
        HTTPSConnection=cloud.connection, HTTPException=http.client.HTTPException
    )
    monkeypatch.setattr(provider, "http", SimpleNamespace(client=client))
    auth = Credentials("g" * 32, "c" * 32)
    events = []

    @contextmanager
    def login(_):
        events.append("login")
        try:
            yield auth
        finally:
            events.append("logout")

    monkeypatch.setattr(operator, "login", login)
    monkeypatch.setattr(operator, "choose", lambda *_: 0)
    answers = iter([True, True, True])
    monkeypatch.setattr(operator, "consent", lambda _: next(answers))
    monkeypatch.setattr(operator, "print", lambda *_a, **_k: None, raising=False)

    def verify(store, scope, secret):
        assert cloud.enabled and not cloud.previews and scope.until == site.until
        with site.chrome(ports) as engine:
            site.browser = engine
            metrics = check(store, scope, secret, site, rehearsal=False)
            events.append("read")
            print("Isolated simulated publication and read", dict(metrics))

    with serving(site.site), Journal(operator.journal_path(True)).lock() as journal:
        try:
            if limited == 4:
                with pytest.raises(ProviderFailure) as limit:
                    operator.operate(journal, "trial", trial_check=verify)
                assert limit.value.status == 429 and events == ["login", "logout"]
                assert not cloud.openings
            else:
                operator.operate(journal, "trial", trial_check=verify)
                assert events == ["login", "read", "logout"] and cloud.openings == 1
            assert cloud.throttled == limited
            # Timing includes the real rate limiter, backoff and provider-read sequence.
            gaps = [b - a for a, b in pairwise(cloud.reads)]
            assert gaps and min(gaps) >= 29.9
            print(
                "Billing reads, minimum interval (s), limited",
                len(cloud.reads),
                round(min(gaps), 2),
                limited,
            )
            plan = journal.read()
            assert plan and plan.trial and plan.target == TARGET and plan.phase == "retired"
            store = trial.existing(journal.folder, plan.trial)
            verify_absence(store)
            assert not list((store.root / "secrets").glob("remote*"))
            assert not (journal.folder / "secrets" / "publisher.key").exists()
            assert not (tmp_path / "unused").exists()
            assert not site.files and not site.proc and not cloud.worker and not cloud.enabled
            assert len(cloud.versions) == 1
            assert sum(method == "PUT" for _, method, _ in cloud.history) == 1
            assert all(v["status"] == "DELETED" for v in cloud.versions.values())
            assert cloud.release and cloud.release["type"] == "SITE_DISABLE"
        finally:
            site.stop()


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("The offline delivery check takes no arguments.")
    offline_checks(__file__)
