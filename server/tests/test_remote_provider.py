"""No provider logins, live credentials, or external requests in these tests."""

import os
import subprocess

import pytest

from airm.common import Problem, encode
from airm.remote import provider as api
from airm.remote.bundle import build


def test_actual_locked_offline_dry_run():
    release = build(
        "https://airm-sample.web.app",
        "wss://room.user-example.workers.dev",
        "f" * 32,
        local=False,
    )
    assert api.dry_run(release) == len(release.room)


def test_operator_cli_does_not_inherit_authentication(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "inherited")
    monkeypatch.setenv("CLOUDFLARE_AUTH_USE_KEYRING", "true")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "inherited")
    monkeypatch.setenv("CLOUDSDK_CONFIG", "inherited")
    monkeypatch.setenv("NODE_OPTIONS", "inherited")

    def run(cmd, **kwargs):
        env = kwargs["env"]
        assert "inherited" not in env.values()
        assert env["CLOUDFLARE_AUTH_USE_KEYRING"] == "false"
        assert kwargs["stdin"] == subprocess.DEVNULL and kwargs["capture_output"]
        assert env["HOME"] == str(tmp_path) and env["CLOUDSDK_CONFIG"] == str(tmp_path / "google")
        assert "DISPLAY" not in env
        if cmd[-1] == "slow":
            raise subprocess.TimeoutExpired(cmd, 60)
        return subprocess.CompletedProcess(cmd, 2, b"private", b"private")

    monkeypatch.setattr(api.subprocess, "run", run)
    for arg in ("failed", "slow"):
        with pytest.raises(Problem, match="operator_cli") as exc:
            api._run(tmp_path, api.WRANGLER, arg)
        assert "private" not in repr(exc.value)


@pytest.mark.parametrize("default", [b"google-chrome.desktop", b"another.desktop"])
def test_only_oauth_uses_operators_default_browser(tmp_path, monkeypatch, default):
    other = tmp_path / "operator"
    home = tmp_path / "session"
    home.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(other))
    monkeypatch.setenv("BROWSER", "other-launcher")
    monkeypatch.delenv("CHROME_CONFIG_HOME", raising=False)
    calls = []
    lookups = []

    def run(cmd, **kwargs):
        if cmd[0] == "/usr/bin/xdg-mime":
            assert cmd[1:] == ["query", "default", "x-scheme-handler/https"]
            env = kwargs["env"]
            lookups.append(env and env["HOME"])
            if env:
                assert env["XDG_CONFIG_HOME"] == str(home / ".config")
                assert (home / ".config" / "mimeapps.list").read_bytes().splitlines() == [
                    b"[Default Applications]",
                    b"x-scheme-handler/https=" + default,
                ]
            return subprocess.CompletedProcess(cmd, 0, default + b"\n")
        env = kwargs["env"]
        assert "BROWSER" not in env and env["HOME"] == str(home)
        assert env["XDG_CONFIG_HOME"] == str(home / ".config")
        assert env["CLOUDSDK_CONFIG"] == str(home / "google")
        calls.append(env.get("CHROME_CONFIG_HOME"))
        return subprocess.CompletedProcess(cmd, 0, b"")

    monkeypatch.setattr(api.subprocess, "run", run)
    api._run(home, api.WRANGLER, "login")
    api._run(home, api.WRANGLER, "logout")
    chrome = default == b"google-chrome.desktop"
    assert calls == [str(other) if chrome else None, None]
    assert not other.exists()
    assert lookups == [None, str(home)]


@pytest.mark.parametrize(
    "default",
    [None, b"", b"../launcher.desktop", b"a.desktop\nb.desktop", b"\xff.desktop", b"other.desktop"],
)
def test_login_stops_before_opening_an_unknown_or_different_browser(tmp_path, monkeypatch, default):
    def run(cmd, **kwargs):
        assert cmd[0] == "/usr/bin/xdg-mime"
        if default is None:
            raise FileNotFoundError
        effective = b"unexpected.desktop" if kwargs["env"] else default
        return subprocess.CompletedProcess(cmd, 0, effective + b"\n")

    monkeypatch.setattr(api.subprocess, "run", run)
    with pytest.raises(Problem, match="operator_browser"):
        api._run(tmp_path, api.WRANGLER, "login")
    assert (tmp_path / ".config" / "mimeapps.list").exists() == (default == b"other.desktop")


@pytest.mark.parametrize("blocked", ["hosting", "relay"])
def test_browser_check_only_revokes_already_started_logins(monkeypatch, blocked):
    calls = []

    def run(home, tool, *args):
        calls.append((home.name, "login" if "login" in args else args[1]))
        if home.name == blocked:
            raise Problem(503, "operator_browser")
        return b""

    monkeypatch.setattr(api, "_run", run)
    monkeypatch.setattr(api.shutil, "which", lambda _: "/unavailable")
    with pytest.raises(Problem, match="operator_browser"), api.login(lambda _: None):
        pytest.fail("no session with an unknown HTTPS handler")
    expected = [("hosting", "login")]
    if blocked == "relay":
        expected.extend([("relay", "login"), ("hosting", "revoke")])
    assert calls == expected


@pytest.mark.parametrize("failure", ["none", "login", "logout", "body"])
def test_credential_lifetime_and_cleanup(failure, monkeypatch):
    calls = []

    def run(home, tool, *args):
        calls.append((home, args))
        assert home.is_dir() and not home.stat().st_mode & 0o077
        if failure in args and (failure != "login" or tool == api.WRANGLER):
            raise Problem(503, "operator_cli")
        if "print-access-token" in args:
            return b"g" * 30
        if "token" in args:
            return encode({"type": "oauth", "token": "c" * 30}).encode()
        return b""

    monkeypatch.setattr(api, "_run", run)
    monkeypatch.setattr(api.shutil, "which", lambda _: "/unavailable")
    notes = []

    def attempt():
        with api.login(notes.append) as creds:
            assert "g" * 30 not in repr(creds) and "c" * 30 not in repr(creds)
            if failure == "body":
                raise Problem(503, "interrupted")

    if failure == "none":
        attempt()
    else:
        expected = {"login": "operator_cli", "logout": "operator_logout", "body": "interrupted"}
        with pytest.raises(Problem, match=expected[failure]):
            attempt()
    assert calls[0][0] != calls[1][0]
    assert calls[-2][1] == ("logout",) and calls[-1][1] == ("auth", "revoke", "--all", "--quiet")
    assert all(not home.exists() for home, _ in calls)
    assert all("g" * 30 not in msg and "c" * 30 not in msg for msg in notes)
    assert any("철회" in msg for msg in notes) == (failure == "logout")


@pytest.mark.parametrize("listing", [b"[]\n", b"[{}]", b"unknown", None])
def test_cancelled_google_login_only_skips_revoke_for_confirmed_empty_profile(monkeypatch, listing):
    actions = []
    notices = []

    def run(home, tool, *args):
        assert home.name == "hosting"
        actions.append(args[1])
        if "login" in args or (listing is None and "list" in args):
            raise Problem(503, "operator_cli")
        if "list" in args:
            return listing
        assert "revoke" in args
        return b""

    monkeypatch.setattr(api, "_run", run)
    monkeypatch.setattr(api.shutil, "which", lambda _: "/unavailable")
    with pytest.raises(Problem, match="operator_cli"), api.login(notices.append):
        pytest.fail("no session after cancelled login")
    empty = listing == b"[]\n"
    assert actions == ["login", "list"] + ([] if empty else ["revoke"])
    assert any("임시 로그인 기록 없음" in msg for msg in notices) == empty


def test_billing_reads_share_pacing_without_caching_results_or_delaying_cleanup(monkeypatch):
    clock = [100.0]
    waits = []
    issued = []

    def wait(seconds):
        waits.append(seconds)
        clock[0] += seconds

    class Client:
        status = 200

        def __init__(self, host, timeout):
            self.host = host

        def request(self, method, path, body, headers):
            issued.append((self.host, method, clock[0]))

        def getresponse(self):
            return self

        def getheader(self, _):
            return None

        def read(self, n):
            return encode({"billingEnabled": len(issued) > 1}).encode()

        def close(self):
            pass

    monkeypatch.setattr(api.http.client, "HTTPSConnection", Client)
    monkeypatch.setattr(api, "monotonic", lambda: clock[0])
    monkeypatch.setattr(api, "sleep", wait)
    auth = api.Credentials("a" * 32, "b" * 32)
    selected = auth.for_project("airm-sample")
    path = "/v1/projects/airm-sample/billingInfo"
    assert not selected.request(api.BILLING, "GET", path)["billingEnabled"]
    clock[0] += 9
    assert auth.for_project("airm-sample").request(api.BILLING, "GET", path)["billingEnabled"]
    selected.request(api.HOSTING, "DELETE", "/fixture")
    clock[0] += 31
    assert selected.request(api.BILLING, "GET", path)["billingEnabled"]
    assert waits == [21.0]
    assert issued == [
        (api.BILLING, "GET", 100.0),
        (api.BILLING, "GET", 130.0),
        (api.HOSTING, "DELETE", 130.0),
        (api.BILLING, "GET", 161.0),
    ]


def test_exact_service_destinations_and_error_redaction(monkeypatch):
    calls = []
    closed = []
    google, cf = os.urandom(32).hex(), os.urandom(32).hex()
    raw = api.Credentials(google, cf)
    creds = raw.for_project("airm-sample")
    assert raw.quota_project == "" and creds.for_project("airm-sample") == creds
    with pytest.raises(Problem, match="operator_destination"):
        raw.for_project("other\nsite")
    with pytest.raises(Problem, match="different_service"):
        creds.for_project("elsewhere")

    class Client:
        def __init__(self, host, timeout):
            self.host = host

        def request(self, method, path, body, headers):
            self.status = int(path.removeprefix("/"))
            assert headers["Authorization"] == "Bearer " + (
                cf if self.host == api.CLOUDFLARE else google
            )
            if self.host in (api.HOSTING, api.UPLOAD):
                assert headers["X-Goog-User-Project"] == "airm-sample"
            else:
                assert "X-Goog-User-Project" not in headers
            calls.append(self.host)

        def getresponse(self):
            return self

        def close(self):
            closed.append(self.host)

        def read(self, n):
            if self.status == 206:
                return b""
            if self.status == 201:
                raise TimeoutError(google)
            if self.status == 202:
                return b"\x00"
            if self.status == 203:
                return b'{"success":false}'
            if self.status == 204:
                return b"x" * n
            return b'{"success":true,"result":{}}'

        def getheader(self, _):
            return "https://example.invalid" if self.status == 205 else None

    monkeypatch.setattr(api.http.client, "HTTPSConnection", Client)
    with pytest.raises(Problem, match="operator_destination"):
        creds.request("example.invalid", "GET", "/200")
    with pytest.raises(Problem, match="operator_destination"):
        creds.request(api.HOSTING, "POST", "//example.invalid")
    for host in (api.HOSTING, api.UPLOAD):
        with pytest.raises(Problem, match="operator_destination"):
            raw.request(host, "GET", "/200")
    assert not calls
    for host in (api.HOSTING, api.BILLING, api.PROJECTS, api.UPLOAD, api.CLOUDFLARE):
        assert creds.request(host, "POST", "/200", {})["success"]
    for status in (201, 202, 203, 204, 205, 302, 401, 403, 429, 500):
        with pytest.raises(Problem) as exc:
            creds.request(api.CLOUDFLARE, "GET", "/" + str(status))
        assert cf not in repr(exc.value) and google not in repr(exc.value)
    assert closed == calls and len(calls) == 15
    for service in (api.HOSTING, api.CLOUDFLARE):
        with pytest.raises(Problem, match="provider_response"):
            creds.request(service, "GET", "/206")
        assert creds.request(service, "DELETE", "/206") == {}
    assert creds.request(api.UPLOAD, "POST", "/206", b"binary") == {}
    with pytest.raises(api.ProviderFailure) as rejection:
        creds.request(api.HOSTING, "POST", "/400", {"private": google})
    assert rejection.value.endpoint == api.HOSTING + " · POST · HTTP 400"
    assert rejection.value.status == 409 and closed == calls
