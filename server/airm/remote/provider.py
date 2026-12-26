"""Short-lived operator credentials, fixed control-plane destinations and local dry run."""

import http.client
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic, sleep

from ..common import PLATFORM, Problem, Record, decode, encode, require
from ..files import materialize
from .bundle import ROOM, Bundle, config

BILLING = "cloudbilling.googleapis.com"
PROJECTS = "cloudresourcemanager.googleapis.com"
HOSTING = "firebasehosting.googleapis.com"
UPLOAD = "upload-firebasehosting.googleapis.com"
CLOUDFLARE = "api.cloudflare.com"
WRANGLER = PLATFORM / "web/relay/node_modules/.bin/wrangler"


class ProviderFailure(Problem):
    """No account ID, URL path, headers or provider body in diagnostics."""

    def __init__(self, host: str, method: str, status: int, retry_after: str | None = None):
        code = {401: "operator_authentication", 403: "operator_permission", 429: "remote_quota"}
        super().__init__(status if status in code else 409, code.get(status, "provider_rejected"))
        self.endpoint = f"{host} · {method} · HTTP {status}"
        hint = "0" if retry_after is None else retry_after
        self.retry_after = int(hint) if re.fullmatch(r"[0-9]{1,3}", hint) else None


@dataclass
class _BillingReads:
    """Pace a single operator's sequential checks, never caching billing answers."""

    next_read: float = 0

    def wait(self):
        remaining = self.next_read - monotonic()
        if remaining > 0:
            sleep(remaining)
        self.next_read = monotonic() + 30


@dataclass(frozen=True, repr=False)
class Credentials:
    google: str = field(repr=False)
    cloudflare: str = field(repr=False)
    quota_project: str = field(default="", repr=False)
    _billing: _BillingReads = field(default_factory=_BillingReads, repr=False, compare=False)

    def __post_init__(self):
        require(
            not self.quota_project
            or re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", self.quota_project),
            "operator_destination",
            403,
        )
        require(
            self.google != self.cloudflare
            and all(re.fullmatch(r"[!-~]{16,8192}", t) for t in (self.google, self.cloudflare)),
            "operator_authentication",
            403,
        )

    def for_project(self, project: str):
        require(project and self.quota_project in ("", project), "different_service", 409)
        return replace(self, quota_project=project)

    def request(
        self,
        host: str,
        method: str,
        path: str,
        data: Record | bytes | None = None,
        content_type: str = "application/json",
    ) -> Record:
        # No URLs from an API, redirects, ambient proxies or cross-provider credentials.
        require(
            host in (BILLING, PROJECTS, HOSTING, UPLOAD, CLOUDFLARE)
            and path.startswith("/")
            and "//" not in path
            and ".." not in path
            and method in ("GET", "POST", "PUT", "DELETE", "PATCH"),
            "operator_destination",
            403,
        )
        cloudflare = host == CLOUDFLARE
        token = self.cloudflare if cloudflare else self.google
        headers = {
            "Authorization": "Bearer " + token,
            "Accept-Encoding": "identity",
            "Content-Type": content_type,
        }
        if host in (HOSTING, UPLOAD):
            require(self.quota_project, "operator_destination", 403)
            headers["X-Goog-User-Project"] = self.quota_project
        if host == BILLING and method == "GET":
            self._billing.wait()
        client = http.client.HTTPSConnection(host, timeout=20)
        body = encode(data).encode() if isinstance(data, dict) else data
        try:
            client.request(method, path, body, headers)
            response = client.getresponse()
            if not 200 <= response.status < 300 or response.getheader("Location") is not None:
                raise ProviderFailure(
                    host, method, response.status, response.getheader("Retry-After")
                )
            limit = 2_000_000
            raw = response.read(limit + 1)
            require(len(raw) <= limit, "provider_response", 409)
            if not raw:
                # DELETE and the binary upload may return no body. Their callers read back
                # the authoritative inventory separately. An empty GET is never a listing.
                require(
                    method == "DELETE" or host == UPLOAD and method == "POST",
                    "provider_response",
                    409,
                )
                return {}
            result = decode(raw)
            require(isinstance(result, dict) and "error" not in result, "provider_response", 409)
            if cloudflare:
                require(
                    result.get("success") is True
                    and not result.get("errors")
                    and "result" in result,
                    "provider_response",
                    409,
                )
            return result
        except ValueError, RecursionError, http.client.HTTPException, OSError:
            raise Problem(503, "provider_unconfirmed") from None
        finally:
            client.close()


def _https_handler(env: dict[str, str] | None = None) -> str:
    try:
        name = subprocess.run(
            ["/usr/bin/xdg-mime", "query", "default", "x-scheme-handler/https"],
            env=env,
            check=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=5,
        ).stdout.strip()
    except OSError, subprocess.SubprocessError:
        raise Problem(503, "operator_browser") from None
    require(
        re.fullmatch(rb"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,240}\.desktop", name), "operator_browser", 503
    )
    return name.decode("ascii")


def _login_browser(home: Path, env: dict[str, str]):
    """Resolve the same HTTPS handler in the isolated home before giving it an OAuth URL."""
    default = _https_handler()
    config = home / ".config"
    config.mkdir(mode=0o700, exist_ok=True)
    with (config / "mimeapps.list").open("x") as selection:
        selection.write(f"[Default Applications]\nx-scheme-handler/https={default}\n")
    if default == "google-chrome.desktop":
        env["CHROME_CONFIG_HOME"] = (
            os.environ.get("CHROME_CONFIG_HOME")
            or os.environ.get("XDG_CONFIG_HOME")
            or str(Path.home() / ".config")
        )
    require(_https_handler(env) == default, "operator_browser", 503)


def _run(home: Path, tool: Path, *args: str) -> bytes:
    env = {
        "HOME": str(home),
        "PATH": os.environ["PATH"],
        "LANG": "C.UTF-8",
        "XDG_CONFIG_HOME": str(home / ".config"),
        "CLOUDSDK_CONFIG": str(home / "google"),
        "CLOUDSDK_CORE_DISABLE_USAGE_REPORTING": "true",
        "CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK": "true",
        "CLOUDFLARE_AUTH_USE_KEYRING": "false",
        "WRANGLER_SEND_METRICS": "false",
        "WRANGLER_LOG": "error",
        "WRANGLER_LOG_PATH": str(home / "wrangler.log"),
    }
    if "login" in args:
        for key in (
            "XDG_CURRENT_DESKTOP",
            "XDG_SESSION_TYPE",
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "DBUS_SESSION_BUS_ADDRESS",
            "XDG_RUNTIME_DIR",
            "XAUTHORITY",
        ):
            if key in os.environ:
                env[key] = os.environ[key]
        _login_browser(home, env)
    try:
        result = subprocess.run(
            [tool, *args],
            cwd=home,
            check=False,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=300 if "login" in args else 60,
        )
    except OSError, subprocess.TimeoutExpired:
        raise Problem(503, "operator_cli") from None
    require(result.returncode == 0, "operator_cli", 503)
    return result.stdout


@contextmanager
def login(notice: Callable[[str], None]):
    """The deployment account is never the PC runtime account. Do not use saved logins."""
    gcloud = shutil.which("gcloud")
    require(gcloud and WRANGLER.is_file(), "operator_tools")
    google = Path(gcloud or "")
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="airm-login-") as scratch:
        root = Path(scratch)
        a, b = root / "hosting", root / "relay"
        a.mkdir(mode=0o700)
        b.mkdir(mode=0o700)
        cleanup: list[tuple[Path, Path, tuple[str, ...]]] = []
        google_complete = False

        def authenticate(folder: Path, tool: Path, revoke: tuple[str, ...], *args: str):
            cleanup.append((folder, tool, revoke))
            try:
                _run(folder, tool, *args)
            except Problem as exc:
                if exc.code == "operator_browser":
                    # The browser check runs before starting this tool in a fresh home.
                    cleanup.pop()
                raise

        try:
            notice("브라우저에서 전용 Google 계정으로 로그인하세요.")
            authenticate(
                a,
                google,
                ("auth", "revoke", "--all", "--quiet"),
                "auth",
                "login",
                "--brief",
                "--quiet",
            )
            google_complete = True
            notice("브라우저에서 중계용 Cloudflare 계정을 확인하세요.")
            authenticate(
                b,
                WRANGLER,
                ("logout",),
                "login",
                "--scopes",
                "account:read",
                "user:read",
                "workers_scripts:write",
            )
            token = decode(_run(b, WRANGLER, "auth", "token", "--json"))
            require(token.get("type") == "oauth", "operator_authentication", 403)
            yield Credentials(
                _run(a, google, "auth", "print-access-token", "--quiet").decode().strip(),
                token["token"],
            )
        finally:
            failed = False
            for folder, tool, args in reversed(cleanup):
                if tool == google and not google_complete:
                    # Revoke on an empty profile itself exits nonzero. Only skip it if login
                    # failed AND gcloud confirms there is nothing in this new temporary profile.
                    try:
                        accounts = _run(folder, tool, "auth", "list", "--format=json", "--quiet")
                    except Problem:
                        accounts = None
                    if accounts is not None and accounts.strip() == b"[]":
                        notice(
                            "Google 임시 로그인 기록 없음 · 브라우저에서 허용했다면 연결된 앱을 확인하세요."
                        )
                        continue
                try:
                    _run(folder, tool, *args)
                except Problem:
                    failed = True
            if failed:
                notice(
                    "로그아웃 확인 실패. 해당 계정의 연결된 앱에서 일회 배포 권한을 직접 철회하세요."
                )
                raise Problem(503, "operator_logout")


def dry_run(bundle: Bundle):
    """Pack the signed Worker with the locked CLI, without a login, URL or live secret."""
    require(not bundle.local, "remote_mode", 403)
    with tempfile.TemporaryDirectory(prefix="airm-dry-") as scratch:
        home = Path(scratch)
        folder = home / "release"
        materialize(
            folder, {ROOM: bundle.room, "wrangler.json": config(bundle.app)["wrangler.json"]}
        )
        target = home / "multipart"
        _run(
            home,
            WRANGLER,
            "deploy",
            "--dry-run",
            "--config",
            str(folder / "wrangler.json"),
            "--outfile",
            str(target),
        )
        multipart = target.read_bytes()
        boundary = multipart.split(b"\r\n", 1)[0]
        require(re.fullmatch(rb"--[-a-zA-Z0-9]{8,90}", boundary), "worker_dry_run")
        parts = multipart.split(boundary)
        require(len(parts) == 4 and not parts[0] and parts[3].strip() == b"--", "worker_dry_run")
        attrs, _, payload = parts[1].partition(b"\r\n\r\n")
        head, _, body = parts[2].partition(b"\r\n\r\n")
        require(
            b'name="metadata"' in attrs
            and b'filename="room.js"' in head
            and b"application/javascript+module" in head
            and body == bundle.room + b"\r\n",
            "worker_dry_run",
        )
        meta = decode(payload)
        require(
            meta.get("main_module") == "room.js"
            and meta.get("observability") == {"enabled": False}
            and meta.get("bindings") == bindings(bundle),
            "worker_dry_run",
        )
        return len(bundle.room)


def bindings(bundle: Bundle):
    return [
        {"name": "APP_ORIGIN", "type": "plain_text", "text": bundle.app.origin},
        {"name": "RELEASE", "type": "plain_text", "text": bundle.app.release},
        {"name": "ROOM", "type": "durable_object_namespace", "class_name": "PersonalRoom"},
    ]
