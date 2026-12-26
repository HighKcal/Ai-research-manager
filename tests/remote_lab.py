"""Separate HTTPS static server, workerd WSS and disposable browser profile, all loopback."""

import http.server
import mimetypes
import os
import secrets
import select
import shlex
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from private_tls import require_delivery_network, temporary_identity

from airm.common import PLATFORM, decode, digest, encode
from airm.remote.bundle import Bundle, headers
from airm.remote.config import Release, Settings, configured, public_pin
from airm.secrets import create_secret

WEB = PLATFORM / "web"


def webkit_launcher(browser, root: Path):
    """WPE trusts the test certificate only inside this short-lived mount namespace."""
    directory = Path(browser.browser_type.executable_path).parent.resolve(strict=True)
    assert browser.browser_type.name == "webkit" and (directory / "pw_run.sh").is_file()
    (root / "hosts").write_text("127.0.0.1 localhost\n")
    (root / "passwd").write_text(f"tester:x:{os.getuid()}:{os.getgid()}::/tmp:/bin/sh\n")
    (root / "group").write_text(f"tester:x:{os.getgid()}:\n")
    # The two servers use the host's loopback. No resolver, user data or key file is bound.
    args = shlex.split("""/usr/bin/bwrap --unshare-all --share-net --unshare-user --disable-userns --die-with-parent
        --new-session --clearenv --cap-drop ALL --symlink usr/lib /lib --symlink usr/lib64 /lib64
        --symlink usr/bin /bin --proc /proc --dev /dev --tmpfs /tmp --tmpfs /run --tmpfs /var
        --dir /var/cache --setenv LANG C.UTF-8 --setenv PATH /usr/bin:/bin
        --setenv HOME /tmp/home --setenv XDG_RUNTIME_DIR /tmp/runtime
        --setenv GIO_USE_NETWORK_MONITOR base --setenv XDG_CACHE_HOME /tmp/home/.cache
        --setenv LIBGL_ALWAYS_SOFTWARE 1 --setenv WEBKIT_DISABLE_DMABUF_RENDERER 1""")
    mounts = {
        name: name for name in ("/usr", "/etc/fonts", "/etc/ld.so.cache", "/etc/ssl/openssl.cnf")
    }
    mounts.update(
        {
            "/etc/hosts": str(root / "hosts"),
            "/etc/passwd": str(root / "passwd"),
            "/etc/group": str(root / "group"),
            "/etc/ssl/certs/ca-certificates.crt": str(root / "test.pem"),
            "/browser": str(directory),
        }
    )
    for target, source in mounts.items():
        args.extend(["--ro-bind", source, target])
    args.extend(
        [
            "--chdir",
            "/tmp",
            "--remount-ro",
            "/",
            "/bin/sh",
            "-ec",
            'umask 077; mkdir /tmp/runtime /tmp/home; exec /browser/pw_run.sh "$@"',
            "test",
        ]
    )
    script = root / "start-webkit"
    script.write_text("#!/bin/sh\nexec " + shlex.join(args) + ' "$@"\n')
    script.chmod(0o700)
    return script


@contextmanager
def serving(server):
    with server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class LocalSite:
    def __init__(self, root: Path, desktop, *, domains: tuple[str, ...] = ()):
        self.root = root
        self.pin = temporary_identity(root, loopback=True, domains=domains)
        self.proc: subprocess.Popen | None = None
        self.credential = secrets.token_urlsafe(32)
        self.key = X25519PrivateKey.generate().private_bytes_raw()
        self.desktop = desktop
        self.requests: list[str] = []
        self.files: dict[str, bytes] = {}
        self.release_status = 200
        self.packaged = False
        self.until = None
        self.omit_header: str | None = None
        self.site = self.static()
        self.origin = f"https://localhost:{self.site.server_port}"
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            self.port = reserve.getsockname()[1]
        self.relay = f"wss://127.0.0.1:{self.port}"

    def build(self):
        subprocess.run(
            ["node", "scripts/remote.mjs", self.origin, self.relay, "--local"],
            cwd=WEB,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        dist = WEB / "remote-dist"
        self.files = {
            "/" + str(p.relative_to(dist)): p.read_bytes() for p in dist.rglob("*") if p.is_file()
        }
        self.files["/"] = self.files["/index.html"]
        self.app = Release.model_validate(decode(self.files["/release.json"]))
        self.app.check(True)
        self.settings = Settings(
            enabled=True,
            rehearsal=True,
            app=self.app,
            credential_hash=digest(self.credential.encode()),
            pin=public_pin(self.key),
        )

    def mount(self, bundle: Bundle, verifier: str, until: int | None = None):
        assert bundle.local and (bundle.app.origin, bundle.app.relay) == (self.origin, self.relay)
        self.app = bundle.app
        self.files = {"/" + name: raw for name, raw in bundle.public.items()}
        self.files["/"] = self.files["/index.html"]
        self.packaged = True
        self.verifier = verifier
        self.until = until
        (self.root / "room.js").write_bytes(bundle.room)

    def install(self, store):
        for name, content in (
            ("remote-x25519.key", self.key),
            ("remote-pc.key", self.credential.encode()),
            ("remote.json", self.settings.model_dump_json().encode()),
            ("remote-test.pem", (self.root / "test.pem").read_bytes()),
        ):
            create_secret(store.root / "secrets" / name, content)
        return configured(store, True)

    def static(self):
        site = self

        class Assets(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                site.requests.append(self.path)
                body = site.files.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(site.release_status if self.path == "/release.json" else 200)
                kind = mimetypes.guess_type(self.path)[0] or "text/html"
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(
                    "Cache-Control",
                    "public, max-age=31536000, immutable"
                    if self.path.startswith("/assets/")
                    else "no-store",
                )
                for name, value in headers(site.app).items():
                    if name != site.omit_header:
                        self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Assets)
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(self.root / "test.pem", self.root / "test.key")
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        return server

    def start(self):
        assert self.proc is None
        self.proc = subprocess.Popen(
            ["node", str(WEB / "relay/tests/local.mjs")],
            cwd=self.root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(
            encode(
                {
                    "port": self.port,
                    "origin": self.origin,
                    "release": self.app.release,
                    "hash": self.verifier if self.packaged else self.settings.credential_hash,
                    "packaged": self.packaged,
                    "until": self.until,
                }
            ).encode()
            + b"\n"
        )
        self.proc.stdin.flush()
        assert select.select([self.proc.stdout], [], [], 12)[0]
        assert self.proc.stdout.readline() == b"ready\n"

    def stop(self):
        proc, self.proc = self.proc, None
        if proc:
            assert proc.stdin
            proc.stdin.close()
            try:
                proc.wait(8)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(5)

    def chrome(self, ports: dict[str, int] | None = None):
        rules = ["MAP localhost 127.0.0.1", "EXCLUDE 127.0.0.1", "MAP * ~NOTFOUND"]
        if ports:
            require_delivery_network()
            rules = [f"MAP {host} 127.0.0.1:{port}" for host, port in ports.items()] + rules
        return self.desktop.browser_type.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            chromium_sandbox=True,
            args=[
                "--disable-background-networking",
                "--no-first-run",
                "--disable-gpu",
                "--disable-sync",
                "--no-proxy-server",
                "--ignore-certificate-errors-spki-list=" + self.pin,
                "--host-resolver-rules=" + ", ".join(rules),
            ],
        )

    @contextmanager
    def running(self):
        if not self.packaged:
            self.build()
        with serving(self.site):
            try:
                self.start()
                if self.desktop.browser_type.name == "webkit":
                    engine = self.desktop.browser_type.launch(
                        executable_path=str(webkit_launcher(self.desktop, self.root)),
                        headless=True,
                        timeout=15000,
                    )
                else:
                    engine = self.chrome()
                with engine:
                    self.browser = engine
                    yield self
            finally:
                self.stop()


def offline_checks(module: str, prepare=None):
    node = shutil.which("node")
    if not node or not __debug__ or not os.getuid():
        sys.exit("Run the offline verifier as a regular user with Node and checks enabled.")
    # Only the new network namespace gets an interface. Without a second link Chrome
    # reports offline even when the PC and both endpoints are reachable on loopback.
    setup = """
        test "$(/usr/sbin/ip -o link show | /usr/bin/wc -l)" -eq 1
        /usr/sbin/ip link set dev lo up
        /usr/sbin/ip link add airm-test type dummy
        /usr/sbin/ip address add 192.0.2.1/32 dev airm-test
        /usr/sbin/ip link set airm-test up
        test -z "$(/usr/sbin/ip -4 route show default)"
        test -z "$(/usr/sbin/ip -6 route show default)"
        exec "$@"
    """
    with tempfile.TemporaryDirectory(prefix="airm-delivery-", dir="/tmp") as home:
        if prepare:
            prepare(Path(home))
        result = subprocess.run(
            [
                "/usr/bin/unshare",
                "--user",
                "--map-current-user",
                "--keep-caps",
                "--net",
                "--",
                "/bin/sh",
                "-eu",
                "-c",
                setup,
                "sh",
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-qs",
                "--tb=short",
                "--show-capture=no",
                str(Path(module).resolve()),
            ],
            check=False,
            cwd=PLATFORM / "server",
            env={
                "HOME": home,
                "TMPDIR": home,
                "PYTHONPATH": home,
                "PATH": f"{Path(node).parent}:/usr/sbin:/usr/bin:/bin",
                "LANG": "C.UTF-8",
                "WRANGLER_SEND_METRICS": "false",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
    sys.exit(result.returncode)
