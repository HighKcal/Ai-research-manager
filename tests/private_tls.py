"""Temporary TLS, on loopback. Never install a certificate or change any machine setting."""

import base64
import hashlib
import http.client
import ipaddress
import json
import os
import select
import socket
import socketserver
import ssl
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from airm.common import PLATFORM
from airm.files import atomic
from tests.private_service import ORIGIN

HOST = urlsplit(ORIGIN).netloc


def require_delivery_network():
    """Only a new namespace, loopback and an unconnected dummy for navigator.onLine."""
    if not __debug__ or not os.getuid() or socket.if_nameindex() != [(1, "lo"), (2, "airm-test")]:
        raise RuntimeError("Use an isolated delivery test network")
    info = json.loads(
        subprocess.check_output(["/usr/sbin/ip", "-j", "-d", "link", "show", "airm-test"])
    )
    if info[0]["linkinfo"]["info_kind"] != "dummy":
        raise RuntimeError("Only an unconnected dummy interface is allowed")


def temporary_identity(root, *, loopback: bool = False, domains: tuple[str, ...] = ()):
    names = (
        [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
        if loopback
        else [x509.DNSName(HOST)]
    )
    if domains:
        require_delivery_network()
        assert loopback
        names.extend(x509.DNSName(name) for name in domains)
    signer = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, HOST)])
    cert = (
        x509.CertificateBuilder()
        .issuer_name(name)
        .subject_name(name)
        .public_key(signer.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .sign(signer, hashes.SHA256())
    )
    atomic(root / "test.pem", cert.public_bytes(serialization.Encoding.PEM))
    atomic(
        root / "test.key",
        signer.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    der = signer.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return base64.b64encode(hashlib.sha256(der).digest()).decode()


@contextmanager
def local_tls(root, path):
    """Minimal test proxy with no request logging, routing or upstream selection."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(root / "test.pem", root / "test.key")

    class Forward(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                with (
                    context.wrap_socket(self.request, server_side=True) as front,
                    socket.socket(socket.AF_UNIX) as back,
                ):
                    back.connect(str(path))
                    while True:
                        ready, _, _ = select.select([front, back], [], [], 10)
                        if not ready:
                            break
                        for source in ready:
                            dest = back if source is front else front
                            while True:
                                data = source.recv(65536)
                                if not data:
                                    return
                                dest.sendall(data)
                                if source is not front or not front.pending():
                                    break
            except OSError, ssl.SSLError:
                return  # A closing browser can abort an in-flight request.

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True

    with Server(("127.0.0.1", 0), Forward) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


def check_peer_boundary(root, port, origin):
    """Only the socket peer can satisfy nginx's VPN allow list, even with a forged header."""
    context = ssl.create_default_context(cafile=str(root / "test.pem"))

    authority = urlsplit(origin).netloc

    def status(peer="127.0.0.1", host=authority, origin=origin):
        with (
            socket.create_connection(
                ("127.0.0.1", port), timeout=4, source_address=(peer, 0)
            ) as raw,
            context.wrap_socket(raw, server_hostname=HOST) as stream,
        ):
            stream.sendall(
                (
                    f"GET / HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\n"
                    "X-Forwarded-For: 127.0.0.1\r\nConnection: close\r\n\r\n"
                ).encode()
            )
            with http.client.HTTPResponse(stream) as response:
                response.begin()
                return response.status

    assert status() == 200
    assert status(peer="127.0.0.2") == 403
    assert status(host="other.invalid") == 421
    assert status(origin="https://other.invalid") == 403
    other = HOST if authority != HOST else HOST + ":8443"
    assert status(host=other) == 421
    assert status(origin="https://" + other) == 403


def nginx_config(root, path, port, origin, *, cert_dir=None):
    """Render the checked-in proxy for a temporary, loopback-only test listener."""
    cert_dir = cert_dir or root
    snippet = (PLATFORM / "configs/private-proxy.example.conf").read_text()
    for old, new in (
        ("192.0.2.7:8443", f"127.0.0.1:{port}"),
        ("192.0.2.8/32", "127.0.0.1/32"),
        ("airm.invalid:8443", urlsplit(origin).netloc),
        ("server_name airm.invalid;", f"server_name {HOST};"),
        ("/EXAMPLE/private.pem", str(cert_dir / "test.pem")),
        ("/EXAMPLE/private.key", str(cert_dir / "test.key")),
        ("/EXAMPLE/airm/mobile.sock", str(path)),
    ):
        assert old in snippet
        snippet = snippet.replace(old, new)
    assert f"listen 127.0.0.1:{port} ssl;" in snippet and snippet.count("listen ") == 1
    conf = root / "nginx.conf"
    (root / "private-proxy.conf").write_text(snippet)
    conf.write_bytes((PLATFORM / "configs/private-nginx.example.conf").read_bytes())
    return conf


@contextmanager
def nginx_tls(root, path, binary, origin):
    """Exercise the example itself, substituting only the per-test paths and loopback addresses."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    assert Path(binary).is_absolute()
    conf = nginx_config(root, path, port, origin)
    command = [binary, "-p", str(root) + "/", "-e", "stderr", "-c", conf.name]
    subprocess.run([*command, "-t"], check=True, timeout=5)
    with subprocess.Popen(command) as proc:
        try:
            end = time.monotonic() + 5
            while True:
                assert proc.poll() is None and time.monotonic() < end
                with socket.socket() as probe:
                    if not probe.connect_ex(("127.0.0.1", port)):
                        break
                time.sleep(0.03)
            check_peer_boundary(root, port, origin)
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise


@contextmanager
def private_browser(browser, lab, origin):
    root = lab.path / "tls"
    root.mkdir(mode=0o700)
    pin = temporary_identity(root)
    path = lab.store.root / "mobile.sock"
    binary = os.environ.get("AIRM_TEST_NGINX")
    proxy = nginx_tls(root, path, binary, origin) if binary else local_tls(root, path)
    with (
        proxy as port,
        browser.browser_type.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            chromium_sandbox=True,
            args=[
                "--disable-background-networking",
                "--disable-gpu",
                "--no-first-run",
                "--disable-sync",
                "--no-proxy-server",
                "--ignore-certificate-errors-spki-list=" + pin,
                f"--host-resolver-rules=MAP {HOST} 127.0.0.1:{port}, MAP * ~NOTFOUND",
            ],
        ) as chrome,
        chrome.new_context(
            viewport={"width": 375, "height": 750}, has_touch=True, is_mobile=True
        ) as mobile,
    ):
        yield mobile
