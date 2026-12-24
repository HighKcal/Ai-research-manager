"""Connection-local TLS for the Codex namespace. No installation or system trust changes."""

import ipaddress
import os
import ssl
from datetime import UTC, datetime, timedelta

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID


def loopback_tls() -> tuple[ssl.SSLContext, bytes]:
    """Only the public trust anchor goes into the peer's private read-only mount."""
    start = datetime.now(UTC) - timedelta(minutes=1)
    authority = ec.generate_private_key(ec.SECP256R1())
    key = ec.generate_private_key(ec.SECP256R1())
    issuer = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "AIRM isolated relay")])

    def certificate(name: x509.Name, private_key: ec.EllipticCurvePrivateKey, ca: bool):
        return (
            x509.CertificateBuilder()
            .serial_number(x509.random_serial_number())
            .subject_name(name)
            .issuer_name(issuer)
            .not_valid_before(start)
            .not_valid_after(start + timedelta(days=1))
            .public_key(private_key.public_key())
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(private_key.public_key()), critical=False
            )
            .add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(authority.public_key()),
                critical=False,
            )
            .add_extension(
                x509.BasicConstraints(ca=ca, path_length=0 if ca else None), critical=True
            )
            .add_extension(
                x509.KeyUsage(True, False, False, False, False, ca, ca, False, False),
                critical=True,
            )
        )

    root = certificate(issuer, authority, True).sign(authority, hashes.SHA256())
    leaf = (
        certificate(
            x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "127.0.0.1")]), key, False
        )
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(authority, hashes.SHA256())
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.set_alpn_protocols(["http/1.1"])
    with os.fdopen(os.memfd_create("airm-relay"), "wb") as secret:
        secret.write(leaf.public_bytes(serialization.Encoding.PEM))
        secret.write(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        secret.flush()
        context.load_cert_chain(f"/proc/self/fd/{secret.fileno()}")
    return context, root.public_bytes(serialization.Encoding.PEM)
