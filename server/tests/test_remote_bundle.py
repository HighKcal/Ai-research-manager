"""Rebuild in distinct folders. Never authenticate, deploy or rely on a bundled trust root."""

import zlib

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from airm.common import Problem, decode
from airm.remote.bundle import INDEX, ROOM, SIGNATURE, Bundle, build, contents, gzip, headers

WEB = "https://airm-sample.web.app"
RELAY = "wss://room.user-example.workers.dev"
GEN = "1" * 32


@pytest.fixture(scope="module")
def release():
    return build(WEB, RELAY, GEN, local=False)


def test_separate_reproducible_outputs(tmp_path, release, monkeypatch):
    private = "private-build-value-must-not-ship"
    monkeypatch.setenv("VITE_NOT_PUBLIC", private)
    second = build(WEB, RELAY, GEN, local=False)
    signer = Ed25519PrivateKey.generate()
    key = signer.public_key()
    for name, item in (("first", release), ("second", second)):
        item.save(tmp_path / name, signer)
        assert Bundle.verify(tmp_path / name, key, local=False) == release
    files = contents(tmp_path / "first")
    assert files == contents(tmp_path / "second")
    assert len(release.public) == 11 and len(files) == 16
    assert all(
        s not in b
        for b in release.public.values()
        for s in (
            b"/api/v1/",
            b"PC_SHA256",
            b"localhost:",
            b"127.0.0.1:",
            b"PersonalRoom",
            b".map\n",
            private.encode(),
            b"/home/",
        )
    )
    assert all(zlib.decompress(gzip(b), 31) == b for b in release.public.values())
    hosting = decode(files["firebase.json"])["hosting"]
    assert hosting["site"] == "airm-sample" and hosting["public"] == "public"
    assert "rewrites" not in hosting and "redirects" not in hosting
    protected = headers(release.app)
    assert protected["Content-Security-Policy"].endswith("connect-src 'self' " + RELAY)
    assert "unsafe-inline" not in protected["Content-Security-Policy"]
    assert {h["key"]: h["value"] for h in hosting["headers"][0]["headers"]} == protected
    worker = decode(files["wrangler.json"])
    assert worker["name"] == "room" and worker["main"] == ROOM
    assert not worker["preview_urls"] and not worker["observability"]["enabled"]
    assert worker["migrations"] == [{"tag": "v1", "new_sqlite_classes": ["PersonalRoom"]}]
    assert worker["vars"] == {"APP_ORIGIN": WEB, "RELEASE": release.app.release}
    assert "PC_SHA256" not in worker["vars"]
    assert signer.private_bytes_raw() not in b"".join(files.values())
    assert decode(files[INDEX]) == release.inventory()
    assert release.inventory()["gzip_bytes"] < release.inventory()["public_bytes"] < 5_000_000
    assert build(WEB, RELAY, "2" * 32, local=False).app.release != release.app.release


@pytest.mark.parametrize(
    "file",
    [
        ROOM,
        INDEX,
        SIGNATURE,
        "firebase.json",
        "wrangler.json",
        "public/index.html",
        "public/sw.js",
        "public/source.js.map",
    ],
)
def test_modified_or_injected_file_is_never_approved(tmp_path, release, file):
    folder = tmp_path / "out"
    signer = Ed25519PrivateKey.generate()
    release.save(folder, signer)
    with (folder / file).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(Problem):
        Bundle.verify(folder, signer.public_key(), local=False)


def test_root_and_environment_are_independent(tmp_path, release):
    signer = Ed25519PrivateKey.generate()
    path = tmp_path / "signed"
    release.save(path, signer)
    with pytest.raises(Problem, match="untrusted_release"):
        Bundle.verify(path, Ed25519PrivateKey.generate().public_key(), local=False)
    with pytest.raises(FileExistsError):
        release.save(path, signer)
    with pytest.raises(Problem, match="remote_mode"):
        Bundle.verify(path, signer.public_key(), local=True)
    local = build("https://localhost:41455", "wss://127.0.0.1:41456", GEN, local=True)
    folder = tmp_path / "local"
    local.save(folder, signer)
    assert not (folder / "wrangler.json").exists() and not (folder / "firebase.json").exists()
    assert Bundle.verify(folder, signer.public_key(), local=True) == local
    with pytest.raises(Problem, match="remote_mode"):
        Bundle.verify(folder, signer.public_key(), local=False)
    with pytest.raises(Problem):
        build(WEB, RELAY, GEN, local=True)
    with pytest.raises(Problem):
        build(WEB + "#unexpected", RELAY, GEN, local=False)
    with pytest.raises(Problem):
        build(WEB, RELAY, "abc", local=False)
    (path / ROOM).unlink()
    (path / ROOM).symlink_to(folder / ROOM)
    with pytest.raises((OSError, Problem)):
        Bundle.verify(path, signer.public_key(), local=False)
