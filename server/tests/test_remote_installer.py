"""Exercise the user-level installer on copies. No live desktop entries or system changes."""

import csv
import os
import subprocess
import zipfile
from pathlib import Path

import certifi
import pytest

from airm.common import Problem, digest
from airm.remote import installer as pc
from airm.remote import package


@pytest.fixture(scope="module")
def releases(tmp_path_factory):
    base = tmp_path_factory.mktemp("pack")
    source = package.sources()
    first, second = base / "one.pyz", base / "two.pyz"
    files = {**source, **package.dependencies()}
    key1 = package.pack(first, files)
    same = base / "repeat.pyz"
    assert package.pack(same, {**source, **package.dependencies()}) == key1
    assert digest(first.read_bytes()) == digest(same.read_bytes())
    files["web/dist/index.html"] += b"\n"
    key2 = package.pack(second, files)
    assert key1 != key2
    return (first, key1), (second, key2)


@pytest.fixture
def isolate(tmp_path, lab, monkeypatch):
    home = tmp_path / "fake"
    for name in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AIRM_HOME", str(lab.store.root))
    monkeypatch.setenv("HOME", str(home))
    root = pc.data_dir() / pc.APP
    pc.directory(root, private=True)
    return root


def test_strict_platform_payload(releases):
    first = releases[0][0]
    _, _, files = pc.read_archive(first)
    assert "server/airm/remote/_noise.so" in files
    assert "server/airm/remote/operator.py" not in files
    # The pinned public CA list is required by requests. Never include a test CA or device key.
    public_bundle = "server/.venv/lib/python3.14/site-packages/certifi/cacert.pem"
    prefix = f"{pc.ENV}/{package.SITE}/"
    for name, body in files.items():
        assert not {".agents", "tests", "__pycache__"}.intersection(Path(name).parts)
        if name.endswith(".dist-info/RECORD"):
            for row in csv.reader(body.decode().splitlines()):
                assert prefix + row[0] in files
    assert files.pop(public_bundle) == Path(certifi.where()).read_bytes()
    assert not any(
        p.lower().endswith(
            (".key", ".pyc", ".pem", ".crt", ".der", ".p12", ".pfx", ".sqlite3", ".log", ".env")
        )
        or "/pytest/" in p
        or "/wrangler/" in p
        for p in files
    )
    with zipfile.ZipFile(first) as source:
        assert all(info.date_time[:3] == (1980, 1, 1) for info in source.infolist())
    with pytest.raises(pc.Refused):
        pc.manifest(
            b'{"schema":1,"python":"3.14","platform":"linux-x86_64","files":{"../../other":"x"}}'
        )


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\\n"], ids=["lf", "crlf", "escaped"])
def test_no_embedded_example_key_can_enter_the_archive(tmp_path, newline):
    with pytest.raises(Problem, match="desktop_secret"):
        package.pack(
            tmp_path / "example.pyz",
            {"sample.py": b"-----BEGIN " + b"TEST PRIVATE KEY-----" + newline + b"example"},
        )
    assert not (tmp_path / "example.pyz").exists()


def test_packaged_training_config_without_installed_runtime(isolate, lab, releases):
    """Validate the same form as V1 before reporting a missing optional environment."""
    from airm import training
    from airm.common import decode, encode

    pc.install(isolate, releases[0][0])
    project = lab.path / "training"
    project.mkdir()
    for name in ("train.py", "synthetic.json"):
        (project / name).write_bytes((training.ROOT / name).read_bytes())
    spec = decode((training.ROOT / "project.example.json").read_bytes())
    spec["root"] = str(project)
    form = lab.path / "example.json"
    try:
        for rate, reason in [("0.02", "training_form"), ("0.01", "training_not_installed")]:
            spec["parameters"]["lr"][0] = rate
            form.write_text(encode(spec))
            check = subprocess.run(
                [isolate / pc.APP, "airm", "allow", form],
                check=False,
                capture_output=True,
                timeout=20,
            )
            assert check.returncode == 2 and check.stderr.rstrip().endswith(reason.encode())
        with lab.store.tx() as db:
            assert not db.execute("SELECT 1 FROM roots").fetchone()
            assert not db.execute("SELECT 1 FROM training_permits").fetchone()
    finally:
        pc.uninstall(isolate, pc.state(isolate))


def test_repeated_install_rollback_and_preserve_database(isolate, lab, releases):
    (first, a), (second, b) = releases
    root = isolate
    pc.install(root, first)
    menu = pc.shortcut(root)
    assert menu.exists() and not pc.shortcut(root, True).exists()
    assert pc.state(root)["home"] == str(lab.store.root)
    assert pc.install(root, first)["versions"] == [a]
    with lab.store.lock("maintenance", shared=True):
        with pytest.raises(pc.Refused):
            pc.install(root, second)
        with pytest.raises(pc.Refused):
            pc.uninstall(root, pc.state(root))
    assert pc.state(root)["active"] == a
    pc.install(root, second)
    info = pc.state(root)
    assert info["versions"] == [a, b] and info["previous"] == a
    pc.rollback(root, info)
    assert pc.state(root)["active"] == a
    pc.register(root, True)
    pc.uninstall(root, pc.state(root))
    assert not menu.exists() and not root.exists() and not pc.shortcut(root, True).exists()
    assert lab.pc.get("/me")["role"] == "admin"


def test_unknown_files_menu_edits_and_home_switch_all_stop(
    isolate, lab, releases, tmp_path, monkeypatch
):
    (first, a), (_, _) = releases
    root = isolate
    info = pc.install(root, first)
    other = root / "versions" / a / "unknown.txt"
    other.write_bytes(b"unrelated")
    with pytest.raises(pc.Refused):
        pc.uninstall(root, info)
    assert other.read_bytes() == b"unrelated" and lab.store.path.is_file()
    other.unlink()
    menu = pc.shortcut(root)
    menu.write_bytes(b"owned elsewhere")
    with pytest.raises(pc.Refused):
        pc.uninstall(root, info)
    assert menu.read_bytes() == b"owned elsewhere"
    menu.write_bytes(pc.icon(root))
    monkeypatch.setenv("AIRM_HOME", str(tmp_path / "wrong"))
    with pytest.raises(pc.Refused):
        pc.install(root, first)
    assert not (tmp_path / "wrong").exists()
    app = root / "versions" / a / "web/dist/sw.js"
    original = app.read_bytes()
    app.write_bytes(original + b" ")
    with pytest.raises(pc.Refused):
        pc.uninstall(root, info)
    assert app.exists() and lab.pc.get("/me")["role"] == "admin"
    app.write_bytes(original)
    pc.uninstall(root, info)


def test_noninteractive_first_secret_rejected(isolate, releases, tmp_path, monkeypatch):
    home = tmp_path / "fresh"
    monkeypatch.setenv("AIRM_HOME", str(home))
    pc.install(isolate, releases[0][0])
    result = subprocess.run(
        [isolate / pc.APP, "airm", "init"],
        capture_output=True,
        check=False,
        env=dict(os.environ, PATH="/usr/bin:/bin"),
        timeout=10,
    )
    assert result.returncode != 0 and not result.stdout and not home.exists()
    pc.uninstall(isolate, pc.state(isolate))
