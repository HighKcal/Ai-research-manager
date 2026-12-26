"""Pack the PC offline, from a clean source snapshot, compiled native module and V1 web build."""

import argparse
import csv
import io
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from ..common import PLATFORM, digest, encode, require
from ..db import private_directory
from ..files import read, root_handle, scan, sync_dir
from . import installer
from .bundle import ASSET

OPERATOR = {
    "deployment",
    "hosting",
    "operator",
    "package",
    "provider",
    "targets",
    "trial",
    "workers",
}
SITE = "lib/python3.14/site-packages"
PC = "server/airm"
ENTRY = PC + "/remote/installer.py"


def sources():
    result: dict[str, bytes] = {}
    with root_handle(PLATFORM) as root:
        for folder in ("", "remote/"):
            for path in (PLATFORM / PC / folder).glob("*.py"):
                if folder and path.stem in OPERATOR:
                    continue
                name = path.relative_to(PLATFORM).as_posix()
                result[name] = read(root, name)
        for path in (PLATFORM / PC / "migrations").glob("[0-9][0-9][0-9]_*.sql"):
            name = path.relative_to(PLATFORM).as_posix()
            result[name] = read(root, name)
        for name in (
            PC + "/remote/_noise.so",
            "server/pyproject.toml",
            "server/uv.lock",
            "configs/gpu_check.py",
            "configs/training/project.example.json",
            "configs/training/pyproject.toml",
            "configs/training/train.py",
            "configs/training/uv.lock",
            "configs/training/synthetic.json",
        ):
            result[name] = read(root, name, 4_000_000)
    with root_handle(PLATFORM / "web/dist") as root:
        names = scan(root, max_files=16)
        allow = {"index.html", "manifest.webmanifest", "sw.js"}
        require(
            len(names) == 8
            and allow <= set(names)
            and all(p in allow or ASSET.fullmatch(p) for p in names),
            "desktop_assets",
        )
        for p in names:
            result["web/dist/" + p] = read(root, p, 5_000_000)
    return result


def runtime(name: str) -> bool:
    path = Path(name)
    return (
        not name.endswith(".pyc")
        and not path.name.startswith("test_")
        and not {"tests", "test", "__pycache__", ".agents"}.intersection(path.parts)
    )


def installed_record(data: bytes, included: set[str]) -> bytes:
    # Generated CLI wrappers have temporary interpreter paths. Keep the RECORD
    # rows only for files installed with the PC, including license notices.
    lines = csv.reader(io.StringIO(data.decode(), newline=""))
    result = io.StringIO(newline="")
    writer = csv.writer(result, lineterminator="\n")
    for line in lines:
        require(len(line) == 3, "desktop_dependencies")
        if line[0] in included:
            writer.writerow(line)
    return result.getvalue().encode()


def dependencies():
    with tempfile.TemporaryDirectory(prefix="airm-pc-build-") as scratch:
        env = Path(scratch) / "runtime"
        subprocess.run(
            [
                "uv",
                "sync",
                "--locked",
                "--offline",
                "--no-dev",
                "--link-mode",
                "copy",
                "--python",
                str(installer.PYTHON),
            ],
            cwd=PLATFORM / "server",
            check=True,
            env=dict(
                os.environ,
                UV_PROJECT_ENVIRONMENT=str(env),
                UV_NO_CONFIG="1",
                UV_PYTHON_DOWNLOADS="never",
            ),
            capture_output=True,
            timeout=120,
        )
        with root_handle(env / SITE) as folder:
            files = {}
            included = {p for p in scan(folder, max_files=3500) if runtime(p)}
            for name in sorted(included):
                require(not name.endswith((".pth", "direct_url.json")), "desktop_dependencies")
                data = read(folder, name, 40_000_000)
                if name.lower().endswith((".pem", ".crt", ".key", ".der", ".p12", ".pfx")):
                    require(
                        name == "certifi/cacert.pem"
                        and b"PRIVATE KEY" not in data
                        and b"-----BEGIN CERTIFICATE-----" in data,
                        "desktop_certificates",
                    )
                if name.endswith(".dist-info/RECORD"):
                    data = installed_record(data, included)
                files[f"{installer.ENV}/{SITE}/{name}"] = data
        files[f"{installer.ENV}/pyvenv.cfg"] = (
            b"home = /usr/bin\ninclude-system-site-packages = false\nversion = 3.14\n"
        )
        return files


def pack(output: Path, files: dict[str, bytes]):
    private_directory(output.parent, True)
    require(not output.exists() and not output.is_symlink(), "destination_exists")
    require(all(str(PLATFORM).encode() not in data for data in files.values()), "build_path")
    # cryptography's SSH parser includes a quoted delimiter, without any key data.
    private_key = re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----(?:\s|\\[rn])")
    require(not any(private_key.search(data) for data in files.values()), "desktop_secret")
    launcher = files[ENTRY]
    index = encode(
        {
            "schema": 1,
            "python": "3.14",
            "platform": "linux-x86_64",
            "launcher": digest(launcher),
            "files": {k: digest(body) for k, body in files.items()},
        }
    ).encode()
    installer.manifest(index)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".airm-package-") as scratch:
        build = Path(scratch) / "AIRM-PC.pyz"
        with build.open("xb") as stream:
            stream.write(b"#!/usr/bin/python3.14 -IB\n")
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, body in sorted(
                    {**files, "__main__.py": launcher, installer.INDEX: index}.items()
                ):
                    info = zipfile.ZipInfo(name)
                    info.external_attr = 0o100600 << 16
                    archive.writestr(
                        info, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=5
                    )
            stream.flush()
            os.fsync(stream.fileno())
        require(installer.read_archive(build)[0] == index, "packaging_failure")
        build.chmod(0o700)
        os.link(build, output)
        sync_dir(output.parent)
    return digest(index)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="AIRM PC 오프라인 설치본 만들기")
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output.absolute()
    version = pack(path, {**sources(), **dependencies()})
    print("PC 판본", version)
    print("설치 파일 SHA-256", digest(path.read_bytes()), "·", path.stat().st_size, "바이트")


if __name__ == "__main__":
    main()
