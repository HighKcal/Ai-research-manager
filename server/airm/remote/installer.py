"""Standard-library only. The same entry point runs in the zipapp and as the installed launcher."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

PYTHON = Path("/usr/bin/python3.14")
APP = "airm-pc"
ENV = Path("server/.venv")
RUNTIME = ENV / "bin/python3.14"
NAME = "airm-personal-pc.desktop"
LIMIT = 160 * 1024**2
INDEX = "manifest.json"


class Refused(Exception):
    pass


def check(condition: object, message="설치 파일과 소유권을 확인하세요."):
    if not condition:
        raise Refused(message)


def sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def directory(path: Path, *, private=False):
    check(path.is_absolute() and path.resolve() == path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    state = path.stat()
    check(state.st_uid == os.getuid() and not state.st_mode & (0o077 if private else 0o022))


def data_dir():
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")


def config_dir():
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def blob(path: Path) -> bytes:
    st = path.lstat()
    check(
        stat.S_ISREG(st.st_mode)
        and st.st_uid == os.getuid()
        and st.st_nlink == 1
        and st.st_size <= LIMIT
        and not st.st_mode & 0o022
    )
    return path.read_bytes()


def sync(path: Path):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def put(path: Path, body: bytes, *, executable=False):
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
            if executable:
                os.fchmod(fd, 0o700)
            stream.flush()
            os.fsync(fd)
        os.replace(tmp, path)
        sync(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def manifest(index: bytes):
    entries = json.loads(index)
    check(
        entries["schema"] == 1
        and entries["python"] == "3.14"
        and entries["platform"] == "linux-x86_64"
    )
    files = entries["files"]
    check(
        isinstance(files, dict)
        and 0 < len(files) <= 4000
        and {
            "web/dist/index.html",
            "server/airm/remote/_noise.so",
            "server/airm/remote/desktop.py",
            "server/airm/__main__.py",
            "server/.venv/pyvenv.cfg",
        }
        <= files.keys()
    )
    for name, value in files.items():
        path = PurePosixPath(name)
        check(
            name == str(path)
            and name.startswith(("server/", "web/", "configs/"))
            and ".." not in path.parts
            and "\\" not in name
            and not path.is_absolute()
            and name != str(RUNTIME)
            and re.fullmatch("[a-f0-9]{64}", value)
        )
    return files


def read_archive(source: Path):
    with zipfile.ZipFile(source) as archive:
        check(sum(info.file_size for info in archive.infolist()) <= LIMIT)
        index = archive.read(INDEX)
        paths = manifest(index)
        names = archive.namelist()
        check(len(set(names)) == len(names) and set(names) == set(paths) | {INDEX, "__main__.py"})
        launcher = archive.read("__main__.py")
        check(sha(launcher) == json.loads(index)["launcher"])
        result = {}
        for name, expected in paths.items():
            raw = archive.read(name)
            check(sha(raw) == expected)
            result[name] = raw
        return index, launcher, result


def verify_version(path: Path, identifier: str):
    check(re.fullmatch("[a-f0-9]{64}", identifier) and path.resolve() == path)
    index = blob(path / INDEX)
    check(sha(index) == identifier)
    files = manifest(index)
    allowed = set(files) | {INDEX, str(RUNTIME)}
    folders = {str(parent) for name in allowed for parent in PurePosixPath(name).parents}
    for folder, sub, items in os.walk(path, onerror=fail_walk):
        directory_path = Path(folder)
        for name in sub:
            child = directory_path / name
            check(not child.is_symlink() and str(child.relative_to(path)) in folders)
        for name in items:
            check(str((directory_path / name).relative_to(path)) in allowed)
    check((path / RUNTIME).is_symlink() and (path / RUNTIME).readlink() == PYTHON)
    for name, expected in files.items():
        check(
            sha(blob(path / name)) == expected, "설치본 파일이 변경되었습니다. 덮어쓰지 않습니다."
        )


def fail_walk(error: OSError):
    raise error


def state(root: Path):
    directory(root, private=True)
    result = json.loads(blob(root / "state.json"))
    check(
        result["format"] == 1
        and result["active"] in result["versions"]
        and all(re.fullmatch("[a-f0-9]{64}", v) for v in result["versions"])
        and len(result["versions"]) == len(set(result["versions"]))
        and (not result["previous"] or result["previous"] in result["versions"])
    )
    check(sha(blob(root / APP)) == result["launcher"])
    home = Path(result["home"])
    check(
        home.is_absolute()
        and home.resolve() == home
        and not home.is_relative_to(root)
        and not root.is_relative_to(home)
    )
    return result


def save(root: Path, info: dict):
    put(root / "state.json", json.dumps(info, sort_keys=True).encode())


def icon(root: Path, automatic=False):
    launcher = str(root / APP)
    check(not any(c in launcher for c in ('"', "%", "\n", "\r", "\\", "`", "$")))
    body = "[Desktop Entry]\nType=Application\nName=AIRM PC\nTerminal=false\nCategories=Science;\n"
    body += f'Exec="{launcher}" start' + (" --background" if automatic else "") + "\n"
    if not automatic:
        body += (
            "Actions=Retry;Stop;\n"
            "\n[Desktop Action Retry]\nName=원격 다시 연결\n" + f'Exec="{launcher}" retry\n'
            "\n[Desktop Action Stop]\nName=PC 화면과 연결 종료\n" + f'Exec="{launcher}" stop\n'
        )
    return body.encode()


def shortcut(root: Path, automatic=False):
    path = (config_dir() / "autostart" if automatic else data_dir() / "applications") / NAME
    check(path.is_absolute() and path.resolve() == path)
    if path.exists():
        check(blob(path) == icon(root, automatic), "기존 실행 메뉴가 다릅니다. 변경하지 않습니다.")
    return path


def register(root: Path, automatic=False):
    path = shortcut(root, automatic)
    directory(path.parent)
    put(path, icon(root, automatic))


@contextlib.contextmanager
def offline(home: Path):
    if not (home / "airm.sqlite3").exists():
        yield
        return
    directory(home, private=True)
    fd = os.open(home / "maintenance.lock", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        check(stat.S_ISREG(os.fstat(fd).st_mode))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused("PC 화면·연결과 작업자가 종료된 뒤 진행하세요.") from None
        yield
    finally:
        os.close(fd)


def environment(home: Path):
    return dict(os.environ, AIRM_HOME=str(home), PYTHONDONTWRITEBYTECODE="1")


def probe(path: Path, home: Path):
    script = """from airm.remote import desktop, _noise
from airm.db import Store
store=Store.configured()
if store.path.exists():
    with store.tx():
        pass
"""
    result = subprocess.run(
        [path / RUNTIME, "-BEs", "-c", script],
        cwd=path / "server",
        env=environment(home),
        capture_output=True,
        check=False,
        timeout=20,
    )
    check(
        result.returncode == 0,
        "PC 실행 환경 또는 DB 버전을 확인하세요. 기존 DB는 자동 이관하지 않습니다.",
    )


def stage(root: Path, index: bytes, files: dict[str, bytes], home: Path):
    versions = root / "versions"
    directory(versions, private=True)
    version = sha(index)
    release = versions / version
    if not release.exists():
        with tempfile.TemporaryDirectory(dir=versions, prefix=".install-") as temporary:
            staging = Path(temporary) / "build"
            for name, data in {**files, INDEX: index}.items():
                path = staging / name
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with path.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            (staging / RUNTIME).parent.mkdir(mode=0o700)
            (staging / RUNTIME).symlink_to(PYTHON)
            for folder, _, _ in os.walk(staging, topdown=False):
                sync(Path(folder))
            verify_version(staging, version)
            probe(staging, home)
            os.rename(staging, release)
            sync(versions)
    verify_version(release, version)
    probe(release, home)
    return version


# The menu path stays fixed. One state file switches both the launcher and the runtime.
START = b"""#!/usr/bin/python3.14 -IB
import hashlib,json,os,pathlib,re,sys
def digest(data):
    return hashlib.sha256(data).hexdigest()
root=pathlib.Path(__file__).resolve().parent
active=json.loads((root/"state.json").read_bytes())["active"]
if not re.fullmatch("[0-9a-f]{64}",active): sys.exit("AIRM state")
release=root/"versions"/active
index=(release/"manifest.json").read_bytes()
entry="server/airm/remote/installer.py"
if digest(index)!=active or digest((release/entry).read_bytes())!=json.loads(index)["files"][entry]:
    sys.exit("AIRM version")
os.execv("/usr/bin/python3.14",["/usr/bin/python3.14","-IB",str(release/entry),*sys.argv[1:]])
"""


def install(root: Path, archive: Path):
    index, launcher, files = read_archive(archive)
    check(launcher == files["server/airm/remote/installer.py"])
    shortcut(root)
    if (root / "state.json").exists():
        info = state(root)
        home = Path(info["home"])
        check(
            not os.environ.get("AIRM_HOME") or Path(os.environ["AIRM_HOME"]).absolute() == home,
            "다른 PC 자료 경로가 지정되었습니다.",
        )
        check(info["launcher"] == sha(START))
    else:
        check(not set(root.iterdir()) - {root / "versions", root / APP})
        if (root / APP).exists():
            check(blob(root / APP) == START)
        home = Path(os.environ.get("AIRM_HOME") or data_dir() / "airm").absolute()
        check(
            home.resolve() == home
            and not home.is_relative_to(root)
            and not root.is_relative_to(home)
        )
        info = {
            "format": 1,
            "active": None,
            "previous": None,
            "home": str(home),
            "launcher": sha(START),
            "versions": [],
        }
    with offline(home):
        release = stage(root, index, files, home)
        if info["active"] != release:
            info["previous"], info["active"] = info["active"], release
        if release not in info["versions"]:
            info["versions"].append(release)
        if not (root / APP).exists():
            put(root / APP, START, executable=True)
        save(root, info)
        register(root)
    print(
        "PC 설치 완료 ·",
        release[:12],
        "· 자동 시작",
        "등록됨" if shortcut(root, True).exists() else "꺼짐",
        flush=True,
    )
    return info


def uninstall(root: Path, info: dict):
    home = Path(info["home"])
    with offline(home):
        check(
            not any(
                (home / "secrets" / n).exists() for n in ("remote.json", "remote-pending.json")
            ),
            "PC 원격 차단과 연결 자격 제거를 먼저 마치세요.",
        )
        menu, auto = shortcut(root), shortcut(root, True)
        check({p.name for p in root.iterdir()} == {APP, "versions", "state.json"})
        versions = root / "versions"
        check(
            versions.resolve() == versions
            and {p.name for p in versions.iterdir()} == set(info["versions"])
        )
        for identifier in info["versions"]:
            verify_version(versions / identifier, identifier)
        for path in (menu, auto):
            if path.exists():
                path.unlink()
                sync(path.parent)
        for identifier in info["versions"]:
            shutil.rmtree(versions / identifier)
        versions.rmdir()
        (root / APP).unlink()
        (root / "state.json").unlink()
        root.rmdir()
        sync(root.parent)
    print("PC 설치본과 실행 메뉴 제거 완료 · 사용자 DB와 연구 자료는 유지합니다.")


def rollback(root: Path, info: dict):
    check(info["previous"], "직전 PC 설치본이 없습니다.")
    with offline(Path(info["home"])):
        previous = info["previous"]
        release = root / "versions" / previous
        verify_version(release, previous)
        probe(release, Path(info["home"]))
        info["active"], info["previous"] = previous, info["active"]
        save(root, info)
    print("PC 코드 원복 완료 ·", previous[:12])


def launch(root: Path, info: dict, args: list[str]):
    release = root / "versions" / info["active"]
    verify_version(release, info["active"])
    home = Path(info["home"])
    if not args:
        args = ["start"]
    if args[0] == "airm":
        args = args[1:]
        module = "airm"
        if args and args[0] in ("init", "device"):
            check(sys.stdout.isatty(), "로그인 비밀은 사용자 터미널에만 표시합니다.")
    else:
        module = "airm.remote.desktop"
    os.chdir(release / "server")
    executable = str(release / RUNTIME)
    os.execve(executable, [executable, "-BEs", "-m", module, *args], environment(home))


def initialize(root: Path, info: dict):
    home = Path(info["home"])
    if (home / "airm.sqlite3").exists():
        return
    check(sys.stdout.isatty(), "PC 터미널에서 airm-pc airm init을 한 번 실행하세요.")
    release = root / "versions" / info["active"]
    subprocess.run(
        [release / RUNTIME, "-BEs", "-m", "airm", "init"],
        check=True,
        cwd=release / "server",
        env=environment(home),
    )


def main():
    os.umask(0o077)
    check(
        sys.version_info[:2] == (3, 14)
        and sys.platform == "linux"
        and platform.machine() == "x86_64"
        and PYTHON.is_file(),
        "Ubuntu x86_64와 /usr/bin/python3.14가 필요합니다.",
    )
    archive = Path(sys.argv[0]).absolute()
    opts = None
    if zipfile.is_zipfile(archive):
        parser = argparse.ArgumentParser(prog="AIRM-PC.pyz")
        parser.add_argument("action", choices=["verify", "install"])
        parser.add_argument(
            "--init", action="store_true", help="비어 있는 PC 자료 경로에서 최초 로그인 준비"
        )
        parser.add_argument("--open", action="store_true", help="등록한 PC 화면 열기")
        opts = parser.parse_args()
        if opts.action == "verify":
            index, _, _ = read_archive(archive)
            print("설치본 내용 확인 완료 ·", sha(index))
            return
        root = data_dir() / APP
    else:
        path = Path(__file__).resolve()
        check(
            path.parents[4].name == "versions"
            and re.fullmatch("[a-f0-9]{64}", path.parents[3].name)
        )
        root = path.parents[5]
    directory(root, private=True)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opts is not None:
            info = install(root, archive)
            if opts.init:
                initialize(root, info)
            if not opts.open:
                if not (Path(info["home"]) / "airm.sqlite3").exists():
                    print("최초 설정 ·", root / APP, "airm init")
                return
            command = ["start"]
        else:
            info = state(root)
            command = sys.argv[1:]
            match command:
                case ["uninstall"]:
                    uninstall(root, info)
                    return
                case ["rollback"]:
                    rollback(root, info)
                    return
                case ["autostart", "on" | "off"]:
                    if command[1] == "on":
                        check(
                            (Path(info["home"]) / "airm.sqlite3").is_file(),
                            "최초 PC 설정을 마치세요.",
                        )
                        register(root, True)
                    else:
                        shortcut(root, True).unlink(missing_ok=True)
                    print("PC 로그인 시 시작 ·", command[1])
                    return
        launch(root, info, command)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except Refused as exc:
        sys.exit(str(exc))
    except OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile, subprocess.SubprocessError:
        sys.exit("설치 경로·권한·실행 중인 PC와 파일 무결성을 확인하세요.")
