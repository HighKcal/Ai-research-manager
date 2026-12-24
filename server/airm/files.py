"""Handle-relative reads. The root and each chosen file are opened exactly once per capture."""

import ctypes
import errno
import hashlib
import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from .common import Problem, Record, digest, require
from .db import available

_LIBC = ctypes.CDLL(None, use_errno=True)
# Linux x86_64 openat2(2), available since 5.6.
_OPENAT2 = 437
_NO_XDEV, _NO_SYMLINKS, _BENEATH = 0x01, 0x04, 0x08
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
_FILE = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOCTTY
MAX_SOURCE = 4 * 1024 * 1024
MAX_INPUT = 128 * 1024 * 1024


def relative(name: str, directory: bool = False) -> str:
    path = PurePosixPath(name)
    require(
        bool(name)
        and len(name) <= 1024
        and name == path.as_posix()
        and not path.is_absolute()
        and ".." not in path.parts
        and (directory or name != ".")
        and not any(ord(c) < 32 or c in "\\\x7f" for c in name),
        "unsafe_path",
    )
    return name


def _open(fd: int, path: str, flags: int, resolve: int) -> int:
    how = (ctypes.c_uint64 * 3)(flags, 0, resolve)
    child = _LIBC.syscall(_OPENAT2, fd, os.fsencode(path), ctypes.byref(how), ctypes.sizeof(how))
    if child < 0:
        if ctypes.get_errno() == errno.ENOENT:
            raise FileNotFoundError
        raise Problem(409, "unsafe_path")
    return child


@contextmanager
def root_handle(root: Path) -> Iterator[int]:
    require(root.is_absolute() and ".." not in root.parts, "unsafe_root")
    try:
        fd = _open(-100, str(root), _DIR, _NO_SYMLINKS)
        try:
            yield fd
        finally:
            os.close(fd)
    except FileNotFoundError:
        raise Problem(409, "path_missing") from None


@contextmanager
def beneath(fd: int, name: str, *, directory: bool = False, package: bool = False) -> Iterator[int]:
    child = _open(
        fd,
        relative(name, directory),
        _DIR if directory else _FILE,
        _BENEATH | _NO_XDEV | _NO_SYMLINKS,
    )
    try:
        st = os.fstat(child)
        if not directory:
            require(
                stat.S_ISREG(st.st_mode) and (st.st_nlink == 1 or package and st.st_nlink > 1),
                "unsafe_file",
                409,
            )
        yield child
    finally:
        os.close(child)


def identity(fd: int) -> list[int]:
    st = os.fstat(fd)
    info = Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
    mount = next(int(line.split()[1]) for line in info if line.startswith("mnt_id:"))
    return [st.st_dev, st.st_ino, mount]


def read_fd(fd: int, limit: int = MAX_SOURCE, offset: int = 0, chunk: bool = False) -> bytes:
    before = os.fstat(fd)
    require(chunk or before.st_size <= limit, "file_too_large", 409)
    data = os.pread(fd, limit, offset)
    after = os.fstat(fd)
    require(
        after.st_nlink == 1
        and (
            chunk
            or (
                len(data) == before.st_size == after.st_size
                and before.st_ctime_ns == after.st_ctime_ns
            )
        ),
        "file_changed",
        409,
    )
    return data


def read(fd: int, name: str, limit: int = MAX_SOURCE) -> bytes:
    with beneath(fd, name) as child:
        return read_fd(child, limit)


def optional(fd: int, name: str, limit: int = MAX_SOURCE) -> bytes | None:
    try:
        return read(fd, name, limit)
    except FileNotFoundError:
        return None


def scan(fd: int, prefix: str = "", *, max_files: int | None = 512, depth: int = 0) -> list[str]:
    require(depth < 24, "too_deep", 409)
    items = []
    for name in sorted(os.listdir(fd)):
        require(max_files is None or len(items) < max_files, "too_many_files", 409)
        path = prefix + relative(name)
        if stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
            with beneath(fd, name, directory=True) as sub:
                items.extend(
                    scan(
                        sub,
                        path + "/",
                        max_files=None if max_files is None else max_files - len(items),
                        depth=depth + 1,
                    )
                )
        else:
            with beneath(fd, name):
                items.append(path)
    return items


def stream_hash(item: int, output: BinaryIO | None = None, *, package: bool = False) -> str:
    """Hash an open regular file from offset zero, optionally copying the very same bytes."""
    before = os.fstat(item)
    hash_ = hashlib.sha256()
    total = 0
    while data := os.pread(item, 1024 * 1024, total):
        total += len(data)
        require(total <= before.st_size, "file_changed", 409)
        hash_.update(data)
        if output is not None:
            output.write(data)
    after = os.fstat(item)
    require(
        (after.st_nlink == 1 or package and output is None and after.st_nlink > 1)
        and after.st_nlink == before.st_nlink
        and before.st_size == total == after.st_size
        and before.st_ctime_ns == after.st_ctime_ns,
        "file_changed",
        409,
    )
    return hash_.hexdigest()


def copy_file(root: Path, name: str, destination: Path | None = None) -> str:
    """Use only private, newly created destination trees. Never follow an attachment link."""
    with root_handle(root) as fd, beneath(fd, name) as item:
        if destination is None:
            return stream_hash(item)
        available(destination, os.fstat(item).st_size)
        target = destination / relative(name)
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp, path = tempfile.mkstemp(dir=target.parent, prefix=".copy-")
        try:
            with os.fdopen(tmp, "wb") as output:
                result = stream_hash(item, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(path, target)
            return result
        finally:
            Path(path).unlink(missing_ok=True)


def hash_tree(path: Path, *, large: bool = False) -> Record:
    with root_handle(path) as root:
        if large:
            result = {}
            for name in scan(root, max_files=None):
                with beneath(root, name) as fd:
                    result[name] = stream_hash(fd)
            return result
        return {name: digest(read(root, name, MAX_INPUT)) for name in scan(root)}


def sync_dir(folder: Path):
    with root_handle(folder) as fd:
        os.fsync(fd)


def atomic(path: Path, data: bytes) -> str:
    """For private, caller-owned directories only. Never replace original research files."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    available(path.parent, len(data))
    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    sync_dir(path.parent)
    return digest(data)


def materialize(root: Path, files: dict[str, bytes]) -> None:
    available(root.parent, sum(map(len, files.values())))
    root.mkdir(mode=0o700)
    for name, data in files.items():
        atomic(root / relative(name), data)
    for folder, _, _ in os.walk(root, topdown=False):
        sync_dir(Path(folder))
    sync_dir(root.parent)
