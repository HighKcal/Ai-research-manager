"""Files supplied by the local operator, never through HTTP or project inputs."""

import os
from pathlib import Path

from .common import Problem, Record, decode, require
from .db import Store, private_directory
from .files import beneath, read_fd, root_handle, sync_dir


def local_file(store: Store, name: str, limit: int = 65536) -> bytes:
    folder = store.root / "secrets"
    private_directory(folder)
    with root_handle(folder) as root, beneath(root, name) as fd:
        st = os.fstat(fd)
        require(st.st_uid == os.getuid() and st.st_mode & 0o077 == 0, "private_file_required", 403)
        return read_fd(fd, limit)


def setting(store: Store, name: str, code: str) -> Record:
    try:
        item = decode(local_file(store, name + ".json"))
        if isinstance(item, dict) and item.get("enabled") is True:
            return item
    except FileNotFoundError:
        pass
    except Problem as exc:
        if exc.code != "path_missing":
            raise Problem(403, code + "_invalid") from None
    except ValueError, OSError:
        raise Problem(403, code + "_invalid") from None
    raise Problem(403, code)


def create_secret(path: Path, data: bytes):
    private_directory(path.parent)
    try:
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        raise Problem(409, "already_configured") from None
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    sync_dir(path.parent)
