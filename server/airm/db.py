"""Single local owner. Transaction exit is the only commit boundary."""

import fcntl
import os
import shutil
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .common import PLATFORM, Problem, Record, boot_id, decode, digest, now, require, uid

type DB = sqlite3.Connection
MIGRATIONS = sorted(Path(__file__).with_name("migrations").glob("[0-9][0-9][0-9]_*.sql"))
MIN_FREE = 32 * 1024 * 1024


def row_factory(cursor: sqlite3.Cursor, row: tuple) -> Record:
    return {
        column[0].removesuffix("_json"): decode(value)
        if column[0].endswith("_json") and value is not None
        else value
        for column, value in zip(cursor.description, row)
    }


def one(db: DB, sql: str, *args: object, code: str = "not_found", status: int = 404) -> Record:
    row = db.execute(sql, args).fetchone()
    if row is None:
        raise Problem(status, code)
    return row


def all_rows(db: DB, sql: str, *args: object) -> list[Record]:
    return db.execute(sql, args).fetchall()


def control(db: DB) -> Record:
    return one(db, "SELECT * FROM control WHERE singleton=1")


def seq(db: DB) -> int:
    return one(db, "SELECT coalesce(max(seq),0) AS n FROM changes")["n"]


def event(db: DB, kind: str, entity_id: str, version: int, project_id: str | None = None):
    db.execute(
        "INSERT INTO changes(kind,project_id,entity_id,version,occurred_at) VALUES(?,?,?,?,?)",
        (kind + ".changed", project_id, entity_id, version, now()),
    )
    if kind == "run":
        db.execute("UPDATE control SET queue_version=queue_version+1")


def expect(row: Record, expected: int, key: str = "version"):
    if row[key] != expected:
        raise Problem(409, "stale", current_version=row[key])


def available(path: Path, size: int = 0):
    require(shutil.disk_usage(path).free >= MIN_FREE + size, "low_space", 503)


def machine() -> str:
    return digest(Path("/etc/machine-id").read_bytes())


def overlaps(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def private_directory(root: Path, create: bool = False) -> None:
    require(
        root.is_absolute() and root.resolve() == root and not overlaps(PLATFORM, root),
        "unsafe_data_directory",
    )
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = root.stat()
    require(
        root.is_dir() and st.st_uid == os.getuid() and not st.st_mode & 0o077,
        "insecure_permissions",
    )
    # Network filesystems cannot provide the assumed SQLite locking model.
    mounts = [
        parts
        for line in Path("/proc/self/mountinfo").read_text().splitlines()
        if (parts := line.split()) and root.is_relative_to(parts[4].replace(r"\040", " "))
    ]
    mount = max(mounts, key=lambda x: len(x[4]))
    require(
        mount[mount.index("-") + 1] in ("ext4", "xfs", "btrfs", "tmpfs", "overlay", "zfs"),
        "local_disk_required",
    )


def version(db: DB) -> int:
    return one(db, "PRAGMA user_version")["user_version"]


def apply(db: DB, scripts: list[Path]) -> None:
    """Each numbered SQL file runs inside the caller's transaction, including DDL."""
    require(version(db) <= len(scripts), "future_schema", 503)
    for index, script in enumerate(scripts, 1):
        require(script.name.startswith(f"{index:03}_"), "migration_order", 503)
        if index <= version(db):
            continue
        statement = ""
        for line in script.read_text().splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                db.execute(statement)
                statement = ""
        require(not statement.strip(), "migration_incomplete", 503)
        db.execute(f"PRAGMA user_version={index}")
        if index == 1:
            db.execute(
                "INSERT INTO control(singleton,owner,generation,boot,host) VALUES(1,'local',?,?,?)",
                (uid(), boot_id(), machine()),
            )
    require(not db.execute("PRAGMA foreign_key_check").fetchall(), "broken_references", 503)


@dataclass(frozen=True)
class Store:
    root: Path

    @staticmethod
    def configured() -> Store:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        return Store(Path(os.environ.get("AIRM_HOME") or base / "airm").absolute())

    @property
    def path(self) -> Path:
        return self.root / "airm.sqlite3"

    @contextmanager
    def lock(self, name: str, shared: bool = False) -> Iterator[int]:
        private_directory(self.root)
        require(not (self.root / "READ_ONLY").exists(), "archive_read_only", 403)
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
        fd = os.open(self.root / (name + ".lock"), flags, 0o600)
        try:
            opened = os.fstat(fd)
            require(
                stat.S_ISREG(opened.st_mode)
                and opened.st_nlink == 1
                and opened.st_uid == os.getuid()
                and not opened.st_mode & 0o077,
                "unsafe_lock",
                503,
            )
            try:
                fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Problem(409, "already_running") from None
            yield fd
        finally:
            os.close(fd)

    def connect(self, create: bool = False) -> DB:
        private_directory(self.root)
        require(not (self.root / "READ_ONLY").exists(), "archive_read_only", 403)
        if self.path.exists() or self.path.is_symlink():
            st = self.path.lstat()
            require(
                self.path.is_file()
                and not self.path.is_symlink()
                and st.st_nlink == 1
                and st.st_uid == os.getuid()
                and not st.st_mode & 0o077,
                "unsafe_database",
                503,
            )
        else:
            require(create, "initialize_first", 503)
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        db = sqlite3.connect(
            self.path.as_uri() + "?mode=rw", uri=True, timeout=2, isolation_level=None
        )
        try:
            require(
                db.execute("PRAGMA application_id").fetchone()[0] == 0, "archive_read_only", 403
            )
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute("PRAGMA secure_delete=ON")
            require(
                db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
                and db.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
                and db.execute("PRAGMA synchronous").fetchone()[0] == 3,
                "sqlite_policy",
                503,
            )
            db.row_factory = row_factory
            return db
        except BaseException:
            db.close()
            raise

    @contextmanager
    def tx(self, write: bool = False, *, migrate: bool = False) -> Iterator[DB]:
        db = None
        try:
            db = self.connect(migrate)
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if not migrate:
                require(version(db) == len(MIGRATIONS), "migration_required", 503)
                require(control(db)["host"] == machine(), "host_changed", 503)
            yield db
            db.execute("COMMIT")
        except sqlite3.Error as exc:
            busy = getattr(exc, "sqlite_errorcode", 0) in (
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            )
            raise Problem(503, "busy" if busy else "storage_error") from exc
        except OSError as exc:
            raise Problem(503, "storage_error") from exc
        finally:
            if db is not None:
                db.close()  # an uncommitted transaction is rolled back

    def initialize(self, scripts: list[Path] | None = None) -> None:
        private_directory(self.root, True)
        available(self.root)
        with self.lock("maintenance"):
            for directory in ("work", "snapshots", "runs", "papers", "secrets"):
                private_directory(self.root / directory, True)
            with self.tx(True, migrate=True) as db:
                apply(db, scripts if scripts is not None else MIGRATIONS)
