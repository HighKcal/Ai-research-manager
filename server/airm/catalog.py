"""PC-owned project specifications. Untrusted clients can select IDs, never executables."""

import difflib
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import research as programs
from . import training
from .common import PLATFORM, Problem, Record, digest, encode, fingerprint, now, require, uid
from .db import DB, Store, all_rows, control, event, one, overlaps
from .files import (
    MAX_INPUT,
    beneath,
    copy_file,
    hash_tree,
    identity,
    materialize,
    optional,
    read,
    relative,
    root_handle,
    scan,
    sync_dir,
)
from .isolate import PYTHON


class Input(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Evaluation(Input):
    metric: str = Field(default="loss", pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
    definition: str = Field(default="1", min_length=1, max_length=128)
    unit: str = Field(default="loss", min_length=1, max_length=32)
    denominator: int = Field(default=100, ge=1, le=10**12)
    aggregation: str = Field(default="mean", min_length=1, max_length=64)
    interval: str = Field(default="full", min_length=1, max_length=64)
    direction: Literal["lower", "higher"] = "lower"
    source: Literal["measured", "simulated"] = "simulated"


def selected_file(name: str):
    p = PurePosixPath(relative(name))
    require(
        not any(
            x.startswith(".")
            or x.lower()
            in {
                "node_modules",
                "__pycache__",
                "credentials",
                "secrets",
                "hooks",
                "config.toml",
                "id_rsa",
                "id_ed25519",
                "auth.json",
                "credentials.json",
            }
            for x in p.parts
        )
        and p.suffix.lower() not in {".pem", ".key", ".p12", ".pfx", ".env", ".sqlite3", ".db"},
        "protected_file",
    )


class Specification(Input):
    name: str = Field(min_length=1, max_length=80)
    root: str
    cwd: str = "."
    files: list[str] = Field(min_length=1)
    entry: str | None = None
    parameters: dict[str, list[programs.LiteralValue]] = Field(default_factory=dict)
    data: list[str] = Field(default_factory=list)
    dataset: str = Field(default="no-data", min_length=1, max_length=128)
    split: str = Field(default="validation", min_length=1, max_length=128)
    required_outputs: list[str] = Field(default_factory=list)
    evaluation: Evaluation = Field(default_factory=Evaluation)
    simulation: bool = False
    training: Literal["cpu", "cuda"] | None = None
    gpu_uuid: str | None = Field(default=None, pattern=r"^GPU-[A-Fa-f0-9-]{36}$")
    min_vram_mib: int = Field(default=512, ge=0, le=programs.MAX_INTEGER)
    research: programs.Form | None = None

    @model_validator(mode="after")
    def check_paths(self):
        relative(self.cwd, True)
        if self.research is None:
            require(
                len(self.files) <= 128
                and len(self.parameters) <= 24
                and len(self.data) <= 64
                and len(self.required_outputs) <= 32
                and 64 <= self.min_vram_mib <= 8192,
                "invalid_form",
            )
        else:
            if "min_vram_mib" not in self.model_fields_set:
                self.min_vram_mib = 0
            programs.validate_settings(self.model_dump())
        require(len(set(self.files + self.data)) == len(self.files + self.data), "duplicate_file")
        folder = [] if self.cwd == "." else [self.cwd]
        for name in self.files + self.data + self.required_outputs + folder:
            selected_file(name)
        require(
            self.entry is None
            or (
                self.entry in self.files
                and self.entry.endswith(".py")
                and PurePosixPath(self.entry).is_relative_to(self.cwd)
            ),
            "invalid_entry",
        )
        for key, options in self.parameters.items():
            if self.research:
                require(
                    re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.-]*", key)
                    and key != "seed"
                    and options
                    and len(set(options)) == len(set(map(str, options))) == len(options)
                    and all(
                        "\0" not in x if isinstance(x, str) else abs(x) <= programs.MAX_INTEGER
                        for x in options
                    ),
                    "invalid_parameters",
                )
                continue
            require(
                re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key)
                and key != "seed"
                and 1 <= len(options) <= 128
                and len(set(options)) == len(set(map(str, options))) == len(options)
                and all(
                    re.fullmatch(r"[a-zA-Z0-9_+.][a-zA-Z0-9._+-]{0,63}", o)
                    if isinstance(o, str)
                    else abs(o) <= 2**53 - 1
                    for o in options
                ),
                "invalid_parameters",
            )
        return self


def source_paths(spec: Record) -> list[str]:
    names = set()
    for location in [
        PurePosixPath(spec["cwd"]),
        *(PurePosixPath(n).parent for n in spec["files"] + spec["data"]),
    ]:
        for folder in (location, *location.parents):
            names.add(str(folder / "AGENTS.md"))
    return sorted(names)


def check_root(store: Store, spec: Record):
    root = Path(spec["root"])
    require(
        root.is_absolute()
        and root.resolve() == root
        and root != Path.home()
        and not overlaps(root, store.root)
        and not overlaps(root, PLATFORM),
        "unsafe_root",
    )
    require(
        not any(
            overlaps(root, Path.home() / name)
            for name in (".ssh", ".gnupg", ".codex", ".config", ".local/share/airm")
        ),
        "protected_root",
    )


def git(fd: int, *args: str) -> bytes:
    """Read objects/index only. No checkout, hooks, filters, external diff or writes."""
    command = [
        "/usr/bin/git",
        "--no-replace-objects",
        "--no-lazy-fetch",
        "--literal-pathspecs",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=/dev/null",
        "--git-dir=./.git",
        "--work-tree=.",
        *args,
    ]
    try:
        return subprocess.run(
            command,
            cwd=f"/proc/self/fd/{fd}",
            pass_fds=(fd,),
            env={
                "PATH": "/usr/bin",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_ALLOW_PROTOCOL": "",
            },
            capture_output=True,
            check=True,
            timeout=4,
        ).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        raise Problem(409, "git_unavailable") from exc


def branch(fd: int) -> str | None:
    try:
        with beneath(fd, ".git", directory=True) as dot:
            head = read(dot, "HEAD", 512).decode().strip()
            if head.startswith("ref: refs/heads/"):
                return head[16:]
            require(re.fullmatch(r"[a-f0-9]{40,64}", head), "unsupported_git", 409)
            return "detached:" + head
    except FileNotFoundError:
        require(".git" not in os.listdir(fd), "unsupported_git", 409)
        return None


def difference(before: bytes, after: bytes, name: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.decode().splitlines(True),
            after.decode().splitlines(True),
            "a/" + name,
            "b/" + name,
        )
    )


def git_manifest(root: int, source: dict[str, bytes], ref: str | None) -> Record:
    if ref is None:
        return {"commit": None, "changes": {}, "git": False}
    history = git(root, "rev-list", "--max-count=1", "--all").strip()
    commit = git(root, "rev-parse", "--verify", "HEAD").decode().strip() if history else None

    def index(args: list[str]) -> dict[str, str]:
        rows = git(root, *args, "--", *source).split(b"\0")
        values = {}
        for row in filter(None, rows):
            info, path = row.split(b"\t", 1)
            parts = info.decode().split()
            require(
                parts[0] in ("100644", "100755")
                and parts[-1] in ("0", parts[2])
                and (parts[1] == "blob" or parts[2] == "0"),
                "git_conflict",
                409,
            )
            values[path.decode()] = parts[2] if parts[1] == "blob" else parts[1]
        return values

    old = index(["ls-tree", "-r", "-z", "HEAD"]) if commit else {}
    staged = index(["ls-files", "--stage", "-z"])
    changes = {}

    def blob(key: str | None) -> bytes:
        if key is None:
            return b""
        require(int(git(root, "cat-file", "-s", key)) <= 4194304, "file_too_large", 409)
        return git(root, "cat-file", "blob", key)

    for name, value in source.items():
        before, after = old.get(name), staged.get(name)
        entry = {}
        if before != after:
            entry["staged"] = difference(blob(before), blob(after), name)
        if after is None:
            entry["untracked"] = digest(value)
        elif (current := blob(after)) != value:
            entry["unstaged"] = difference(current, value, name)
        if entry:
            changes[name] = {**entry, "base_blob": before, "index_blob": after}
    return {"commit": commit, "changes": changes, "git": True}


def proof_at(fd: int, spec: Record) -> tuple[Record, dict[str, bytes]]:
    with beneath(fd, spec["cwd"], directory=True) as work:
        cwd_id = identity(work)
    instructions = {}
    for name in source_paths(spec):
        data = optional(fd, name)
        if data is not None:
            instructions[name] = data
    extra = {}
    if spec.get("research"):
        external = {}
        for alias, location in spec["research"]["inputs"].items():
            with root_handle(Path(location)) as folder:
                external[alias] = identity(folder)
        extra["inputs"] = external
    return {
        **extra,
        "root": identity(fd),
        "cwd": cwd_id,
        "branch": branch(fd),
        "instructions": {n: digest(d) for n, d in instructions.items()},
    }, instructions


def verify_root(row: Record) -> None:
    with root_handle(Path(row["spec"]["root"])) as root:
        proof, _ = proof_at(root, row["spec"])
        require(proof == row["proof"], "registration_changed", 409)
        # An allowed name can turn into a link, mount or directory between requests.
        # Content changes are handled separately by revision capture and run preflight.
        for name in row["spec"]["files"] + row["spec"]["data"]:
            with beneath(root, name):
                pass


def research_data(spec: Record, destination: Path | None = None) -> Record:
    """Handle both individual project files and PC-selected external datasets."""
    files = {}
    if destination:
        destination.mkdir(mode=0o700)
    for name in spec["data"]:
        files["data/" + name] = copy_file(Path(spec["root"]), name, destination)
    for alias, location in spec["research"]["inputs"].items():
        root = Path(location)
        target = destination / alias if destination else None
        if target:
            target.mkdir(mode=0o700)
        with root_handle(root) as folder:
            names = scan(folder, max_files=None)
        require(names, "empty_dataset")
        for name in names:
            selected_file(name)
            files["data/" + alias + "/" + name] = copy_file(root, name, target)
    if destination:
        for folder, _, _ in os.walk(destination, topdown=False):
            sync_dir(Path(folder))
        sync_dir(destination.parent)
    return files


def capture(
    spec: Record, expected: Record | None = None
) -> tuple[Record, Record, dict[str, bytes]]:
    with root_handle(Path(spec["root"])) as root:
        proof, instructions = proof_at(root, spec)
        require(expected is None or expected == proof, "registration_changed", 409)
        source = {**instructions, **{name: read(root, name) for name in spec["files"]}}
        data = {}
        remaining = MAX_INPUT
        for name in [] if spec.get("research") else spec["data"]:
            data[name] = read(root, name, remaining)
            remaining -= len(data[name])
        require(sum(map(len, source.values())) <= 16 * 1024 * 1024, "source_too_large")
        try:
            for content in source.values():
                require("\0" not in content.decode(), "binary_source")
            manifest = git_manifest(root, source, proof["branch"])
        except UnicodeError as exc:
            raise Problem(409, "non_utf8_source") from exc
        files = {
            **{"code/" + n: d for n, d in source.items()},
            **{"data/" + n: d for n, d in data.items()},
        }
        hashes = {n: digest(d) for n, d in files.items()}
        if spec.get("research"):
            hashes.update(research_data(spec))
        manifest.update(
            branch=proof["branch"],
            files=hashes,
            instructions=proof["instructions"],
            root=proof["root"],
        )
        return proof, manifest, files


def register_root(store: Store, config: Specification) -> str:
    spec = config.model_dump()
    check_root(store, spec)
    if spec.get("research"):
        programs.check_locations(store, spec)
        spec["research_environment"] = programs.environment(spec)
    proof, manifest, _ = capture(spec)
    if spec["training"]:
        spec["training_environment"] = training.register(spec, manifest)
    key = uid()
    with store.tx(True) as db:
        for row in all_rows(
            db, "SELECT spec_json FROM roots JOIN projects USING(root_id) WHERE state='active'"
        ):
            require(
                not overlaps(Path(spec["root"]), Path(row["spec"]["root"])), "root_overlap", 409
            )
        db.execute(
            "INSERT INTO roots(root_id,name,spec_json,proof_json,created_at) VALUES(?,?,?,?,?)",
            (key, spec["name"], encode(spec), encode(proof), now()),
        )
        db.execute("UPDATE control SET projects_version=projects_version+1")
        event(db, "project", key, control(db)["projects_version"])
    return key


def project(db: DB, key: str, *, history: bool = False, inspect: bool = True) -> Record:
    row = one(
        db,
        "SELECT p.*,r.spec_json,r.proof_json FROM projects p JOIN roots r USING(root_id) "
        "WHERE project_id=? AND owner='local'",
        key,
    )
    require(history or row["state"] == "active", "archived", 410)
    if row["state"] == "active" and inspect:
        verify_root(row)
    return row


def describe(row: Record, admin: bool) -> Record:
    spec = row["spec"].copy()
    if not admin:
        spec.pop("root", None)
        if spec.get("research"):
            spec["research"] = programs.public_form(spec["research"])
    return {
        **row,
        "spec": spec,
        "proof": {k: v for k, v in row["proof"].items() if k in ("branch", "instructions")},
        "python": spec.get("research_environment", {}).get("python", PYTHON),
        "arguments": {
            key: [str(value) for value in options] for key, options in spec["parameters"].items()
        },
        "form_version": 1,
    }


def install_project(db: DB, root_id: str, scope_hash: str) -> Record:
    root = one(db, "SELECT * FROM roots WHERE root_id=?", root_id)
    require(scope_hash == fingerprint(root), "scope_changed", 409)
    require(
        not db.execute("SELECT 1 FROM projects WHERE root_id=?", (root_id,)).fetchone(),
        "registration_used",
        409,
    )
    verify_root(root)
    for row in all_rows(
        db, "SELECT spec_json FROM roots JOIN projects USING(root_id) WHERE state='active'"
    ):
        require(
            not overlaps(Path(root["spec"]["root"]), Path(row["spec"]["root"])), "root_overlap", 409
        )
    key = uid()
    db.execute(
        "INSERT INTO projects(project_id,root_id,name,scope_hash,created_at) VALUES(?,?,?,?,?)",
        (key, root_id, root["name"], scope_hash, now()),
    )
    db.execute("UPDATE control SET projects_version=projects_version+1")
    event(db, "project", key, 1, key)
    return {"project_id": key, "state": "active", "version": 1}


def prepare_revision(store: Store, row: Record) -> Record:
    _, manifest, files = capture(row["spec"], row["proof"])
    content = fingerprint(manifest)
    with store.tx() as db:
        existing = db.execute(
            "SELECT revision_id, manifest_json FROM revisions WHERE project_id=? AND content_hash=?",
            (row["project_id"], content),
        ).fetchone()
    key = existing["revision_id"] if existing else uid()
    snapshot = store.root / "snapshots" / key
    if existing:
        # A matching source hash alone says nothing about the stored copy.
        # Leave damaged evidence intact. Never reconstruct it as a side effect.
        require(existing["manifest"] == manifest, "snapshot_changed", 409)
        try:
            stored = hash_tree(snapshot, large=bool(row["spec"].get("research")))
        except (Problem, OSError) as exc:
            raise Problem(409, "snapshot_changed") from exc
        require(stored == manifest["files"], "snapshot_changed", 409)
    else:
        materialize(snapshot, files)
        if row["spec"].get("research"):
            hashes = research_data(row["spec"], snapshot / "data")
            require(
                hashes == {k: v for k, v in manifest["files"].items() if k.startswith("data/")},
                "input_drift",
                409,
            )
    return {
        "revision_id": key,
        "project_id": row["project_id"],
        "manifest": manifest,
        "content_hash": content,
    }
