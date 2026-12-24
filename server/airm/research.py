"""PC-selected Python research programs, read-only environments and literal arguments."""

import base64
import csv
import os
import re
import stat
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .common import PLATFORM, Problem, Record, digest, fingerprint, require
from .db import Store, overlaps
from .files import beneath, identity, read, relative, root_handle, stream_hash
from .isolate import PYTHON

# The script receives argv as individual strings. No shell, interpolation of
# environment variables, path expansion or interpreter options from the browser.
TOKEN = re.compile(r"\{([A-Za-z_][A-Za-z_0-9.-]*)\}")
MAX_INTEGER = 2**53 - 1  # numeric values that can round-trip through the browser
LiteralValue = Annotated[str, StringConstraints(strip_whitespace=False)] | int | float


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    arguments: list[str] = Field(default_factory=list)
    exclusive: bool = False
    timeout_s: int | None = Field(default=None, gt=0, le=MAX_INTEGER)
    memory_limit_mib: int | None = Field(default=None, gt=0, le=MAX_INTEGER)
    vram_limit_mib: int | None = Field(default=None, gt=0, le=MAX_INTEGER)
    min_vram_mib: int | None = Field(default=None, ge=0, le=MAX_INTEGER)

    @model_validator(mode="after")
    def validate_strings(self):
        require(all("\x00" not in item for item in self.arguments), "invalid_argument")
        return self


class Form(Options):
    # None means the host Ubuntu Python with the standard library only.
    venv: str | None = None
    sharing: Literal["available", "exclusive", "desktop"] = "available"
    desktop_apps: list[str] = Field(default_factory=list)
    editable_arguments: bool = True
    inputs: dict[str, str] = Field(default_factory=dict)
    defaults: dict[str, str] = Field(default_factory=dict)
    seed: int | str = 42

    @model_validator(mode="after")
    def validate_form(self):
        check_seed(self.seed)
        for k, v in self.defaults.items():
            require(
                re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.-]*", k) and k != "seed" and "\x00" not in v,
                "invalid_parameters",
            )
        for label in self.inputs:
            require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label), "unsafe_path")
        for name in self.desktop_apps:
            path = Path(name)
            require(
                path.is_absolute()
                and path.resolve() == path
                and any(
                    path.is_relative_to(base)
                    for base in ("/usr/bin", "/usr/lib", "/usr/libexec", "/opt")
                )
                and path.is_file()
                and os.access(path, os.X_OK)
                and path.stat().st_uid == 0
                and not path.stat().st_mode & 0o022,
                "invalid_desktop_app",
            )
        return self


def check_seed(seed: int | str):
    # Use a decimal string for seeds beyond JavaScript's safe integer range.
    require(
        (type(seed) is int and abs(seed) <= MAX_INTEGER)
        or (isinstance(seed, str) and re.fullmatch(r"-?[0-9]+", seed)),
        "invalid_seed",
    )


def public_form(form: Record) -> Record:
    return {**form, "inputs": sorted(form["inputs"]), "venv": bool(form["venv"])}


def validate_settings(spec: Record):
    form = spec["research"]
    require(spec["entry"] and not spec["training"], "research_form")
    require(
        not (set(form["defaults"]) & set(spec["parameters"]))
        and not ({Path(name).parts[0] for name in spec["data"]} & form["inputs"].keys()),
        "duplicate_file",
    )
    placeholders = {k for token in form["arguments"] for k in TOKEN.findall(token)}
    require(
        (set(form["defaults"]) | set(spec["parameters"])) <= placeholders,
        "unused_parameter",
    )


def settings(
    spec: Record, seed: int | str, parameters: Record, options: Options | None, device: str
) -> tuple[Record, list[str]]:
    check_seed(seed)
    form = spec["research"]
    override = options.model_dump(exclude_unset=True) if options else {}
    inputs = {k: override.get(k, form[k]) for k in Options.model_fields}
    require(
        form["editable_arguments"] or inputs["arguments"] == form["arguments"], "argument_scope"
    )
    names = set(form["defaults"]) | set(spec["parameters"])
    require(
        parameters.keys() == names
        and all(
            isinstance(parameters[n], str) and "\x00" not in parameters[n] for n in form["defaults"]
        ),
        "parameter_names",
    )
    placeholders = {k for token in inputs["arguments"] for k in TOKEN.findall(token)}
    require(names <= placeholders, "unused_parameter")
    values = {"seed": str(seed), **{key: str(value) for key, value in parameters.items()}}
    argv = [spec["research_environment"]["python"], "-SBu", "/code/" + spec["entry"]]
    for token in inputs["arguments"]:
        argv.append(TOKEN.sub(lambda m: values.get(m[1], m[0]), token))
    # Enforce real Linux execve limits before committing a run.
    sizes = [len(os.fsencode(x)) + 1 for x in argv]
    require(
        max(sizes) <= 32 * os.sysconf("SC_PAGE_SIZE")
        and sum(sizes) + 8 * len(sizes) < os.sysconf("SC_ARG_MAX") - 32768,
        "argument_size",
    )
    if device == "cpu":
        inputs["vram_limit_mib"] = None
        inputs["min_vram_mib"] = 0
    if inputs["min_vram_mib"] is None:
        inputs["min_vram_mib"] = spec["min_vram_mib"]
    sharing = "exclusive" if inputs["exclusive"] else form["sharing"]
    return {**inputs, "sharing": sharing, "desktop_apps": form["desktop_apps"]}, argv


def check_locations(store: Store, spec: Record):
    form = spec["research"]
    for location in [*form["inputs"].values(), *([form["venv"]] if form["venv"] else [])]:
        root = Path(location)
        bundled = location == form["venv"] and root in {
            PLATFORM / "configs" / "training" / d for d in (".venv", ".venv-cuda")
        }
        require(
            root.is_absolute()
            and root.resolve() == root
            and root != Path.home()
            and not overlaps(root, store.root)
            and (bundled or not overlaps(root, PLATFORM))
            and not any(
                overlaps(root, Path.home() / name)
                for name in (".ssh", ".gnupg", ".codex", ".config", ".local/share/airm")
            )
            and not any(root.is_relative_to(p) for p in ("/proc", "/dev", "/sys", "/run", "/etc")),
            "protected_root",
        )
        with root_handle(root):
            pass
    if form["venv"]:
        require(
            not any(overlaps(Path(form["venv"]), Path(d)) for d in form["inputs"].values()),
            "protected_root",
        )


def locations(spec: Record) -> dict[str, Path]:
    """Resolve a CPython venv without executing any code from the selected environment."""
    venv = spec["research"]["venv"]
    if not venv:
        return {}
    folder = Path(venv)
    with root_handle(folder) as root:
        cfg = read(root, "pyvenv.cfg", 65536)
        require(
            b"include-system-site-packages = true" not in cfg.lower(), "research_environment", 409
        )
        with beneath(root, "lib", directory=True) as lib:
            versions = [d for d in os.listdir(lib) if re.fullmatch(r"python3\.[0-9]+t?", d)]
        require(len(versions) == 1, "research_environment", 409)
        version = versions[0]
        site = f"lib/{version}/site-packages"
        with beneath(root, site, directory=True):
            paths = {"/packages": folder / site}
    executable = (folder / "bin/python").resolve(strict=True)
    if executable == Path(PYTHON):
        require(version == "python3.14", "research_environment", 409)
        return paths
    # A dedicated CPython installation (including a uv-managed interpreter)
    # contributes only its interpreter, matching stdlib and shared libpython.
    base = executable.parent.parent
    require(
        executable.name == version
        and executable.parent.name == "bin"
        and executable.is_file()
        and os.access(executable, os.X_OK)
        and (base / "lib" / version / "os.py").is_file(),
        "research_environment",
        409,
    )
    paths["/runtime/bin/" + version] = executable
    paths["/runtime/lib/" + version] = base / "lib" / version
    for lib in (base / "lib").glob("lib" + version + ".so*"):
        target = lib.resolve(strict=True)
        require(target.parent == base / "lib" and target.is_file(), "research_environment", 409)
        paths["/runtime/lib/" + lib.name] = target
    return paths


def package_links(root: int) -> dict[str, str]:
    """Hash claims for wheel files shared with a local package cache.

    RECORD paths are only comparison keys. Never open a file named by a manifest.
    The operator still has to trust the installed environment.
    """
    claims: dict[str, str] = {}
    for name in os.listdir(root):
        if not name.endswith(".dist-info"):
            continue
        try:
            with (
                beneath(root, name + "/RECORD") as fd,
                os.fdopen(fd, "r", newline="", encoding="utf8", closefd=False) as data,
            ):
                for row in csv.reader(data):
                    if len(row) == 3 and row[1].startswith("sha256="):
                        claims[row[0]] = row[1][7:]
        except FileNotFoundError:
            continue
    return claims


def environment(spec: Record) -> Record:
    """Hash the whole selected package tree without importing untrusted packages."""
    try:
        mounts = locations(spec)
        entries: dict[str, str] = {}
        versions = {}
        executable = PYTHON
        mounted = {}
        recorded = None

        def tree(folder: int, prefix: str, package_root: int | None = None):
            nonlocal recorded
            for name in sorted(os.listdir(folder)):
                relative(name)
                key = prefix + "/" + name
                info = os.stat(name, dir_fd=folder, follow_symlinks=False)
                require(
                    info.st_uid in (0, os.getuid()) and not info.st_mode & 0o002,
                    "research_environment",
                    409,
                )
                if stat.S_ISDIR(info.st_mode):
                    with beneath(folder, name, directory=True) as child:
                        tree(child, key, package_root)
                else:
                    linked = info.st_nlink > 1 and package_root is not None
                    claim = None
                    if linked and package_root is not None:
                        if recorded is None:
                            recorded = package_links(package_root)
                        claim = recorded.get(key.removeprefix("/packages/"))
                        require(claim, "unsafe_file", 409)
                    with beneath(folder, name, package=linked) as file:
                        entries[key] = stream_hash(file, package=linked)
                        if linked:
                            encoded = (
                                base64.urlsafe_b64encode(bytes.fromhex(entries[key]))
                                .decode()
                                .rstrip("=")
                            )
                            require(encoded == claim, "research_environment", 409)
                if prefix == "/packages" and name.endswith(".dist-info") and "-" in name:
                    package, version = name.removesuffix(".dist-info").rsplit("-", 1)
                    versions[package.lower().replace("_", "-")] = version

        for target, source in mounts.items():
            if source.is_dir():
                with root_handle(source) as folder:
                    mounted[target] = identity(folder)
                    tree(folder, target, folder if target == "/packages" else None)
            else:
                with root_handle(source.parent) as parent, beneath(parent, source.name) as item:
                    mounted[target] = identity(item)
                    entries[target] = stream_hash(item)
                if target.startswith("/runtime/bin/"):
                    executable = target
        if mounts:
            with root_handle(Path(spec["research"]["venv"])) as root:
                entries["pyvenv.cfg"] = digest(read(root, "pyvenv.cfg", 65536))
        return {
            "python": executable,
            "executable_hash": entries.get(executable) or digest(Path(PYTHON).read_bytes()),
            "file_count": len(entries),
            "versions": versions,
            "site_hash": fingerprint(entries),
            "packages": bool(mounts),
            "mount_hash": fingerprint(mounted),
        }
    except OSError, ValueError, RecursionError, csv.Error:
        raise Problem(409, "research_environment") from None


def runtime(host: Record, selected: Record) -> Record:
    """Do not label the host PID 1 interpreter as the selected training runtime."""
    keys = ("version", "python", "executable_hash", "packages")
    return {
        **{k: v for k, v in host.items() if k not in keys},
        "bootstrap": {k: host[k] for k in keys},
        "research": selected,
        "python": selected["python"],
        "executable_hash": selected["executable_hash"],
        "version": (
            host["version"]
            if selected["python"] == host["python"]
            else Path(selected["python"]).name.removeprefix("python")
        ),
        "packages": "/packages (read-only, -S)" if selected["packages"] else "stdlib (-S)",
    }


def variables(plan: Record) -> dict[str, str]:
    opts = plan["research"]
    runtime = plan["environment"]["research"]
    paths = ["/code", plan["cwd"]]
    if runtime["packages"]:
        paths.append("/packages")
    return {
        "AIRM_RESEARCH": "1",
        "AIRM_MONITOR_REQUIRED": "1"
        if (
            opts["memory_limit_mib"]
            or (
                plan["device"] == "gpu"
                and (opts["vram_limit_mib"] or opts["sharing"] == "exclusive")
            )
        )
        else "",
        "AIRM_BACKEND": "cuda" if plan["device"] == "gpu" else "cpu",
        "AIRM_SEED": str(plan["seed"]),
        "AIRM_TIMEOUT_S": str(opts["timeout_s"] or ""),
        "AIRM_VRAM_LIMIT_MIB": str(opts["vram_limit_mib"] or ""),
        "AIRM_MEMORY_LIMIT_MIB": str(opts["memory_limit_mib"] or ""),
        "PYTHONPATH": ":".join(dict.fromkeys(paths)),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": "/runtime/bin:/usr/bin",
    }
