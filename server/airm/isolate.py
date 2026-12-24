"""Ubuntu x86_64 runtime shared by the local protocol simulator and CPU jobs."""

from pathlib import Path

PYTHON = "/usr/bin/python3.14"
RUNTIME = (PYTHON, "/usr/lib/python3.14", "/usr/lib/x86_64-linux-gnu", "/usr/lib64")


def isolation(*, parent_bound: bool = True, nested: bool = False) -> list[str]:
    args = [
        "/usr/bin/bwrap",
        "--unshare-all",
        "--unshare-user",
        *([] if nested else ["--disable-userns"]),
        "--new-session",
        "--clearenv",
        "--cap-drop",
        "ALL",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--setenv",
        "HOME",
        "/tmp",
    ]
    if parent_bound:
        args.append("--die-with-parent")
    for item in RUNTIME:
        args.extend(["--ro-bind", item, item])
    return args


def simulator_command(work: Path, cwd: str, lease: Path | None = None) -> list[str]:
    return [
        *isolation(),
        "--ro-bind",
        str(Path(__file__).with_name("simulator.py")),
        "/peer.py",
        "--bind",
        str(work),
        "/work",
        "--chdir",
        cwd,
        *(["--ro-bind", str(lease), "/lease", "--lock-file", "/lease"] if lease else []),
        "--remount-ro",
        "/",
        PYTHON,
        "-ISu",
        "/peer.py",
    ]
