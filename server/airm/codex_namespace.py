"""Private, rootless outer namespace for the Codex peer, including its PID 1.

Only the trusted setup below runs with capabilities in the new user namespace.
The peer receives an empty capability set, a minimal root, no host network and
no inherited descriptors except stdio. Its own tool sandbox is still mandatory.
"""

import ctypes
import fcntl
import json
import os
import resource
import signal
import socket
import subprocess
import sys
from pathlib import Path

LIBC = ctypes.CDLL(None, use_errno=True)
RDONLY, NOSUID, NODEV, NOEXEC, REMOUNT, BIND = 1, 2, 4, 8, 32, 4096
NAMES = ("user", "mnt", "net", "pid", "ipc", "uts", "cgroup")


def check(ok: bool):
    if not ok:
        raise RuntimeError("namespace check failed")


def syscall(result: int):
    if result != 0:
        raise OSError(ctypes.get_errno(), "namespace setup failed")


def namespaces():
    return [os.stat("/proc/self/ns/" + kind).st_ino for kind in NAMES]


def launch():
    # Keep the lease in the host-side waiter. unshare --kill-child ties PID 1
    # to this process, including if the stdio worker dies during startup.
    parent, lease, *args = sys.argv[1:]
    syscall(LIBC.prctl(1, int(signal.SIGKILL), 0, 0, 0))  # PR_SET_PDEATHSIG
    check(os.getppid() == int(parent) and os.getuid() != 0)
    os.setsid()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    syscall(LIBC.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    if lease:
        fd = os.open(lease, os.O_RDONLY | os.O_NOFOLLOW)
        fcntl.lockf(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        os.set_inheritable(fd, True)
    cmd = [
        "/usr/bin/unshare",
        "--user",
        "--map-current-user",
        "--keep-caps",
        "--mount",
        "--propagation",
        "private",
        "--net",
        "--pid",
        "--ipc",
        "--uts",
        "--cgroup",
        "--mount-proc",
        "--fork",
        "--kill-child",
        sys.executable,
        "-ISB",
        __file__,
        "init",
        json.dumps(namespaces()),
        *args,
    ]
    os.execve(cmd[0], cmd, {})


def mount(
    target: Path,
    flags: int,
    source: str | None = None,
    kind: bytes | None = None,
    options: bytes | None = None,
):
    syscall(
        LIBC.mount(
            os.fsencode(source) if source else None, os.fsencode(target), kind, flags, options
        )
    )


def bind(
    src: str, dest: str, *, writable: bool = False, device: bool = False, noexec: bool = False
):
    target = Path(dest.lstrip("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    if Path(src).is_dir():
        target.mkdir()
    else:
        target.touch(exist_ok=False)
    mount(target, BIND, src)
    flags = BIND | REMOUNT | NOSUID
    if not writable:
        flags |= RDONLY
    if not device:
        flags |= NODEV
    if noexec:
        flags |= NOEXEC
    mount(target, flags)


def setup():
    _, prior, folder, work, cwd, bindings, *command = sys.argv[1:]
    # Never mount, or bring up lo, in any original namespace.
    check(os.getpid() == 1 and os.getuid() != 0 and socket.if_nameindex() == [(1, "lo")])
    check(all(a != b for a, b in zip(json.loads(prior), namespaces(), strict=True)))
    for name, number in (("uid", os.getuid()), ("gid", os.getgid())):
        check(
            Path("/proc/self/" + name + "_map").read_text().split()
            == [str(number), str(number), "1"]
        )
    check(
        all("shared:" not in line for line in Path("/proc/self/mountinfo").read_text().splitlines())
    )
    os.closerange(3, os.sysconf("SC_OPEN_MAX"))
    subprocess.run(["/usr/bin/ip", "link", "set", "dev", "lo", "up"], check=True, env={}, timeout=3)
    root = Path(folder)
    check(
        root.resolve(strict=True) == root
        and root.stat().st_uid == os.getuid()
        and not any(root.iterdir())
    )
    mount(root, NOSUID | NODEV, "tmpfs", b"tmpfs", b"mode=0755,size=32m")
    check(os.path.ismount(root))
    os.chdir(root)
    os.symlink("usr/lib", "lib")
    os.symlink("usr/lib64", "lib64")
    for name in ("tmp", "state", "dev/shm"):
        path = Path(name)
        path.mkdir(parents=True)
        mount(path, NOSUID | NODEV, "tmpfs", b"tmpfs", b"mode=0700,size=128m")
    for dev in ("null", "zero", "random", "urandom", "full", "tty"):
        bind("/dev/" + dev, "/dev/" + dev, device=True, writable=True, noexec=True)
    os.symlink("/proc/self/fd", "dev/fd")
    for n, name in enumerate(("stdin", "stdout", "stderr")):
        os.symlink("/proc/self/fd/" + str(n), "dev/" + name)
    Path("proc").mkdir()
    mount(Path("proc"), NOSUID | NODEV | NOEXEC, "proc", b"proc")
    for src, dest in json.loads(bindings):
        bind(src, dest)
    bind(work, "/work", writable=True, noexec=True)
    mount(Path("."), REMOUNT | NOSUID | NODEV | RDONLY)
    # pivot_root(2)'s documented stacking form. Detach the original root
    # before executing any peer code. No chroot or host-path fallback.
    syscall(LIBC.pivot_root(b".", b"."))
    syscall(LIBC.umount2(b".", 2))  # MNT_DETACH
    os.chdir("/")
    os.chdir(cwd)
    check(Path.cwd().is_relative_to("/work") and not os.access("/", os.W_OK))
    env = {"HOME": "/state", "CODEX_HOME": "/state", "PATH": "/usr/bin", "LANG": "C.UTF-8"}
    if Path("/state/relay-ca.pem").is_file():
        env["CODEX_CA_CERTIFICATE"] = "/state/relay-ca.pem"
    cmd = [
        "/usr/bin/setpriv",
        "--no-new-privs",
        "--bounding-set=-all",
        "--inh-caps=-all",
        "--ambient-caps=-all",
        "--",
        *command,
    ]
    os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "init":
        setup()
    else:
        launch()
