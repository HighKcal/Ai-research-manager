"""systemd --user transient service identity and liveness evidence."""

import os
import re
import subprocess
import sys
from pathlib import Path

from .common import PLATFORM, Problem, Record, boot_id, require
from .db import Store

PROPERTIES = (
    "LoadState",
    "ActiveState",
    "SubState",
    "InvocationID",
    "ControlGroup",
    "Result",
    "ExecMainPID",
    "MainPID",
    "ExecMainStatus",
    "ExecMainExitTimestampMonotonic",
    "Type",
    "ExitType",
    "Restart",
    "RemainAfterExit",
    "Id",
)
PATTERN = r"airm-run-[0-9a-f]{32}\.service"


def systemctl(*args: str) -> str:
    try:
        return subprocess.run(
            ["/usr/bin/systemctl", "--user", "--no-pager", *args],
            capture_output=True,
            timeout=5,
            check=True,
            text=True,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise Problem(503, "service_query") from exc


def units() -> set[str]:
    output = systemctl(
        "list-units", "--all", "--no-legend", "--plain", "--full", "airm-run-*.service"
    )
    return {line.split()[0] for line in output.splitlines() if line.strip()}


def inspect(name: str) -> Record:
    require(re.fullmatch(PATTERN, name), "invalid_unit", 503)
    output = systemctl("show", "--property=" + ",".join(PROPERTIES), name)
    props: Record = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    require(
        all(k in props for k in PROPERTIES)
        and props["Id"] == name
        and props["LoadState"] == "loaded"
        and props["InvocationID"]
        and props["Type"] == "exec"
        and props["ExitType"] == "cgroup"
        and props["RemainAfterExit"] == "yes"
        and props["Restart"] == "no",
        "service_identity",
        503,
    )
    group = props["ControlGroup"]
    props["populated"] = None
    if group:
        require(
            group.startswith("/") and ".." not in Path(group).parts and Path(group).name == name,
            "wrong_cgroup",
            503,
        )
        try:
            events = Path("/sys/fs/cgroup" + group + "/cgroup.events").read_text()
            props["populated"] = int(dict(x.split() for x in events.splitlines())["populated"])
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError) as exc:
            raise Problem(503, "cgroup_unavailable") from exc
    return props


def self_unit(row: Record) -> Record:
    props = inspect(row["unit"])
    actual = Path("/proc/self/cgroup").read_text().strip().removeprefix("0::")
    require(
        row["boot"] == boot_id()
        and props["InvocationID"] == os.environ.get("INVOCATION_ID")
        and props["ControlGroup"] == actual
        and props["populated"] == 1
        and int(props["ExecMainPID"]) == os.getpid(),
        "wrong_supervisor",
        409,
    )
    return props


def finished(row: Record, props: Record) -> bool:
    require(
        row["invocation"]
        and row["invocation"] == props["InvocationID"]
        and row["unit"] == props["Id"]
        and (not props["ControlGroup"] or row["cgroup"] == props["ControlGroup"]),
        "service_identity",
        503,
    )
    state = (props["ActiveState"], props["SubState"])
    if state in (("active", "running"), ("activating", "start"), ("deactivating", "stop-sigterm")):
        return False
    # RemainAfterExit + ExitType=cgroup retains an exited service after systemd prunes its
    # empty cgroup. Never infer completion merely from an absent unit or a missing PID.
    require(
        state in (("active", "exited"), ("failed", "failed"))
        and props["MainPID"] == "0"
        and int(props["ExecMainExitTimestampMonotonic"]) > 0
        and (not props["ControlGroup"] or props["populated"] == 0),
        "exit_uncertain",
        503,
    )
    return True


def invocation_command(store: Store, row: Record) -> list[str]:
    return [
        "/usr/bin/systemd-run",
        "--user",
        "--unit=" + row["unit"],
        "--quiet",
        "--working-directory=" + str(PLATFORM / "server"),
        "--setenv=AIRM_HOME=" + str(store.root),
        "--property=Type=exec",
        "--property=ExitType=cgroup",
        "--property=RemainAfterExit=yes",
        "--property=Restart=no",
        "--property=StandardOutput=null",
        "--property=StandardError=null",
        "--property=UMask=0077",
        *([] if row.get("plan", {}).get("research") else ["--property=TasksMax=256"]),
        sys.executable,
        "-BEs",
        "-m",
        "airm.supervisor",
        row["run_id"],
        row["token"],
    ]


def start(store: Store, row: Record):
    command = invocation_command(store, row)
    try:
        subprocess.run(command, capture_output=True, timeout=10, check=True)
    except FileNotFoundError as exc:
        raise Problem(503, "creator_missing") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise Problem(503, "creation_uncertain") from exc


def cleanup(row: Record):
    props = inspect(row["unit"])
    require(finished(row, props) and row["released_at"], "cleanup_blocked", 409)
    if props["ActiveState"] == "failed":
        systemctl("reset-failed", row["unit"])
    else:
        systemctl("stop", row["unit"])
