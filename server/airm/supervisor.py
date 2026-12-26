"""Transient user-service entry. The AIRM worker does not own this process or its pipes."""

import os
import select
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from . import desktop, devices, gpu_meter, gpu_online, occupancy, research, training, units
from .actor import ticks
from .catalog import project
from .common import Problem, Record, boot_id, decode, encode, fingerprint, now, require
from .db import DB, Store, available
from .files import atomic, beneath, identity, root_handle, sync_dir
from .isolate import PYTHON, isolation
from .jobs import (
    InputDrift,
    block,
    device_ok,
    failure_reason,
    owned,
    update,
    verify_inputs,
    verify_research,
)
from .results import evaluation, inventory


def eligible(db: DB, row: Record, props: Record):
    require(
        row["boot"] == boot_id()
        and row["unit"] == props["Id"]
        and row["state"] == "starting"
        and not row["consumed_at"]
        and not row["blocked_at"]
        and device_ok(db, row["device_id"]),
        "not_authorized",
        409,
    )
    p = project(db, row["project_id"])
    require(p["scope_hash"] == row["plan"]["scope_hash"], "scope_changed", 409)
    require(
        row["invocation"]
        and row["invocation"] == props["InvocationID"]
        and row["cgroup"] == props["ControlGroup"],
        "wrong_invocation",
        409,
    )


def bind(db: DB, key: str, token: str, props: Record) -> Record:
    row = owned(db, key, token)
    require(
        row["boot"] == boot_id()
        and row["unit"] == props["Id"]
        and not row["invocation"]
        and not row["consumed_at"]
        and props["ControlGroup"]
        and props["InvocationID"],
        "already_bound",
        409,
    )
    # Even a blocked service records its identity. It cannot consume the right to start.
    return update(
        db, row, row["state"], invocation=props["InvocationID"], cgroup=props["ControlGroup"]
    )


def consume(
    db: DB,
    key: str,
    token: str,
    props: Record,
    actual: Record,
    trial: devices.Observer | None = None,
) -> Record:
    row = owned(db, key, token)
    eligible(db, row, props)
    from . import gpu_queue, gpu_reports, gpu_resume

    tag = gpu_queue.binding(db, row)
    shared = False
    if row["plan"].get("research"):
        plan = row["plan"]
        verify_research(project(db, row["project_id"]), row, actual["revision"], tag)
        if tag:
            gpu_resume.check_copy(db, row, actual)
            gpu_queue.check_start(
                db,
                row,
                actual["device"]
                | {
                    "host": actual["gpu_host"],
                    "observed_ns": actual["device"].get("observed_ns")
                    or actual["device"].get("window", {}).get("ended_ns", 0),
                },
                copied=tag["purpose"] == "resume",
            )
            require(
                actual["env"].get("AIRM_GPU_SPEC")
                == (None if tag["level"] == "L1" else encode(gpu_reports.spec(row)))
                and actual["env"].get("CUDA_VISIBLE_DEVICES") == plan["gpu_uuid"]
                and actual["env"].get("AIRM_BACKEND") == "cuda"
                and actual["env"].get("AIRM_SEED") == str(plan["seed"])
                and all(actual[k] == row[k] for k in ("boot", "invocation", "cgroup")),
                "gpu_spec",
                409,
            )
        require(
            actual["argv"] == plan["argv"]
            and actual["environment"] == plan["environment"]
            and actual["cwd"] == plan["cwd"]
            and (row["device"] == "gpu") == isinstance(trial, occupancy.Admission),
            "research_form",
            409,
        )
        if isinstance(trial, occupancy.Admission) and trial.available:
            device = actual["device"]
            shared = bool(device["external_count"])
            require(
                trial.plan == plan
                and trial.last
                and all(device.get(k) == v for k, v in trial.last.items())
                and device["uuid"] == plan["gpu_uuid"]
                and device["free_bytes"] > 0
                and device["free_bytes"] >= plan["min_vram_mib"] << 20
                and 0 <= time.monotonic_ns() - device["observed_ns"] <= desktop.MAX_GAP * 1e9,
                "gpu_unverified",
                409,
            )
        elif isinstance(trial, occupancy.Admission):
            device = actual["device"]
            window = device["window"]
            shared = bool(trial.pins)
            require(
                trial.pins is not None
                and trial.plan == plan
                and device["uuid"] == plan["gpu_uuid"]
                and device["desktop_count"] == len(trial.pins)
                and device["admission"] == ("shared_desktop" if shared else "exclusive")
                and (not shared or plan["research"]["sharing"] == "desktop")
                and window["samples"] >= 1 + desktop.WINDOW / desktop.MAX_GAP
                and window["duration_ms"] >= desktop.WINDOW * 1000
                and window["peak_percent"] <= desktop.MAX_LOAD
                and window["min_free_bytes"] >= plan["min_vram_mib"] << 20
                and 0 <= time.monotonic_ns() - window["ended_ns"] <= desktop.MAX_GAP * 1e9,
                "gpu_unverified",
                409,
            )
    else:
        require(not isinstance(trial, occupancy.Admission), "wrong_manifest", 409)
    if row["plan"].get("training") == "cuda":
        training.permission(db, row)
        if not trial:
            training.verify_device(actual["device"])
        require(actual["device"]["uuid"] == row["plan"]["gpu_uuid"], "training_device", 409)
    if isinstance(trial, desktop.Trial):
        shared = True
        device = actual["device"]
        window = device["window"]
        training.verify_hardware(device)
        require(
            row["device"] == "gpu"
            and trial.receipt["run_ids"][row["position"] - 1] == key
            and device["uuid"] == trial.receipt["gpu_uuid"] == row["plan"]["gpu_uuid"]
            and device["desktop_count"] == len(desktop.BINARIES)
            and window["samples"] >= 1 + desktop.WINDOW / desktop.MAX_GAP
            and window["duration_ms"] >= desktop.WINDOW * 1000
            and window["peak_percent"] <= desktop.MAX_LOAD
            and window["min_free_bytes"] >= desktop.MIN_FREE
            and 0 <= time.monotonic_ns() - window["ended_ns"] <= desktop.MAX_GAP * 1e9,
            "gpu_unverified",
            409,
        )
    require(
        actual["run_id"] == key
        and actual["plan_hash"] == row["plan_hash"]
        and actual["device"]["state"] == ("busy" if shared else "idle"),
        "wrong_manifest",
        409,
    )
    return update(
        db,
        row,
        "starting",
        consumed_at=now(),
        actual_json=encode(actual),
        actual_revision_id=row["revision_id"],
    )


def save(root: Path, name: str, record: Record):
    atomic(root / name, encode(record).encode())


def command(
    store: Store,
    row: Record,
    folder: Path,
    device: Record,
    environment: Record,
    status: int,
    mounts: dict[str, int] | None = None,
) -> list[str]:
    plan = row["plan"]
    snapshot = store.root / "snapshots" / row["revision_id"]
    args = [
        *isolation(parent_bound=False),
        "--as-pid-1",
        "--json-status-fd",
        str(status),
        "--ro-bind",
        str(Path(__file__).with_name("runner.py")),
        "/init.py",
        "--ro-bind",
        str(snapshot / "code"),
        "/code",
        "--bind",
        str(folder / "out"),
        "/out",
    ]
    if plan.get("training"):
        args.extend(["--ro-bind", str(training.packages(plan["training"])), "/packages"])
    if mounts:
        for target, fd in mounts.items():
            args.extend(["--ro-bind-fd", str(fd), target])
    if (snapshot / "data").is_dir():
        args.extend(["--ro-bind", str(snapshot / "data"), "/data"])
    else:
        args.extend(["--dir", "/data"])
    if row["device"] == "gpu":
        for node in ("/dev/nvidiactl", "/dev/nvidia-uvm", f"/dev/nvidia{device['minor']}"):
            args.extend(["--dev-bind", node, node])
    for k, v in environment.items():
        args.extend(["--setenv", k, v])
    return [
        *args,
        "--chdir",
        plan["cwd"],
        "--remount-ro",
        "/",
        PYTHON,
        "-ISu",
        "/init.py",
        *plan["argv"],
    ]


def pid_for(group: str, ns_pid: int, started: int, sandbox: int) -> int:
    procs = Path("/sys/fs/cgroup" + group + "/cgroup.procs").read_text().splitlines()
    for value in procs:
        try:
            host = int(value)
            path = Path("/proc", value)
            data = path.joinpath("status").read_text()
            fields = dict(line.split(":", 1) for line in data.splitlines() if ":" in line)
            if (
                int(fields["PPid"]) == sandbox
                and int(fields["NSpid"].split()[-1]) == ns_pid
                and ticks(host) == started
            ):
                return host
        except FileNotFoundError, ProcessLookupError:
            continue
    raise Problem(503, "child_identity")


def sample_to(
    root: Path,
    row: Record,
    trial: devices.Observer | None = None,
    *,
    meter: gpu_meter.Monitor | None = None,
):
    args = (row["run_id"], row["cgroup"], row["plan"], trial)
    if meter:
        meter.poll()
        before = meter.member()
        reading = devices.sample(*args, payload=str(row["pid"]))
        meter.mark(reading, before)
    else:
        reading = devices.sample(*args)
    if (
        not row["plan"].get("research")
        and reading["gpu"]
        and set(reading["gpu"].get("run_vram_bytes", {})) - {str(row["pid"])}
    ):
        reading["errors"].append("external_compute")
    if row["plan"].get("research") and row["plan"]["device"] == "gpu":
        reading.update({k: row[k] for k in ("boot", "invocation", "cgroup")})
    with (root / "resources.jsonl").open("ab") as f:
        f.write((encode(reading) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    return reading


def monitor(
    parent: socket.socket, folder: Path, row: Record, trial: devices.Observer | None = None
):
    plan = row["plan"]
    guarded = (
        bool(research.variables(plan)["AIRM_MONITOR_REQUIRED"])
        if plan.get("research")
        else row["device"] == "gpu"
    )
    publisher = gpu_online.Publisher(row) if "online" in plan.get("gpu", {}) else None
    meter = gpu_meter.Monitor(folder, row) if gpu_meter.active(plan) else None
    while True:
        reading = (
            sample_to(folder, row, trial, meter=meter) if meter else sample_to(folder, row, trial)
        )
        if guarded:
            # PID 1 validates the control channel. No host PID is ever signalled.
            limit = (
                occupancy.guard(plan, reading)
                if plan.get("research")
                else training.limit(reading, desktop_trial=trial is not None)
            )
            if meter and not limit and not gpu_meter.safe(reading):
                limit = "monitor_lost"
            try:
                parent.sendall(
                    {
                        None: b"H",
                        "vram_limit": b"M",
                        "external_compute": b"E",
                        "memory_limit": b"R",
                    }.get(limit, b"P")
                )
            except BrokenPipeError, ConnectionResetError:
                return
            if limit:
                return
        if publisher:
            publisher.offer(folder, reading)
        if meter:
            meter.confirm(reading)
        if select.select(
            [parent], [], [], 0.025 if meter else 0.4 if guarded or row["device"] == "gpu" else 2
        )[0]:
            return


def mount_handles(store: Store, row: Record, stack: ExitStack) -> dict[str, int]:
    if not row["plan"].get("research"):
        return {}
    with store.tx() as db:
        spec = project(db, row["project_id"])["spec"]
    mounts = {}
    for target, path in research.locations(spec).items():
        if path.is_dir():
            fd = stack.enter_context(root_handle(path))
        else:
            parent = stack.enter_context(root_handle(path.parent))
            fd = stack.enter_context(beneath(parent, path.name))
        mounts[target] = fd
    require(
        fingerprint({k: identity(v) for k, v in mounts.items()})
        == row["plan"]["environment"]["research"]["mount_hash"],
        "environment_changed",
        409,
    )
    return mounts


def enter(
    store: Store,
    row: Record,
    props: Record,
    folder: Path,
    actual: Record,
    admission: occupancy.Admission | None = None,
):
    key, token = row["run_id"], row["token"]
    trial = admission or desktop.for_run(store, row)
    with (
        (folder / "stdout").open("xb") as stdout,
        (folder / "stderr").open("xb") as stderr,
        tempfile.TemporaryFile(dir=folder) as status,
    ):
        parent, init = socket.socketpair()
        with parent, init, ExitStack() as stack:
            mounts = mount_handles(store, row, stack)
            if "online" in row["plan"].get("gpu", {}):
                require("/control" not in mounts, "gpu_boundary", 409)
                mounts["/control"] = gpu_online.handle(folder, stack)
            if gpu_meter.active(row["plan"]):
                require("/meter" not in mounts, "gpu_meter", 409)
                mounts["/meter"] = stack.enter_context(root_handle(folder / "meter"))
                require(not os.listdir(mounts["/meter"]), "gpu_meter", 409)
            if "resume" in actual:
                from . import gpu_resume

                mounts.update(gpu_resume.handles(folder, actual["resume"]["files"], stack))
            argv = command(
                store, row, folder, actual["device"], actual["env"], status.fileno(), mounts
            )
            with store.tx(True) as db:
                tag = row["plan"].get("gpu") or {}
                if tag.get("allocator_test"):
                    from . import gpu_plans, gpu_quota

                    gpu_quota.check_runtime(store, db, gpu_plans.get(db, tag["gpu_plan_id"]))
                row = consume(db, key, token, props, actual, trial)
            # No launcher retry, even for a failed exec or an unconfirmed commit.
            process = subprocess.Popen(
                argv,
                stdin=init.fileno(),
                stdout=stdout,
                stderr=stderr,
                pass_fds=(status.fileno(), *mounts.values()),
                env={},
                cwd="/",
            )
            init.close()
            parent.settimeout(12)
            with parent.makefile("rb", buffering=0) as control:
                packet = control.readline(2048)
                if not packet:
                    result = process.wait(10)
                    raise Problem(503, "sandbox_exit_" + str(result))
                info = decode(packet)
                sandbox = decode(os.pread(status.fileno(), 4096, 0).splitlines()[0])
                host = pid_for(row["cgroup"], info["ns_pid"], info["ticks"], sandbox["child-pid"])
                if trial:
                    devices.desktop_reading(row["plan"], trial)
                start = {
                    "pid": host,
                    "pid_ticks": info["ticks"],
                    "ns_pid": info["ns_pid"],
                    "started_at": now(),
                    "started_ns": time.monotonic_ns(),
                }
                save(
                    folder,
                    "start.json",
                    {
                        **start,
                        "run_id": key,
                        "boot": row["boot"],
                        "invocation": row["invocation"],
                        "wrapper_pid": process.pid,
                        "namespace": sandbox,
                    },
                )
                with store.tx(True) as db:
                    current = owned(db, key, token)
                    require(
                        current["consumed_at"] and not current["started_at"], "already_started", 409
                    )
                    # Recovery may have recorded an unconfirmed launch while the
                    # child was behind the gate. Keep that reason only in its history.
                    row = update(db, current, "running", reason=None, **start)
                parent.sendall(b"1")
                monitor(parent, folder, row, trial)
                packet = control.readline(2048)
                require(packet, "missing_exit", 503)
                exit_info = decode(packet)
                code = exit_info["code"]
                end = {
                    "ended_at": exit_info["ended_at"],
                    "ended_ns": exit_info["ended_ns"],
                    "exit_code": code if code >= 0 else None,
                    "signal": -code if code < 0 else None,
                }
                save(
                    folder,
                    "end.json",
                    {
                        **end,
                        "guard": exit_info.get("guard"),
                        "run_id": key,
                        "boot": row["boot"],
                        "invocation": row["invocation"],
                    },
                )
                try:
                    provisional, _ = inventory(
                        folder / "out", large=bool(row["plan"].get("research"))
                    )
                except OSError, Problem:
                    provisional = {}
                with store.tx(True) as db:
                    current = owned(db, key, token)
                    update(
                        db,
                        current,
                        "finalizing",
                        **end,
                        provisional_json=encode(provisional),
                        reason=None
                        if code == 0
                        else exit_info.get("guard")
                        or ("exit_" + str(code) if code > 0 else "signal_" + str(-code)),
                    )
                while process.poll() is None:
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        sample_to(folder, row, trial)
                sample_to(folder, row, trial)
                os.fsync(stdout.fileno())
                os.fsync(stderr.fileno())
                save(
                    folder,
                    "supervisor.json",
                    {
                        "run_id": key,
                        "launcher_exit": process.returncode,
                        "at": now(),
                        "invocation": row["invocation"],
                    },
                )
                sync_dir(folder)


def supervise(store: Store, key: str, token: str):
    with store.tx() as db:
        row = owned(db, key, token)
    props = units.self_unit(row)
    with store.tx(True) as db:
        row = bind(db, key, token, props)
    if row["blocked_at"]:
        return
    try:
        manifest = verify_inputs(store, row)
        folder = store.root / "runs" / key
        available(folder.parent)
        folder.mkdir(mode=0o700)
        (folder / "out").mkdir(mode=0o700)
        sync_dir(folder.parent)
        plan = row["plan"]
        save(folder, "plan.json", {"run_id": key, "plan": plan, "hash": row["plan_hash"]})
        env = {
            "AIRM_RUN_ID": key,
            "AIRM_BOOT_ID": row["boot"],
            "AIRM_OUTPUT": "/out",
            "AIRM_DATA": "/data",
            "LANG": "C.UTF-8",
            "HOME": "/tmp",
        }
        if plan.get("research"):
            env.update(research.variables(plan))
            if plan.get("gpu") and plan["gpu"]["level"] != "L1":
                from .gpu_reports import spec

                env["AIRM_GPU_SPEC"] = encode(spec(row))
        elif plan.get("training"):
            env.update(
                AIRM_BACKEND=plan["training"],
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                CUDA_CACHE_DISABLE="1",
                CUBLAS_WORKSPACE_CONFIG=":16:8",
            )
        if row["device"] == "gpu":
            devices.require_gpu_scope(store, row, manifest)
            env["CUDA_VISIBLE_DEVICES"] = plan["gpu_uuid"]
            env["CUDA_MODULE_LOADING"] = "LAZY"
        restore = None
        if plan.get("gpu", {}).get("purpose") == "resume":
            from . import gpu_resume

            inputs = gpu_resume.copy_inputs(store, row, folder)
            with ExitStack() as checks:
                gpu_resume.handles(folder, inputs, checks)
            restore = {"files": inputs, "stamp": gpu_resume.copy_stamp(folder, inputs)}
        preflight = gpu_meter.preflight(store.root, plan) if gpu_meter.active(plan) else None
        trial = desktop.for_run(store, row)
        admission = None
        if row["device"] == "gpu" and plan.get("research"):
            require(trial is None, "research_form", 409)
            admission = occupancy.Admission(plan)
            device = (
                devices.desktop_reading(plan, admission)
                if admission.available
                else devices.desktop_window(plan, admission)
            )
        elif trial:
            device = devices.desktop_window(plan, trial)
        else:
            device = devices.probe(plan)
            require(device["state"] == "idle", device["state"], 409)
        env["AIRM_EVALUATION"] = encode(evaluation(plan, device))
        props = units.self_unit(row)
        actual = {
            "run_id": key,
            "boot": row["boot"],
            "device": device,
            "argv": plan["argv"],
            "cwd": plan["cwd"],
            "revision": manifest,
            "environment": plan["environment"],
            "env": env,
            "plan_hash": row["plan_hash"],
            "invocation": row["invocation"],
            "cgroup": row["cgroup"],
        }
        if preflight:
            require(
                device.get("source", "measured") == "measured"
                and device.get("driver") == preflight["readings"][-1]["driver"],
                "gpu_meter",
                409,
            )
            actual["cuda_preflight"] = preflight
            (folder / "meter").mkdir(mode=0o700)
        if restore is not None:
            actual["resume"] = restore
        if plan.get("gpu"):
            from .gpu_profiles import host_budget

            actual["gpu_host"] = host_budget(store.root, plan)
        if admission:
            actual["memory_events_before"] = devices.memory_events(row["cgroup"])
        if "online" in plan.get("gpu", {}):
            if gpu_meter.active(plan):
                require(
                    preflight
                    and plan["gpu"]["online"].get("source") == "measured"
                    and device.get("source", "measured") == "measured",
                    "gpu_boundary",
                    409,
                )
            else:
                require(device.get("source") == "simulated", "gpu_boundary", 409)
            (folder / "control").mkdir(mode=0o700)
        save(folder, "actual.json", actual)
        if admission:
            enter(store, row, props, folder, actual, admission)
        else:
            enter(store, row, props, folder, actual)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, Problem) as exc:
        reason = failure_reason(exc, "supervisor_error")
        with store.tx(True) as db:
            current = owned(db, key, token)
            if not current["consumed_at"]:
                block(db, current, reason, exc.changes if isinstance(exc, InputDrift) else None)
            elif current["ended_at"] is None:
                update(db, current, "unknown", reason=reason)


if __name__ == "__main__":
    os.umask(0o077)
    supervise(Store.configured(), sys.argv[1], sys.argv[2])
