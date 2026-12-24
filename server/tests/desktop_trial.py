"""Manual only. One local consent file for one B4 pair followed by one CUDA pair."""

import os
import time
from contextlib import contextmanager
from pathlib import Path

from airm import desktop, devices, training
from airm.common import Record, boot_id, decode, digest, encode, require
from airm.db import Store, private_directory
from airm.files import beneath, read_fd, root_handle, sync_dir
from airm.secrets import create_secret


def load(directory: Path, kind: str, uuid: str) -> Record:
    private_directory(directory)
    with root_handle(directory) as root, beneath(root, "desktop.json") as f:
        require(
            os.fstat(f).st_uid == os.getuid() and not os.fstat(f).st_mode & 0o077,
            "private_file_required",
        )
        data = read_fd(f, 16384)
        consent = decode(data)
        require(
            consent["scope"] == desktop.SCOPE
            and consent["directory"] == str(directory)
            and kind in ("b4", "cuda")
            and consent["boot"] == boot_id()
            and consent["uid"] == os.getuid()
            and consent["gpu_uuid"] == uuid
            and 0 <= time.time() - consent["at"] < 3600
            and not (directory / (kind + ".claimed")).exists(),
            "gpu_unverified",
        )
        if kind == "cuda":
            with beneath(root, "b4.verified") as proof:
                require(read_fd(proof, 128) == digest(data).encode(), "diagnostic_required")
    return consent | {"approval": digest(data)}


def preflight(directory: Path, kind: str, uuid: str) -> Record:
    consent = load(directory, kind, uuid)
    gpu = devices.probe({"device": "gpu", "gpu_uuid": uuid, "min_vram_mib": 1536}, graphics=True)
    training.verify_hardware(gpu)
    desktop.check_background(consent, gpu)
    return consent


@contextmanager
def issue(store: Store, keys: list[str], consent: Record | None, kind: str):
    if consent is None:
        yield
        return
    directory = Path(consent["directory"])
    require(load(directory, kind, consent["gpu_uuid"]) == consent, "gpu_unverified")
    with store.tx() as db:
        rows = db.execute("SELECT * FROM runs ORDER BY position").fetchall()
        require(
            len(keys) == len(rows) == len(set(keys)) == 2
            and [r["run_id"] for r in rows] == keys
            and all(
                r["state"] == "queued"
                and not r["token"]
                and r["batch_id"] == rows[0]["batch_id"]
                and r["plan"]["gpu_uuid"] == consent["gpu_uuid"]
                for r in rows
            ),
            "gpu_unverified",
        )
    # O_EXCL claim survives failure, expiry and helper death. Never rearm that pair.
    create_secret(directory / (kind + ".claimed"), encode(keys).encode())
    path = store.root / "secrets/desktop-trial"
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as lease:
        try:
            receipt = consent | {
                "issuer": os.getpid(),
                "fd": lease.fileno(),
                "monotonic": time.monotonic(),
                "home": str(store.root),
                "kind": kind,
                "run_ids": keys,
                "batch_id": rows[0]["batch_id"],
                "plan_hashes": [r["plan_hash"] for r in rows],
            }
            lease.write(encode(receipt).encode())
            lease.flush()
            os.fsync(lease.fileno())
            sync_dir(path.parent)
            require(desktop.for_run(store, rows[0]) is not None, "gpu_unverified")
            yield
        finally:
            path.unlink(missing_ok=True)
            sync_dir(path.parent)


def verify(lab, keys: list[str], consent: Record | None, kind: str):
    if not consent:
        return
    for key in keys:
        r = lab.pc.get("/runs/" + key)
        device = r["actual"]["device"]
        window = device["window"]
        require(
            r["state"] == "succeeded"
            and r["collection"] == "valid"
            and r["released_at"]
            and device["state"] == "busy"
            and device["desktop_count"] == 3
            and window["duration_ms"] >= 10000
            and window["peak_percent"] <= 20
            and window["min_free_bytes"] >= 4096 << 20
            and window["samples"] >= 8
            and "compute" not in device
            and "graphics" not in device
            and all(
                s["gpu"]["desktop_count"] == 3
                and not s["errors"]
                and "graphics" not in s["gpu"]
                and not training.limit(s, desktop_trial=True)
                for s in r["resources"]
            ),
            "desktop_evidence",
        )
        print(
            kind,
            key[:8],
            "window ms, readings, peak %, min free MiB",
            window["duration_ms"],
            window["samples"],
            window["peak_percent"],
            window["min_free_bytes"] >> 20,
            flush=True,
        )
    create_secret(Path(consent["directory"]) / (kind + ".verified"), consent["approval"].encode())
