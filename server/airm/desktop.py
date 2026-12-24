"""Narrow admission for a supervised, one-pair hardware test, never a device-wide allowlist.

Normal runs have no such lease. It is additive to the diagnostic/CUDA grant, tied to
a live local issuer and checked on every reading. The device itself stays busy.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path

from .common import Problem, Record, boot_id, decode, digest, require
from .db import Store
from .secrets import local_file

BINARIES = {
    "/usr/libexec/xdg-desktop-portal-gnome",
    "/opt/google/chrome/chrome",
    "/usr/bin/sunshine",
}
MIN_FREE = 4096 << 20
MAX_BACKGROUND = 512 << 20
MAX_LOAD = 20
WINDOW = 10.0
MAX_GAP = 1.5
DURATION = 180
SCOPE = ["b4", "b4", "cuda", "cuda"]


def identity(pid: str, *, binaries: set[str] | None = None) -> Record:
    require(pid.isascii() and pid.isdecimal() and str(int(pid)) == pid and int(pid) > 0, "busy")
    folder = Path("/proc") / pid
    exe = folder / "exe"
    start = int((folder / "stat").read_text().rsplit(")", 1)[1].split()[19])
    path = os.readlink(exe)
    require(path in (BINARIES if binaries is None else binaries), "busy")
    info = exe.stat()
    require(
        folder.stat().st_uid == os.getuid()
        and info.st_uid == 0
        and not info.st_mode & 0o022
        and os.path.samestat(info, os.stat(path))
        and int((folder / "stat").read_text().rsplit(")", 1)[1].split()[19]) == start,
        "busy",
    )
    return {"exe": path, "start": start, "ino": info.st_ino, "dev": info.st_dev}


@dataclass(frozen=True)
class Trial:
    store: Store
    receipt: Record
    checksum: str

    def live(self):
        item = self.receipt
        issuer, fd, stamp = item["issuer"], item["fd"], item["monotonic"]
        require(
            type(issuer) is int
            and issuer > 0
            and type(fd) is int
            and fd >= 0
            and item["scope"] == SCOPE
            and 0 <= time.monotonic() - stamp < DURATION
            and item["boot"] == boot_id()
            and item["uid"] == os.getuid()
            and item["home"] == str(self.store.root)
            and os.path.samefile(
                self.store.root / "secrets/desktop-trial", f"/proc/{issuer}/fd/{fd}"
            )
            and digest(local_file(self.store, "desktop-trial")) == self.checksum,
            "gpu_unverified",
            409,
        )

    def review(self, gpu: Record, *, running: bool = False) -> Record:
        """Check the external compute set only. Never persist other applications' PIDs."""
        self.live()
        try:
            return check_background(self.receipt, gpu, running=running)
        except OSError, ValueError, KeyError, TypeError, IndexError:
            raise Problem(409, "probe_error") from None


def check_background(receipt: Record, gpu: Record, *, running: bool = False) -> Record:
    require(
        gpu["state"] == "busy"
        and gpu["uuid"] == receipt["gpu_uuid"]
        and gpu.get("source") is None
        and gpu.get("device_count") == 1,
        "probe_error",
        409,
    )
    processes = gpu["compute"]
    pins = receipt["desktop"]
    require(
        len(processes) == len(BINARIES)
        and set(processes) == set(pins)
        and set(pins) <= set(gpu["graphics"])
        and {p["exe"] for p in pins.values()} == BINARIES
        and all(identity(pid) == pin for pid, pin in pins.items()),
        "external_compute" if running else "busy",
        409,
    )
    load = gpu["utilization_percent"]
    require(
        type(load) is int
        and 0 <= load <= 100
        and type(gpu.get("temperature_c")) is int
        and all(type(n) is int and n >= 0 for n in processes.values()),
        "probe_error",
        409,
    )
    require(running or load <= MAX_LOAD, "busy", 409)
    require(
        gpu["free_bytes"] >= MIN_FREE and sum(processes.values()) <= MAX_BACKGROUND,
        "insufficient_memory",
        409,
    )
    return {
        "desktop_count": len(processes),
        "desktop_vram_bytes": sum(processes.values()),
    }


def for_run(store: Store, row: Record) -> Trial | None:
    if row["device"] != "gpu":
        return None
    try:
        raw = local_file(store, "desktop-trial")
    except FileNotFoundError:
        return None
    except Problem as exc:
        if exc.code == "path_missing":
            return None
        raise
    try:
        item = decode(raw)
        trial = Trial(store, item, digest(raw))
        trial.live()
        ids = item["run_ids"]
        index = row["position"] - 1
        require(
            isinstance(ids, list)
            and isinstance(item["plan_hashes"], list)
            and len(ids) == len(set(ids)) == len(item["plan_hashes"]) == 2
            and index in (0, 1)
            and ids[index] == row["run_id"]
            and item["gpu_uuid"] == row["plan"]["gpu_uuid"]
            and item["plan_hashes"][index] == row["plan_hash"]
            and item["batch_id"] == row["batch_id"]
            and item["kind"] == ("cuda" if row["plan"].get("training") == "cuda" else "b4")
            and not row["retry_of"],
            "gpu_unverified",
            409,
        )
        if index:
            with store.tx() as db:
                first = db.execute(
                    "SELECT * FROM runs WHERE run_id=? AND batch_id=?", (ids[0], row["batch_id"])
                ).fetchone()
                require(
                    first
                    and first["state"] == "succeeded"
                    and first["collection"] == "valid"
                    and first["exit_code"] == 0
                    and first["released_at"]
                    and first["cleaned_at"]
                    and first["metrics"]["source"] == "measured"
                    and (item["kind"] == "cuda" or first["metrics"]["value"] == 16)
                    and first["plan_hash"] == item["plan_hashes"][0],
                    "gpu_unverified",
                    409,
                )
        return trial
    except OSError, ValueError, KeyError, TypeError, IndexError:
        raise Problem(409, "gpu_unverified") from None
