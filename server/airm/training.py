"""PC-enrolled, immutable synthetic PyTorch form. GPU grants never authorize general jobs."""

import hashlib
import math
import os
import random
import stat
import tomllib
from itertools import pairwise
from pathlib import Path

from . import desktop
from .common import PLATFORM, Record, boot_id, decode, digest, fingerprint, now, require
from .db import DB, Store, all_rows, one
from .files import beneath, read, root_handle

ROOT = PLATFORM / "configs" / "training"
GPU_NAME = "NVIDIA GeForce RTX 5060 Ti"
PEAK = 1024**3
STEPS = 24
LEARNING_RATES = ("0.01", "0.05")


def packages(backend: str) -> Path:
    require(backend in ("cpu", "cuda"), "training_backend")
    return ROOT / (".venv" if backend == "cpu" else ".venv-cuda") / "lib/python3.14/site-packages"


def pinned(backend: str, lock: bytes) -> dict[str, str]:
    entries = tomllib.loads(lock.decode())["package"]
    root = entries[0]
    deps = root["dependencies"] + root["optional-dependencies"][backend]
    required = {}
    while deps:
        ref = deps.pop()
        name = ref["name"]
        choices = [
            p
            for p in entries
            if p["name"] == name and p["version"] == ref.get("version", p["version"])
        ]
        require(len(choices) == 1, "training_lock", 409)
        item = choices[0]
        for extra in ref.get("extra", []):
            deps.extend(item["optional-dependencies"][extra])
        if name in required:
            continue
        required[name] = item["version"]
        deps.extend(item.get("dependencies", []))
    return required


def runtime(backend: str) -> Record:
    root = packages(backend)
    require(root.is_dir() and root.resolve() == root, "training_not_installed", 409)
    lock = (ROOT / "uv.lock").read_bytes()
    versions = pinned(backend, lock)
    actual = {}
    contents = {}
    # The runtime is installed with --link-mode copy. Detect a writable link or a
    # replacement between registration and dispatch, without importing any package.
    with root_handle(root) as fd:

        def walk(folder: int, path: str, depth: int = 0):
            require(depth < 40, "training_path", 409)
            for name in sorted(os.listdir(folder)):
                key = path + name
                info = os.stat(name, dir_fd=folder, follow_symlinks=False)
                require(
                    info.st_uid == os.getuid() and not info.st_mode & 0o002, "training_owner", 409
                )
                if stat.S_ISDIR(info.st_mode):
                    with beneath(folder, name, directory=True) as child:
                        walk(child, key + "/", depth + 1)
                else:
                    with beneath(folder, name) as f:
                        with os.fdopen(f, "rb", closefd=False) as file:
                            contents[key] = hashlib.file_digest(file, "sha256").hexdigest()
                        require(os.fstat(f).st_ctime_ns == info.st_ctime_ns, "training_drift", 409)
                if depth == 0 and name.endswith(".dist-info"):
                    pkg, version = name.removesuffix(".dist-info").rsplit("-", 1)
                    actual[pkg.lower().replace("_", "-")] = version

        walk(fd, "")
    require(versions == actual, "training_versions", 409)
    return {
        "backend": backend,
        "torch": versions["torch"],
        "lock": digest(lock),
        "site_hash": fingerprint(contents),
        "file_count": len(contents),
        "versions": versions,
        "timeout_s": 60,
        "vram_limit_bytes": PEAK if backend == "cuda" else None,
        "allocator_fraction": 0.03 if backend == "cuda" else None,
    }


def allowed_inputs() -> Record:
    return {
        "code/train.py": digest((ROOT / "train.py").read_bytes()),
        "data/synthetic.json": digest((ROOT / "synthetic.json").read_bytes()),
    }


def register(spec: Record, manifest: Record) -> Record:
    template = decode((ROOT / "project.example.json").read_bytes())
    backend = spec["training"]
    require(
        all(spec[k] == v for k, v in template.items() if k not in ("name", "root", "training"))
        and spec["cwd"] == "."
        and (backend == "cuda") == bool(spec["gpu_uuid"])
        and manifest["files"] == allowed_inputs()
        and not spec["simulation"],
        "training_form",
    )
    return runtime(backend)


def plan_fields(spec: Record, revision: Record, device: str, seed: int) -> Record:
    mode = spec.get("training")
    if not mode:
        return {}
    require(
        device == ("cpu" if mode == "cpu" else "gpu")
        and seed == 17
        and revision["manifest"]["files"] == allowed_inputs(),
        "training_form",
        409,
    )
    return {"training": mode}


def validate_pair(db: DB, key: str) -> list[Record]:
    rows = all_rows(db, "SELECT * FROM runs WHERE batch_id=? ORDER BY position", key)
    require(len(rows) == 2, "training_pair", 409)
    for i, r in enumerate(rows):
        plan = r["plan"]
        require(
            r["device"] == "gpu"
            and plan.get("training") == "cuda"
            and not r["retry_of"]
            and r["position"] == i + 1
            and plan["seed"] == 17
            and plan["parameters"] == {"lr": LEARNING_RATES[i]}
            and plan["environment"]["training"]["backend"] == "cuda"
            and plan["environment"]["training"]["torch"] == "2.16.0+cu132"
            and plan["min_vram_mib"] == 1536
            and plan["evaluation"]["source"] == "measured"
            and r["baseline_id"] == rows[0]["run_id"]
            and not r["dependency_id"]
            and r["revision_id"] == rows[0]["revision_id"]
            and r["project_id"] == rows[0]["project_id"]
            and r["plan_hash"] == fingerprint(plan)
            and plan["gpu_uuid"] == rows[0]["plan"]["gpu_uuid"],
            "training_pair",
            409,
        )
    return rows


def grant_pair(store: Store, key: str):
    from .catalog import project

    stamp = now()
    with store.tx(True) as db:
        rows = validate_pair(db, key)
        p = project(db, rows[0]["project_id"])
        require(
            p["spec"].get("training") == "cuda"
            and p["scope_hash"] == rows[0]["plan"]["scope_hash"],
            "training_form",
            409,
        )
        for row in rows:
            if row["token"] or row["state"] not in ("queued", "held"):
                # A worker restart can track previously started runs but cannot renew them.
                continue
            require(not row["consumed_at"] and not row["blocked_at"], "training_used", 409)
            db.execute(
                "INSERT INTO training_permits VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET boot=excluded.boot,granted_at=excluded.granted_at,"
                "expires_at=excluded.expires_at WHERE plan_hash=excluded.plan_hash AND batch_id=excluded.batch_id",
                (
                    row["run_id"],
                    key,
                    row["plan_hash"],
                    row["plan"]["gpu_uuid"],
                    boot_id(),
                    stamp,
                    stamp + 600000,
                ),
            )


def permission(db: DB, r: Record):
    pair = validate_pair(db, r["batch_id"])
    require(
        any(x["run_id"] == r["run_id"] and x["plan_hash"] == r["plan_hash"] for x in pair),
        "training_pair",
        409,
    )
    grant = one(
        db,
        "SELECT * FROM training_permits WHERE run_id=? AND batch_id=? AND plan_hash=? AND gpu_uuid=?",
        r["run_id"],
        r["batch_id"],
        r["plan_hash"],
        r["plan"]["gpu_uuid"],
        status=403,
        code="training_held",
    )
    require(
        grant["boot"] == boot_id() and grant["granted_at"] <= now() < grant["expires_at"],
        "training_expired",
        403,
    )


def verify_hardware(device: Record):
    require(
        device.get("name") == GPU_NAME
        and 7800 * 1024**2 <= device.get("total_bytes", 0) <= 8192 * 1024**2
        and int(device.get("driver", "0").split(".")[0]) >= 595
        and device.get("free_bytes", 0) >= 1536 * 1024**2,
        "training_device",
        409,
    )


def verify_device(device: Record):
    require(device.get("state") == "idle" and device.get("compute") == {}, "training_device", 409)
    verify_hardware(device)


def limit(reading: Record, *, desktop_trial: bool = False) -> str | None:
    gpu = reading.get("gpu")
    if (
        not gpu
        or gpu.get("state") not in ("idle", "busy", "insufficient_memory")
        or "pid_scope" in reading["errors"]
    ):
        return "monitor_lost"
    values = gpu.get("run_vram_bytes")
    if not isinstance(values, dict) or any(type(v) is not int or v < 0 for v in values.values()):
        return "monitor_lost"
    if sum(values.values()) > PEAK:
        return "vram_limit"
    if "external_compute" in reading["errors"]:
        return "external_compute"
    if reading["errors"] or (gpu["state"] == "busy") != bool(values or desktop_trial):
        return "monitor_lost"
    if desktop_trial:
        amount = gpu.get("desktop_vram_bytes")
        if (
            gpu.get("desktop_count") != len(desktop.BINARIES)
            or type(amount) is not int
            or not 0 <= amount <= desktop.MAX_BACKGROUND
        ):
            return "monitor_lost"
    elif "desktop_count" in gpu or "desktop_vram_bytes" in gpu:
        return "monitor_lost"
    return None


def samples() -> list[tuple[float, float, float]]:
    gen = random.Random(17)
    return [(gen.uniform(-1, 1), gen.uniform(-1, 1), 1.0) for _ in range(160)]


def residuals(weights: list[float], features: list[tuple[float, float, float]]) -> list[float]:
    a, b, c = weights
    return [(a - 1.75) * x + (b + 0.5) * y + (c - 0.25) for x, y, _ in features]


def mse(errors: list[float]) -> float:
    return math.fsum(x * x for x in errors) / len(errors)


def score(weights: list[float]) -> float:
    """Independent stdlib validation of the held-out split, without loading a model."""
    return mse(residuals(weights, samples()[128:]))


def verify_steps(model: Record, steps: list[Record]):
    """Recompute the fixed affine-v1 updates in float64, allowing for float32 rounding."""
    require(model["lr"] in LEARNING_RATES, "training_trajectory")
    rate = float(model["lr"])
    inputs = samples()
    train, validation = inputs[:128], inputs[128:]
    weights = [0.125, -0.125, 0.0]

    def close(observed, expected: float) -> bool:
        return type(observed) in (int, float) and math.isclose(
            observed, expected, rel_tol=1e-5, abs_tol=1e-6
        )

    for step in steps:
        errors = residuals(weights, train)
        gradient = [
            2 * math.fsum(r * x[j] for r, x in zip(errors, train, strict=True)) / len(train)
            for j in range(3)
        ]
        weights = [w - rate * g for w, g in zip(weights, gradient, strict=True)]
        require(
            close(step["train_loss"], mse(errors))
            and close(step["gradient"], math.hypot(*gradient))
            and close(step["loss"], mse(residuals(weights, validation))),
            "training_trajectory",
        )
    require(
        all(close(a, b) for a, b in zip(model["after"], weights, strict=True)),
        "training_trajectory",
    )


def verify_out(r: Record, out: Path, value: float, files: Record) -> Record:
    backend = r["plan"]["training"]
    with root_handle(out) as folder:

        def artifact(name: str):
            data = read(folder, name)
            require(digest(data) == files[name]["sha256"], "output_unstable")
            return data

        model = decode(artifact("checkpoint.json"))
        rows = [decode(line) for line in artifact("observations.jsonl").splitlines()]
    require(
        len(rows) == STEPS + 2
        and [x["event"] for x in rows] == ["start", *(["step"] * STEPS), "end"]
        and all(
            x["run_id"] == r["run_id"]
            and x["boot"] == r["boot"]
            and x["backend"] == backend
            and x["pid"] == r["ns_pid"]
            for x in rows
        )
        and all(a["ns"] < b["ns"] for a, b in pairwise(rows))
        and r["started_ns"] <= rows[0]["ns"] < rows[-1]["ns"] <= r["ended_ns"],
        "training_observations",
    )
    require(
        model["run_id"] == r["run_id"]
        and model["schema"] == 1
        and model["backend"] == backend
        and model["torch"] == r["plan"]["environment"]["training"]["torch"] == rows[-1]["torch"]
        and model["lr"] == r["plan"]["parameters"]["lr"] == rows[0]["lr"]
        and model["seed"] == rows[0]["seed"] == 17
        and model["steps"] == rows[-1]["steps"] == STEPS
        and model["peak_bytes"] == rows[-1]["peak_bytes"]
        and all(
            x["step"] == i
            and 0 < x["gradient"] < 1e6
            and 0 <= x["loss"] < 1e6
            and 0 <= x["train_loss"] < 1e6
            for i, x in enumerate(rows[1:-1], 1)
        )
        and model["before"] == [0.125, -0.125, 0.0]
        and len(model["after"]) == 3
        and model["after"] != model["before"]
        and model["loss"] == value == rows[-1]["loss"] == rows[-2]["loss"]
        and math.isclose(model["initial"], score(model["before"]), rel_tol=1e-5)
        and math.isclose(value, score(model["after"]), rel_tol=1e-5),
        "training_checkpoint",
    )
    verify_steps(model, rows[1:-1])
    if backend == "cuda":
        with root_handle(out.parent) as folder:
            readings = [decode(line) for line in read(folder, "resources.jsonl").splitlines()]
        trial = r["actual"]["device"].get("desktop_count") is not None
        require(
            type(model["peak_bytes"]) is int
            and 0 < model["peak_bytes"] <= 256 * 1024**2
            and all(
                x["run_id"] == r["run_id"]
                and x.get("gpu")
                and x["gpu"].get("uuid") == r["plan"]["gpu_uuid"]
                and not limit(x, desktop_trial=trial)
                and set(x["gpu"]["run_vram_bytes"]) <= {str(r["pid"])}
                for x in readings
            )
            and all(a["mono_ns"] < b["mono_ns"] for a, b in pairwise(readings))
            and any(
                r["started_ns"] <= x["mono_ns"] <= r["ended_ns"]
                and x["gpu"]["run_vram_bytes"].get(str(r["pid"]))
                for x in readings
            ),
            "cuda_evidence",
        )
    else:
        require(model["peak_bytes"] is None and r["device"] == "cpu", "training_backend")
    return {
        "steps": STEPS,
        "initial": model["initial"],
        "loss": value,
        "history": [x["loss"] for x in rows[1:-1]],
        "gradient": rows[-2]["gradient"],
        "backend": backend,
        "peak_bytes": model["peak_bytes"],
        "torch": model["torch"],
        "before": model["before"],
        "after": model["after"],
    }
