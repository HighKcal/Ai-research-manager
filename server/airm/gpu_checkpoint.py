"""Only handle a bounded manifest and opaque hashes in the server, never training state."""

import os
import re
from pathlib import Path

from .common import Record, decode, digest, encode, fingerprint, require
from .files import beneath, read_fd, root_handle, stream_hash

MAX_MANIFEST = 16 * 1024
MAX_STATE = 128 * 1024
PAUSE = 4
EXIT = 75
IDS = ("project_id", "revision_id", "gpu_plan_id")
HASHES = ("content_hash", "environment_hash", "profile_hash", "consent_hash")


def identifier(value: object, length: int) -> bool:
    return (
        isinstance(value, str) and len(value) == length and bool(re.fullmatch("[0-9a-f]+", value))
    )


def spec(tag: Record, run_id: str) -> Record:
    purpose = tag["purpose"]
    if tag.get("level") != "L3":
        require("checkpoint" not in tag and purpose != "resume", "gpu_checkpoint")
        return {}
    cp = tag["checkpoint"]
    source = cp["restore"]
    scope = cp["scope"]
    require(
        set(cp) == {"scope", "pause_at", "restore"}
        and set(scope) == set(IDS + HASHES)
        and all(identifier(scope[k], 32) for k in IDS)
        and all(identifier(scope[k], 64) for k in HASHES)
        and purpose in ("probe", "train", "resume")
        and (source is not None) == (purpose == "resume")
        and (
            cp["pause_at"] is None
            or purpose == "train"
            and type(cp["pause_at"]) is int
            and cp["pause_at"] == PAUSE
        ),
        "gpu_checkpoint",
    )
    if source is not None:
        require(
            set(source) == {"run_id", "plan_hash", "manifest_hash", "next_update"}
            and source["run_id"] != run_id
            and identifier(source["run_id"], 32)
            and identifier(source["plan_hash"], 64)
            and identifier(source["manifest_hash"], 64)
            and type(source["next_update"]) is int
            and source["next_update"] == PAUSE + 1,
            "gpu_checkpoint",
        )
    return {"level": "L3", "checkpoint": cp}


def generation(update: int) -> str:
    return f"checkpoint-{update:06d}"


def check(
    row: Record,
    out: Path,
    files: Record,
    config: Record,
    groups: list[list[int]],
    update: int,
    tokens: int,
    *,
    saved: bool,
    metrics: bool,
) -> Record:
    tag = row["plan"]["gpu"]
    folder = generation(update)
    state, manifest = (f"{folder}/{k}.json" for k in ("state", "manifest"))
    names = {"airm-steps.jsonl", "airm-report.json", state, manifest}
    if saved:
        names.add("model.json")
    if metrics:
        names.add("metrics.json")
    require(names == set(files), "gpu_checkpoint")
    with root_handle(out) as fd:
        with beneath(fd, manifest) as entry:
            raw = read_fd(entry, MAX_MANIFEST)
            s = os.fstat(entry)
            require(
                files[manifest]
                == {"identity": [s.st_dev, s.st_ino], "size": len(raw), "sha256": digest(raw)},
                "gpu_checkpoint",
            )
        with beneath(fd, state) as entry:
            s = os.fstat(entry)
            require(
                0 < s.st_size <= MAX_STATE
                and files[state]
                == {
                    "identity": [s.st_dev, s.st_ino],
                    "size": s.st_size,
                    "sha256": stream_hash(entry),
                },
                "gpu_checkpoint",
            )
    sampler = {
        "epoch": 0,
        "order": [n for group in groups for n in group],
        "cursor": 16 * update,
        "next_sample": groups[update][0] if update < len(groups) else None,
        "workers": 0,
        "prefetch": 0,
    }
    versions = row["plan"]["environment"]["research"]["versions"]
    metadata = {
        "name": "state.json",
        "format": "masked-linear-state-v1",
        "size": s.st_size,
        "sha256": files[state]["sha256"],
    }
    expected = {
        "schema": 1,
        "run_id": row["run_id"],
        "plan_hash": row["plan_hash"],
        "scope": tag["checkpoint"]["scope"],
        "config_hash": fingerprint(config),
        "framework": {"torch": versions["torch"], "numpy": versions["numpy"]},
        "update": update,
        "next_update": update + 1,
        "tokens": tokens,
        "sampler_hash": fingerprint(sampler),
        "files": [metadata],
    }
    tensors = {}
    if tag.get("cuda_trial"):
        meta = decode(raw)
        require(isinstance(meta, dict), "gpu_checkpoint")
        for field in ("weights_hash", "ema_hash"):
            require(identifier(meta.get(field), 64), "gpu_checkpoint")
            tensors[field] = meta[field]
        expected.update(tensors)
    require(raw == encode(expected).encode(), "gpu_checkpoint")
    return {
        **tensors,
        "manifest_hash": digest(raw),
        "state_hash": metadata["sha256"],
        "next_update": update + 1,
        "bytes": len(raw) + s.st_size,
    }


def verify_loaded(folder: Path, source: Record, state_hash: str, initial_hash: str):
    """Bind the loaded tensors to the sealed manifest without opening training state."""
    with root_handle(folder) as fd, beneath(fd, "resume/manifest.json") as entry:
        raw = read_fd(entry, MAX_MANIFEST)
    require(digest(raw) == source["manifest_hash"], "gpu_checkpoint")
    meta = decode(raw)
    require(
        meta["weights_hash"] == initial_hash and meta["files"][0]["sha256"] == state_hash,
        "gpu_checkpoint",
    )
