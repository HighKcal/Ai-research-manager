"""Fixed, local T23 specifications. Importing them never inspects a device."""

import itertools
from pathlib import Path
from typing import Any

from airm.catalog import Specification
from airm.common import PLATFORM, Record

SOURCE = PLATFORM / "configs/gpu/t23.py"
MIB = 1 << 20
UPDATES = 64
MIN_FREE = 5120
VRAM = 3072
RAM = 6144
TIMEOUT = 120


def case(kind: str) -> Record:
    # Derive the declared counts without importing the research program.
    shape: dict[str, Any] = {"fixed_groups": True}
    if kind == "cnn":
        batch, outputs, seed = 64, 64, 173
        channels = [3, 24, 32, 48, 64]
        count = sum((i * 9 + 1) * o for i, o in itertools.pairwise(channels)) + 65 * 8
        shape.update(unit="samples", resolution=[128, 128], bucket="rgb128")
        # The first two ReLU results are live together during training.
        sizes = [24 * 128**2, 32 * 128**2]
        loss = "sum_over_samples"
    elif kind == "transformer":
        batch, outputs, seed = 32, 8 * (96 + 192 + 288 + 384), 179
        width = 96
        block = (
            (width + 1) * width * 4 + (width + 1) * 3 * width + (3 * width + 1) * width + 4 * width
        )
        count = (256 + 384) * width + 2 * block + (width + 1) * 16
        shape.update(
            unit="tokens",
            tokens_max=384,
            vocab=16,
            logit_dtype="fp32",
            valid_tokens="padding_mask",
            bucket="tokens96_384",
        )
        # The explicit attention implementation materializes all heads.
        sizes = [4 * 384**2]
        loss = "sum_over_valid_tokens"
    else:
        raise ValueError("unknown workload")
    shape["tensors"] = [{"start": 0, "end": 1, "elements": n, "dtype": "fp32"} for n in sizes]
    pairs = [[batch, 1], [batch // 4, 4]]
    profile = {
        "schema": 1,
        "level": "L1",
        "workload": kind,
        "model": {
            "identity": "synthetic_" + kind + "_v1",
            "total": count,
            "trainable": count,
            "weights": "fp32",
            "grads": "fp32",
            "master": "none",
            "optimizer": "sgd",
            "autocast": "none",
        },
        "shape": shape,
        "bindings": {"micro": "mb", "accum": "ga"},
        "pairs": pairs,
        "effective_batch": batch,
        "fixed": [
            "seed",
            "model",
            "dataset",
            "split",
            "updates",
            "lr",
            "optimizer",
            "autocast",
        ],
        "loss_reduction": loss,
        "ram_b": 2048 * MIB,
        "output_b": 8 * MIB,
    }
    return {
        "kind": kind,
        "seed": seed,
        "profile": profile,
        "evaluation": {
            "metric": "cross_entropy",
            "definition": "t23-" + kind + "-v1",
            "unit": "nats",
            "denominator": outputs,
            "aggregation": "mean",
            "interval": "last",
            "direction": "lower",
            "source": "measured",
        },
        "policy": {
            "mode": "recommend",
            "goal": "memory",
            "allow": ["micro_accum_pair"],
            "pairs": pairs,
            "headroom_mib": 1536,
        },
    }


def project_spec(kind: str, root: Path, venv: Path, uuid: str | None) -> Specification:
    c = case(kind)
    return Specification.model_validate(
        {
            "name": "T23 " + kind,
            "root": str(root),
            "entry": SOURCE.name,
            "files": [SOURCE.name],
            "dataset": "t23-" + kind + "-v1",
            "split": "validation",
            "gpu_uuid": uuid,
            "evaluation": c["evaluation"],
            "parameters": {"mb": [p[0] for p in c["profile"]["pairs"]], "ga": [1, 4]},
            "required_outputs": ["t23.json", "weights.npz"],
            "research": {
                "venv": str(venv),
                "sharing": "available",
                "editable_arguments": False,
                "arguments": [
                    "--model",
                    kind,
                    "--updates",
                    str(UPDATES),
                    "--mb",
                    "{mb}",
                    "--ga",
                    "{ga}",
                ],
                "seed": c["seed"],
                "timeout_s": TIMEOUT,
                "vram_limit_mib": VRAM,
                "min_vram_mib": MIN_FREE,
                "memory_limit_mib": RAM,
            },
        }
    )
