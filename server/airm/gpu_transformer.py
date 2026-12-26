"""Closed T23 Transformer contract. No import or deserialization of training code."""

import math
import struct
from typing import TYPE_CHECKING

from .common import Record, decode, digest, encode, fingerprint, require

if TYPE_CHECKING:
    from .gpu_planner import Profile
    from .gpu_profiles import Context

NAME = "t23-transformer-8-v1"
ENTRY_HASH = "675de5088e40415a7065db465c2b558cf4195b9f458f36ae7bdeb220cfe829b3"
SOURCE_HASH = "10e12c407d5ba0365aaf74074d0f0b303cb97bc3af025a30bc30a1eb61e8f772"
PROFILE_HASH = "f15629d279049c65e9666ad930c9aa929f0f02047faddfef2da068e53e06719f"
# Previously sealed plans still bind the exact per-micro transfer implementation.
LEGACY_SOURCE = "06ba68fb2dbc8d12c323df9a02e598f0789dd551e2816c936c3f491defa12bef"
LEGACY_PROFILE = "2b7b13a402b8b4f443f5fec8ff2af042d7de39e7b1df67bb2540e6f3a200a714"
# Independently frozen from seed 179 on the CPU generator used by both backends.
INITIAL = "0e6fa456cd7dc5ef17161f33e18717a3eb4b6c1df6998419b4a9175b39bdd126"
RAW_INITIAL = "8ae81bacb602b444e9fedc1c2395248e543c366c1e073790db2937b2cc54eb3f"
INPUTS = {
    4: "55020b4a98536661c0c8bc053332b81da6833bce192b3de73ce0de046ebb6b79",
    8: "ff1965d1c138e09ba7ad4ade50af42bdd098645a16085a37f7471369ed007925",
}
WORK = [(384, 12288), (384, 7680), (288, 6912), (192, 5376)] * 2
# Per-token cross entropy from the unmodified T23 CPU loop with the same prefix.
# These guard only this exact workload, never a value used to rank candidates.
LOSSES = (
    3.1160319646199546,
    3.056202697753906,
    2.997709768789786,
    2.9493529910133,
    2.9105199178059897,
    2.857829793294271,
    2.8088325217918113,
    2.766038258870443,
)
VALIDATION = {4: 2.907332674662272, 8: 2.7358065923055013}
# Token and position embeddings, the two blocks and the classifier in parameter order.
# Independent sums and squared norms distinguish a probe export from the full training
# export. The sealed file digest still binds every byte, including its order.
LAYERS = (256 * 96, 384 * 96, 93312, 93312, 1552)
WEIGHTS = {
    4: (
        (-111.032843757, 24311.542943858),
        (0.232851455, 36753.083665261),
        (185.713314581, 449.496675653),
        (212.025840798, 449.976713214),
        (1.577468775, 5.006435468),
    ),
    8: (
        (-111.020741793, 24311.494671295),
        (0.244946632, 36752.856584912),
        (186.155180623, 449.484246102),
        (212.427639485, 450.020454735),
        (1.577468726, 4.753205334),
    ),
}
PARAMETERS = sum(LAYERS)
PAIRS = [[32, 1], [8, 4]]
EVALUATION = {
    "metric": "cross_entropy",
    "definition": "t23-transformer-v1",
    "unit": "nats",
    "denominator": 7680,
    "aggregation": "mean",
    "interval": "last",
    "direction": "lower",
    "source": "measured",
}
ERR = "gpu_transformer"


def validate(ctx: Context, profile: Profile, journal_hash: str):
    spec = ctx.project["spec"]
    policy = ctx.policy
    profile_hash = fingerprint(profile.model_dump(by_alias=True))
    require(
        profile_hash in (PROFILE_HASH, LEGACY_PROFILE)
        and ctx.rev["manifest"]["files"]
        == {
            "code/transformer.py": ENTRY_HASH,
            "code/adapter.py": journal_hash,
            "code/t23.py": SOURCE_HASH if profile_hash == PROFILE_HASH else LEGACY_SOURCE,
        }
        and spec["entry"] == "transformer.py"
        and sorted(spec["files"]) == ["adapter.py", "t23.py", "transformer.py"]
        and spec["cwd"] == "."
        and not spec["data"]
        and not spec["research"]["inputs"]
        and not spec["research"]["editable_arguments"]
        and spec["research"]["arguments"] == ["--mb", "{mb}", "--ga", "{ga}", "--phase", "{phase}"]
        and spec["parameters"] == {"mb": [32, 8], "ga": [1, 4], "phase": ["train", "probe"]}
        and spec["dataset"] == "t23-transformer-v1"
        and spec["split"] == "validation"
        and spec["evaluation"] == EVALUATION
        and set(spec["required_outputs"])
        == {"model.json", "weights.f32", "airm-steps.jsonl", "airm-report.json"}
        and spec["research_environment"]["versions"].get("torch") == "2.16.0+cu132"
        and spec["research_environment"]["versions"].get("numpy")
        and str(ctx.condition.seed) == "179"
        and not {"phase", "purpose"} & set(policy.independent)
        and policy.advice == "off"
        and not policy.max_extra_runs
        and not policy.online_change
        and (
            policy.mode == "reproduce"
            or (
                policy.mode == "auto"
                and 0 < policy.max_probes <= len(policy.pairs) <= 2
                and (
                    policy.goal == "memory"
                    or (
                        profile_hash == PROFILE_HASH
                        and policy.goal == "throughput"
                        and policy.max_probes == 2
                        and sorted(policy.pairs) == sorted(PAIRS)
                    )
                )
                and policy.probe_timeout_s <= 40
                and policy.allow_unmeasured_probe
            )
        ),
        ERR,
    )


def limits(limits: Record):
    require(
        type(limits["timeout_s"]) is int
        and 0 < limits["timeout_s"] <= 40
        and limits["vram_limit_mib"] == 3072
        and limits["memory_limit_mib"] == 6144,
        ERR,
    )


def delegated(row: Record) -> Record:
    plan = row["plan"]
    tag = plan["gpu"]
    p = plan["parameters"]
    pair = [p["mb"], p["ga"]]
    cuda = plan["device"] == "gpu"
    require(
        tag["level"] == "L2"
        and tag["purpose"] in ("train", "probe")
        and p["phase"] == tag["purpose"]
        and pair in PAIRS
        and all(type(v) is int for v in pair)
        and str(plan["seed"]) == "179"
        and type(tag["ordinal"]) is int
        and 1 <= tag["ordinal"] <= (2 if tag["purpose"] == "probe" else 3)
        and not {"online", "checkpoint", "allocator_test", "resume_hash"} & tag.keys()
        and (tag.get("cuda_trial") == "bounded-v1" if cuda else "cuda_trial" not in tag)
        and plan["evaluation"]
        == EVALUATION | {"dataset": "t23-transformer-v1", "split": "validation"},
        ERR,
    )
    if cuda:
        limits(plan["research"])
    return {
        "schema": 1,
        "report": "airm-training-v1",
        "adapter": NAME,
        "ordinal": tag["ordinal"],
        "purpose": tag["purpose"],
        "pair": pair,
        "plan_hash": row["plan_hash"],
        **({"cuda_trial": "bounded-v1"} if cuda else {}),
    }


def configuration(row: Record) -> Record:
    return {
        "model": NAME,
        "trainable": PARAMETERS,
        "frozen": 0,
        "shape": [96, 192, 288, 384],
        "seed": "179",
        "optimizer": "sgd",
        "dtype": "fp32",
        "backend": "cuda" if row["plan"]["device"] == "gpu" else "cpu",
        "reduction": "sum_over_valid_tokens",
        "lr": 0.1,
        "pair": delegated(row)["pair"],
        "effective_batch": 32,
        "validation": "fixed_7680",
        "training_hash": "c8726bacbe622ceb01439620be28c9281d842b898cfa9b858ba9bad9036a1358",
        "validation_hash": "a160003ddcf9411e99f2212d512914d6452b27d50f68b922fd0b21c35900f6f0",
    }


def same_loss(value: float, expected: float):
    require(math.isclose(value, expected, rel_tol=1e-5, abs_tol=1e-5), "gpu_loss")


def model_output(row: Record, root: int, files: Record, model: Record, count: int):
    from .gpu_reports import MAX_ROW, sealed

    weights = sealed(root, files, "weights.f32", 4 * PARAMETERS)
    sha = digest(weights)
    require(
        len(weights) == 4 * PARAMETERS
        and sha != RAW_INITIAL
        and set(model)
        == {"weights_sha256", "update", "correct", "denominator", "initial_loss", "loss"}
        and model["weights_sha256"] == sha
        and type(model["update"]) is int
        and model["update"] == count
        and type(model["correct"]) is int
        and type(model["denominator"]) is int
        and 0 <= model["correct"] <= model["denominator"] == 7680
        and all(
            type(model[k]) is float and 0 <= model[k] and math.isfinite(model[k])
            for k in ("initial_loss", "loss")
        ),
        "gpu_model",
    )
    offset = 0
    for size, (total, squared) in zip(LAYERS, WEIGHTS[count], strict=True):
        layer = struct.unpack_from(f"<{size}f", weights, offset)
        offset += 4 * size
        require(
            all(math.isfinite(v) for v in layer)
            and math.isclose(math.fsum(layer), total, abs_tol=1e-5, rel_tol=1e-5)
            and math.isclose(math.fsum(v * v for v in layer), squared, abs_tol=1e-5, rel_tol=1e-5),
            "gpu_model",
        )
    same_loss(model["initial_loss"], 3.110663477579753)
    same_loss(model["loss"], VALIDATION[count])
    if count == 4:
        require("metrics.json" not in files, "gpu_probe_result")
    else:
        metrics = decode(sealed(root, files, "metrics.json", MAX_ROW))
        require(
            encode(metrics)
            == encode(
                {
                    "schema": 1,
                    "run_id": row["run_id"],
                    "observations": [row["plan"]["evaluation"] | {"value": model["loss"]}],
                }
            ),
            "gpu_model",
        )


def inputs(report: Record, samples: list[str], count: int) -> Record:
    hashes = report["input_hashes"]
    require(
        report["initial_hash"] == INITIAL
        and isinstance(hashes, list)
        and len(hashes) == len(samples) == count
        and fingerprint(list(zip(samples, hashes, strict=True))) == INPUTS[count],
        ERR,
    )
    return {"initial_hash": INITIAL, "input_hashes": hashes}
