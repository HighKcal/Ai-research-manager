"""Bounded L2 exercise with the T23 model. CPU is reserved for contract tests."""

import argparse
import hashlib
import json
import math
import os
import re
import socket
import sys
from pathlib import Path

NAME = "t23-transformer-8-v1"


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--mb", required=True, type=int)
    parser.add_argument("--ga", required=True, type=int)
    parser.add_argument("--phase", required=True, choices=("train", "probe"))
    args = parser.parse_args()
    backend = os.environ["AIRM_BACKEND"]
    spec = json.loads(os.environ.get("AIRM_GPU_SPEC", "null"))
    if (
        not isinstance(spec, dict)
        or backend not in ("cpu", "cuda")
        or (args.mb, args.ga) not in ((32, 1), (8, 4))
        or os.environ.get("AIRM_SEED") != "179"
        or type(spec.get("schema")) is not int
        or not isinstance(spec.get("pair"), list)
        or not all(type(v) is int for v in spec["pair"])
        or type(spec.get("ordinal")) is not int
        or not 1 <= spec["ordinal"] <= (2 if args.phase == "probe" else 3)
        or type(spec.get("plan_hash")) is not str
        or not re.fullmatch(r"[a-f0-9]{64}", spec["plan_hash"])
        or spec
        != {
            "schema": 1,
            "report": "airm-training-v1",
            "adapter": NAME,
            "plan_hash": spec["plan_hash"],
            "ordinal": spec["ordinal"],
            "purpose": args.phase,
            "pair": [args.mb, args.ga],
            **({"cuda_trial": "bounded-v1"} if backend == "cuda" else {}),
        }
        or os.path.lexists("/resume")
    ):
        parser.error("requires a matching T23 L2 attempt")
    out = Path(os.environ["AIRM_OUTPUT"])
    evaluation = json.loads(os.environ["AIRM_EVALUATION"])
    if (
        evaluation.get("definition") != "t23-transformer-v1"
        or evaluation.get("dataset") != "t23-transformer-v1"
        or evaluation.get("split") != "validation"
        or evaluation.get("denominator") != 7680
    ):
        parser.error("T23 validation split required")
    if backend == "cuda" and (
        out != Path("/out")
        or os.environ.get("AIRM_RESEARCH") != "1"
        or os.environ.get("AIRM_MONITOR_REQUIRED") != "1"
        or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
        or "," in os.environ["CUDA_VISIBLE_DEVICES"]
        or evaluation.get("source") != "measured"
        or not 0 < int(os.environ["AIRM_TIMEOUT_S"]) <= 40
        or os.environ.get("AIRM_VRAM_LIMIT_MIB") != "3072"
        or os.environ.get("AIRM_MEMORY_LIMIT_MIB") != "6144"
        or socket.if_nameindex() != [(1, "lo")]
        or any(os.access(p, os.W_OK) for p in (__file__, "/packages", "/"))
    ):
        parser.error("requires an isolated and monitored CUDA trial")
    return backend, spec, out, evaluation


def main():
    backend, spec, out, evaluation = arguments()
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    # These two modules are part of the same pinned research revision.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import t23
    import torch
    from adapter import Journal, digest, publish, sync_directory

    torch.set_num_threads(1)
    torch.manual_seed(179)
    if backend == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    j = Journal(out, spec, backend, torch)
    j.begin("load")
    model = t23.model_for(torch, "transformer")
    initial = t23.sha(model.parameters())
    model.to(backend)
    training = t23.dataset(torch, "transformer", 179, False)
    validation = t23.dataset(torch, "transformer", 179, True)
    initial_loss, _, _ = t23.evaluate(torch, model, validation, backend)
    if not math.isfinite(initial_loss):
        raise ArithmeticError("invalid initial loss")
    model.train()
    config = {
        "model": NAME,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen": 0,
        "shape": [96, 192, 288, 384],
        "seed": "179",
        "optimizer": "sgd",
        "dtype": "fp32",
        "backend": backend,
        "reduction": "sum_over_valid_tokens",
        "lr": 0.1,
        "pair": spec["pair"],
        "effective_batch": 32,
        "validation": "fixed_7680",
        "training_hash": t23.sha(training),
        "validation_hash": t23.sha(validation),
    }
    order = torch.Generator().manual_seed(182)
    j.emit("load")
    probe = spec["purpose"] == "probe"
    inputs = []
    for index in range(4 if probe else 8):
        j.begin("input")
        ids = torch.randperm(32, generator=order) + (index % 4) * 32
        x, y, units, total = t23.update(torch, model, training, backend, j.micro, ids, 0.1)
        loss = total.item()
        if not math.isfinite(loss):
            raise ArithmeticError("invalid training loss")
        inputs.append(t23.sha([ids, x, y]))
        j.emit("warmup" if index == 0 else "update", units, x.shape[1], ids.tolist(), loss)

    j.begin("validation")
    value, correct, count = t23.evaluate(torch, model, validation, backend)
    if not math.isfinite(value) or count != 7680:
        raise ArithmeticError("invalid validation")
    j.emit("validation", count, 384)
    j.begin("save")
    weights = torch.cat([p.detach().cpu().flatten() for p in model.parameters()])
    if t23.sha(model.parameters()) == initial or not torch.isfinite(weights).all():
        raise ArithmeticError("invalid weights")
    raw = weights.numpy().astype("<f4", copy=False).tobytes()
    with (out / "weights.f32").open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    saved = {
        "weights_sha256": hashlib.sha256(raw).hexdigest(),
        "update": j.update,
        "correct": correct,
        "denominator": count,
        "initial_loss": initial_loss,
        "loss": value,
    }
    publish(out / "model.json", saved)
    if not probe:
        publish(
            out / "metrics.json",
            {
                "schema": 1,
                "run_id": j.key["run_id"],
                "observations": [evaluation | {"value": value}],
            },
        )
    j.emit("save")
    # This contract has no failure recovery, checkpoint or online command.
    report = j.key | {
        "purpose": spec["purpose"],
        "model_hash": digest(saved),
        "actual_config": config,
        "framework": {"name": "torch", "version": str(torch.__version__)},
        "device": os.environ["CUDA_VISIBLE_DEVICES"] if j.cuda else "cpu",
        "phases": j.phases,
        "last_seq": j.seq,
        "updates": j.update,
        "samples": j.update * 32,
        "tokens": j.units,
        "allocated_peak_b": j.allocated,
        "reserved_peak_b": j.reserved,
        "status": "complete",
        "failure": None,
        "checkpoint_manifest": None,
        "initial_hash": initial,
        "input_hashes": inputs,
    }
    if j.meter:
        report.update(edges=j.edges, allocator_b=j.allocator)
    publish(out / "airm-report.json", report)
    sync_directory(out)


if __name__ == "__main__":
    main()
