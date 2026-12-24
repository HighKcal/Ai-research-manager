"""Example only. Other projects can choose their own model, data, CLI and framework."""

import argparse
import json
import math
import os
import random
import socket
import time
from pathlib import Path

OUTPUT = Path(os.environ["AIRM_OUTPUT"])
RUN = os.environ["AIRM_RUN_ID"]
DEVICE = os.environ["AIRM_BACKEND"]


def record(event, **fields):
    line = json.dumps(
        {
            "run_id": RUN,
            "boot": os.environ["AIRM_BOOT_ID"],
            "pid": os.getpid(),
            "ns": time.monotonic_ns(),
            "event": event,
            "device": DEVICE,
            **fields,
        },
        allow_nan=False,
    )
    with (OUTPUT / "observations.jsonl").open("a") as stream:
        print(line, file=stream, flush=True)
    print(line, flush=True)


def save(name, **values):
    (OUTPUT / name).write_text(json.dumps({"run_id": RUN, "schema": 1, **values}, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    seed = int(os.environ["AIRM_SEED"])
    record("start", seed=seed, **vars(args))
    data = Path(os.environ["AIRM_DATA"]) / "points.json"
    if socket.if_nameindex() != [(1, "lo")] or any(
        os.access(path, os.W_OK) for path in (data, __file__, "/packages", "/")
    ):
        raise RuntimeError("input isolation")
    if DEVICE == "cpu" and Path("/dev/nvidiactl").exists():
        raise RuntimeError("unexpected device")
    import torch

    torch.set_num_threads(1)
    if DEVICE == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA required")
        if limit := os.environ.get("AIRM_VRAM_LIMIT_MIB"):
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.memory.set_per_process_memory_fraction(
                min(1.0, (int(limit) << 20) / total), 0
            )
    fixture = json.loads(data.read_text())
    rng = random.Random(fixture["data_seed"])
    points = [rng.uniform(-1, 1) for _ in range(fixture["train"] + fixture["validation"])]
    features = torch.tensor(
        [[x**i for i in range(args.degree + 1)] for x in points], device=DEVICE, dtype=torch.float32
    )
    labels = torch.tensor(
        [sum(w * x**i for i, w in enumerate(fixture["target"])) for x in points],
        device=DEVICE,
        dtype=torch.float32,
    )
    rng = random.Random(seed)
    initial = [rng.uniform(-0.1, 0.1) for _ in range(args.degree + 1)]
    weights = torch.tensor(initial, device=DEVICE, dtype=torch.float32, requires_grad=True)
    train, valid = slice(fixture["train"]), slice(fixture["train"], None)

    def loss(part):
        return ((features[part].mul(weights).sum(dim=1) - labels[part]) ** 2).mean()

    before = loss(valid).item()
    for step in range(1, args.steps + 1):
        objective = loss(train)
        objective.backward()
        if weights.grad is None or any(
            data.device.type != DEVICE
            for data in (features, labels, weights, objective, weights.grad)
        ):
            raise RuntimeError("training backend")
        gradient = weights.grad.norm().item()
        if not math.isfinite(gradient):
            raise RuntimeError("gradient")
        with torch.no_grad():
            weights.add_(weights.grad, alpha=-args.lr)
            weights.grad = None
            record(
                "step",
                step=step,
                train=objective.item(),
                gradient=gradient,
                loss=loss(valid).item(),
            )
    model = weights.detach().cpu().tolist()
    value = loss(valid).item()
    peak = None
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        # Give the independent sampler time to see even this tiny example.
        time.sleep(2)
    save(
        "checkpoint.json",
        **vars(args),
        seed=seed,
        device=DEVICE,
        torch=torch.__version__,
        before=initial,
        after=model,
        initial=before,
        loss=value,
        peak_bytes=peak,
    )
    evaluation = json.loads(os.environ["AIRM_EVALUATION"])
    save("metrics.json", observations=[{**evaluation, "value": value}])
    record("end", loss=value, peak_bytes=peak)


if __name__ == "__main__":
    main()
