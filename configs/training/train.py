"""Small deterministic training payload. No credentials, downloads, third-party code or pickle."""

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

OUT = Path(os.environ["AIRM_OUTPUT"])
KEY = os.environ["AIRM_RUN_ID"]
BACKEND = os.environ["AIRM_BACKEND"]


def record(event, **values):
    data = {
        "run_id": KEY,
        "boot": os.environ["AIRM_BOOT_ID"],
        "ns": time.monotonic_ns(),
        "pid": os.getpid(),
        "event": event,
        "backend": BACKEND,
        **values,
    }
    line = json.dumps(data, allow_nan=False)
    with (OUT / "observations.jsonl").open("a") as f:
        print(line, file=f, flush=True)
    print(line, flush=True)


def write(name, **fields):
    (OUT / name).write_text(
        json.dumps({"schema": 1, "run_id": KEY, **fields}, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", choices=("0.01", "0.05"), required=True)
    parser.add_argument("--seed", type=int, choices=[17], required=True)
    args = parser.parse_args()
    record("start", seed=args.seed, lr=args.lr)
    if socket.if_nameindex() != [(1, "lo")] or any(
        os.access(p, os.W_OK) for p in ("/code/train.py", "/data/synthetic.json", "/packages", "/")
    ):
        raise RuntimeError("isolation")
    if BACKEND not in ("cuda", "cpu") or (BACKEND == "cpu" and Path("/dev/nvidiactl").exists()):
        raise RuntimeError("device_scope")
    # -IS prevents site startup files, users' packages and import from the working directory.
    sys.path.insert(0, "/packages")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    expected = "2.16.0+" + ("cu132" if BACKEND == "cuda" else "cpu")
    if torch.__version__ != expected:
        raise RuntimeError("environment")
    if BACKEND == "cuda":
        if (
            not torch.cuda.is_available()
            or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 5060 Ti"
            or torch.cuda.get_device_capability(0) != (12, 0)
        ):
            raise RuntimeError("cuda_required")
        torch.cuda.memory.set_per_process_memory_fraction(0.03, device=0)
    source = json.loads(Path("/data/synthetic.json").read_text())
    gen = random.Random(args.seed)
    # A fixed independent validation slice, shared by both learning rates.
    features = torch.tensor(
        [
            [gen.uniform(-1, 1), gen.uniform(-1, 1), 1.0]
            for _ in range(source["train"] + source["validation"])
        ],
        dtype=torch.float32,
        device=BACKEND,
    )
    labels = (features * torch.tensor(source["target"], device=BACKEND)).sum(dim=1)
    weights = torch.tensor(source["start"], device=BACKEND, requires_grad=True)
    train = slice(0, source["train"])
    valid = slice(source["train"], None)

    def loss(part):
        return (((features[part] * weights).sum(dim=1) - labels[part]) ** 2).mean()

    initial = loss(valid).item()
    history = []
    for step in range(1, 25):
        objective = loss(train)
        objective.backward()
        gradient = weights.grad
        if gradient is None or any(
            t.device.type != BACKEND for t in (weights, features, labels, gradient, objective)
        ):
            raise RuntimeError("wrong_backend")
        norm = float(gradient.norm().item())
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("gradient")
        with torch.no_grad():
            weights.add_(gradient, alpha=-float(args.lr))
            weights.grad = None
            value = float(loss(valid).item())
        history.append(value)
        record("step", step=step, train_loss=float(objective.item()), loss=value, gradient=norm)
    final = weights.detach().cpu().tolist()
    if final == source["start"]:
        raise RuntimeError("no_weight_update")
    peak = None
    if BACKEND == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        if not (0 < peak <= 256 * 1024**2):
            raise RuntimeError("cuda_memory")
        # Keep this tiny context visible long enough for the independent NVML monitor.
        time.sleep(2.5)
    write(
        "checkpoint.json",
        backend=BACKEND,
        torch=expected,
        seed=args.seed,
        lr=args.lr,
        steps=24,
        peak_bytes=peak,
        before=source["start"],
        after=final,
        initial=initial,
        loss=history[-1],
    )
    evaluation = json.loads(os.environ["AIRM_EVALUATION"])
    write("metrics.json", observations=[{**evaluation, "value": history[-1]}])
    record("end", steps=24, loss=history[-1], torch=expected, peak_bytes=peak)


if __name__ == "__main__":
    main()
