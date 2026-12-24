"""Optional AIRM example. Only imports the research runtime inside its own process."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def publish(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("x") as f:
        f.write(encode(value))
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--mb", type=int, required=True)
    parser.add_argument("--ga", type=int, required=True)
    parser.add_argument("--phase", choices=["probe", "train"], required=True)
    opt = parser.parse_args()
    spec = json.loads(os.getenv("AIRM_GPU_SPEC", "null"))
    if "AIRM_GPU_SPEC" not in os.environ and opt.phase == "train":
        # An ordinary, manually submitted train has no delegated capabilities.
        spec = {"purpose": "train", "plan_hash": None, "pair": [opt.mb, opt.ga]}
    elif (
        not isinstance(spec, dict)
        or type(spec["schema"]) is not int
        or spec["schema"] != 1
        or type(spec["ordinal"]) is not int
        or spec["ordinal"] < 1
        or spec["report"] != "airm-training-v1"
    ):
        parser.error("expected a delegated attempt")
    if (
        not all(type(n) is int for n in spec["pair"])
        or spec["pair"] != [opt.mb, opt.ga]
        or not (opt.mb > 0 and opt.mb * opt.ga == 16)
        or (spec["purpose"] == "probe") != (opt.phase == "probe")
        or spec["purpose"] not in {"probe", "train"}
    ):
        parser.error("attempt does not match the registered recipe")
    return spec


class Journal:
    def __init__(self, out, spec, backend, torch):
        self.out = out
        self.torch = torch
        self.cuda = backend == "cuda"
        self.key = {
            "schema": 1,
            "run_id": os.environ["AIRM_RUN_ID"],
            "plan_hash": spec["plan_hash"],
        }
        self.micro, self.accum = spec["pair"]
        self.phases = {}
        self.seq = self.update = self.units = 0
        self.allocated = self.reserved = None
        self.config = {
            "model": "masked-linear-v1",
            "trainable": 4,
            "frozen": 0,
            "shape": [8, 16],
            "seed": os.environ["AIRM_SEED"],
            "optimizer": "sgd_momentum_fp32",
            "dtype": "fp32",
            "backend": backend,
            "reduction": "sum_over_valid_tokens",
            "clip": 1.0,
            "lr": 0.03,
            "schedule": "inverse_per_update",
            "momentum": 0.9,
            "ema": 0.99,
            "pair": spec["pair"],
            "effective_batch": 16,
            "validation": "fixed_256",
        }
        self.plan = spec

    def begin(self):
        if self.cuda:
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
        self.start = time.monotonic_ns()

    def emit(self, phase, units=0, width=0, samples=None, loss=None):
        if self.cuda:
            self.torch.cuda.synchronize()
        elapsed = (time.monotonic_ns() - self.start) / 1_000_000
        allocated = reserved = None
        if self.cuda:
            allocated = self.torch.cuda.max_memory_allocated()
            reserved = self.torch.cuda.max_memory_reserved()
            self.allocated = max(allocated, self.allocated or 0)
            self.reserved = max(reserved, self.reserved or 0)
        applied = phase in {"warmup", "update"}
        self.seq += 1
        self.phases[phase] = self.phases.get(phase, 0) + 1
        if applied:
            self.update += 1
            self.units += units
        row = self.key | {
            "seq": self.seq,
            "phase": phase,
            "update": self.update,
            "micro": self.micro,
            "accum": self.accum,
            "valid_units": units,
            "unit": "tokens",
            "elapsed_ms": elapsed,
            "allocated_peak_b": allocated,
            "reserved_peak_b": reserved,
            "optimizer_applied": applied,
            "shape_bucket": width,
            "sample_hash": digest(samples) if samples else None,
            "loss": loss,
        }
        with (self.out / "airm-steps.jsonl").open("a") as f:
            f.write(encode(row) + "\n")

    def finish(self, model):
        report = self.key | {
            "purpose": self.plan["purpose"],
            "model_hash": digest(model),
            "actual_config": self.config,
            "framework": {"name": "torch", "version": str(self.torch.__version__)},
            "device": os.environ["CUDA_VISIBLE_DEVICES"] if self.cuda else "cpu",
            "phases": self.phases,
            "last_seq": self.seq,
            "updates": self.update,
            "samples": self.update * 16,
            "tokens": self.units,
            "allocated_peak_b": self.allocated,
            "reserved_peak_b": self.reserved,
            "status": "complete",
            "failure": None,
            "checkpoint_manifest": None,
        }
        publish(self.out / "airm-report.json", report)


def train(journal, torch, np):
    j = journal
    device = j.config["backend"]
    j.begin()
    seed = int.from_bytes(hashlib.sha256(j.config["seed"].encode()).digest()[:4], "big")
    rng = random.Random(seed)
    numpy = np.random.default_rng(seed)
    torch.random.default_generator.manual_seed(seed)
    if j.cuda:
        torch.cuda.manual_seed(seed)
    order = list(range(160))
    rng.shuffle(order)
    target = torch.tensor([0.5, -0.2, 0.7, 1.2], device=device)
    w = torch.randn(4, device=device, requires_grad=True)
    ema = w.detach().clone()
    velocity = None
    j.emit("load")
    total = 3 if j.plan["purpose"] == "probe" else 10
    for step in range(total):
        j.begin()
        samples = order[step * 16 : (step + 1) * 16]
        width = 8 if step == 0 else 16
        lengths = [width] + [1 + i % width for i in samples[1:]]
        count = sum(lengths)
        mask = (
            torch.arange(width, device=device)[None, :]
            < torch.tensor(lengths, device=device)[:, None]
        )
        # Generate a whole logical group in a fixed order. Split only the model work.
        x = torch.randn(16, width, 4, device=device) * float(numpy.uniform(0.95, 1.05))
        x += (rng.random() - 0.5) * 0.01
        w.grad = None
        losses = []
        for start in range(0, 16, j.micro):
            part = slice(start, start + j.micro)
            residual = x[part] @ w - x[part] @ target
            loss = (residual.square() * mask[part]).sum() / count
            loss.backward()
            losses.append(loss.detach())
        with torch.no_grad():
            value = float(torch.stack(losses).sum())
            if not math.isfinite(value):
                raise ArithmeticError
            torch.nn.utils.clip_grad_norm_([w], 1.0, error_if_nonfinite=True)
            if velocity is None:
                velocity = torch.zeros_like(w)
            velocity.mul_(0.9).add_(w.grad)
            w.add_(velocity, alpha=-0.03 / (1 + step))
            ema.mul_(0.99).add_(w, alpha=0.01)
        j.emit("warmup" if step == 0 else "update", count, width, samples, value)
    j.begin()
    with torch.no_grad():
        valid = torch.arange(1024, device=device, dtype=torch.float32).reshape(16, 16, 4).sin()
        score = float(((valid @ w) - (valid @ target)).square().mean())
    j.emit("validation", 256, 16)
    j.begin()
    model = {"weights": w.detach().tolist(), "ema": ema.tolist(), "update": j.update}
    publish(j.out / "model.json", model)
    j.emit("save")
    if j.plan["purpose"] != "probe":
        observation = json.loads(os.environ["AIRM_EVALUATION"]) | {"value": score}
        publish(
            j.out / "metrics.json",
            {
                "schema": 1,
                "run_id": j.key["run_id"],
                "observations": [observation],
            },
        )
    j.finish(model)


def main():
    spec = arguments()
    backend = os.environ["AIRM_BACKEND"]
    if backend not in {"cpu", "cuda"}:
        raise ValueError("unsupported device")
    import numpy
    import torch

    torch.set_num_threads(1)
    journal = Journal(Path(os.environ["AIRM_OUTPUT"]), spec, backend, torch)
    train(journal, torch, numpy)


if __name__ == "__main__":
    main()
