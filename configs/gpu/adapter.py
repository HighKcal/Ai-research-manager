"""Optional AIRM example. Only imports the research runtime inside its own process."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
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
        or spec["purpose"] not in {"probe", "train", "retry"}
    ):
        parser.error("attempt does not match the registered recipe")
    return spec


def allocation_message(error):
    """Recognize only the allocator diagnostic. Unknown or mixed text needs review."""
    text = str(error)
    if error.__context__ is not None or error.__cause__ is not None:
        return False
    if text == "CUDA out of memory.":
        return True
    if len(text) > 8192 or not text.isascii() or not text.isprintable():
        return False
    size = r"\d+(?:\.\d+)? (?:bytes|KiB|MiB|GiB|TiB)"
    prefix = re.match(rf"CUDA out of memory\. Tried to allocate {size}\.", text)
    if not prefix:
        return False
    tail = text[prefix.end() :].strip()
    # Device and process statistics can disclose other jobs. Do not publish them.
    statistics = (
        rf"GPU 0 has a total capacity of {size}(?: of which {size} is free)?\.",
        rf"(?:Including non-PyTorch memory, this process|Process \d+) has {size} memory in use\.",
        rf"Of the allocated memory {size} is allocated by PyTorch,(?: with {size} allocated in private pools \(e\.g\., CUDA Graphs\),)? and {size} is reserved by PyTorch but unallocated\.",
        r"If reserved but unallocated memory is large try setting PYTORCH_(?:CUDA_)?ALLOC_CONF=expandable_segments:True to avoid fragmentation\.",
        r"See documentation for Memory Management +\(https://(?:docs\.)?pytorch\.org/(?:docs/)?stable/notes/cuda\.html#environment-variables\)",
    )
    while tail:
        part = next((m for s in statistics if (m := re.match(s, tail))), None)
        if part is None:
            return False
        tail = tail[part.end() :].lstrip()
    return True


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
        self.saved = None
        self.stage = "load"
        self.start = time.monotonic_ns()
        (self.out / "airm-steps.jsonl").touch(exist_ok=False)

    def begin(self, stage):
        self.stage = stage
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

    def fail(self, error):
        # An OOM exception class can be shared by CPU and CUDA allocators.
        # The stage, device context and independent run evidence are mandatory.
        is_cuda_oom = (
            self.cuda
            and type(error) is self.torch.cuda.OutOfMemoryError
            and allocation_message(error)
            and self.torch.cuda.is_initialized()
            and self.torch.cuda.current_device() == 0
            and self.torch.cuda.device_count() == 1
        )
        code, kind = (
            ("cuda_out_of_memory", "torch.cuda.OutOfMemoryError")
            if is_cuda_oom
            else ("host_oom", "MemoryError")
            if isinstance(error, MemoryError)
            else ("numeric", "ArithmeticError")
            if isinstance(error, ArithmeticError)
            else ("storage", "OSError")
            if isinstance(error, OSError)
            else ("data", "ValueError")
            if isinstance(error, ValueError)
            else ("runtime", "RuntimeError")
        )
        free = allocated = reserved = peak_a = peak_r = None
        if self.cuda:
            cuda = self.torch.cuda
            free = cuda.mem_get_info()[0]
            allocated = cuda.memory_allocated()
            reserved = cuda.memory_reserved()
            peak_a = cuda.max_memory_allocated()
            peak_r = cuda.max_memory_reserved()
            self.allocated = max(peak_a, self.allocated or 0)
            self.reserved = max(peak_r, self.reserved or 0)
        self.finish(
            self.saved,
            {
                "code": code,
                "exception": kind,
                "backend": self.config["backend"],
                "device": os.environ["CUDA_VISIBLE_DEVICES"] if self.cuda else "cpu",
                "phase": self.stage,
                "last_update": self.update,
                "last_checkpoint": None,
                "shape_bucket": 0 if self.stage in {"load", "save"} else 16 if self.update else 8,
                "requested_b": None,
                "free_b": free,
                "allocated_b": allocated,
                "reserved_b": reserved,
                "allocated_peak_b": peak_a,
                "reserved_peak_b": peak_r,
                "seq": self.seq + 1,
                "elapsed_ms": (time.monotonic_ns() - self.start) / 1_000_000,
            },
        )

        return is_cuda_oom

    def finish(self, model, failure=None):
        report = self.key | {
            "purpose": self.plan["purpose"],
            "model_hash": digest(model) if model is not None else None,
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
            "status": "failed" if failure else "complete",
            "failure": failure,
            "checkpoint_manifest": None,
        }
        publish(self.out / "airm-report.json", report)


def train(journal, torch, np):
    j = journal
    device = j.config["backend"]
    j.begin("load")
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
        j.begin("group")
        samples = order[step * 16 : (step + 1) * 16]
        width = 8 if step == 0 else 16
        lengths = [width] + [1 + i % width for i in samples[1:]]
        count = sum(lengths)
        # Keep the logical order and loss denominator on the host. Only the
        # chosen microbatch crosses the device boundary at a time.
        mask = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
        x = torch.randn(16, width, 4) * float(numpy.uniform(0.95, 1.05))
        x += (rng.random() - 0.5) * 0.01
        w.grad = None
        losses = []
        for start in range(0, 16, j.micro):
            part = slice(start, start + j.micro)
            j.stage = "input"
            batch = x[part].to(device)
            valid_mask = mask[part].to(device)
            j.stage = "forward"
            residual = batch @ w - batch @ target
            loss = (residual.square() * valid_mask).sum() / count
            j.stage = "backward"
            loss.backward()
            losses.append(loss.detach())
            del batch, valid_mask, residual, loss
        j.stage = "optimizer"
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
    j.begin("validation")
    with torch.no_grad():
        valid = torch.arange(1024, device=device, dtype=torch.float32).reshape(16, 16, 4).sin()
        score = float(((valid @ w) - (valid @ target)).square().mean())
    j.emit("validation", 256, 16)
    j.begin("save")
    model = {"weights": w.detach().tolist(), "ema": ema.tolist(), "update": j.update}
    publish(j.out / "model.json", model)
    j.saved = model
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
    j.emit("save")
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
    try:
        train(journal, torch, numpy)
    except (RuntimeError, ArithmeticError, ValueError, MemoryError, OSError) as exc:
        # Publish only the unambiguous class. Prior warnings and chained
        # failures must not silently become permission for another attempt.
        if journal.fail(exc):
            print("AIRM: torch.cuda.OutOfMemoryError", file=sys.stderr, flush=True)
            raise SystemExit(1) from None
        raise


if __name__ == "__main__":
    main()
