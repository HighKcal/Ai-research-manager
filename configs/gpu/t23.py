"""Local T23 fixtures. One ordinary research job trains one model and one fixed partition."""

import argparse
import hashlib
import json
import math
import os
import resource
import socket
import time
from contextlib import contextmanager
from pathlib import Path


def sha(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(str((array.shape, array.dtype.str)).encode())
        h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def model_for(torch, kind):
    nn = torch.nn
    if kind == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 8),
        )

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(96)
            self.qkv = nn.Linear(96, 288)
            self.mix = nn.Linear(96, 96)
            self.ffn = nn.Sequential(
                nn.LayerNorm(96), nn.Linear(96, 288), nn.GELU(), nn.Linear(288, 96)
            )

        def forward(self, x, valid):
            b, t, _ = x.shape
            q, k, v = (
                self.qkv(self.norm(x)).reshape(b, t, 3, 4, 24).permute(2, 0, 3, 1, 4).unbind(0)
            )
            scores = (q @ k.transpose(-2, -1)) * (24**-0.5)
            probs = scores.masked_fill(~valid[:, None, None, :], float("-inf")).softmax(dim=-1)
            h = x + self.mix((probs @ v).transpose(1, 2).reshape(b, t, 96))
            return h + self.ffn(h)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = nn.Embedding(256, 96)
            self.positions = nn.Embedding(384, 96)
            self.blocks = nn.ModuleList([Block(), Block()])
            self.head = nn.Linear(96, 16)

        def forward(self, x, valid):
            h = self.tokens(x) + self.positions(torch.arange(x.shape[1], device=x.device))
            for block in self.blocks:
                h = block(h, valid)
            return self.head(h)

    return Encoder()


def dataset(torch, kind, seed, validation):
    rng = torch.Generator().manual_seed(seed + (2 if validation else 1))
    if kind == "cnn":
        n = 64 if validation else 256
        y = torch.arange(n) % 8
        bits = (y[:, None] >> torch.arange(3)) % 2
        x = (
            torch.randn((n, 3, 128, 128), generator=rng) * 0.25
            + (bits.float() * 2 - 1)[:, :, None, None] * 0.6
        )
    else:
        n = 32 if validation else 128
        x = torch.randint(0, 256, (n, 384), generator=rng)
        lengths = torch.tensor([96, 192, 288, 384] * 8)
        if not validation:
            lengths = torch.cat(
                (
                    torch.full((32,), 384),
                    lengths,
                    lengths.clamp_max(288),
                    lengths.clamp_max(192),
                )
            )
        valid = torch.arange(384)[None, :] < lengths[:, None]
        y = (x % 16).masked_fill(~valid, -100)
        x.masked_fill_(~valid, 0)
    return x, y


def partitions(torch, x, y, backend, micro):
    if y.ndim == 1:
        # Keep the large image tensors on the host until their own micro-batch.
        for a, b in zip(x.split(micro), y.split(micro), strict=True):
            yield (a.to(backend),), b.to(backend)
        return
    # At most 192 KiB for these paired token IDs and targets. Pack strided
    # slices once, then partition on the device without a host wait per copy.
    xs, ys = torch.stack((x, y)).to(backend, non_blocking=True).unbind()
    mask = ys != -100
    for a, b, valid in zip(xs.split(micro), ys.split(micro), mask.split(micro), strict=True):
        yield (a, valid), b


def evaluate(torch, model, valid, backend):
    model.eval()
    losses, correct = [], []
    count = int((valid[1] != -100).sum())
    with torch.no_grad():
        for inputs, y in partitions(torch, *valid, backend, 8):
            logits = model(*inputs)
            losses.append(
                torch.nn.functional.cross_entropy(
                    logits.flatten(0, -2), y.flatten(), reduction="sum"
                )
            )
            correct.append((logits.argmax(dim=-1) == y).sum())
    return (
        math.fsum(torch.stack(losses).tolist()) / count,
        int(torch.stack(correct).sum()),
        count,
    )


class Meter:
    def __init__(self, torch, gpu, out):
        self.stop = out / "stop_requested"
        self.cuda = torch.cuda if gpu else None
        self.phases = []

    def sync(self):
        if self.cuda:
            self.cuda.synchronize()

    def check(self):
        # The T23 observer can request a cooperative stop, never signal a host PID.
        if self.stop.exists():
            raise RuntimeError("trial stopped by observer")
        if not self.cuda:
            return None
        free, total = self.cuda.mem_get_info()
        if free < 1024 << 20:
            raise RuntimeError("insufficient CUDA headroom")
        return total - free

    @contextmanager
    def measure(self, name):
        self.sync()
        if self.cuda:
            self.cuda.reset_peak_memory_stats()
        start = time.monotonic_ns()
        before = self.check()
        yield
        self.sync()
        after = self.check()
        self.phases.append(
            {
                "name": name,
                "start_ns": start,
                "end_ns": time.monotonic_ns(),
                "peak_allocated_b": self.cuda.max_memory_allocated() if self.cuda else None,
                "peak_reserved_b": self.cuda.max_memory_reserved() if self.cuda else None,
                "device_used_start_b": before,
                "device_used_end_b": after,
                "rss_high_b": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            }
        )


def update(torch, model, training, backend, micro, ids, lr):
    """One complete effective batch. Normalize every micro-batch by the same denominator."""
    x, y = (v.index_select(0, ids) for v in training)
    if y.ndim == 2:
        length = int((y != -100).sum(dim=1).max())
        x, y = x[:, :length], y[:, :length]
    denominator = int((y != -100).sum())
    model.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=backend)
    for inputs, b in partitions(torch, x, y, backend, micro):
        logits = model(*inputs)
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, -2), b.flatten(), reduction="sum"
        )
        (loss / denominator).backward()
        loss_sum.add_(loss.detach())
        del logits, loss
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is None or param.grad.device.type != backend:
                raise RuntimeError("missing gradient on requested device")
            param.add_(param.grad, alpha=-lr)
    return x, y, denominator, loss_sum


def train(torch, args, backend, seed, out):
    import numpy as np

    kind = args.model
    gpu = backend == "cuda"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("one CUDA device required")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.memory.set_per_process_memory_fraction(
            (2048 << 20) / torch.cuda.get_device_properties(0).total_memory, 0
        )

    meter = Meter(torch, gpu, out)
    with meter.measure("load"):
        model = model_for(torch, kind)
        before = sha(model.parameters())
        model.to(backend)
        training = dataset(torch, kind, seed, False)
        validation = dataset(torch, kind, seed, True)
        initial_loss, _, _ = evaluate(torch, model, validation, backend)
        if not math.isfinite(initial_loss):
            raise RuntimeError("non-finite initial loss")
        model.train()

    lr = 0.06 if kind == "cnn" else 0.10
    batch = args.mb * args.ga
    rng = torch.Generator().manual_seed(seed + 3)
    steps = []
    order = []
    for phase, indices in [("max_input", range(1)), ("steady", range(1, args.updates))]:
        with meter.measure(phase):
            for step in indices:
                start = time.monotonic_ns()
                ids = torch.randperm(batch, generator=rng) + (step % 4) * batch
                order.extend(ids.tolist())
                x, _y, denominator, loss_sum = update(
                    torch, model, training, backend, args.mb, ids, lr
                )
                meter.sync()
                value = loss_sum.item()
                if not math.isfinite(value):
                    raise RuntimeError("non-finite loss")
                used = meter.check()
                steps.append(
                    {
                        "update": step + 1,
                        "loss_sum": value,
                        "denominator": denominator,
                        "shape": list(x.shape),
                        "device_used_b": used,
                        "start_ns": start,
                        "end_ns": time.monotonic_ns(),
                    }
                )
    with meter.measure("validation"):
        score, correct, count = evaluate(torch, model, validation, backend)
    with meter.measure("save"):
        final = sha(model.parameters())
        if before == final or not math.isfinite(score):
            raise RuntimeError("unverified update")
        checkpoint = out / "weights.npz"
        with checkpoint.open("xb") as stream:
            np.savez(
                stream,
                **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
            )
            stream.flush()
            os.fsync(stream.fileno())
        checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return {
        "model": kind,
        "backend": backend,
        "torch": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name() if gpu else "cpu",
        "pid": os.getpid(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "seed": seed,
        "pair": [args.mb, args.ga],
        "lr": lr,
        "dtype": "fp32",
        "optimizer": "sgd",
        "initial_hash": before,
        "final_hash": final,
        "checkpoint_hash": checksum,
        "train_hash": sha(training),
        "valid_hash": sha(validation),
        "order_hash": sha([torch.tensor(order)]),
        "steps": steps,
        "phases": meter.phases,
        "total_work": sum(s["denominator"] for s in steps),
        "initial_loss": initial_loss,
        "val_loss": score,
        "correct": correct,
        "valid_count": count,
    }


def main():
    parsed = argparse.ArgumentParser(allow_abbrev=False)
    parsed.add_argument("--model", required=True, choices=("cnn", "transformer"))
    parsed.add_argument("--updates", required=True, type=int, choices=(2, 64))
    parsed.add_argument("--mb", required=True, type=int)
    parsed.add_argument("--ga", required=True, type=int)
    args = parsed.parse_args()
    batch = 64 if args.model == "cnn" else 32
    if args.ga not in (1, 4) or args.ga * args.mb != batch:
        raise ValueError("invalid partition")
    backend = os.environ["AIRM_BACKEND"]
    seed = int(os.environ["AIRM_SEED"])
    evaluation = json.loads(os.environ["AIRM_EVALUATION"])
    out = Path(os.environ["AIRM_OUTPUT"])
    if backend == "cuda":
        if (
            args.updates != 64
            or out != Path("/out")
            or os.environ.get("AIRM_RESEARCH") != "1"
            or os.environ.get("AIRM_MONITOR_REQUIRED") != "1"
            or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            or "," in os.environ["CUDA_VISIBLE_DEVICES"]
            or seed != (173 if args.model == "cnn" else 179)
            or evaluation.get("source") != "measured"
            or os.environ.get("AIRM_TIMEOUT_S") != "120"
            or os.environ.get("AIRM_VRAM_LIMIT_MIB") != "3072"
            or os.environ.get("AIRM_MEMORY_LIMIT_MIB") != "6144"
            or socket.if_nameindex() != [(1, "lo")]
            or any(os.access(p, os.W_OK) for p in (__file__, "/packages", "/"))
        ):
            raise RuntimeError("CUDA trial requires the isolated, monitored research form")
    elif backend != "cpu":
        raise ValueError("unsupported device")
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    import torch

    data = train(torch, args, backend, seed, out)
    if evaluation["denominator"] != data["valid_count"]:
        raise ValueError("evaluation denominator")
    base = {"schema": 1, "run_id": os.environ["AIRM_RUN_ID"]}
    for name, fields in (
        ("t23", data),
        ("metrics", {"observations": [evaluation | {"value": data["val_loss"]}]}),
    ):
        with (out / (name + ".json")).open("x") as f:
            json.dump(base | fields, f, allow_nan=False)


if __name__ == "__main__":
    main()
