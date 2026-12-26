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
    pending = temp.open("x")
    try:
        with pending:
            pending.write(encode(value))
            pending.flush()
            os.fsync(pending.fileno())
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def sync_directory(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint_contract(spec):
    cp = spec.get("checkpoint")
    purpose = spec["purpose"]
    if cp is None:
        if purpose == "resume" or spec.get("level") == "L3":
            raise ValueError("missing checkpoint contract")
        return
    scope = cp["scope"]
    source = cp["restore"]
    if (
        spec.get("level") != "L3"
        or set(cp) != {"scope", "restore", "pause_at"}
        or (purpose == "resume") != (source is not None)
        or purpose == "retry"
        or (
            cp["pause_at"] is not None
            and (type(cp["pause_at"]) is not int or cp["pause_at"] != 4 or purpose != "train")
        )
        or set(scope)
        != {
            "project_id",
            "revision_id",
            "gpu_plan_id",
            "content_hash",
            "environment_hash",
            "profile_hash",
            "consent_hash",
        }
        or any(
            not re.fullmatch(r"[0-9a-f]{32}" if k.endswith("_id") else r"[0-9a-f]{64}", v)
            for k, v in scope.items()
        )
    ):
        raise ValueError("invalid checkpoint contract")
    if source is not None and (
        set(source) != {"run_id", "plan_hash", "manifest_hash", "next_update"}
        or source["run_id"] == os.environ["AIRM_RUN_ID"]
        or not re.fullmatch(r"[0-9a-f]{32}", source["run_id"])
        or not all(re.fullmatch(r"[0-9a-f]{64}", source[k]) for k in ("plan_hash", "manifest_hash"))
        or type(source["next_update"]) is not int
        or source["next_update"] != 5
    ):
        raise ValueError("invalid restore contract")


def online_contract(spec):
    if "online" not in spec:
        return
    policy = spec["online"]
    mb, ga = policy["pair"]
    save = policy["action"] == "save_and_exit"
    fields = {"source", "headroom_b", "action", "candidate_id", "pair", "valid_until_update"}
    if spec.get("cuda_trial") == "bounded-v1":
        fields |= {"cuda_control", "deadline_ns", "expires_at"}
        if (
            os.environ.get("AIRM_BACKEND") != "cuda"
            or policy["source"] != "measured"
            or policy["cuda_control"] not in ("margin", "trial_reserve")
            or type(policy["deadline_ns"]) is not int
            or policy["deadline_ns"] <= 0
            or type(policy["expires_at"]) is not int
            or policy["expires_at"] <= 0
            or not (
                policy["headroom_b"] == 8192 << 20
                if policy["cuda_control"] == "trial_reserve"
                else 1025 << 20 <= policy["headroom_b"] <= 8192 << 20
            )
        ):
            raise ValueError("invalid CUDA boundary control contract")
    elif os.environ.get("AIRM_BACKEND") != "cpu" or policy["source"] != "simulated":
        raise ValueError("expected simulation contract")
    if (
        spec.get("level") != "L3"
        or spec["purpose"] != "train"
        or spec["checkpoint"]["pause_at"] is not None
        or set(policy) != fields
        or type(policy["headroom_b"]) is not int
        or not 0 < policy["headroom_b"] <= 2**51
        or type(policy["valid_until_update"]) is not int
        or policy["valid_until_update"] != (4 if save else 9)
        or not re.fullmatch(r"[0-9a-f]{64}", policy["candidate_id"])
        or not re.fullmatch(r"[0-9a-f]{64}", spec["plan_hash"])
        or not re.fullmatch(r"[0-9a-f]{32}", os.environ["AIRM_RUN_ID"])
        or type(mb) is not int
        or type(ga) is not int
        or mb * ga != 16
        or not (
            policy["pair"] == spec["pair"]
            if save
            else policy["action"] == "shrink_next" and 0 < mb < spec["pair"][0]
        )
        or not Path("/control").is_dir()
    ):
        raise ValueError("invalid boundary control contract")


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
        or spec["purpose"] not in {"probe", "train", "retry", "resume"}
    ):
        parser.error("attempt does not match the registered recipe")
    if os.path.lexists("/resume") != (spec["purpose"] == "resume"):
        parser.error("restore path and delegated purpose must match")
    checkpoint_contract(spec)
    online_contract(spec)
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
        self.checkpoint = spec.get("checkpoint")
        self.online = spec.get("online")
        self.changed_after = self.ack = None
        self.received = False
        self.manifest = None
        self.saved = None
        self.stage = "load"
        self.start = time.monotonic_ns()
        (self.out / "airm-steps.jsonl").touch(exist_ok=False)
        self.edges = []
        self.inputs = []
        self.initial = self.restored = None
        self.meter = spec.get("cuda_trial") is not None
        self.quota = "allocator_test" in spec
        self.buffer = None
        if self.quota:
            allowed = {
                ("probe", 1, 1),
                ("probe", 2, 16),
                ("train", 3, 1),
                ("train", 3, 16),
                ("retry", 4, 1),
            }
            if (
                spec["allocator_test"] != "allocation-test-v1"
                or not self.meter
                or self.checkpoint
                or self.online
                or (spec["purpose"], spec["ordinal"], self.micro) not in allowed
                or int(os.environ["AIRM_TIMEOUT_S"]) > 40
                or int(os.environ["AIRM_VRAM_LIMIT_MIB"]) != 3072
            ):
                raise ValueError("unexpected allocation test")
        if self.meter:
            if (
                not self.cuda
                or spec["cuda_trial"] != "bounded-v1"
                or not Path("/meter").is_dir()
                or os.getenv("AIRM_MONITOR_REQUIRED") != "1"
                or not 0 < int(os.environ["AIRM_VRAM_LIMIT_MIB"]) <= 3072
                or not 0 < int(os.environ["AIRM_MEMORY_LIMIT_MIB"]) <= 6144
                or not 0 < int(os.environ["AIRM_TIMEOUT_S"]) <= 120
                or torch.cuda.device_count() != 1
            ):
                raise ValueError("unavailable CUDA measurement contract")
            torch.cuda.init()
            total = torch.cuda.get_device_properties(0).total_memory
            self.allocator = min(2048, int(os.environ["AIRM_VRAM_LIMIT_MIB"])) << 20
            if self.quota and spec["purpose"] != "probe":
                self.allocator = 128 << 20
            torch.cuda.set_per_process_memory_fraction(self.allocator / total, 0)
            if abs(torch.cuda.get_per_process_memory_fraction(0) * total - self.allocator) > 1:
                raise ValueError("CUDA allocator limit")
            torch.cuda.synchronize()
            self.observe("ready", time.monotonic_ns())

    def observe(self, phase, end):
        """Do not advance while an observation is outstanding. No training on timeout."""
        if not self.meter:
            return
        self.check_headroom()
        edge = [len(self.edges), phase, self.start, end]
        marker = {"run_id": self.key["run_id"], "plan_hash": self.key["plan_hash"], "edge": edge}
        gate = self.out / "airm-meter.json"
        publish(gate, marker)
        expected = digest(marker).encode()
        try:
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    if Path("/meter/ack").read_bytes() == expected:
                        self.edges.append(edge)
                        return
                except FileNotFoundError:
                    pass
                time.sleep(0.002)
            raise TimeoutError("missing CUDA boundary observation")
        finally:
            gate.unlink()

    def input_buffer(self):
        """Only issued by the single-use local test. No device-wide saturation."""
        if not self.quota or self.update != 1:
            return
        self.stage = "input"
        cuda = self.torch.cuda
        n = self.micro * (16 << 20)
        before = cuda.memory_stats()["num_ooms"]
        if before != 0 or self.buffer is not None:
            raise RuntimeError("unexpected prior allocation")
        self.buffer = {
            "request_b": n,
            "update": 2,
            "limit_b": self.allocator,
            "ooms_before": before,
            "ooms_after": None,
        }
        try:
            staging = self.torch.empty(n, device="cuda", dtype=self.torch.uint8)
        finally:
            self.buffer["ooms_after"] = cuda.memory_stats()["num_ooms"]
        del staging

    def denied(self):
        return (
            self.quota
            and self.plan["purpose"] == "train"
            and self.stage == "input"
            and self.update == 1
            and self.micro == 16
            and self.buffer
            and self.buffer["request_b"] > self.allocator
            and self.buffer["ooms_before"] == 0
            and self.buffer["ooms_after"] == 1
        )

    def check_headroom(self):
        if self.meter and (
            self.torch.cuda.mem_get_info()[0] < 1024 << 20 or (self.out / "stop_requested").exists()
        ):
            raise RuntimeError("stopped by CUDA measurement guard")

    def begin(self, stage):
        self.stage = stage
        self.check_headroom()
        if self.cuda:
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
        self.start = time.monotonic_ns()

    def emit(self, phase, units=0, width=0, samples=None, loss=None):
        if self.cuda:
            self.torch.cuda.synchronize()
        end = time.monotonic_ns()
        elapsed = (end - self.start) / 1_000_000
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
        if self.ack is not None:
            row["control"] = self.ack
            row["received_ns"] = self.received_ns
            self.ack = None
        with (self.out / "airm-steps.jsonl").open("a") as f:
            f.write(encode(row) + "\n")
        self.observe(phase, end)

    def segments(self, update):
        split = self.changed_after
        if split is None:
            return [{"start": 1, "end": update, "pair": self.config["pair"]}]
        return [
            {"start": 1, "end": split, "pair": self.config["pair"]},
            {"start": split + 1, "end": update, "pair": [self.micro, self.accum]},
        ]

    def boundary(self, w):
        """Poll exactly between complete logical batches. One command per run, no retries."""
        save = self.online["action"] == "save_and_exit"
        if self.received or (save and self.update < 4):
            return False
        if w.grad is not None or self.stage != "optimizer":
            raise ValueError("not an update boundary")
        try:
            fd = os.open("/control/request.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as f:
                raw = f.read(1025)
        except FileNotFoundError:
            return False
        except OSError:
            raw = b""
        # Never parse an instruction, a path, or even a number from the file.
        # The only accepted bytes are reconstructed from the sealed contract.
        expected = {
            "run_id": self.key["run_id"],
            "plan_hash": self.key["plan_hash"],
            "seq": 1,
            "action": self.online["action"],
            "candidate_id": self.online["candidate_id"],
            "valid_until_update": self.online["valid_until_update"],
        }
        self.received_ns = time.monotonic_ns()
        self.received = True
        matches = raw == encode(expected).encode()
        expired = self.update > expected["valid_until_update"] or (
            self.meter
            and (
                self.received_ns >= self.online["deadline_ns"]
                # A stalled supervisor or delayed fsync must not make an old command effective.
                or not self.edges
                or self.edges[-1][0] != self.update + 1
                or self.edges[-1][1] not in ("warmup", "update")
                or not 0 <= self.received_ns - self.edges[-1][3] <= 1_500_000_000
                or time.time_ns() // 1000000 >= self.online["expires_at"]
            )
        )
        self.ack = {
            "seq": 1 if matches else None,
            "after_update": self.update,
            "applied_update": None,
            "reason": "mismatch" if not matches else "expired" if expired else None,
        }
        if not matches:
            self.ack["request_hash"] = hashlib.sha256(raw).hexdigest()
        if not matches or expired:
            return False
        self.ack["applied_update"] = self.update if save else self.update + 1
        if not save:
            self.changed_after = self.update
            self.micro, self.accum = self.online["pair"]
        return save

    def fail(self, error):
        # An OOM exception class can be shared by CPU and CUDA allocators.
        # The stage, device context and independent run evidence are mandatory.
        is_cuda_oom = (
            self.cuda
            and type(error) is self.torch.cuda.OutOfMemoryError
            and (
                (
                    self.denied()
                    and error.__context__ is None
                    and error.__cause__ is None
                    and str(error).startswith("CUDA out of memory.")
                )
                if self.quota
                else allocation_message(error)
            )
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
        end = time.monotonic_ns()
        self.observe("failure", end)
        self.finish(
            self.saved,
            {
                "code": code,
                "exception": kind,
                "backend": self.config["backend"],
                "device": os.environ["CUDA_VISIBLE_DEVICES"] if self.cuda else "cpu",
                "phase": self.stage,
                "last_update": self.update,
                "last_checkpoint": self.manifest,
                "shape_bucket": 0
                if self.stage in {"load", "save", "checkpoint"}
                else 16
                if self.update
                else 8,
                "requested_b": self.buffer["request_b"] if self.quota and is_cuda_oom else None,
                "free_b": free,
                "allocated_b": allocated,
                "reserved_b": reserved,
                "allocated_peak_b": peak_a,
                "reserved_peak_b": peak_r,
                "seq": self.seq + 1,
                "elapsed_ms": (end - self.start) / 1_000_000,
            },
        )

        return is_cuda_oom

    def finish(self, model, failure=None, *, status="complete"):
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
            "status": "failed" if failure else status,
            "failure": failure,
            "checkpoint_manifest": self.manifest,
        }
        if self.changed_after is not None and self.update > self.changed_after:
            report["segments"] = self.segments(self.update)
        if self.meter:
            report.update(
                edges=self.edges,
                initial_hash=self.initial,
                input_hashes=self.inputs,
                allocator_b=self.allocator,
            )
        if self.quota:
            report["input_buffer"] = self.buffer
        if self.meter and self.restored:
            report["restored_state_hash"] = self.restored
        publish(self.out / "airm-report.json", report)


def cursor(order, update):
    return {
        "epoch": 0,
        "order": order,
        "cursor": 16 * update,
        "next_sample": order[16 * update] if update < 10 else None,
        "workers": 0,
        "prefetch": 0,
    }


def manifest(j, identity, order, update, units, size, sha, np):
    return identity | {
        "scope": j.checkpoint["scope"],
        "config_hash": digest(j.config),
        "framework": {"torch": str(j.torch.__version__), "numpy": str(np.__version__)},
        "update": update,
        "next_update": update + 1,
        "tokens": units,
        "sampler_hash": digest(cursor(order, update)),
        "files": [
            {"name": "state.json", "format": "masked-linear-state-v1", "size": size, "sha256": sha}
        ],
    }


def progress(j, order, update, units):
    return {
        "schema": 1,
        "config": j.config,
        "target": [0.5, -0.2, 0.7, 1.2],
        "trainable": ["weights"],
        "sampler": cursor(order, update),
        "scheduler": {"completed": update, "next_lr": 0.03 / (update + 1)},
        "tokens": units,
        "scaler": None,
        "pending_gradients": 0,
        "segments": j.segments(update),
    }


def save_checkpoint(j, order, w, velocity, ema, rng, numpy, np):
    j.begin("checkpoint")
    if w.grad is not None or velocity is None or j.update < 1:
        raise ValueError("not an update boundary")
    folder = j.out / f"checkpoint-{j.update:06d}"
    folder.mkdir(mode=0o700)
    sync_directory(j.out)
    state = capture(j, order, w, velocity, ema, rng, numpy)
    publish(folder / "state.json", state)
    sync_directory(folder)
    info = manifest(
        j, j.key, order, j.update, j.units, len(encode(state).encode()), digest(state), np
    )
    if j.meter:
        info.update(weights_hash=digest(state["weights"]), ema_hash=digest(state["ema"]))
    publish(folder / "manifest.json", info)
    sync_directory(folder)
    j.manifest = digest(info)
    j.emit("checkpoint")


def capture(j, order, w, velocity, ema, rng, numpy):
    """Reconstruct state from the live tensors and generators, including after restore."""
    return progress(j, order, j.update, j.units) | {
        "weights": w.detach().tolist(),
        "optimizer": {"velocity": velocity.tolist()},
        "ema": ema.tolist(),
        "rng": {
            "python": rng.getstate(),
            "numpy": numpy.bit_generator.state,
            "cpu": bytes(j.torch.get_rng_state().tolist()).hex(),
            "cuda": bytes(j.torch.cuda.get_rng_state().tolist()).hex() if j.cuda else None,
        },
    }


def verified_json(name, sha, limit):
    fd = os.open(Path("/resume") / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("incomplete checkpoint")
    value = json.loads(raw)
    if encode(value).encode() != raw:
        raise ValueError("invalid checkpoint encoding")
    return value


def restore(j, order, rng, numpy, np):
    src = j.checkpoint["restore"]
    update = src["next_update"] - 1
    units = 0
    for step in range(update):
        width = 8 if not step else 16
        units += width + sum(1 + i % width for i in order[16 * step + 1 : 16 * (step + 1)])
    info = verified_json("manifest.json", src["manifest_hash"], 16384)
    file = info["files"][0]
    identity = {"schema": 1, "run_id": src["run_id"], "plan_hash": src["plan_hash"]}
    expected = manifest(j, identity, order, update, units, file["size"], file["sha256"], np)
    if j.meter:
        expected.update(weights_hash=info["weights_hash"], ema_hash=info["ema_hash"])
    if (
        encode(info) != encode(expected)
        or type(file["size"]) is not int
        or not 0 < file["size"] <= 131072
        or not re.fullmatch("[0-9a-f]{64}", file["sha256"])
    ):
        raise ValueError("wrong checkpoint")
    state = verified_json("state.json", file["sha256"], file["size"])
    if j.meter and (
        digest(state["weights"]) != info["weights_hash"] or digest(state["ema"]) != info["ema_hash"]
    ):
        raise ValueError("checkpoint tensor digest changed")
    if len(encode(state).encode()) != file["size"]:
        raise ValueError("invalid checkpoint size")
    randoms = state.pop("rng")
    opt = state.pop("optimizer")
    tensors = [state.pop("weights"), state.pop("ema"), opt["velocity"]]
    if (
        set(opt) != {"velocity"}
        or set(randoms) != {"python", "numpy", "cpu", "cuda"}
        or j.cuda != (randoms["cuda"] is not None)
        or encode(state) != encode(progress(j, order, update, units))
        or not all(
            len(v) == 4
            and all(
                type(n) is float and math.isfinite(n) and abs(n) <= 3.4028234663852886e38 for n in v
            )
            for v in tensors
        )
    ):
        raise ValueError("checkpoint state mismatch")
    version, internal, gaussian = randoms["python"]
    rng.setstate((version, tuple(internal), gaussian))
    numpy.bit_generator.state = randoms["numpy"]

    def byte_state(key):
        return j.torch.tensor(list(bytes.fromhex(randoms[key])), dtype=j.torch.uint8)

    j.torch.set_rng_state(byte_state("cpu"))
    if j.cuda:
        j.torch.cuda.set_rng_state(byte_state("cuda"))
    restored = [
        j.torch.tensor(v, dtype=j.torch.float32, device=j.config["backend"], requires_grad=i == 0)
        for i, v in enumerate(tensors)
    ]
    j.update, j.units = update, units
    w, ema, velocity = restored
    proof = digest(capture(j, order, w, velocity, ema, rng, numpy))
    if proof != file["sha256"]:
        raise ValueError("restored training state changed")
    j.restored = proof
    return restored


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
    if j.checkpoint and j.checkpoint["restore"]:
        w, ema, velocity = restore(j, order, rng, numpy, np)
    else:
        w = torch.randn(4, device=device, requires_grad=True)
        ema = w.detach().clone()
        velocity = None
    if j.meter:
        j.initial = digest(w.detach().tolist())
    j.emit("load")
    total = 3 if j.plan["purpose"] == "probe" else 10
    for step in range(j.update, total):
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
        if j.meter:
            j.inputs.append(
                hashlib.sha256(x.numpy().tobytes() + bytes(lengths) + bytes(samples)).hexdigest()
            )
            j.input_buffer()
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
        w.grad = None
        j.emit("warmup" if step == 0 else "update", count, width, samples, value)
        pause = bool(j.checkpoint and j.checkpoint["pause_at"] == j.update)
        if j.online and j.update < total:
            pause = j.boundary(w)
        if j.checkpoint and (j.update == total or pause):
            save_checkpoint(j, order, w, velocity, ema, rng, numpy, np)
            if pause:
                j.finish(None, status="checkpoint_exit")
                sync_directory(j.out)
                raise SystemExit(75)
    j.begin("validation")
    with torch.no_grad():
        valid = torch.arange(1024, device=device, dtype=torch.float32).reshape(16, 16, 4).sin()
        score = float(((valid @ w) - (valid @ target)).square().mean())
        if not math.isfinite(score):
            raise ArithmeticError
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
