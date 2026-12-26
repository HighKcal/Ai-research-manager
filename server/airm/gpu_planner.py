"""Bounded declarative GPU recipes. No research runtime or code is loaded here."""

import ast
import io
import itertools
import math
import re
import statistics
import threading
import tokenize
import warnings
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .catalog import Input
from .common import Problem, Record, fingerprint, require
from .occupancy import Admission
from .research import TOKEN

MIB = 1 << 20
ALGORITHM = "airm-gpu-v1"
HISTORY = 20
type Count = Annotated[int, Field(ge=1, le=10**14)]
type Width = Annotated[int, Field(ge=1, le=10**7)]
type Name = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z_0-9.-]{0,95}$")]
type DType = Literal["fp64", "fp32", "bf16", "fp16", "int8", "int4"]
type Pairs = Annotated[
    list[Annotated[list[Width], Field(min_length=2, max_length=2)]], Field(max_length=64)
]
BITS = {"fp64": 64, "fp32": 32, "bf16": 16, "fp16": 16, "int8": 8, "int4": 4, "none": 0}


class Storage(Input):
    name: Name
    elements: Count
    dtype: DType
    trainable: bool


class Model(Input):
    total: Count
    trainable: int = Field(ge=0, le=10**14)
    weights: DType
    grads: DType
    master: Literal["fp32", "none"]
    optimizer: Literal["adamw_fp32", "adam_fp32", "sgd", "sgd_momentum_fp32", "unknown"]
    autocast: Literal["fp16", "bf16", "none"]
    storage: list[Storage] = Field(default_factory=list, max_length=1024)
    quantization_metadata_b: int | None = Field(default=None, ge=0, le=2**53 - 1)
    load_peak_b: int | None = Field(default=None, ge=1, le=2**53 - 1)
    identity: Name | None = None

    @model_validator(mode="after")
    def check(self):
        require(self.trainable <= self.total, "model_counts")
        seen: dict[str, Storage] = {}
        for s in self.storage:
            require(seen.setdefault(s.name, s) == s, "storage_conflict")
        if seen:
            require(
                sum(s.elements for s in seen.values()) == self.total
                and sum(s.elements for s in seen.values() if s.trainable) == self.trainable,
                "storage_counts",
            )
        return self


class Activation(Input):
    # Half-open lifetime and elements per sample, only for known tensors.
    start: int = Field(ge=0, le=10**6)
    end: Width
    elements: Count
    dtype: DType


class Shape(Input):
    unit: Literal["samples", "tokens", "objects"]
    tokens_max: Width | None = None
    vocab: Width | None = None
    logit_dtype: DType | None = None
    valid_tokens: Name | None = None
    resolution: list[Width] | None = Field(default=None, min_length=2, max_length=2)
    objects_max: Width | None = None
    tensors: list[Activation] = Field(default_factory=list, max_length=1024)
    fixed_groups: bool = False
    bucket: Name | None = None
    # Opt-in annotation for an unchanged kernel across the declared pairs.
    # Omission keeps the serialized shape and existing profile hashes stable.
    kernel_bucket: Name | None = Field(default=None, exclude_if=lambda value: value is None)


class Bindings(Input):
    micro: Name
    accum: Name
    purpose: Name | None = None


class Profile(Input):
    schema_version: int = Field(alias="schema", ge=1, le=1)
    level: Literal["L1", "L2", "L3"]
    workload: Name
    model: Model
    shape: Shape
    bindings: Bindings
    pairs: Pairs
    effective_batch: Count
    fixed: list[Name] = Field(max_length=128)
    loss_reduction: Literal[
        "sum_over_valid_tokens", "sum_over_samples", "sum_over_objects", "unknown"
    ]
    probe_value: Name = "probe"
    train_value: Name = "train"
    report: Literal["airm-training-v1"] | None = None
    restart: Literal["none", "from_start", "checkpoint"] = "none"
    adapter: Name | None = None
    allocator_test: Literal["allocation-test-v1"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    cuda_trial: Literal["bounded-v1"] | None = Field(default=None, exclude_if=lambda v: v is None)
    ram_b: int | None = Field(default=None, gt=0, le=2**53 - 1)
    output_b: int | None = Field(default=None, gt=0, le=2**53 - 1)

    @model_validator(mode="after")
    def check(self):
        pairs = {tuple(p) for p in self.pairs}
        require(
            pairs
            and len(pairs) == len(self.pairs)
            and all(m * a == self.effective_batch for m, a in pairs),
            "effective_batch",
        )
        names = self.bindings.model_dump(exclude_none=True).values()
        require(
            len(set(names)) == len(names)
            and "seed" not in names
            and self.probe_value != self.train_value,
            "gpu_bindings",
        )
        require(all(t.start < t.end for t in self.shape.tensors), "activation_lifetime")
        require(
            self.level == "L1"
            or self.report
            and self.bindings.purpose
            and self.loss_reduction != "unknown",
            "gpu_contract",
        )
        require(self.level == "L3" or self.restart != "checkpoint", "checkpoint_contract")
        require(not self.cuda_trial or self.level in ("L2", "L3"), "gpu_meter")
        require(
            not self.allocator_test
            or self.cuda_trial
            and self.level == "L2"
            and self.restart == "from_start",
            "gpu_quota",
        )
        return self


class Policy(Input):
    mode: Literal["free", "recommend", "auto", "reproduce"] = "free"
    advice: Literal["off", "agent"] = "off"
    goal: Literal["throughput", "memory"] = "throughput"
    independent: list[Name] = Field(default_factory=list, max_length=128)
    allow: list[Literal["micro_accum_pair"]] = Field(default_factory=list, max_length=1)
    pairs: Pairs = Field(default_factory=list)
    headroom_mib: int = Field(default=768, ge=0, le=2**31)
    max_probes: int = Field(default=0, ge=0, le=32)
    probe_timeout_s: int = Field(default=120, ge=1, le=86400)
    probe_total_s: int = Field(default=300, ge=1, le=86400)
    allow_unmeasured_probe: bool = False
    max_extra_runs: int = Field(default=0, ge=0, le=8)
    reuse: Literal["none", "from_start", "checkpoint"] = "none"
    online_change: bool = False
    cuda_control: Literal["margin", "trial_reserve"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    valid_for_s: int = Field(default=28800, ge=1, le=7 * 86400)

    @model_validator(mode="after")
    def check(self):
        require(
            len({tuple(p) for p in self.pairs}) == len(self.pairs)
            and len(set(self.independent)) == len(self.independent),
            "duplicate_gpu_value",
        )
        require(
            self.mode == "auto"
            or not (self.max_probes or self.max_extra_runs or self.online_change),
            "gpu_mode",
        )
        require(
            not self.cuda_control
            or (
                self.online_change
                and self.mode == "auto"
                and 1025 <= self.headroom_mib <= 8192
                and self.max_probes >= len(self.pairs) > 0
                and self.allow_unmeasured_probe
            ),
            "gpu_boundary",
        )
        require(not self.max_probes or self.probe_total_s >= self.probe_timeout_s, "gpu_time")
        require(not self.allow_unmeasured_probe or self.max_probes, "gpu_probe")
        require((self.reuse != "none") == bool(self.max_extra_runs), "gpu_reuse")
        require(
            self.mode != "reproduce" or not (self.allow or self.pairs or self.advice != "off"),
            "gpu_reproduce",
        )
        return self


def _size(n: int, dtype: str) -> int:
    return (n * BITS[dtype] + 7) // 8


def memory_floor(model: Model, shape: Shape | None = None, micro: int = 1) -> Record:
    unique = {s.name: s for s in model.storage}
    weights = (
        sum(_size(s.elements, s.dtype) for s in unique.values())
        if unique
        else _size(model.total, model.weights)
    )
    quantized = (
        any(s.dtype.startswith("int") for s in unique.values())
        if unique
        else model.weights.startswith("int")
    )
    grads = _size(model.trainable, model.grads)
    master = _size(model.trainable, model.master)
    opt = {"adamw_fp32": 8, "adam_fp32": 8, "sgd_momentum_fp32": 4, "sgd": 0}.get(model.optimizer)
    optimizer = None if opt is None else opt * model.trainable
    meta = model.quantization_metadata_b if quantized else 0
    state = weights + grads + master + (optimizer or 0) + (meta or 0)
    logits = None
    activation = None
    if shape and shape.tokens_max and shape.vocab and shape.logit_dtype:
        logits = _size(micro * shape.tokens_max * shape.vocab, shape.logit_dtype)
    if shape and shape.tensors:
        live = activation = 0
        events = []
        for t in shape.tensors:
            size = _size(micro * t.elements, t.dtype)
            events.extend([(t.start, size), (t.end, -size)])
        for _, size in sorted(events):
            live += size
            activation = max(live, activation)
    # No assumption that all temporaries, gradients and logits coexist.
    floor = max(state, model.load_peak_b or 0, weights + max(activation or 0, logits or 0))
    require(floor < 2**53, "memory_range")
    return {
        "state_b": state,
        "weights_b": weights,
        "grads_b": grads,
        "master_b": master,
        "optimizer_b": optimizer,
        "metadata_b": meta,
        "activation_b": activation,
        "logits_b": logits,
        "load_peak_b": model.load_peak_b,
        "floor_b": floor,
        "workspace_b": None,
    }


def budget(gpu: Record, plan: Record, headroom_mib: int) -> Record:
    free = gpu.get("free_bytes")
    total = gpu.get("total_bytes")
    valid = (
        gpu.get("uuid") == plan["gpu_uuid"]
        and gpu.get("state") in ("idle", "busy", "insufficient_memory")
        and type(free) is int
        and type(total) is int
        and 0 <= free <= total
        and total > 0
    )
    limit = plan["research"].get("vram_limit_mib")
    cap = (
        max(0, min(limit * MIB if limit else free, free - headroom_mib * MIB))
        if valid and free is not None
        else None
    )
    warnings = []
    admitted = False
    if valid:
        try:
            warnings = Admission(plan).advisory(gpu, running=False)["warnings"]
            if plan["research"]["sharing"] == "available":
                admitted = True
            else:
                warnings.append("requires_start_window")
        except (Problem, KeyError, ValueError, TypeError) as exc:
            warnings = [exc.code if isinstance(exc, Problem) else "probe_error"]
    else:
        warnings = ["absent" if gpu.get("state") == "absent" else "probe_error"]
    return {
        "availability": ("available" if admitted else "held") if valid else "unknown",
        "free_b": free if valid else None,
        "total_b": total if valid else None,
        "capacity_b": cap,
        "minimum_b": plan["min_vram_mib"] * MIB,
        "limit_b": limit * MIB if limit else None,
        "headroom_b": headroom_mib * MIB,
        "admitted": admitted,
        "warnings": warnings,
        "source": gpu.get("source", "measured") if valid else "unknown",
    }


def predict(floor: int, rows: list[Record]) -> Record:
    """Newest first, already partitioned by exact recipe. Never count a run twice."""
    peaks: list[int] = []
    speeds: list[float] = []
    ids: list[str] = []
    measured: dict[str, int] = {}
    seen = set()
    error = 0
    invalid = False
    runs: list[str] = []
    residuals: list[int] = []
    confirmed_oom = 0
    for r in rows:
        key = r["run_id"]
        purpose = r.get("purpose", "train")
        if key in seen or r.get("source") != "measured" or purpose not in ("train", "manual"):
            continue
        if len(runs) >= HISTORY:
            break
        if purpose == "manual" and len(seen) >= HISTORY:
            continue
        seen.add(key)
        # Manual choices provide only an observed lower bound. Count failed
        # main runs in the OOM denominator even if they lack usable peaks.
        if purpose == "train":
            runs.append(key)
            confirmed_oom += r.get("failure_class") == "cuda_oom_confirmed"
        peak, reserved = r.get("peak_b"), r.get("reserved_b")
        if type(peak) is int and peak > 0 and r.get("attributed", True):
            measured[key] = peak
        if (
            purpose == "manual"
            or not r.get("valid")
            or type(peak) is not int
            or type(reserved) is not int
            or min(peak, reserved) <= 0
        ):
            invalid = True
            continue
        p = max(peak, reserved)
        if r.get("upper_b") is not None:
            residual = p - r["upper_b"]
            error = max(error, residual)
            residuals.append(residual)
        ids.append(key)
        peaks.append(p)
        speed = r.get("throughput")
        if speed is not None and type(speed) in (int, float) and math.isfinite(speed) and speed > 0:
            speeds.append(speed)
    upper = None
    if peaks:
        maximum = max(peaks)
        margin = max(256 * MIB, (maximum + 9) // 10, error)
        upper = ((max(floor, maximum) + margin + MIB - 1) // MIB) * MIB
    result: Record = {
        "ids": ids,
        "observation_ids": list(measured),
        "observed_lower_b": max(measured.values(), default=None),
        "upper_b": upper,
        "reusable": len(peaks) >= 3 and not invalid and not error,
        "max_peak_b": max(peaks, default=None),
        "positive_error_b": error if peaks else None,
        "throughput": statistics.median(speeds) if speeds else None,
        "range": [min(speeds), max(speeds)] if speeds else None,
        "recheck": invalid or error > 0,
    }
    if runs:
        result["calibration"] = {
            "run_ids": runs,
            "verified": len(peaks),
            "confirmed_oom": confirmed_oom,
            "comparisons": len(residuals),
            "underestimates": sum(r > 0 for r in residuals),
            "median_absolute_error_b": statistics.median(map(abs, residuals))
            if residuals
            else None,
            "max_excess_b": max(0, max(residuals)) if residuals else None,
        }
        if peaks:
            result["historical_peak_id"] = ids[peaks.index(max(peaks))]
    return result


def interpolate(points: dict[int, int], micro: int, state_b: int) -> int | None:
    """Within one shape/kernel bucket. Display and probe ordering only."""
    xs = sorted(points)
    if len(xs) < 2 or not xs[0] < micro < xs[-1] or micro in points:
        return None
    slopes = [(points[b] - points[a]) / (b - a) for a, b in itertools.pairwise(xs)]
    if min(slopes) <= 0:
        return None
    b = statistics.median(slopes)
    a = max(state_b, max(points[x] - b * x for x in xs))
    return math.ceil(a + b * micro)


def probe_estimates(profile: Profile, candidates: list[Record]):
    """Only annotate a single view's exact-history candidates, never their upper bounds."""
    if (
        profile.level == "L1"
        or not profile.shape.bucket
        or not profile.shape.kernel_bucket
        or any(c["prediction"]["recheck"] for c in candidates)
    ):
        return
    points = []
    for c in sorted(candidates, key=lambda item: item["pair"][0]):
        pred = c["prediction"]
        if pred.get("historical_peak_id"):
            if pred["max_peak_b"] < c["memory"]["floor_b"]:
                return
            points.append(
                {
                    "micro": c["pair"][0],
                    "peak_b": pred["max_peak_b"],
                    "run_id": pred["historical_peak_id"],
                }
            )
    if len(points) < 2:
        return
    peaks = {point["micro"]: point["peak_b"] for point in points}
    for c in candidates:
        # The slope already includes batch-dependent activations and logits.
        estimate = interpolate(peaks, c["pair"][0], c["memory"]["state_b"])
        if estimate is not None and c["memory"]["floor_b"] <= estimate < 2**53:
            c["probe_estimate"] = {"peak_b": estimate, "points": points}


def aggregate_loss(parts: list[tuple[float, int]]) -> float:
    require(
        parts
        and all(
            math.isfinite(value) and type(count) is int and count >= 0 and (count or value == 0)
            for value, count in parts
        ),
        "gpu_loss",
    )
    units = sum(count for _, count in parts)
    require(units > 0, "gpu_loss")
    return math.fsum(value for value, _ in parts) / units


def representative_sites(sites: list[Record]) -> list[Record]:
    """Reserve one citation for each known role before filling spare slots."""
    first = {}
    rest = []
    for site in sites:
        kind = site["kind"]
        if kind in first:
            rest.append(site)
        else:
            first[kind] = site
    priority = ("entry", "argument", "model", "loader", "loss", "backward", "update", "save")
    lead = [first.pop(kind) for kind in priority if kind in first]
    return [*lead, *first.values(), *rest]


# Python builds without context-aware warnings share filters between threads.
_parse_lock = threading.Lock()


def static_hints(source: bytes) -> Record:
    """Only line numbers and known syntax categories can leave the parser."""
    unknown = {"source": "unknown", "locations": []}
    if len(source) > 128 * 1024:
        return unknown
    # Use the same physical line boundaries as the Python tokenizer.
    source = source.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if source.count(b"\n") > 4096:
        return unknown
    # Bound each logical statement, including multi-line expressions and explicit
    # continuations. Many independent, short lines do not share a parser stack.
    try:
        text = source.decode("utf-8")
        size = 0
        for count, part in enumerate(tokenize.generate_tokens(io.StringIO(text).readline), 1):
            if part.type == tokenize.NEWLINE:
                size = 0
            elif part.type not in (tokenize.NL, tokenize.COMMENT):
                size += 1
            if size > 1200 or count > 32768:
                return unknown
        with _parse_lock, warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"^<gpu-entry>$")
            tree = ast.parse(text, filename="<gpu-entry>")
    except (
        SyntaxError,
        SyntaxWarning,
        RecursionError,
        ValueError,
        OverflowError,
        tokenize.TokenError,
    ):
        return unknown
    locations = []
    reductions = set()
    seen = set()
    for node in ast.walk(tree):
        label = None
        if isinstance(node, (ast.For, ast.While)):
            label = "loop"
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "loss" for t in node.targets)
            and any(
                isinstance(x, ast.Call)
                and isinstance(x.func, ast.Attribute)
                and x.func.attr in ("sum", "mean")
                for x in ast.walk(node.value)
            )
        ):
            reductions.add(node.lineno)
        if isinstance(node, ast.Call):
            name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else node.func.id
                if isinstance(node.func, ast.Name)
                else ""
            )
            label = {
                "add_argument": "argument",
                "step": "update",
                "backward": "backward",
                "BatchNorm1d": "batch_norm",
                "BatchNorm2d": "batch_norm",
                "BatchNorm3d": "batch_norm",
                "Linear": "model",
                "Embedding": "model",
                "load_state_dict": "load",
                "DataLoader": "loader",
                "MSELoss": "loss",
                "CrossEntropyLoss": "loss",
                "cross_entropy": "loss",
                "mse_loss": "loss",
                "binary_cross_entropy_with_logits": "loss",
                "save": "save",
                "save_checkpoint": "save",
            }.get(name)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            test = node.test
            if len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
                match test.left, test.comparators[0]:
                    case (ast.Name(id="__name__"), ast.Constant(value="__main__")) | (
                        ast.Constant(value="__main__"),
                        ast.Name(id="__name__"),
                    ):
                        label = "entry"
        if label and isinstance(node, (ast.expr, ast.stmt)) and (node.lineno, label) not in seen:
            locations.append({"line": node.lineno, "kind": label})
            seen.add((node.lineno, label))
    # The reference adapter uses a manually reduced loss. Prefer recognized
    # loss calls when present, including calls on a different physical line.
    if not any(item["kind"] == "loss" for item in locations):
        locations.extend({"line": line, "kind": "loss"} for line in sorted(reductions))
    locations.sort(key=lambda v: v["line"])
    if len(locations) > 128:
        locations = sorted(representative_sites(locations)[:128], key=lambda v: v["line"])
    return {"source": "static", "locations": locations}


def as_value(spec: Record, name: str, value: int | str):
    if name in spec["research"]["defaults"]:
        return str(value)
    values = spec["parameters"].get(name, [])
    require(any(type(x) is type(value) and x == value for x in values), "gpu_value")
    return value


def validate_bindings(spec: Record, profile: Profile):
    require(spec.get("research") and spec["gpu_uuid"], "research_form")
    b = profile.bindings
    for m, a in profile.pairs:
        as_value(spec, b.micro, m)
        as_value(spec, b.accum, a)
    if b.purpose:
        as_value(spec, b.purpose, profile.train_value)
        as_value(spec, b.purpose, profile.probe_value)
    require(unambiguous(spec["research"]["arguments"], profile), "gpu_arguments")


def unambiguous(args: list[str], profile: Profile) -> bool:
    """Bind only whole values of unique named options, with no positional overrides."""
    flags = set()
    bound = set()
    names = set(profile.bindings.model_dump(exclude_none=True).values())
    for i, token in enumerate(args):
        if token == "--":
            return False
        flag = token.split("=", 1)[0]
        if flag.startswith("-"):
            if flag in flags or TOKEN.search(flag):
                return False
            flags.add(flag)
        for name in TOKEN.findall(token):
            if name not in names:
                continue
            value = "{" + name + "}"
            if name in bound or not (
                token == value
                and i > 0
                and re.fullmatch(r"--[A-Za-z0-9_-]+", args[i - 1])
                or token == flag + "=" + value
                and re.fullmatch(r"--[A-Za-z0-9_-]+", flag)
            ):
                return False
            bound.add(name)
    return names == bound


def regular_purpose(template: list[str], plan: Record, profile: Record):
    """Reserve only the registered probe binding, including overrides in edited argv."""
    if profile["level"] == "L1":
        return
    name = profile["bindings"]["purpose"]
    placeholder = "{" + name + "}"
    flag = next(
        (
            template[i - 1] if token == placeholder else token.split("=", 1)[0]
            for i, token in enumerate(template)
            if token == placeholder or token.endswith("=" + placeholder)
        ),
        None,
    )
    require(flag, "gpu_arguments")
    assert flag
    require(plan["parameters"].get(name) != profile["probe_value"], "gpu_probe_reserved")
    check_probe_flag(plan["argv"][3:], flag, profile["probe_value"])


def check_probe_flag(args: list[str], flag: str, reserved: str):
    values = [
        word.split("=", 1)[1] if "=" in word else (args[i + 1] if i + 1 < len(args) else None)
        for i, word in enumerate(args)
        if word.split("=", 1)[0] == flag
    ]
    require(len(values) <= 1 and reserved not in values, "gpu_probe_reserved")


def variants(
    spec: Record, profile: Profile, policy: Policy, original: Record, plan: Record
) -> tuple[list[Record], list[str]]:
    b = profile.bindings
    actual = plan["argv"][3:]
    template = spec["research"]["arguments"]
    # Reject dynamically built flags, including an empty placeholder before "--...".
    if len(actual) != len(template) or any(
        value.startswith("-")
        and not re.fullmatch(r"-\d+(\.\d+)?", value)
        and (not token.startswith("-") or value.split("=", 1)[0] != token.split("=", 1)[0])
        for token, value in zip(template, actual, strict=True)
    ):
        return [], ["edited_arguments"]
    if plan["research"]["arguments"] != template or any(
        str(v).lstrip().startswith("-") and not re.fullmatch(r"-\d+(\.\d+)?", str(v))
        for v in original["parameters"].values()
    ):
        return [], ["edited_arguments"]
    validate_bindings(spec, profile)
    values = original["parameters"]
    if b.purpose and values[b.purpose] != profile.train_value:
        return [], ["training_only"]
    choices = []
    for m, a in profile.pairs:
        change = {b.micro: as_value(spec, b.micro, m), b.accum: as_value(spec, b.accum, a)}
        matching = all(type(values[k]) is type(v) and values[k] == v for k, v in change.items())
        choices.append((matching, [m, a], change))
    if not any(match for match, _, _ in choices):
        return [], ["original_pair"]
    if policy.mode == "free":
        return [], []
    if policy.mode != "reproduce":
        if {b.micro, b.accum, "micro", "accum"} & set(profile.fixed + policy.independent):
            return [], ["variable_locked"]
        if profile.shape.unit != "samples" and not profile.shape.fixed_groups:
            return [], ["variable_groups"]
        if not policy.allow or not policy.pairs:
            return [], ["no_permission"]
    candidates = []
    for match, pair, change in choices:
        if not (match if policy.mode == "reproduce" else pair in policy.pairs):
            continue
        condition = original | {"parameters": values | change}
        delta = {k: [values[k], v] for k, v in change.items() if values[k] != v}
        candidates.append(
            {
                "pair": pair,
                "condition": condition,
                "differences": delta,
                "candidate_id": fingerprint([original, profile.bindings.model_dump(), change]),
            }
        )
    return candidates, ([] if candidates else ["no_candidate"])


def best_candidate(candidates: list[Record], original_micro: int, goal: str) -> Record | None:
    """Comparable throughput within 5% ties. Break ties without a score or wall clock."""
    choices = [item for item in candidates if item["eligible"]]
    if not choices:
        return None
    confirmed = [item for item in choices if item["prediction"]["reusable"]]
    choices = confirmed or choices
    if goal == "throughput":
        fastest = max(item["prediction"]["throughput"] or 0 for item in choices)
        if fastest:
            choices = [
                item
                for item in choices
                if (item["prediction"]["throughput"] or 0) >= fastest * 0.95
            ]

    def rank(cand: Record):
        pred = cand["prediction"]
        return (
            max(pred["upper_b"] or 0, pred.get("observed_lower_b") or 0, cand["memory"]["floor_b"]),
            abs(cand["pair"][0] - original_micro),
            cand["candidate_id"],
        )

    return min(choices, key=rank)
