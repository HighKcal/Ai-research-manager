"""Read-only GPU advice. Only a bounded, typed projection crosses the mock boundary."""

from typing import Annotated, Literal

from pydantic import Field

from .access import Id
from .catalog import Input
from .common import Problem, Record, decode, encode, fingerprint, require
from .gpu_planner import Width

LIMIT = 16 * 1024
ERR = "gpu_advice_invalid"
type Hash = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
type Count = Annotated[int, Field(ge=0, lt=2**53)]
type Lines = Annotated[
    list[Annotated[int, Field(ge=1, le=4097)]], Field(min_length=2, max_length=2)
]


class Citation(Input):
    path: Literal["entry.py"]
    lines: Lines
    evidence_id: Id


class Site(Citation):
    kind: Literal[
        "argument",
        "entry",
        "model",
        "loop",
        "loader",
        "load",
        "save",
        "loss",
        "update",
        "backward",
        "batch_norm",
    ]


class Candidate(Input):
    candidate_id: Hash
    pair: list[Width] = Field(min_length=2, max_length=2)
    eligible: bool
    floor_b: Count
    upper_b: Count | None


class Observation(Input):
    source: Literal["measured", "simulated", "unknown"]
    quality: Literal["complete", "partial", "missing", "invalid"]
    samples: Count
    missing: Count
    gap_ns: Count | None
    peak_b: Count | None
    free_min_b: Count | None
    pressure_episodes: Count | None
    failure: (
        Literal["cuda_oom_confirmed", "host_oom", "policy_stop", "suspected_oom", "unknown_failure"]
        | None
    )


class Summary(Input):
    schema_version: Literal[1] = Field(alias="schema")
    revision_id: Id
    preview_hash: Hash
    level: Literal["L0", "L1", "L2", "L3"]
    limit_b: Count | None
    headroom_b: Count
    candidates: list[Candidate] = Field(max_length=64)
    recommended_id: Hash | None
    observation: Observation | None
    locations: list[Site] = Field(max_length=32)
    truncated: bool


class Finding(Citation):
    confidence: Literal["low", "medium"]


class Reply(Input):
    schema_version: Literal[1] = Field(alias="schema")
    revision_id: Id
    input_hash: Hash
    findings: list[Finding] = Field(max_length=8)
    candidate_ids: list[Hash] = Field(max_length=4)
    expected_effect: Literal["check_capacity", "measure_first", "lower_peak"]
    risks: list[
        Literal[
            "unmeasured", "static_only", "missing_samples", "batch_statistics", "memory_pressure"
        ]
    ] = Field(min_length=1, max_length=5)
    verification: list[
        Literal["inspect_entry", "check_peak", "check_valid_tokens", "compare_fixed_work"]
    ] = Field(min_length=1, max_length=4)


def parse(kind: type[Input], raw: bytes) -> Record:
    try:
        require(type(raw) is bytes and 0 < len(raw) <= LIMIT, ERR)
        value = decode(raw.decode("utf-8"))
        parsed = kind.model_validate(value).model_dump(by_alias=True)
        # Avoid implicit normalization of IDs, whitespace and JSON true/1/1.0.
        require(encode(parsed) == encode(value), ERR)
        return parsed
    except ValueError, TypeError, OverflowError, RecursionError:
        raise Problem(422, ERR) from None


def site_id(rid: str, line: int, kind: str) -> str:
    return fingerprint([rid, line, kind])[:32]


def checked_input(raw: bytes) -> Record:
    data = parse(Summary, raw)
    entries = data["locations"]
    require(len({x["evidence_id"] for x in entries}) == len(entries), ERR)
    for site in entries:
        start, end = site["lines"]
        require(
            start == end
            and site["evidence_id"] == site_id(data["revision_id"], start, site["kind"]),
            ERR,
        )
    options = data["candidates"]
    require(len({x["candidate_id"] for x in options}) == len(options), ERR)
    require(
        data["recommended_id"] is None
        or any(c["eligible"] and c["candidate_id"] == data["recommended_id"] for c in options),
        ERR,
    )
    return data


def previous(obs: Record | None) -> Record | None:
    if not obs:
        return None
    valid = obs["quality"] in ("complete", "partial")
    details = obs["details"] if valid else {}
    failure = (details.get("failure") or {}).get("class")
    if failure not in (None, "cuda_oom_confirmed", "host_oom", "policy_stop", "suspected_oom"):
        failure = "unknown_failure"
    return {
        "source": obs["source"],
        "quality": obs["quality"],
        "samples": obs["sample_count"],
        "missing": obs["missing_count"],
        "gap_ns": obs["max_gap_ns"],
        "peak_b": obs["run_peak_b"] if valid else None,
        "free_min_b": obs["free_min_b"] if valid else None,
        "pressure_episodes": (details.get("pressure") or {}).get("episodes"),
        "failure": failure,
    }


def summary(view: Record, obs: Record | None = None) -> Record:
    """No file content, argv, project or host names, raw logs, paths or model text."""
    rid = view["requested"]["revision_id"]
    locations = []
    seen = set()
    sites = view["static"]["locations"]
    for item in sites:
        point = item["line"], item["kind"]
        if point not in seen:
            seen.add(point)
            locations.append(
                {
                    "path": "entry.py",
                    "lines": [point[0], point[0]],
                    "kind": point[1],
                    "evidence_id": site_id(rid, *point),
                }
            )
    data = {
        "schema": 1,
        "revision_id": rid,
        "preview_hash": view["preview_hash"],
        "level": view["level"],
        "limit_b": view["budget"]["limit_b"],
        "headroom_b": view["budget"]["headroom_b"],
        "candidates": [
            {
                "candidate_id": c["candidate_id"],
                "pair": c["pair"],
                "eligible": c["eligible"],
                "floor_b": c["memory"]["floor_b"],
                "upper_b": c["prediction"]["upper_b"],
            }
            for c in view["candidates"]
        ],
        "recommended_id": view["recommended_id"],
        "observation": previous(obs),
        "locations": locations[:32],
        "truncated": len(locations) > 32 or len(sites) >= 128,
    }
    while len(encode(data).encode()) > LIMIT and data["locations"]:
        data["locations"].pop()
        data["truncated"] = True
    return checked_input(encode(data).encode())


def validate(data: Record, raw: bytes) -> Record:
    """Treat even the built-in mock as untrusted. No executable actions or free text."""
    data = checked_input(encode(data).encode())
    reply = parse(Reply, raw)
    allowed = {c["candidate_id"] for c in data["candidates"] if c["eligible"]}
    sites = {x["evidence_id"]: x for x in data["locations"]}
    require(
        reply["revision_id"] == data["revision_id"] and reply["input_hash"] == fingerprint(data),
        ERR,
    )
    seen = set()
    for f in reply["findings"]:
        key = f["evidence_id"]
        require(
            key not in seen
            and key in sites
            and all(f[k] == sites[key][k] for k in ("path", "lines")),
            ERR,
        )
        seen.add(key)
    require(allowed.issuperset(reply["candidate_ids"]), ERR)
    for field in ("candidate_ids", "risks", "verification"):
        require(len(reply[field]) == len(set(reply[field])), ERR)
    return reply


def simulate(raw: bytes) -> bytes:
    """The entire mock transport receives only the approved bytes. It has no tools."""
    data = checked_input(raw)
    recommended = data["recommended_id"]
    obs = data["observation"]
    risks = ["static_only"]
    if not obs or obs["source"] != "measured":
        risks.append("unmeasured")
    if obs and obs["quality"] != "complete":
        risks.append("missing_samples")
    if obs and (obs["pressure_episodes"] or obs["failure"] == "cuda_oom_confirmed"):
        risks.append("memory_pressure")
    if len(data["candidates"]) > 1:
        risks.append("batch_statistics")
    findings = []
    for x in data["locations"]:
        if not any(f["lines"] == x["lines"] for f in findings):
            findings.append(
                {k: x[k] for k in ("path", "lines", "evidence_id")} | {"confidence": "low"}
            )
        if len(findings) == 8:
            break
    return encode(
        {
            "schema": 1,
            "revision_id": data["revision_id"],
            "input_hash": fingerprint(data),
            "findings": findings,
            "candidate_ids": [recommended] if recommended else [],
            "expected_effect": "check_capacity"
            if obs and obs["quality"] == "complete"
            else "measure_first",
            "risks": risks,
            "verification": [
                "inspect_entry",
                "check_peak",
                "check_valid_tokens",
                "compare_fixed_work",
            ],
        }
    ).encode()
