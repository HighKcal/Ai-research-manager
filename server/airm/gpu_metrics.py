"""Closed, local GPU comparison. Only wire() may cross the isolated model relay."""

from typing import Literal

from pydantic import Field

from . import gpu_advice, gpu_meter, gpu_profile, gpu_reports
from .access import Id, Write
from .catalog import Input
from .common import Record, decode, encode, fingerprint, require
from .db import DB, one
from .gpu_advice import Hash

MODE = "gpu_metrics"
INVALID = "gpu_metrics_proof"
LIMITS = {
    "mode": MODE,
    "max_tasks": 1,
    "max_requests": 2,
    "account_checks": 1,
    "model_calls": 1,
    "valid_for_s": 300,
    "existing_plan_only": True,
}
INSTRUCTIONS = (
    "Compare these synthetic GPU probes. Throughput means valid tokens per second after warmup. "
    "Peak means observed MiB, not a memory guarantee. Choose either the faster or the lower "
    "peak candidate. Return only a JSON object with exactly three keys. "
    '"candidate" is "A" or "B", "evidence" is ["A","B"], and "reason" is '
    '"higher_throughput" or "lower_peak" for a strict advantage, or "tie" only if both metrics tie.'
)


class Open(Write):
    mode: Literal["gpu_metrics"]
    gpu_plan_id: Id
    scope_hash: Hash
    input_hash: Hash


class Candidate(Input):
    id: Literal["A", "B"]
    micro: int
    accum: int
    peak_mib: int = Field(ge=1, le=3072)
    tokens_per_s: int = Field(ge=1, le=10**9)


class Summary(Input):
    mode: Literal["gpu_metrics"]
    gpu_plan_id: Id
    revision_id: Id
    source_hash: Hash
    candidates: list[Candidate] = Field(min_length=2, max_length=2)
    account_tag: str = Field(pattern=r"^[0-9a-f]{16}$")
    model: str = Field(pattern=r"^gpt-[a-z0-9.-]{1,70}$")
    plan_type: str = Field(pattern=r"^[a-z]{2,24}$")
    permit_hash: Hash
    permit_expires_at: int = Field(gt=0)
    wire_hash: Hash


class Reply(Input):
    candidate: Literal["A", "B"]
    evidence: list[Literal["A", "B"]] = Field(min_length=2, max_length=2)
    reason: Literal["higher_throughput", "lower_peak", "tie"]


def external(row: Record) -> bool:
    return row["summary"].get("mode") == MODE


def payload(candidates: list[Record], model: str) -> Record:
    """Tool-free Responses input. No CLI instructions, item IDs or tool advertisements."""
    return {
        "model": model,
        "store": False,
        "stream": True,
        "tool_choice": "none",
        "parallel_tool_calls": False,
        # Match the installed Lite client's context setting. Only the two fixed
        # messages below leave the relay, without history or cache identifiers.
        "reasoning": {"context": "all_turns"},
        "include": [],
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": INSTRUCTIONS}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": encode(candidates)}],
            },
        ],
    }


def _legacy_payload(candidates: list[Record], model: str) -> Record:
    """Reconstruct pre-Lite receipts only. Never upgrade a user's consent in place."""
    return {
        "model": model,
        "store": False,
        "stream": True,
        "tools": [],
        "tool_choice": "none",
        "parallel_tool_calls": False,
        "instructions": INSTRUCTIONS,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": encode(candidates)}],
            }
        ],
    }


def wire(summary: Record, *, archive: bool = False) -> bytes:
    data = gpu_advice.parse(Summary, encode(summary).encode())
    a, b = data["candidates"]
    require(
        [(v["id"], v["micro"], v["accum"]) for v in (a, b)] == [("A", 1, 16), ("B", 16, 1)], INVALID
    )
    body = payload(data["candidates"], data["model"])
    if archive and fingerprint(body) != data["wire_hash"]:
        # The first Lite projection dropped the required reasoning context.
        # Preserve its exact receipt, including 400s, without enabling replay.
        body = body | {"reasoning": {}}
        if fingerprint(body) != data["wire_hash"]:
            body = _legacy_payload(data["candidates"], data["model"])
    require(fingerprint(body) == data["wire_hash"], INVALID)
    return encode(body).encode()


def project_request(summary: Record, raw: bytes) -> bytes:
    """The CLI may add platform context. Forward zero bytes of that context or any tool."""
    body = decode(raw)
    approved = wire(summary)
    entries = body["input"]
    require(
        body["model"] == summary["model"]
        and entries
        and all(
            item.get("type", "message") in ("message", "additional_tools")
            and item.get("role") in ("system", "developer", "user")
            for item in entries
        )
        and entries[-1].get("role") == "user"
        and entries[-1].get("content") == decode(approved)["input"][-1]["content"],
        INVALID,
        403,
    )
    return approved


def validate(summary: Record, raw: bytes, *, archive: bool = False) -> Record:
    wire(summary, archive=archive)
    out = gpu_advice.parse(Reply, raw)
    first, other = summary["candidates"]
    if out["candidate"] == "B":
        first, other = other, first
    valid = {
        "higher_throughput": first["tokens_per_s"] > other["tokens_per_s"],
        "lower_peak": first["peak_mib"] < other["peak_mib"],
        "tie": all(first[k] == other[k] for k in ("tokens_per_s", "peak_mib")),
    }
    require(out["evidence"] == ["A", "B"] and valid[out["reason"]], INVALID)
    return out


def source(db: DB, plan: Record) -> Record:
    """Rebuild from the completed fixed adapter, never from browser numbers or free text."""
    from . import gpu_plans, gpu_queue

    g = plan["grant"]
    require(
        plan["state"] == "completed"
        and g["level"] == "L2"
        and g.get("cuda_trial") == gpu_meter.TRIAL
        and g["pairs"] == [[1, 16], [16, 1]]
        and "advice" not in g
        and g.get("seal_observation") is True
        and plan["requested"]["seed"] in (123, "123")
        and plan["policy"]["mode"] == "auto"
        and plan["policy"]["advice"] == "off"
        and not plan["policy"]["online_change"]
        and plan["policy"]["max_extra_runs"] == 0,
        INVALID,
        409,
    )
    files = one(
        db,
        "SELECT manifest_json FROM revisions WHERE project_id=? AND revision_id=?",
        plan["project_id"],
        plan["revision_id"],
    )["manifest"]["files"]
    profile = one(
        db,
        "SELECT spec_json FROM gpu_profiles WHERE project_id=? AND profile_id=?",
        plan["project_id"],
        plan["profile_id"],
    )["spec"]
    require(
        profile["adapter"] == gpu_reports.ADAPTER and profile["cuda_trial"] == gpu_meter.TRIAL,
        INVALID,
        409,
    )
    require(
        set(files) == {"code/adapter.py"}
        and files["code/adapter.py"] in gpu_reports.LEGACY_HASHES | {gpu_reports.ENTRY_HASH},
        INVALID,
        409,
    )
    gpu_plans.check_record(db, plan)
    rows = gpu_queue.outcomes(db, plan["gpu_plan_id"])
    require(
        [(r["purpose"], r["verdict"]) for r in rows]
        == [("probe", "passed"), ("probe", "passed"), ("train", "completed")],
        INVALID,
        409,
    )
    readings = []
    for r in rows:
        obs = gpu_profile.stored(db, r["run_id"])
        require(
            obs
            and obs["source"] == "measured"
            and obs["details"]["cuda_window"]["quality"] == "complete"
            and obs["details"]["report"]["status"] == "verified"
            and r["outcome"]["source"] == "measured",
            INVALID,
            409,
        )
    for key, pair, row in zip("AB", g["pairs"], rows[:2], strict=True):
        v = row["outcome"]
        require(
            row["selection"]["pair"] == pair
            and type(v["peak_b"]) is int
            and type(v["reserved_b"]) is int,
            INVALID,
            409,
        )
        peak = max(v["peak_b"], v["reserved_b"])
        readings.append(
            {
                "id": key,
                "micro": pair[0],
                "accum": pair[1],
                "peak_mib": (peak + 2**20 - 1) // 2**20,
                "tokens_per_s": round(v["throughput"]),
            }
        )
    return {
        "mode": MODE,
        "gpu_plan_id": plan["gpu_plan_id"],
        "revision_id": plan["revision_id"],
        "source_hash": fingerprint(
            [plan["consent_hash"], [[r["run_id"], r["result_hash"]] for r in rows]]
        ),
        "candidates": readings,
    }


def bind(
    data: Record,
    account_tag: str,
    model: str,
    permit_hash: str,
    permit_expires_at: int,
    plan_type: str,
) -> Record:
    summary = data | {
        "account_tag": account_tag,
        "plan_type": plan_type,
        "model": model,
        "permit_hash": permit_hash,
        "permit_expires_at": permit_expires_at,
        "wire_hash": fingerprint(payload(data["candidates"], model)),
    }
    wire(summary)
    return summary


def final_run(db: DB, plan: Record) -> str:
    return one(
        db,
        "SELECT run_id FROM gpu_attempts WHERE gpu_plan_id=? AND ordinal=3 AND purpose='train' AND verdict='completed'",
        plan["gpu_plan_id"],
        code=INVALID,
        status=409,
    )["run_id"]


def binding(row: Record) -> Record:
    return {k: row["summary"][k] for k in ("gpu_plan_id", "permit_hash")}


def prior(db: DB, pid: str, key: str) -> Record | None:
    """Renewal of a permit cannot re-send a spent comparison, including an unknown outcome."""
    row = db.execute(
        "SELECT * FROM gpu_advice WHERE project_id=? AND task_id IS NOT NULL AND json_extract(summary_json,'$.mode')='gpu_metrics' AND json_extract(summary_json,'$.gpu_plan_id')=?",
        (pid, key),
    ).fetchone()
    receipts = [
        x["result"]
        for x in db.execute(
            "SELECT result_json FROM operations WHERE project_id=? AND json_extract(result_json,'$.kind')='gpu_advice' "
            "AND json_extract(result_json,'$.gpu_metrics.gpu_plan_id')=? AND json_extract(result_json,'$.task_id') IS NOT NULL",
            (pid, key),
        )
    ]
    require(
        bool(receipts) == bool(row)
        and (
            not row
            or all(
                x["task_id"] == row["task_id"] and x["gpu_metrics"] == binding(row)
                for x in receipts
            )
        ),
        INVALID,
        409,
    )
    return row


def last_contact(db: DB, row: Record) -> int:
    return one(
        db,
        "SELECT coalesce(max(occurred_at),0) t FROM changes WHERE project_id=? AND entity_id=? AND kind IN ('gpu_metrics_route.changed','gpu_metrics_model.changed')",
        row["project_id"],
        row["conversation_id"],
    )["t"]


STAGES = ("gpu_metrics_route", "gpu_metrics_model")


# Only relay-generated HTTP refusals, never diagnostics or upstream text.
REFUSALS = {
    f"gpu_http_{stage}_{status}": (stage, status)
    for stage, codes in (
        ("account", (401, 403, 429)),
        ("model", (400, 401, 403, 404, 422, 426, 429)),
    )
    for status in codes
}


def contacts(db: DB, row: Record) -> tuple[int, Record | None]:
    events = list(
        db.execute(
            "SELECT kind,version,occurred_at,seq FROM changes WHERE project_id=? AND entity_id=? "
            "AND (kind IN ('gpu_metrics_route.changed','gpu_metrics_model.changed','gpu_advice_dispatch.changed','gpu_advice.changed') "
            "OR kind GLOB 'gpu_http_*') ORDER BY seq",
            (row["project_id"], row["conversation_id"]),
        )
    )
    sent = [e for e in events if e["kind"].startswith("gpu_metrics_")]
    count = len(sent)
    require([e["kind"] for e in sent] == [s + ".changed" for s in STAGES[:count]], INVALID, 409)
    if count:
        require(
            row["attempted_at"] is not None
            and sent[0]["occurred_at"] <= sent[-1]["occurred_at"]
            and (row["ended_at"] is None or sent[-1]["occurred_at"] <= row["ended_at"])
            and all(
                e["version"] == 1
                and row["attempted_at"]
                <= e["occurred_at"]
                < min(row["expires_at"], row["summary"]["permit_expires_at"])
                for e in sent
            )
            and [e["kind"] for e in events[2 : 3 + count]]
            == ["gpu_advice_dispatch.changed", *[s + ".changed" for s in STAGES[:count]]],
            INVALID,
            409,
        )
    require(
        row["state"] != "verified"
        or (count == 2 and row["ended_at"] < row["summary"]["permit_expires_at"]),
        INVALID,
        409,
    )
    refused = [e for e in events if e["kind"].startswith("gpu_http_")]
    if not refused:
        return count, None
    # Optional for older ledgers. A refusal and its terminal event commit together.
    receipt = refused[0]
    label = receipt["kind"].removesuffix(".changed")
    require(label in REFUSALS and receipt["kind"] == label + ".changed", INVALID, 409)
    stage, status = REFUSALS[label]
    require(
        refused == [events[-1]]
        and count == (1 if stage == "account" else 2)
        and row["state"] == ("limited" if status == 429 else "unknown")
        and row["ended_at"] <= events[-2]["occurred_at"] <= receipt["occurred_at"]
        and events[-2]["kind"] == "gpu_advice.changed"
        and events[-2]["version"] == receipt["version"] == row["version"] == 3
        and events[-2]["seq"] + 1 == receipt["seq"],
        INVALID,
        409,
    )
    return count, {"stage": stage, "status": status}


def stages(db: DB, row: Record) -> int:
    return contacts(db, row)[0]


def check_source(db: DB, row: Record):
    from . import gpu_plans

    data = row["summary"]
    plan = gpu_plans.get(db, data["gpu_plan_id"])
    require(
        row["project_id"] == plan["project_id"]
        and row["scope_hash"] == plan["scope_hash"]
        and row["revision_id"] == plan["revision_id"]
        and row["profile_id"] == plan["profile_id"]
        and row["source_run_id"] == final_run(db, plan)
        and one(db, "SELECT role FROM devices WHERE device_id=?", row["device_id"])["role"]
        == "admin",
        INVALID,
        409,
    )
    require(all(encode(data[k]) == encode(v) for k, v in source(db, plan).items()), INVALID, 409)
    stages(db, row)


class BoundReply(Reply):
    peer_hash: Hash


def checked_result(summary: Record, result: Record, *, archive: bool = False) -> Record:
    checked = gpu_advice.parse(BoundReply, encode(result).encode())
    proof = checked.pop("peer_hash")
    return validate(summary, encode(checked).encode(), archive=archive) | {"peer_hash": proof}
