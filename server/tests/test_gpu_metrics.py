"""T19. Synthetic histories with a closed numerical outbound and response contract."""

import pytest

from airm import gpu_metrics as metrics
from airm import gpu_plans, model_relay
from airm.common import Problem, decode, encode, fingerprint, uid
from tests.test_cuda_flow import Synthetic


def summary():
    return metrics.bind(
        {
            "mode": metrics.MODE,
            "gpu_plan_id": uid(),
            "revision_id": uid(),
            "source_hash": fingerprint(uid()),
            "candidates": [
                {"id": "A", "micro": 1, "accum": 16, "peak_mib": 320, "tokens_per_s": 20406},
                {"id": "B", "micro": 16, "accum": 1, "peak_mib": 576, "tokens_per_s": 108840},
            ],
        },
        "d" * 16,
        "gpt-test",
        "f" * 64,
        10000,
        "plus",
    )


def test_t19_rebuild_two_probes_and_refuse_unverified_numbers(lab, monkeypatch):
    rig = Synthetic(lab, monkeypatch, "select")
    assert rig.run()["state"] == "completed"
    with lab.store.tx(True) as db:
        plan = gpu_plans.get(db, rig.key)
        data = metrics.source(db, plan)
        assert data["revision_id"] == rig.row["revision_id"]
        assert [(v["id"], v["micro"], v["accum"]) for v in data["candidates"]] == [
            ("A", 1, 16),
            ("B", 16, 1),
        ]
        assert all(r not in encode(data) for r in rig.starts)
        for key in ["state", "policy", "requested", "grant"]:
            with pytest.raises(Problem):
                metrics.source(
                    db,
                    plan
                    | {
                        key: {
                            "state": "running",
                            "policy": plan["policy"] | {"advice": "agent"},
                            "requested": plan["requested"] | {"seed": 124},
                            "grant": plan["grant"] | {"level": "L3"},
                        }[key]
                    },
                )
        db.execute("UPDATE gpu_observations SET run_peak_b=1 WHERE run_id=?", (rig.starts[0],))
        with pytest.raises(Problem):
            metrics.source(db, plan)


def test_t19_project_only_displayed_bytes_not_cli_context():
    data = summary()
    approved = metrics.wire(data)
    body = decode(approved)
    model_relay.validate(approved, data["model"])
    assert body["tools"] == [] and body["tool_choice"] == "none"
    assert decode(body["input"][0]["content"][0]["text"]) == data["candidates"]
    assert all(
        data[k].encode() not in approved
        for k in (
            "revision_id",
            "source_hash",
            "account_tag",
            "wire_hash",
            "permit_hash",
            "gpu_plan_id",
        )
    )
    body["input"].insert(
        0, {"role": "developer", "content": [{"type": "input_text", "text": "private folder"}]}
    )
    body.update(
        prompt_cache_key="private key",
        instructions="unexpected text",
        tools=[{"type": "function", "name": "apply_patch"}],
    )
    raw = encode(body).encode()
    model_relay.validate(raw, data["model"])
    assert metrics.project_request(data, raw) == approved and b"private" not in approved
    for update in [
        {"model": "gpt-other"},
        {"input": body["input"][:1]},
        {"input": [{"type": "function_call"}, *body["input"]]},
    ]:
        with pytest.raises(Problem):
            metrics.project_request(data, encode(body | update).encode())
    for value in (True, 0, 1.5, 3073, "path"):
        changed = summary()
        changed["candidates"][0]["peak_mib"] = value
        with pytest.raises(Problem):
            metrics.wire(changed)


def test_t19_only_numerically_supported_closed_comparisons():
    data = summary()
    answer = {"candidate": "A", "evidence": ["A", "B"], "reason": "lower_peak"}

    def check(value):
        return metrics.validate(data, encode(value).encode())

    assert check(answer) == answer
    assert check(answer | {"candidate": "B", "reason": "higher_throughput"})["candidate"] == "B"
    for mutation in (
        {"candidate": "B"},
        {"candidate": "C"},
        {"reason": "tie"},
        {"reason": "higher_throughput"},
        {"evidence": ["A", "A"]},
        {"path": "entry.py"},
        {"apply": True},
        {"command": "run"},
    ):
        with pytest.raises(Problem):
            check(answer | mutation)
    for raw in (b"{}", b"x" * 16385, b'{"candidate":"A","candidate":"B"}', b"\xff"):
        with pytest.raises(Problem):
            metrics.validate(data, raw)
