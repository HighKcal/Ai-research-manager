"""T19. Synthetic histories with a closed numerical outbound and response contract."""

import pytest

from airm import gpu_metrics as metrics
from airm import gpu_plans, gpu_reply, model_relay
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
    # A Lite request must not be rebuilt with legacy top-level tools or instructions.
    assert body == {
        "model": data["model"],
        "stream": True,
        "store": False,
        "tool_choice": "none",
        "parallel_tool_calls": False,
        "reasoning": {"context": "all_turns"},
        "include": [],
        "input": [
            {
                "type": "message",
                "role": role,
                "content": [{"type": "input_text", "text": text}],
            }
            for role, text in (
                ("developer", metrics.INSTRUCTIONS),
                ("user", encode(data["candidates"])),
            )
        ],
    }
    assert decode(body["input"][-1]["content"][0]["text"]) == data["candidates"]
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
        {"input": [body["input"][-1] | {"content": body["input"][-2]["content"]}]},
        {"input": [{"type": "function_call"}, *body["input"]]},
    ]:
        with pytest.raises(Problem):
            metrics.project_request(data, encode(body | update).encode())
    for value in (True, 0, 1.5, 3073, "path"):
        changed = summary()
        changed["candidates"][0]["peak_mib"] = value
        with pytest.raises(Problem):
            metrics.wire(changed)


def test_t19_project_native_messages_drops_context_offers_and_session_ids():
    data = summary()
    raw = encode(
        {
            "model": data["model"],
            "stream": True,
            "store": False,
            "tool_choice": "auto",
            "reasoning": {"context": "all_turns", "effort": "low"},
            "include": ["reasoning.encrypted_content"],
            "input": [
                {
                    "type": "additional_tools",
                    "id": "at_private",
                    "role": "developer",
                    "tools": [{"type": "function", "name": "apply_patch"}],
                },
                {
                    "type": "message",
                    "id": "msg_private",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "private instructions"}],
                },
                {
                    "type": "message",
                    "id": "msg_private2",
                    "role": "user",
                    "content": [{"type": "input_text", "text": encode(data["candidates"])}],
                },
            ],
        }
    ).encode()
    model_relay.validate(raw, data["model"])
    approved = metrics.project_request(data, raw)
    assert approved == metrics.wire(data)
    assert b"private" not in approved and b"apply_patch" not in approved
    body = decode(approved)
    assert body["reasoning"] == {"context": "all_turns"} and body["include"] == []
    assert body["tool_choice"] == "none" and body["parallel_tool_calls"] is False
    assert "tools" not in body and "instructions" not in body
    assert "previous_response_id" not in body and "prompt_cache_key" not in body
    assert [item["role"] for item in body["input"]] == ["developer", "user"]


@pytest.mark.parametrize(
    "size,wire_hash",
    [
        (805, "17116ec1d4502e8ed410f10cb3fc00e49a2fe373b6f66080429d950aba7deb23"),
        (886, "fac71f3819b8f81483a3900438f73cbad66e85ed7f5b72021a04f15939d0eb5e"),
    ],
)
def test_t19_exact_legacy_bytes_cannot_authorize_a_new_request(size, wire_hash):
    data = summary()
    data["model"] = "gpt-fake-v1"
    data["wire_hash"] = wire_hash
    original = metrics.wire(data, archive=True)
    assert len(original) == size and fingerprint(decode(original)) == wire_hash
    with pytest.raises(Problem):
        metrics.wire(data)
    with pytest.raises(Problem):
        metrics.validate(
            data,
            encode(
                {"candidate": "B", "evidence": ["A", "B"], "reason": "higher_throughput"}
            ).encode(),
        )
    with pytest.raises(Problem):
        metrics.wire(data | {"wire_hash": "0" * 64}, archive=True)


@pytest.mark.parametrize("tier", ["priority", "fast", "ultrafast", "flex", "scale", "other", [], 0])
def test_t19_tier_metadata_cannot_opt_into_other_processing(tier):
    from tests.test_gpu_peer import stream

    data = summary()
    body = decode(metrics.wire(data))
    assert "service_tier" not in body
    for choice in (tier, "auto"):
        with pytest.raises(Problem, match="model_scope"):
            model_relay.validate(encode(body | {"service_tier": choice}).encode(), data["model"])

    # An explicit tier change in any response frame invalidates the entire reply.
    raw = stream(data["model"], "ok")
    assert gpu_reply.stream(data, raw)["candidate"] == "B"
    obj = {"id": "r", "service_tier": tier}
    marker = b"event: response.completed"
    for key in ("response.queued", "response.in_progress"):
        extra = {"type": key, "response": obj}
        frame = b"data: " + encode(extra).encode() + b"\n\n"
        assert raw.count(marker) == 1
        with pytest.raises(Problem, match=gpu_reply.INVALID):
            gpu_reply.stream(data, raw.replace(marker, frame + marker))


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
