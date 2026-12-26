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


@pytest.mark.parametrize(
    "frame",
    [
        {
            "type": "response.metadata",
            "metadata": {"openai_chatgpt_moderation_metadata": {"presentation": "inline"}},
        },
        {
            "type": "response.metadata",
            "response_id": "r",
            "sequence_number": 1,
            "headers": {"OpenAI-Model": ["gpt-test"]},
        },
        {"type": "codex.response.metadata", "headers": {"openai-model": "gpt-test"}},
        {"type": "codex.response.metadata", "metadata": {"type": "safety_buffering_released"}},
        {
            "type": "response.metadata",
            "safety_buffering": {"use_cases": ["test"], "reasons": ["test"], "retry_model": None},
        },
        {
            "type": "response.metadata",
            "metadata": {"type": "safety_buffering", "use_cases": [], "reasons": []},
        },
        {"type": "response.metadata", "metadata": {"openai_verification_recommendation": ["test"]}},
        {
            "type": "codex.rate_limits",
            "credits": {"has_credits": False, "unlimited": False, "balance": None},
            "rate_limits": {
                "primary": None,
                "secondary": {"used_percent": 25, "window_minutes": 30, "reset_at": 20},
            },
        },
        {
            "type": "codex.rate_limits",
            "rate_limits": {"primary": {"used_percent": 15.5}},
            "plan_type": "plus",
        },
    ],
)
def test_t19_codex_stream_metadata_is_never_the_advice(frame):
    from tests.test_gpu_peer import stream

    data = summary()
    raw = stream(data["model"], "tier_auto")
    marker = b"event: response.completed"
    note = b"data: " + encode(frame).encode() + b"\n\n"
    assert gpu_reply.stream(data, raw.replace(marker, note + marker)) == gpu_reply.stream(data, raw)
    for invalid in (note + raw, raw + note, raw.split(marker)[0] + note):
        with pytest.raises(Problem, match=gpu_reply.INVALID):
            gpu_reply.stream(data, invalid)


@pytest.mark.parametrize(
    "change",
    [
        {"type": "response.unrecognized"},
        {"type": "response.function_call_arguments.delta", "delta": "{}"},
        {"type": "response.custom_tool_call_input.done"},
        {"response_id": "other"},
        {"sequence_number": True},
        {"metadata": "{}"},
        {"headers": {"OpenAI-Model": "other"}},
        {"headers": {"openai-model": ["gpt-test", "other"]}},
        {"headers": {"openai-model": "gpt-test", "OpenAI-Model": "other"}},
        {"metadata": {"service_tier": "priority"}},
        {"metadata": {"model": "another"}},
        {"metadata": {"type": "function_call"}},
        {"metadata": {"item": {"type": "function_call"}}},
        {"response": {"model": "other"}},
        {"error": {"type": "failed"}},
        {"item": {"type": "message"}},
        {"delta": "extra"},
        {"text": "private"},
        {"output": []},
        {"type": "codex.rate_limits", "rate_limits": {}, "text": "extra"},
        {"type": "codex.rate_limits", "rate_limits": []},
        {"type": "codex.rate_limits", "service_tier": "fast"},
    ],
)
def test_t19_processing_metadata_cannot_supply_an_item_or_change_the_route(change):
    from tests.test_gpu_peer import stream

    data = summary()
    raw = stream(data["model"], "tier_auto")
    marker = b"event: response.completed"
    frame = (
        {"type": "response.metadata", "metadata": {}}
        if change.get("type") != "codex.rate_limits"
        else {}
    ) | change
    note = b"data: " + encode(frame).encode() + b"\n\n"
    with pytest.raises(Problem, match=gpu_reply.INVALID):
        gpu_reply.stream(data, raw.replace(marker, note + marker))


@pytest.mark.parametrize(
    "where",
    [
        "start",
        "response",
        "opening",
        "added_item",
        "content",
        "part",
        "delta",
        "closing",
        "done_item",
        "done_content",
        "completed",
        "final",
        "final_item",
        "final_content",
        "reasoning",
    ],
)
def test_t19_only_same_response_can_supply_a_part(where):
    from tests.test_gpu_peer import stream

    data = summary()
    raw = stream(data["model"], "ok")
    start, end = [decode(line[5:]) for line in raw.splitlines() if line.startswith(b"data:")]
    item = end["response"]["output"][0]
    part = item["content"][0]
    added = item | {"status": "in_progress", "content": []}
    done = item | {"content": [part.copy()]}
    opening = {"type": "response.output_item.added", "item": added}
    pos = {"output_index": 0, "content_index": 0, "item_id": item["id"]}
    content = pos | {"type": "response.content_part.done", "part": part.copy()}
    delta = pos | {"type": "response.output_text.delta", "delta": part["text"]}
    closing = {"type": "response.output_item.done", "item": done}
    reasoning = {"type": "response.reasoning_summary_text.done", "text": ""}
    frames = [start, reasoning, opening, delta, content, closing, end]
    record = {
        "start": start,
        "response": start["response"],
        "opening": opening,
        "added_item": added,
        "content": content,
        "part": content["part"],
        "delta": delta,
        "closing": closing,
        "done_item": done,
        "done_content": done["content"][0],
        "completed": end,
        "final": end["response"],
        "final_item": item,
        "final_content": part,
        "reasoning": reasoning,
    }[where]

    def checked():
        body = b"".join(b"data: " + encode(frame).encode() + b"\n\n" for frame in frames)
        return gpu_reply.stream(data, body)

    record["response_id"] = start["response"]["id"]
    assert checked() == gpu_reply.stream(data, raw)
    for parent in (None, "other"):
        record["response_id"] = parent
        with pytest.raises(Problem, match=gpu_reply.INVALID):
            checked()


@pytest.mark.parametrize(
    "info",
    [
        None,
        False,
        "private",
        0,
        ["private", {"flags": [True, None]}],
        {"presentation": None, "checks": [{"flagged": False}]},
        {"presentation": {"display": "private"}, "scores": [0.002]},
        {"presentation": {"text": "private"}},
        {"checks": [{"type": 1}]},
    ],
)
def test_t19_moderation_between_deltas_is_data_only(info):
    from tests.test_gpu_peer import stream

    data = summary()
    raw = stream(data["model"], "tier_auto")
    body = decode(raw.split(b"event: response.completed\ndata: ")[1])
    item = body["response"]["output"][0]
    text = item["content"][0]["text"]
    delta = {"type": "response.output_text.delta", "item_id": item["id"]}
    notice = {
        "type": "response.metadata",
        "response_id": body["response"]["id"],
        "sequence_number": 2,
        "metadata": {"openai_chatgpt_moderation_metadata": info},
    }
    pieces = [delta | {"delta": text[:8]}, notice, delta | {"delta": text[8:]}]
    frames = b"".join(b"data: " + encode(event).encode() + b"\n\n" for event in pieces)
    marker = b"event: response.completed"
    assert gpu_reply.stream(data, raw.replace(marker, frames + marker)) == gpu_reply.stream(
        data, raw
    )
    with pytest.raises(Problem, match=gpu_reply.INVALID):
        gpu_reply.stream(data, raw.split(marker)[0] + frames)


@pytest.mark.parametrize(
    "control",
    [
        {"item": {}},
        {"type": "function_call"},
        {"tools": []},
        {"toolChoice": "auto"},
        {"headers": {"openai-model": ["other"]}},
        {"response_id": "different"},
        {"model": "other"},
        {"service-tier": "priority"},
        {"output": []},
        {"delta": "extra"},
        {"candidate": "B", "evidence": ["A", "B"], "reason": "higher_throughput"},
        {"retry_model": "other"},
        {"command": "change"},
        {"safety_buffering": {}},
        decode("[" * 20 + "null" + "]" * 20),
    ],
)
def test_t19_moderation_cannot_supply_output_or_controls(control):
    from tests.test_gpu_peer import stream

    data = summary()
    raw = stream(data["model"], "ok")
    envelope = {
        "type": "response.metadata",
        "response_id": "r",
        "metadata": {"openai_chatgpt_moderation_metadata": {"checks": [control]}},
    }
    marker = b"event: response.completed"
    frame = b"data: " + encode(envelope).encode() + b"\n\n"
    with pytest.raises(Problem, match=gpu_reply.INVALID):
        gpu_reply.stream(data, raw.replace(marker, frame + marker))


@pytest.mark.parametrize(
    "notice",
    [
        {"type": "response.metadata", "metadata": {"response_id": "other"}},
        {"type": "response.metadata", "safety_buffering": {"service_tier": "priority"}},
        {"type": "response.metadata", "safety_buffering": {"retry_model": "other"}},
        {"type": "codex.response.metadata", "headers": {"openai-model": "other"}},
        {
            "type": "response.metadata",
            "metadata": {"openai_chatgpt_moderation_metadata": {"item": {"type": "message"}}},
        },
        {"type": "codex.rate_limits", "rate_limits": {"item": {"type": "function_call"}}},
        {"type": "codex.rate_limits", "rate_limits": {"primary": {"used_percent": True}}},
        {
            "type": "codex.rate_limits",
            "rate_limits": {"primary": {"used_percent": 12.5, "item": {}}},
        },
        {"type": "codex.rate_limits", "rate_limits": {}, "credits": {"service_tier": "priority"}},
        {"type": "codex.rate_limits", "rate_limits": {}, "plan_type": "free"},
        {
            "type": "response.metadata",
            "metadata": {"openai_verification_recommendation": [{"item": {}}]},
        },
        {
            "type": "codex.response.metadata",
            "metadata": {
                "type": "safety_buffering",
                "use_cases": ["a"],
                "reasons": ["b"],
                "retry_model": "other",
            },
        },
        {
            "type": "response.metadata",
            "metadata": {"type": "safety_buffering", "use_cases": ["a"], "reasons": [{}]},
        },
        {"type": "response.metadata", "headers": {"custom": {"type": "function_call"}}},
        {"type": "response.metadata", "obfuscation": {"text": "extra"}, "metadata": {}},
        {"type": "response.metadata", "headers": {"service_tier": "priority"}},
    ],
)
def test_t19_reject_nested_metadata_changes(notice):
    from tests.test_gpu_peer import stream

    data = summary()
    raw = stream(data["model"], "tier_auto")
    marker = b"event: response.completed"
    note = b"data: " + encode(notice).encode() + b"\n\n"
    with pytest.raises(Problem, match=gpu_reply.INVALID):
        gpu_reply.stream(data, raw.replace(marker, note + marker))


@pytest.mark.parametrize(
    "change",
    [
        "other_id",
        "text",
        "extra",
        "duplicate",
        "missing_done",
        "after",
        "foreign_delta",
        "text_done",
        "part_done",
        "other_delta",
        "part_type",
        "repeat_end",
        "output_index",
        "second_content",
        "extra_start",
        "late_delta",
    ],
)
def test_t19_one_streamed_assistant_message_must_match_completion(change):
    from tests.test_gpu_peer import stream

    data = summary()
    raw = stream(data["model"], "ok")
    marker = b"event: response.completed"
    result = decode(raw.split(marker + b"\ndata: ")[1])
    item = result["response"]["output"][0]
    added = {
        "type": "response.output_item.added",
        "item": item | {"status": "in_progress", "content": []},
    }
    done = {"type": "response.output_item.done", "item": item}

    def check(events):
        note = b"".join(b"data: " + encode(event).encode() + b"\n\n" for event in events)
        return gpu_reply.stream(data, raw.replace(marker, note + marker))

    assert check([added, done]) == gpu_reply.stream(data, raw)
    body = item["content"][0]
    started = {
        "type": "response.content_part.added",
        "item_id": "m",
        "part": {"type": "output_text", "text": ""},
    }
    delta = {"type": "response.output_text.delta", "item_id": "m", "delta": body["text"]}
    final = {"type": "response.output_text.done", "item_id": "m", "text": body["text"]}
    part = {"type": "response.content_part.done", "item_id": "m", "part": body}
    assert check([added, started, delta, final, part, done]) == gpu_reply.stream(data, raw)
    events = [added, done]
    match change:
        case "other_id":
            added["item"]["id"] = "elsewhere"
        case "text":
            item["content"][0]["text"] = "different"
        case "extra":
            events.insert(0, done | {"item": item | {"id": "another"}})
        case "duplicate":
            events.append(done)
        case "missing_done":
            events.pop()
        case "after":
            events.reverse()
        case "text_done":
            events.insert(1, final | {"text": "different"})
        case "part_done":
            events.insert(1, part | {"part": body | {"text": "different"}})
        case "part_type":
            events.insert(1, part | {"part": body | {"type": "refusal"}})
        case "other_delta":
            events.insert(1, delta | {"delta": "different"})
        case "late_delta":
            events[1:1] = [final, delta]
        case "repeat_end":
            events[1:1] = [part, part]
        case "output_index":
            events.insert(1, delta | {"output_index": 1})
        case "second_content":
            events.insert(1, delta | {"content_index": 1})
        case "extra_start":
            added["item"]["content"] = [body | {"text": "different"}]
        case "foreign_delta":
            events.insert(
                1, {"type": "response.output_text.delta", "item_id": "other", "delta": "x"}
            )
    with pytest.raises(Problem, match=gpu_reply.INVALID):
        check(events)


@pytest.mark.parametrize("foreign", ["other-response", None])
def test_t19_explicit_response_id_must_match_on_each_frame(foreign):
    from tests.test_gpu_peer import stream

    data = summary()
    raw = stream(data["model"], "metadata")
    events = [decode(line[6:]) for line in raw.splitlines() if line.startswith(b"data: ")]
    response = events[-1]["response"]
    item = response["output"][0]
    events[1:1] = [
        {"type": kind, "response": events[0]["response"]}
        for kind in ("response.queued", "response.in_progress")
    ]
    events[-1:-1] = [
        {
            "type": "response.output_item.added",
            "item": item | {"status": "in_progress", "content": []},
        },
        {
            "type": "response.output_text.delta",
            "item_id": item["id"],
            "delta": item["content"][0]["text"],
        },
        {"type": "response.output_item.done", "item": item},
    ]

    def parse(frames):
        body = "".join("data: " + encode(event) + "\n\n" for event in frames)
        return gpu_reply.stream(data, body.encode())

    expected = gpu_reply.stream(data, raw)
    assert parse(events) == expected
    tagged = [event | {"response_id": response["id"]} for event in events]
    assert parse(tagged) == expected
    for i, event in enumerate(tagged):
        changed = tagged.copy()
        changed[i] = event | {"response_id": foreign}
        with pytest.raises(Problem, match=gpu_reply.INVALID):
            parse(changed)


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
