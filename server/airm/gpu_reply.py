"""Verify both the bounded Responses stream and the isolated App Server's final message."""

import time
from collections.abc import Callable

from . import gpu_metrics as metrics
from .common import Record, decode, fingerprint, require
from .protocol import Stdio

INVALID = "gpu_metrics_reply"
NOTIFICATIONS = {"response.metadata", "codex.response.metadata", "codex.rate_limits"}
EVENTS = NOTIFICATIONS | {
    "response.created",
    "response.queued",
    "response.in_progress",
    "response.completed",
    "response.output_item.added",
    "response.output_item.done",
    "response.content_part.added",
    "response.content_part.done",
    "response.output_text.delta",
    "response.output_text.done",
    "response.reasoning_summary_part.added",
    "response.reasoning_summary_part.done",
    "response.reasoning_summary_text.delta",
    "response.reasoning_summary_text.done",
    "response.reasoning_text.delta",
    "response.reasoning_text.done",
}


def message(items: list[Record]) -> bytes:
    require(
        isinstance(items, list)
        and all(
            isinstance(item, dict) and item.get("type") in ("message", "reasoning")
            for item in items
        ),
        INVALID,
    )
    replies = [i for i in items if i["type"] == "message"]
    require(len(replies) == 1, INVALID)
    item = replies[0]
    content = item.get("content")
    require(
        item.get("role") == "assistant"
        and item.get("status") == "completed"
        and isinstance(content, list)
        and len(content) == 1
        and isinstance(content[0], dict)
        and content[0].get("type") == "output_text"
        and isinstance(content[0].get("text"), str),
        INVALID,
    )
    assert isinstance(content, list)
    return content[0]["text"].encode()


def text_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def check_response_links(event: Record, identity: str | None) -> None:
    """Check explicit parent references before using any fragment, including final content."""
    response = event.get("response")
    if identity is None and isinstance(response, dict):
        identity = response.get("id")

    def linked(node: object) -> None:
        if isinstance(node, dict) and "response_id" in node:
            require(identity and node["response_id"] == identity, INVALID)

    def item_links(item: object) -> None:
        linked(item)
        if isinstance(item, dict) and isinstance(item.get("content"), list):
            for part in item["content"]:
                linked(part)

    linked(event)
    linked(event.get("part"))
    item_links(event.get("item"))
    linked(response)
    if isinstance(response, dict) and isinstance(response.get("output"), list):
        for item in response["output"]:
            item_links(item)


def check_route(obj: Record, model: str):
    """Codex can read the model from a response or from case-insensitive headers."""
    require(
        obj.get("model") in (None, model)
        and obj.get("service_tier") in (None, "default", "auto")
        and obj.get("error") is None,
        INVALID,
    )
    headers = obj.get("headers")
    if headers is not None:
        require(isinstance(headers, dict), INVALID)
        assert isinstance(headers, dict)
        for key, value in headers.items():
            require(isinstance(value, str) or text_list(value), INVALID)
            if key.lower() == "openai-model":
                require(value == model or value == [model], INVALID)
            require(
                key.lower().replace("-", "_") not in ("service_tier", "openai_service_tier"),
                INVALID,
            )


def check_limits(event: Record, plan_type: str):
    """A notice can neither grant another request nor change the account or local budget."""
    limits = event.get("rate_limits")
    require(
        isinstance(limits, dict)
        and limits.keys() <= {"primary", "secondary"}
        and event.get("plan_type") in (None, plan_type)
        and all(
            event.get(k) is None or isinstance(event[k], str)
            for k in ("metered_limit_name", "limit_name")
        ),
        INVALID,
    )
    assert isinstance(limits, dict)
    for window in limits.values():
        if window is not None:
            require(
                isinstance(window, dict)
                and window.keys() <= {"used_percent", "window_minutes", "reset_at"}
                and type(window.get("used_percent")) in (int, float)
                and window["used_percent"] >= 0
                and all(
                    window.get(k) is None or (type(window[k]) is int and window[k] >= 0)
                    for k in ("window_minutes", "reset_at")
                ),
                INVALID,
            )
    credits = event.get("credits")
    if credits is not None:
        require(
            isinstance(credits, dict)
            and credits.keys() <= {"has_credits", "unlimited", "balance"}
            and type(credits.get("has_credits")) is bool
            and type(credits.get("unlimited")) is bool
            and (credits.get("balance") is None or isinstance(credits["balance"], str)),
            INVALID,
        )


# The installed App Server carries moderation as a JSON value, without
# requiring a particular UI presentation. The relay passes that value through
# unchanged. It must never become a second reply, a tool or a routing decision.
_RESERVED_KEYS = {
    "command",
    "delta",
    "functioncall",
    "headers",
    "instructions",
    "item",
    "model",
    "output",
    "outputtext",
    "response",
    "responseid",
    "retrymodel",
    "safetybuffering",
    "servicetier",
    "tool",
    "toolcalls",
    "toolchoice",
    "tools",
}


def check_moderation(value: object, depth: int = 0) -> None:
    # The entire stream is byte-limited by the relay. Bound nested work as well.
    require(depth <= 16, INVALID)
    if isinstance(value, list):
        for element in value:
            check_moderation(element, depth + 1)
    elif isinstance(value, dict):
        require(not {"candidate", "reason", "evidence"} <= value.keys(), INVALID)
        for key, child in value.items():
            field = key.lower().replace("-", "").replace("_", "")
            require(field not in _RESERVED_KEYS, INVALID)
            if field == "type" and isinstance(child, str):
                require(
                    child not in ("message", "reasoning", "output_text")
                    and not child.startswith(
                        ("response.", "codex.", "function_", "tool_", "custom_tool_")
                    ),
                    INVALID,
                )
            check_moderation(child, depth + 1)


def check_buffering(data: Record):
    require(
        data.keys() <= {"type", "use_cases", "reasons", "retry_model"}
        and data.get("type") in (None, "safety_buffering")
        and data.get("retry_model") is None
        and text_list(data.get("use_cases"))
        and text_list(data.get("reasons")),
        INVALID,
    )


def check_metadata(event: Record, summary: Record):
    """Accept only non-output notices between creation and completion. Keep safety notices intact."""
    common = {"type", "response_id", "sequence_number", "obfuscation"}
    seq = event.get("sequence_number", 0)
    require(
        type(seq) is int and seq >= 0 and isinstance(event.get("obfuscation", ""), str),
        INVALID,
    )
    if event["type"] == "codex.rate_limits":
        require(
            event.keys()
            <= common | {"plan_type", "rate_limits", "credits", "metered_limit_name", "limit_name"},
            INVALID,
        )
        check_limits(event, summary["plan_type"])
        return
    fields = {"headers", "metadata", "safety_buffering"}
    require(
        event.keys() <= common | fields
        and any(isinstance(event.get(key), dict) for key in fields)
        and all(event.get(key) is None or isinstance(event[key], dict) for key in fields),
        INVALID,
    )
    if event.get("safety_buffering") is not None:
        check_buffering(event["safety_buffering"])
    data = event.get("metadata") or {}
    if data.get("type") == "safety_buffering":
        check_buffering(data)
    elif data.get("type") == "safety_buffering_released":
        require(len(data) == 1, INVALID)
    else:
        require(
            data.keys()
            <= {"openai_verification_recommendation", "openai_chatgpt_moderation_metadata"}
            and text_list(data.get("openai_verification_recommendation", [])),
            INVALID,
        )
        check_moderation(data.get("openai_chatgpt_moderation_metadata"))


class StreamedMessage:
    """Bind all parts of one assistant message to the final output, before forwarding."""

    def __init__(self):
        self.key: str | None = None
        self.index: int | None = None
        self.seen: set[str] = set()
        self.deltas: list[str] = []
        self.ends: list[bytes] = []

    def feed(self, event: Record):
        kind = event["type"]
        if kind.startswith("response.output_item."):
            item = event.get("item")
            require(
                isinstance(item, dict) and item.get("type") in ("reasoning", "message"), INVALID
            )
            assert isinstance(item, dict)
            if item["type"] == "reasoning":
                return
            key = item.get("id")
            require(item.get("role") == "assistant", INVALID)
            if kind == "response.output_item.added":
                require(not self.seen and item.get("content") in (None, []), INVALID)
            else:
                self.ends.append(message([item]))
        else:
            key = event.get("item_id")
            pos = event.get("content_index", 0)
            require(
                type(pos) is int and pos == 0 and "response.content_part.done" not in self.seen,
                INVALID,
            )
            if kind.startswith("response.content_part."):
                part = event.get("part")
                require(isinstance(part, dict) and part.get("type") == "output_text", INVALID)
                assert isinstance(part, dict)
                if kind == "response.content_part.added":
                    require(
                        not self.deltas and not self.ends and part.get("text", "") == "", INVALID
                    )
                else:
                    require(isinstance(part.get("text"), str), INVALID)
                    self.ends.append(part["text"].encode())
            elif kind == "response.output_text.delta":
                require(not self.ends and isinstance(event.get("delta"), str), INVALID)
                self.deltas.append(event["delta"])
            else:
                require(isinstance(event.get("text"), str), INVALID)
                self.ends.append(event["text"].encode())
        require(
            isinstance(key, str)
            and key
            and self.key in (None, key)
            and "response.output_item.done" not in self.seen
            and (kind not in self.seen or kind == "response.output_text.delta"),
            INVALID,
        )
        self.key = key
        self.seen.add(kind)
        if "output_index" in event:
            pos = event["output_index"]
            require(type(pos) is int and pos >= 0 and self.index in (None, pos), INVALID)
            self.index = pos

    def finish(self, items: list[Record]) -> bytes:
        text = message(items)
        index = next(i for i, item in enumerate(items) if item["type"] == "message")
        require(
            (self.key is None or items[index].get("id") == self.key)
            and self.index in (None, index)
            and (
                "response.output_item.added" not in self.seen
                or "response.output_item.done" in self.seen
            )
            and (
                "response.content_part.added" not in self.seen
                or "response.content_part.done" in self.seen
            )
            and (not self.deltas or "".join(self.deltas).encode() == text)
            and all(end == text for end in self.ends),
            INVALID,
        )
        return text


def stream(summary: Record, raw: bytes) -> Record:
    """Accept only a single complete, same-model, tool-free response. Never store the stream."""
    identity = None
    reply = StreamedMessage()
    result = None
    name = None
    for line in raw.decode("utf-8").split("\n"):
        line = line.removesuffix("\r")
        if not line or line.startswith(":"):
            continue
        key, sep, value = line.partition(":")
        require(sep and key in ("event", "data") and "\r" not in value, INVALID)
        if key == "event":
            require(name is None and result is None, INVALID)
            name = value.strip()
            continue
        if value.strip() == "[DONE]":
            require(result and name is None, INVALID)
            continue
        event = decode(value)
        require(
            isinstance(event, dict)
            and result is None
            and isinstance(event.get("type"), str)
            and event["type"] in EVENTS
            and name in (None, event["type"]),
            INVALID,
        )
        name = None
        kind = event["type"]
        if kind not in NOTIFICATIONS:
            check_response_links(event, identity)
        check_route(event, summary["model"])
        if kind in NOTIFICATIONS:
            check_metadata(event, summary)
        elif kind in (
            "response.created",
            "response.in_progress",
            "response.completed",
            "response.queued",
        ):
            obj = event.get("response")
            require(
                isinstance(obj, dict) and isinstance(obj.get("id"), str) and obj.get("id"), INVALID
            )
            assert isinstance(obj, dict)
            check_route(obj, summary["model"])
            if identity is None:
                require(kind != "response.completed", INVALID)
                identity = obj["id"]
            require(
                obj["id"] == identity
                and all(
                    isinstance(item, dict) and item.get("type") in ("message", "reasoning")
                    for item in obj.get("output", [])
                ),
                INVALID,
            )
            if kind == "response.completed":
                require(
                    obj.get("model") == summary["model"] and obj.get("status") == "completed",
                    INVALID,
                )
                result = metrics.validate(summary, reply.finish(obj["output"]))
        elif kind.startswith(
            ("response.output_item.", "response.output_text.", "response.content_part.")
        ):
            reply.feed(event)
        # Item IDs can repeat across responses. An explicit parent must
        # match even when the streamed text is identical to the final answer.
        require(identity and event.get("response_id", identity) == identity, INVALID)
    require(name is None and result, INVALID)
    assert result
    return result


NOTICES = {
    "thread/status/changed",
    "thread/readState/changed",
    "thread/queue/changed",
    "thread/tokenUsage/updated",
    "thread/name/updated",
}
DELTAS = {
    "item/agentMessage/delta": "agentMessage",
    "item/reasoning/summaryTextDelta": "reasoning",
    "item/reasoning/textDelta": "reasoning",
    "item/reasoning/summaryPartAdded": "reasoning",
}


def notice(method: str, p: Record, thread: str, turn: str | None) -> bool:
    if method == "remoteControl/status/changed":
        require(p.get("status") == "disabled", INVALID)
        return True
    if method in ("account/rateLimits/updated", "app/list/updated", "skills/changed"):
        return True
    if method == "thread/started":
        require(
            turn is None and p["thread"]["id"] == thread and p["thread"]["cwd"] == "/work", INVALID
        )
        return True
    if method in NOTICES:
        require(p.get("threadId") == thread and p.get("turnId", turn) == turn, INVALID)
        return True
    return False


def before_turn(peer: Stdio, thread: str):
    """Match one thread/started, which may arrive after the thread/start RPC response."""
    deadline = time.monotonic() + 2
    started = False
    for _ in range(256):
        # A partially read notification must also be checked before starting a turn.
        waiting = not started or bool(peer.frames.buffer)
        remaining = deadline - time.monotonic()
        require(remaining > 0, INVALID)
        frame = peer.event(remaining if waiting else 0)
        if frame is None:
            if not waiting and not peer.frames.buffer:
                return
            continue
        method = frame["method"]
        require(
            "id" not in frame and notice(method, frame.get("params", {}), thread, None),
            INVALID,
        )
        if method == "thread/started":
            require(not started, INVALID)
            started = True
    require(False, INVALID)


def read(
    peer: Stdio,
    ticket: Record,
    summary: Record,
    thread: str,
    turn: str,
    running: Callable[[], bool],
    permit_post: Callable[[], None],
) -> Record:
    opened: dict[str, str] = {}
    seen: set[str] = set()
    started = False
    result = None
    while running():
        frame = peer.event(0 if started else 0.25)
        if frame is None and started:
            # Only an acknowledged, matching turn with a drained notice queue
            # can publish the single outbound request.
            if not peer.frames.buffer:
                permit_post()
            frame = peer.event(0.25)
        if frame is None:
            continue
        method = frame["method"]
        p = frame.get("params", {})
        require(
            "id" not in frame and peer.epoch == ticket["epoch"] and isinstance(p, dict), INVALID
        )
        if notice(method, p, thread, turn):
            continue
        require(p.get("threadId") == thread, INVALID)
        if method in ("turn/started", "turn/completed"):
            current = p["turn"]
            require(current["id"] == turn and not current.get("error"), INVALID)
            if method == "turn/started":
                require(not started and current["status"] == "inProgress", INVALID)
                started = True
                continue
            require(
                started
                and current["status"] == "completed"
                and not opened
                and result
                and running(),
                INVALID,
            )
            assert result
            return result
        require(started and p.get("turnId") == turn, INVALID)
        if method in DELTAS:
            require(opened.get(p["itemId"]) == DELTAS[method], INVALID)
            continue
        require(method in ("item/started", "item/completed"), INVALID)
        item = p["item"]
        key, kind = item["id"], item["type"]
        require(
            kind in ("userMessage", "agentMessage", "reasoning")
            and isinstance(key, str)
            and 0 < len(key) <= 256
            and p.get("itemId", key) == key,
            INVALID,
        )
        if method == "item/started":
            require(key not in seen and len(seen) < 64, INVALID)
            seen.add(key)
            opened[key] = kind
        else:
            require(
                opened.pop(key, None) == kind and item.get("status", "completed") == "completed",
                INVALID,
            )
            if kind == "agentMessage":
                require(result is None and isinstance(item.get("text"), str), INVALID)
                result = metrics.validate(summary, item["text"].encode()) | {
                    "peer_hash": fingerprint([ticket, thread, turn, key])
                }
    raise TimeoutError
