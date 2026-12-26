"""Verify both the bounded Responses stream and the isolated App Server's final message."""

import time
from collections.abc import Callable

from . import gpu_metrics as metrics
from .common import Record, decode, fingerprint, require
from .protocol import Stdio

INVALID = "gpu_metrics_reply"
EVENTS = {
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


def stream(summary: Record, raw: bytes) -> Record:
    """Accept only a single complete, same-model, tool-free response. Never store the stream."""
    identity = None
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
            and event.get("type") in EVENTS
            and name in (None, event["type"]),
            INVALID,
        )
        name = None
        kind = event["type"]
        if kind in (
            "response.created",
            "response.in_progress",
            "response.completed",
            "response.queued",
        ):
            obj = event.get("response")
            require(
                isinstance(obj, dict)
                and obj.get("model") in (None, summary["model"])
                and isinstance(obj.get("id"), str)
                and obj.get("id")
                # The installed client omits the default request tier. The
                # response can report "auto". Never request it or accept an
                # explicit upgrade, even in an intermediate event.
                and obj.get("service_tier") in (None, "default", "auto")
                and not obj.get("error"),
                INVALID,
            )
            assert isinstance(obj, dict)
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
                result = metrics.validate(summary, message(obj["output"]))
        elif kind.startswith("response.output_item."):
            require(
                isinstance(event.get("item"), dict)
                and event["item"].get("type") in ("reasoning", "message"),
                INVALID,
            )
        require(identity, INVALID)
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
