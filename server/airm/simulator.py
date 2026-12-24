"""Deterministic offline stdio peer. Only modifies a fixed one-line marker inside /work.

Test directives at the start of a message are fixtures, never shell commands or decisions.
Runs with the Ubuntu standard library in its own PID/mount/network namespace.
"""

import difflib
import json
import os
import select
import sys
import time
import uuid
from pathlib import Path
from typing import Any

type Message = dict[str, Any]

# Contract tests exercise the opt-in branch without a login, relay or a real server.
PROFILE = sys.argv[1:] in (["--profile-fixture"], ["--profile-fixture", "--drop"])
PROVIDER = "airm" if PROFILE else "openai"
MODEL = "gpt-isolation-probe" if PROFILE else "simulation"


def emit(**data: Any):
    print(json.dumps(data, separators=(",", ":")), flush=True)


def stamp() -> int:
    return time.time_ns() // 1_000_000


def new_id() -> str:
    return str(uuid.uuid7())


def thread_info() -> Message:
    return {
        "id": thread_id,
        "sessionId": thread_id,
        "projectId": None,
        "cliVersion": "0.179.0-alpha.5.1",
        "cwd": os.getcwd(),
        "preview": "",
        "source": "appServer",
        "status": {"type": "idle"},
        "ephemeral": True,
        "modelProvider": PROVIDER,
        "createdAt": started,
        "updatedAt": started,
        "turns": [],
    }


def turn(status: str = "inProgress") -> Message:
    return {"id": turn_id, "items": [], "status": status}


def notify(method: str, **data: Any):
    emit(method=method, params=dict(threadId=thread_id, turnId=turn_id, **data))


def item_event(complete: bool, item: Message) -> None:
    if complete:
        notify("item/completed", item=item, completedAtMs=stamp())
    else:
        notify("item/started", item=item, startedAtMs=stamp())


def finish(status: str):
    global due, callback
    due = callback = None
    completed = turn(status)
    history.append(completed)
    emit(method="turn/completed", params={"threadId": thread_id, "turn": completed})


def request() -> None:
    global callback, due, item, after, sequence
    due = None
    callback = sequence
    sequence += 1
    item_id = new_id()
    params: Message = {"threadId": thread_id, "turnId": turn_id, "itemId": item_id}
    if mode == "/question":
        emit(
            id=callback,
            method="item/tool/requestUserInput",
            params=dict(
                **params,
                isBlocking=True,
                questions=[
                    {
                        "id": "format",
                        "header": "보고 형식",
                        "question": "어떤 형식으로 볼까요?",
                        "options": [
                            {"label": "요약", "description": "핵심만 표시"},
                            {"label": "표", "description": "항목별 비교"},
                        ],
                    }
                ],
            ),
        )
        return
    if mode in ("/command", "/network", "/permissions"):
        command = (
            "cat "
            + ("same-prefix/" * 12)
            + "first-end.txt "
            + ("same-prefix/" * 12)
            + "second-end.txt"
        )
        if mode != "/command":
            command = "fixture request https://example.invalid/"
        item = {
            "id": item_id,
            "type": "commandExecution",
            "command": command,
            "cwd": os.getcwd(),
            "commandActions": [],
            "status": "inProgress",
        }
        item_event(False, item)
        if mode == "/permissions":
            emit(
                id=callback,
                method="item/permissions/requestApproval",
                params=dict(
                    **params,
                    cwd=os.getcwd(),
                    startedAtMs=stamp(),
                    reason="모의 추가 권한 요청 · 빈 권한만 응답",
                    permissions={"network": {"enabled": True}},
                ),
            )
            return
        if mode == "/network":
            params["networkApprovalContext"] = {"host": "example.invalid", "protocol": "https"}
        emit(
            id=callback,
            method="item/commandExecution/requestApproval",
            params=dict(
                **params,
                reason="긴 명령 표시 검사 · 실행 불가"
                if mode == "/command"
                else "모의 네트워크 요청 · 연결 불가",
                startedAtMs=stamp(),
                command=command,
                commandActions=[],
                cwd=os.getcwd(),
                kind="command",
            ),
        )
        return
    before = marker.read_text() if marker.exists() else ""
    after = before + ("" if not before or before.endswith("\n") else "\n") + "AIRM checked\n"
    addition = not marker.exists()
    patch = "".join(
        difflib.unified_diff(
            before.splitlines(True), after.splitlines(True), "a/line.txt", "b/line.txt"
        )
    )
    changes = [
        {
            "path": str(marker),
            "kind": {"type": "add" if addition else "update"},
            "diff": after if addition else patch,
        }
    ]
    item = {"id": item_id, "type": "fileChange", "changes": changes, "status": "inProgress"}
    item_event(False, item)
    notify("item/fileChange/patchUpdated", itemId=item_id, changes=changes)
    notify("turn/diff/updated", diff=patch)
    emit(
        id=callback,
        method="item/fileChange/requestApproval",
        params=dict(**params, startedAtMs=stamp(), reason="모의 작업 사본에 검증 문구 한 줄 추가"),
    )


def handle(message: Message) -> None:
    global due, mode, turn_id, callback, item
    method = message.get("method")
    params = message.get("params") or {}
    if method == "initialized":
        return
    key = message["id"]

    def respond(**data: Any):
        emit(id=key, result=data)

    if method == "initialize":
        respond(
            codexHome="/state" if PROFILE else "/tmp",
            platformOs="linux",
            platformFamily="unix",
            userAgent="airm-simulator",
        )
    elif method == "account/read":
        respond(
            requiresOpenaiAuth=True,
            userId="offline",
            account={
                "type": "chatgpt",
                "workspaceName": "simulation",
                "planType": "free",
                "email": None,
            },
        )
    elif method == "configRequirements/read":
        if PROFILE:
            respond(
                supportsIndependentSpeedModes=True,
                requirements={
                    "allowedLoginMethods": ["chatgpt"],
                    "allowLocal": True,
                    "network": None,
                },
            )
        else:
            respond(requirements=None)
    elif method == "config/read" and PROFILE:
        respond(
            config={
                "model": MODEL,
                "model_provider": PROVIDER,
                "approval_policy": "on-request",
                "approvals_reviewer": "user",
                "forced_login_method": "chatgpt",
                "forced_chatgpt_workspace_id": "00000000-0000-4000-8000-000000000000",
                "web_search": "disabled",
            },
            origins={},
        )
    elif method == "thread/start":
        if PROFILE:
            emit(method="thread/started", params={"thread": thread_info()})
        respond(
            thread=thread_info(),
            model=MODEL,
            modelProvider=PROVIDER,
            cwd=os.getcwd(),
            approvalPolicy="on-request",
            approvalsReviewer="user",
            instructionSources=[
                str(p)
                for p in sorted(Path("/work").rglob("AGENTS.md"))
                if Path.cwd().is_relative_to(p.parent)
            ],
            sandbox={"type": "readOnly", "networkAccess": False},
        )
    elif method == "thread/read":
        respond(thread=thread_info())
    elif method == "thread/turns/list":
        respond(data=history)
    elif method == "thread/items/list":
        respond(data=[])
    elif method == "turn/start":
        mode = params["input"][0]["text"].strip().split(" ")[0]
        if PROFILE:
            mode = "/disconnect" if "--drop" in sys.argv else "/wait"
        turn_id = new_id()
        item = {}
        # Exercise the case where notifications beat the RPC response.
        emit(method="turn/started", params={"threadId": thread_id, "turn": turn()})
        respond(turn=turn())
        agent = {"type": "agentMessage", "id": new_id(), "text": ""}
        item_event(False, agent)
        notify("item/agentMessage/delta", itemId=agent["id"], delta="작업 사본 확인 중")
        item_event(True, {**agent, "text": "작업 사본을 확인했습니다. 모의 검토를 준비합니다."})
        due = time.monotonic() + (8 if mode == "/wait" else 0.25)
    elif method == "turn/steer" and params["expectedTurnId"] == turn_id:
        respond(turnId=turn_id)
        due = time.monotonic() + 0.1
    elif method == "turn/interrupt" and params["turnId"] == turn_id:
        respond()
        if mode == "/no-final-item" and callback is not None:
            cancelled = callback
            finish("interrupted")
            emit(
                method="serverRequest/resolved",
                params={"threadId": thread_id, "requestId": cancelled},
            )
            return
        if callback is not None:
            emit(
                method="serverRequest/resolved",
                params={"threadId": thread_id, "requestId": callback},
            )
        if item:
            item_event(True, {**item, "status": "declined"})
        finish("interrupted")
    elif not method and callback is not None and key == callback:
        if mode == "/disconnect":
            sys.exit(0)
        emit(method="serverRequest/resolved", params={"threadId": thread_id, "requestId": callback})
        callback = None
        if mode == "/resolved":
            sys.exit(0)
        if mode == "/question":
            mode = ""
            due = time.monotonic() + 0.15
            return
        if mode == "/permissions" and message["result"] != {"permissions": {}}:
            sys.exit(1)
        accepted = item["type"] == "fileChange" and message["result"]["decision"] == "accept"
        if accepted:
            marker.write_text(after)
        item_event(True, {**item, "status": "completed" if accepted else "declined"})
        finish("completed")
    else:
        emit(id=key, error={"code": -32601, "message": "unsupported"})


if __name__ == "__main__":
    thread_id, turn_id, started = new_id(), "", int(time.time())
    history: list[Message] = []
    marker = Path.cwd() / "line.txt"
    sequence = 0
    due: float | None = None
    callback: int | None = None
    mode, after = "", ""
    item: Message = {}
    while True:
        if due is not None:
            seconds = max(0, due - time.monotonic())
            if not select.select([sys.stdin], [], [], seconds)[0]:
                request()
                continue
        line = sys.stdin.readline()
        if not line:
            break
        handle(json.loads(line))
