"""Fixture-only stdio process. Transport is TLS over a temporary Unix socket, no IP."""

import http.client
import json
import os
import socket
import ssl
import sys
import time
from pathlib import Path


def contact(
    folder: Path,
    route: str,
    workspace: str,
    body: bytes,
    *,
    expected: int = 200,
    lite: str | None = None,
):
    context = ssl.create_default_context(cafile=str(folder / "relay-ca.pem"))
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(4)
        fd = os.open(folder, os.O_DIRECTORY)
        try:
            client.connect(f"/proc/self/fd/{fd}/model.sock")
        finally:
            os.close(fd)
        with context.wrap_socket(client, server_hostname="127.0.0.1") as secure:
            method = "POST" if body else "GET"
            marker = f"x-openai-internal-codex-responses-lite: {lite}\r\n" if lite else ""
            secure.sendall(
                (
                    f"{method} {route} HTTP/1.1\r\nHost: 127.0.0.1:18453\r\n"
                    "Content-Type: application/json\r\nAuthorization: Bearer fixture-only\r\n"
                    f"{marker}ChatGPT-Account-Id: {workspace}\r\nContent-Length: {len(body)}\r\n\r\n"
                ).encode()
                + body
            )
            reply = http.client.HTTPResponse(secure)
            reply.begin()
            data = reply.read()
            if reply.status != expected:
                raise SystemExit(1)
            return data


def emit(**frame):
    print(json.dumps(frame), flush=True)


def main():
    name, workspace, model, version, case = sys.argv[1:]
    folder = Path(name)
    thread = {
        "id": "test-thread",
        "cwd": "/work",
        "modelProvider": "airm",
        "cliVersion": version,
        "turns": [],
        "status": {"type": "idle"},
    }
    for line in sys.stdin:
        req = json.loads(line)
        method = req["method"]

        rpc_id = req.get("id")

        def answer(*, rpc=rpc_id, **result):
            emit(id=rpc, result=result)

        if method == "initialize":
            answer(platformOs="linux", userAgent="local-protocol-double", codexHome="/state")
        elif method == "initialized":
            continue
        elif method == "account/read":
            assert not req["params"]["refreshToken"]
            if case in ("bootstrap", "unexpected_path"):
                path = "/backend-api/wham/statsig/bootstrap"
                if case == "unexpected_path":
                    path += "?unexpected=1"
                assert contact(folder, path, workspace, b"{}", expected=403) == b""
            route = "/backend-api/wham/accounts/check"
            for _ in range(2):
                assert (
                    json.loads(contact(folder, route, workspace, b""))["accounts"][0]["id"]
                    == workspace
                )
            answer(
                requiresOpenaiAuth=True,
                userId="offline",
                account={
                    "type": "chatgpt",
                    "workspaceName": "simulation",
                    "planType": "plus" if case != "plan" else "free",
                },
            )
        elif method == "configRequirements/read":
            answer(requirements={"allowedLoginMethods": ["chatgpt"], "allowLocal": True})
        elif method == "config/read":
            answer(
                config={
                    "model": model,
                    "model_provider": "airm",
                    "approval_policy": "on-request",
                    "approvals_reviewer": "user",
                    "forced_login_method": "chatgpt",
                    "forced_chatgpt_workspace_id": workspace,
                    "web_search": "disabled",
                }
            )
        elif method == "thread/start":
            if case not in ("delayed_start", "missing_start"):
                reported = thread
                if case == "wrong_thread":
                    reported = thread | {"id": "other"}
                if case == "wrong_folder":
                    reported = thread | {"cwd": "/other"}
                emit(method="thread/started", params={"thread": reported})
            if case == "duplicate_start":
                emit(method="thread/started", params={"thread": thread})
            if case == "early_notice":
                emit(method="account/updated", params={})
            answer(
                thread=thread,
                model=model,
                modelProvider="airm",
                cwd="/work",
                approvalPolicy="on-request",
                approvalsReviewer="user",
                sandbox={"type": "readOnly", "networkAccess": False},
            )
            if case == "delayed_start":
                time.sleep(0.08)
                emit(method="thread/started", params={"thread": thread})
        elif method == "turn/start":
            text = req["params"]["input"][0]["text"]
            turn = {"id": "test-turn", "status": "inProgress"}
            emit(method="turn/started", params={"threadId": thread["id"], "turn": turn})
            if case == "late_notice":
                emit(method="model/rerouted", params={})
            if case not in ("early_notice", "late_notice"):
                answer(turn=turn)
            if case == "loss_before":
                return
            body = json.dumps(
                {
                    "model": model,
                    "stream": True,
                    "store": False,
                    "tool_choice": "auto",
                    "reasoning": {"context": "all_turns", "effort": "low"},
                    "parallel_tool_calls": False,
                    "tools": [{"name": "apply_patch", "type": "function"}],
                    "instructions": "private system text",
                    "prompt_cache_key": "private key",
                    "input": [
                        {
                            "role": "developer",
                            "content": [{"type": "input_text", "text": "private context"}],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "other" if case == "changed" else text,
                                }
                            ],
                        },
                    ],
                }
            ).encode()
            route = "/backend-api/codex/responses"
            lite = {"missing_lite": None, "bad_lite": "false"}.get(case, "true")
            raw = contact(folder, route, workspace, body, lite=lite)
            if case == "loss_after":
                return
            if case == "duplicate":
                contact(folder, route, workspace, body, lite=lite)
            frames = [json.loads(s[5:]) for s in raw.splitlines() if s.startswith(b"data:")]
            if case == "moderation":
                assert len(frames) == 3 and frames[1]["type"] == "response.metadata"
                assert frames[1]["metadata"]["openai_chatgpt_moderation_metadata"] == {
                    "checks": [
                        {
                            "flagged": False,
                            "presentation": {"text": "private-moderation"},
                            "details": [{"type": 1}],
                        }
                    ]
                }
            proposal = frames[-1]["response"]["output"][0]["content"][0]["text"]
            scope = {"threadId": thread["id"], "turnId": turn["id"] if case != "turn" else "other"}
            if case == "request":
                emit(id=22, method="item/fileChange/requestApproval", params=scope)
            item = {"type": "agentMessage", "id": "test-item"}
            emit(method="item/started", params=scope | {"item": item})
            complete = item | {"text": proposal if case != "answer" else "{}"}
            emit(method="item/completed", params=scope | {"item": complete})
            if case == "repeated":
                emit(method="item/completed", params=scope | {"item": complete})
            emit(
                method="turn/completed",
                params={
                    "threadId": thread["id"],
                    "turn": {"id": turn["id"], "status": "completed"},
                },
            )
        else:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
