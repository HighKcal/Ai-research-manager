"""Build approval targets only from stable, fully reconstructible data."""

import re
from pathlib import Path, PurePosixPath

from .common import Problem, Record, digest, require
from .files import optional, relative, root_handle
from .protocol import check

FILE = "item/fileChange/requestApproval"
COMMAND = "item/commandExecution/requestApproval"
QUESTION = "item/tool/requestUserInput"
PERMISSIONS = "item/permissions/requestApproval"
ALLOWED = {"threadId", "turnId", "itemId", "reason", "startedAtMs", "grantRoot"}


def patched(before: str, diff: str, name: str) -> str:
    """Strict unified hunks, exact context and coordinates, no fuzz or substring matching."""
    old = before.splitlines(keepends=True)
    lines = diff.splitlines(keepends=True)
    output = []
    previous = 0
    i = 2 if len(lines) >= 2 and lines[0].startswith("--- ") and lines[1].startswith("+++ ") else 0
    if i:
        require(lines[:2] == ["--- a/" + name + "\n", "+++ b/" + name + "\n"], "conflicting_paths")
    require(i < len(lines), "empty_diff")
    while i < len(lines):
        match = re.fullmatch(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?\n", lines[i])
        if not match:
            raise Problem(409, "incomplete_diff")
        start, removed, new, added = [int(v or 1) for v in match.groups()]
        position = start - int(removed > 0)
        require(previous <= position <= len(old), "bad_hunk")
        output.extend(old[previous:position])
        require(len(output) == new - int(added > 0), "bad_offset")
        previous = position
        i += 1
        begin = len(output)
        while i < len(lines) and not lines[i].startswith("@@ "):
            change = lines[i][0]
            require(change in "+- " and lines[i].endswith("\n"), "invalid_line")
            value = lines[i][1:]
            if change in "- ":
                require(previous < len(old) and old[previous] == value, "stale_line")
                previous += 1
            if change in "+ ":
                output.append(value)
            i += 1
        require(previous - position == removed and len(output) - begin == added, "truncated")
    return "".join(output + old[previous:])


def file_target(work: Path, cwd: str, changes: list[Record]) -> list[Record]:
    require(0 < len(changes) <= 32, "incomplete_diff")
    seen = set()
    files = []
    with root_handle(work) as folder:
        for entry in changes:
            require(
                set(entry) == {"path", "kind", "diff"} and isinstance(entry["diff"], str),
                "file_contract",
            )
            kind = entry["kind"]
            require(
                kind
                in ({"type": "add"}, {"type": "update"}, {"type": "update", "move_path": None}),
                "unsupported_change",
            )
            path = PurePosixPath(entry["path"])
            if not path.is_absolute():
                path = PurePosixPath(cwd) / relative(entry["path"])
            name = relative(str(path.relative_to("/work")))
            require(
                name not in seen
                and not any(s.startswith(".") or s == "AGENTS.md" for s in path.parts),
                "protected_target",
            )
            seen.add(name)
            original = optional(folder, name)
            require((original is None) == (kind["type"] == "add"), "file_state")
            before = (original or b"").decode()
            require(not before or before.endswith("\n"), "unterminated_text")
            after = (
                entry["diff"]
                if original is None
                else patched(before, entry["diff"], str(path.relative_to(cwd)))
            )
            require(
                before != after and not any(c in before + after for c in ("\0", "\r", "\u202e")),
                "binary_or_empty",
            )
            files.append(
                {
                    "path": str(path),
                    "name": name,
                    "before": before,
                    "after": after,
                    "before_hash": digest(original) if original is not None else None,
                    "after_hash": digest(after.encode()),
                }
            )
    return files


def pure_questions(params: Record) -> list[Record]:
    check(
        params.get("isBlocking") is True
        and set(params)
        <= {"threadId", "turnId", "itemId", "questions", "isBlocking", "autoResolutionMs"}
        and params.get("autoResolutionMs") is None,
        "not_blocking",
    )
    questions = params["questions"]
    check(isinstance(questions, list) and 0 < len(questions) <= 8, "invalid_questions")
    seen = set()
    for q in questions:
        check(
            set(q) <= {"id", "header", "question", "options", "isSecret", "isOther"}
            and not q.get("isSecret")
            and not q.get("isOther")
            and q["id"] not in seen
            and q["id"]
            and q["header"]
            and q["question"]
            and q["options"],
            "unsupported_question",
        )
        seen.add(q["id"])
        labels = [o["label"] for o in q["options"]]
        check(
            len(set(labels)) == len(labels)
            and all(labels)
            and all(set(o) == {"label", "description"} for o in q["options"]),
            "ambiguous_options",
        )
        # AIRM only supports the simulator's audited read-only preference. The text of a
        # question is never sufficient proof that a real tool is harmless.
        check(
            q["id"] == "format"
            and q["header"] == "보고 형식"
            and q["question"] == "어떤 형식으로 볼까요?"
            and labels == ["요약", "표"]
            and [o["description"] for o in q["options"]] == ["핵심만 표시", "항목별 비교"],
            "unverified_question",
        )
    return questions


def approval(
    work: Path, conversation: Record, task: Record, item: Record, method: str, params: Record
) -> tuple[str, bool, Record]:
    check(method in (FILE, COMMAND, QUESTION, PERMISSIONS), "unsupported_callback")
    check(
        params["threadId"] == conversation["thread_id"]
        and params["turnId"] == task["turn_id"]
        and params["itemId"] == item["remote_id"]
        and item["task_id"] == task["task_id"],
        "wrong_callback",
    )
    target = {
        k: conversation[k]
        for k in (
            "project_id",
            "conversation_id",
            "epoch",
            "thread_id",
            "cwd",
            "account",
            "scope_hash",
        )
    }
    target.update(
        task_id=task["task_id"],
        turn_id=task["turn_id"],
        item_id=item["item_id"],
        method=method,
        params=params,
        policy="simulation-read-only-v1"
        if conversation["account"] == "simulation"
        else "codex-isolated-v1",
        scope="once",
    )
    if method == QUESTION:
        target["questions"] = pure_questions(params)
        return "question", False, target
    if method == COMMAND:
        target["blocked"] = "command_scope_unverified"
        target["command"] = params.get("command")
        if params.get("networkApprovalContext"):
            target["network"] = params["networkApprovalContext"]
            return "network", False, target
        return "command", False, target
    if method == PERMISSIONS:
        target["blocked"] = "permissions_not_supported"
        return "permissions", False, target
    target["changes"] = item["body"].get("changes", [])
    try:
        require(
            set(params) <= ALLOWED
            and type(params.get("startedAtMs")) is int
            and params.get("grantRoot") is None
            and item["item_type"] == "fileChange"
            and item["state"] == "inProgress",
            "unsafe_scope",
        )
        files = file_target(work, conversation["cwd"], target["changes"])
        if conversation["account"].startswith("trial-"):
            require(
                len(files) == 1
                and files[0]["name"] == "line.txt"
                and files[0]["before"] == "first\n"
                and files[0]["after"] == "first\nAIRM checked\n",
                "outside_trial",
            )
        elif conversation["account"] != "simulation":
            require(
                all(f["before_hash"] and f["name"] in task["before"] for f in files),
                "outside_revision",
            )
        target["files"] = files
    except Problem, KeyError, TypeError, ValueError, OSError:
        target["blocked"] = "incomplete_or_unsafe_diff"
        return "file", False, target
    return "file", True, target


def response(request: Record, choice: str, answers: dict[str, str] | None = None) -> Record:
    if request["kind"] == "question":
        require(choice == "answer" and answers is not None, "answer_required")
        assert answers is not None
        questions = request["target"]["questions"]
        require(set(answers) == {q["id"] for q in questions}, "answer_ids")
        for question in questions:
            require(
                answers[question["id"]] in [o["label"] for o in question["options"]],
                "answer_option",
            )
        return {"answers": {key: {"answers": [answer]} for key, answer in answers.items()}}
    require(choice in ("accept", "decline") and answers is None, "decision_required")
    require(choice == "decline" or request["can_accept"] == 1, "unsafe_approval", 403)
    if request["kind"] == "permissions":
        return {"permissions": {}}
    return {"decision": choice}
