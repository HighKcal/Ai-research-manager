"""PC-only selection and consent management. No login, token refresh, server or HTTP.

Unverified local metadata is used for selection and early rejection only.
The live worker still checks account/read, effective settings and the routing
header. Neither the credential nor the raw identifiers are printed.
"""

import base64
import hmac
import os
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from .common import Problem, Record, decode, encode, fingerprint, now, require
from .db import Store, private_directory
from .files import atomic, beneath, read_fd, root_handle
from .live import Permit, parse_permit
from .protocol import VERSION
from .secrets import create_secret, local_file

PLANS = {
    "free",
    "go",
    "plus",
    "pro",
    "prolite",
    "team",
    "business",
    "enterprise",
    "edu",
    "education",
    "unknown",
}


@dataclass(frozen=True, repr=False)
class Account:
    user: str
    workspace_id: str
    plan: str

    @property
    def tag(self) -> str:
        return fingerprint(["managed-login", self.user, self.workspace_id])[:16]

    def public(self) -> Record:
        return {
            "account_tag": fingerprint(["user", self.user])[:12],
            "workspace_tag": fingerprint(["workspace", self.workspace_id])[:12],
            "target": self.tag,
            "plan_hint": self.plan,
            "verified": False,
        }


def inspect(store: Store, *, authorization: str | None = None) -> Account:
    """Only explicit ChatGPT file logins in this operator's dedicated home."""
    home = store.root / "secrets" / "codex-home"
    try:
        for path in (store.root, home.parent, home):
            private_directory(path)
        with root_handle(home) as fd, beneath(fd, "auth.json") as f:
            st = os.fstat(f)
            require(st.st_uid == os.getuid() and not st.st_mode & 0o077, "codex_login_required")
            credentials = decode(read_fd(f, 256 * 1024))
        require(
            credentials.get("auth_mode") == "chatgpt"
            and not any(
                credentials.get(k)
                for k in ("OPENAI_API_KEY", "agent_identity", "personal_access_token", "bedrock")
            ),
            "codex_login_required",
        )
        tokens = credentials["tokens"]
        token = tokens["id_token"]
        require(
            isinstance(tokens["access_token"], str)
            and tokens["access_token"]
            and isinstance(token, str),
            "codex_login_required",
        )
        if authorization is not None:
            require(
                hmac.compare_digest("Bearer " + tokens["access_token"], authorization),
                "codex_login_required",
            )
        _, payload, _ = token.split(".")
        claims = decode(
            base64.b64decode(payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True)
        )
        identity = claims["https://api.openai.com/auth"]
        user = identity.get("chatgpt_user_id") or identity["user_id"]
        workspace = UUID(tokens["account_id"])
        require(
            isinstance(user, str)
            and re.fullmatch(r"[A-Za-z0-9_-]{2,128}", user)
            and workspace.int
            and tokens["account_id"] == str(workspace) == identity["chatgpt_account_id"],
            "codex_login_required",
        )
        plan = identity.get("chatgpt_plan_type")
        return Account(user, str(workspace), plan if plan in PLANS else "unknown")
    except OSError, Problem, AttributeError, ValueError, KeyError, TypeError, RecursionError:
        raise Problem(403, "codex_login_required") from None


def credential(store: Store, permit: Permit, *, authorization: str | None = None) -> Path:
    login = inspect(store, authorization=authorization)
    require(
        (login.user, login.workspace_id) == (permit.user_id, permit.workspace_id),
        "account_mismatch",
        403,
    )
    return store.root / "secrets" / "codex-home" / "auth.json"


OFF = {"enabled": False, "transmit": False}
ON = {"enabled": True, "transmit": True}


def saved(store: Store) -> Record | None:
    try:
        data = decode(local_file(store, "codex.json"))
    except FileNotFoundError:
        return None
    except Problem as exc:
        if exc.code == "path_missing":
            return None
        raise
    require(isinstance(data, dict), "codex_config")
    return data


def disabled(store: Store, scope: str) -> Record:
    data = saved(store)
    if data is None:
        raise Problem(403, "codex_disabled")
    require(data.get("enabled") is data.get("transmit") is False, "disable_first", 409)
    require(scope == fingerprint(data), "codex_consent_changed", 409)
    return data


def preview(store: Store) -> Record:
    """Only the local operator sees the draft. Do not print raw login or workspace IDs."""
    data = saved(store)
    if data is None:
        return {"enabled": False, "configured": False}
    result: Record = {
        "configured": True,
        "enabled": data.get("enabled") is True,
        "transmit": data.get("transmit") is True,
        "scope": fingerprint(data),
    }
    try:
        permit = parse_permit(data | ON)
    except Problem as exc:
        return {**result, "reason": exc.code}
    with store.tx() as db:
        state = permit.status(db)
        return {
            **result,
            "cli_version": permit.cli_version,
            "target": Account(permit.user_id, permit.workspace_id, "unknown").tag,
            "trial": permit.trial,
            "project_id": permit.project_id,
            "revision_id": permit.revision_id,
            "model": permit.model,
            "expires_at": permit.expires_at,
            "expired": permit.expires_at <= now(),
            "max_tasks": permit.max_tasks,
            "max_requests": permit.max_requests,
            "tasks_left": state["remaining"],
            "requests_left": state["requests_left"],
            "trial_verified": permit.trial_verified(db),
        }


def disable(store: Store):
    """Emergency stop for new attempts, including while a worker is running."""
    data = saved(store)
    if data is None:
        return
    if data.get("enabled") is not False or data.get("transmit") is not False:
        atomic(store.root / "secrets/codex.json", encode(data | OFF).encode())


def enable(store: Store, scope: str):
    data = disabled(store, scope) | ON
    permit = parse_permit(data)
    credential(store, permit)
    with store.tx() as db:
        permit.check(db)
        state = permit.status(db)
        require(min(state["remaining"], state["requests_left"]) > 0, "codex_limit", 409)
    atomic(store.root / "secrets/codex.json", encode(data).encode())


def draft(
    store: Store,
    *,
    target: str,
    model: str,
    workspace_name: str | None,
    project_id: str,
    revision_id: str,
    expires_at: int,
    max_tasks: int = 8,
    max_requests: int = 24,
    replace_disabled: str | None = None,
):
    """A new trial never replaces an active or unreviewed configuration."""
    login = inspect(store)
    require(target == login.tag, "account_mismatch", 403)
    require(expires_at > now(), "codex_expired", 403)
    permit = Permit(
        enabled=True,
        cli_version=VERSION,
        transmit=True,
        trial=True,
        existing_plan_only=True,
        user_id=login.user,
        workspace_id=login.workspace_id,
        workspace=workspace_name,
        project_id=project_id,
        revision_id=revision_id,
        model=model,
        max_tasks=max_tasks,
        max_requests=max_requests,
        expires_at=expires_at,
    )
    with store.tx() as db:
        permit.check(db)
    data = encode(permit.model_dump() | OFF).encode()
    path = store.root / "secrets/codex.json"
    if replace_disabled is None:
        create_secret(path, data)
    else:
        disabled(store, replace_disabled)
        atomic(path, data)


def project_draft(
    store: Store,
    *,
    scope: str,
    project_id: str,
    revision_id: str,
    expires_at: int,
    max_tasks: int,
    max_requests: int,
):
    """Carry forward proof only. The project, limits and deadline need fresh PC consent."""
    previous = parse_permit(disabled(store, scope) | ON)
    credential(store, previous)
    permit = Permit.model_validate(
        previous.model_dump()
        | {
            "trial": False,
            "verified_trial": previous.key if previous.trial else previous.verified_trial,
            "project_id": project_id,
            "revision_id": revision_id,
            "expires_at": expires_at,
            "max_tasks": max_tasks,
            "max_requests": max_requests,
        }
    )
    with store.tx() as db:
        permit.check(db)
    atomic(store.root / "secrets/codex.json", encode(permit.model_dump() | OFF).encode())
