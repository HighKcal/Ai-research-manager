"""PC-only hints for the dedicated login. No login, token refresh, server or HTTP.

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
from .files import beneath, read_fd, root_handle
from .live import Permit
from .protocol import VERSION
from .secrets import create_secret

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
):
    """Create a disabled PC draft. Never overwrite or activate an earlier consent."""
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
    data = permit.model_dump() | {"enabled": False, "transmit": False}
    create_secret(store.root / "secrets" / "codex.json", encode(data).encode())
