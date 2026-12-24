"""Synthetic local selection metadata. No account, client, or outbound requests."""

import base64
import os
import subprocess
import sys

import pytest

from airm import codex_account, codex_isolation, live
from airm.common import PLATFORM, Problem, decode, encode, now
from airm.protocol import VERSION, ProtocolError, Scope, Stdio
from airm.secrets import create_secret

from .test_live import trial


def synthetic(lab, *, plan="pro", user="offline", **changes):
    home = lab.store.root / "secrets/codex-home"
    home.mkdir(mode=0o700)
    data = encode(
        {
            "email": "dummy@example.invalid",
            "https://api.openai.com/auth": {
                "chatgpt_plan_type": plan,
                "chatgpt_user_id": user,
                "chatgpt_account_id": codex_isolation.PROBE_ID,
            },
        }
    ).encode()
    payload = base64.urlsafe_b64encode(data).decode().rstrip("=")
    fake = {
        "auth_mode": "chatgpt",
        "tokens": {
            "access_token": "test-only",
            "id_token": f"fixture.{payload}.not-a-signature",
            "account_id": codex_isolation.PROBE_ID,
        },
    }
    create_secret(home / "auth.json", encode(fake | changes).encode())
    return home / "auth.json"


def cli(lab, *args):
    return subprocess.run(
        [sys.executable, "-BEs", "-m", "airm", *args],
        check=False,
        cwd=PLATFORM / "server",
        env={"AIRM_HOME": str(lab.store.root), "HOME": str(lab.path)},
        text=True,
        capture_output=True,
        timeout=10,
    )


def test_pc_selection_local_only_and_draft_stays_disabled(lab, monkeypatch):
    login = synthetic(lab)
    info = cli(lab, "codex-account")
    assert info.returncode == 0 and not info.stderr
    data = decode(info.stdout)
    assert set(data) == {"account_tag", "workspace_tag", "target", "plan_hint", "verified"}
    assert data["verified"] is False and data["plan_hint"] == "pro"
    assert data == codex_account.inspect(lab.store).public()
    for text in ("test-only", "offline", codex_isolation.PROBE_ID, "@", "id_token"):
        assert text not in info.stdout
    grant = trial(lab)
    path = lab.store.root / "secrets/codex.json"
    path.unlink()
    command = [
        "codex-trial",
        "--target",
        data["target"],
        "--model",
        grant.model,
        "--revision-id",
        grant.revision_id,
        "--project-id",
        grant.project_id,
        "--unnamed-workspace",
        "--expires-at",
        str(now() + 600000),
    ]
    assert cli(lab, *command, "--max-requests", "25").returncode == 2
    assert not path.exists()
    assert cli(lab, *command).returncode == 0
    draft = decode(path.read_bytes())
    assert (
        draft["workspace"] is None
        and draft["user_id"] == "offline"
        and draft["workspace_id"] == codex_isolation.PROBE_ID
    )
    assert draft["enabled"] is draft["transmit"] is False
    assert draft["cli_version"] == VERSION
    assert draft["max_tasks"] == 8 and draft["max_requests"] == 24
    assert not path.stat().st_mode & 0o077
    assert "test-only" not in path.read_text() and "id_token" not in path.read_text()
    with pytest.raises(Problem, match="codex_disabled"):
        live.load_permit(lab.store)
    assert "already_configured" in cli(lab, *command).stderr and decode(path.read_bytes()) == draft
    # Only this isolated fake login and stubbed preflight. Never start the server.
    path.write_text(encode(draft | {"enabled": True, "transmit": True}))
    monkeypatch.setattr(codex_isolation, "check_isolation", lambda *_: None)
    active = codex_isolation.authorize(lab.store)
    assert active.permit.user_id == grant.user_id and active.permit.workspace is None
    assert codex_account.credential(lab.store, active.permit) == login
    for field in ("user_id", "workspace_id"):
        with pytest.raises(Problem, match="account_mismatch"):
            codex_account.credential(lab.store, active.permit.model_copy(update={field: "changed"}))
    with lab.store.tx() as db:
        assert not db.execute("SELECT * FROM conversations").fetchall()
        assert not db.execute("SELECT * FROM model_requests").fetchall()


@pytest.mark.parametrize("changed", [None, "0.179.0-alpha.5.1", "unknown"])
def test_update_never_reissues_a_permit_for_a_different_binary(lab, changed):
    grant = trial(lab)
    path = lab.store.root / "secrets/codex.json"
    data = decode(path.read_bytes())
    if changed is None:
        data.pop("cli_version", None)
    else:
        data["cli_version"] = changed
    path.write_text(encode(data))
    with pytest.raises(Problem, match="codex_binary"):
        live.load_permit(lab.store)
    with lab.store.tx() as db:
        assert live.status(lab.store, db, grant.project_id, False, grant.key) == {
            "reason": "codex_binary"
        }
        assert not db.execute("SELECT * FROM account_checks").fetchall()
        assert not db.execute("SELECT * FROM model_requests").fetchall()
        assert not db.execute("SELECT * FROM conversations").fetchall()


def test_pc_only_switches_bind_the_preview_and_do_not_clear_counters(lab):
    assert decode(cli(lab, "codex-status").stdout) == {"configured": False, "enabled": False}
    assert cli(lab, "codex-disable").returncode == 0
    original = synthetic(lab).read_bytes()
    grant = trial(lab)
    path = lab.store.root / "secrets/codex.json"
    with lab.store.lock("worker"):
        assert cli(lab, "codex-disable").returncode == 0
        saved = decode(path.read_bytes())
        assert saved["enabled"] is saved["transmit"] is False
        state = cli(lab, "codex-status")
        assert state.returncode == 0 and not state.stderr
        for text in ("test-only", "offline", grant.user_id, grant.workspace_id, "@", "id_token"):
            assert text not in state.stdout
        info = decode(state.stdout)
        assert info["cli_version"] == VERSION
        assert info["project_id"] == grant.project_id and info["revision_id"] == grant.revision_id
        assert info["trial"] and not info["trial_verified"] and not info["expired"]
        assert info["target"] == codex_account.inspect(lab.store).tag
        assert info["tasks_left"] == info["requests_left"] == 2
        args = ["codex-enable", "--scope", info["scope"]]
        assert "already_running" in cli(lab, *args).stderr
    path.write_text(encode(saved | {"expires_at": saved["expires_at"] + 1}))
    assert "codex_consent_changed" in cli(lab, *args).stderr
    assert not decode(path.read_bytes())["enabled"]
    path.write_text(encode(saved))
    assert cli(lab, *args).returncode == 0
    assert live.load_permit(lab.store) == grant
    assert "disable_first" in cli(lab, *args).stderr
    assert cli(lab, "codex-disable").returncode == 0
    assert cli(lab, "codex-disable").returncode == 0
    assert cli(lab, *args).returncode == 0
    assert live.load_permit(lab.store).key == grant.key
    assert not path.stat().st_mode & 0o077
    assert (lab.store.root / "secrets/codex-home/auth.json").read_bytes() == original
    with lab.store.tx() as db:
        for name in ("conversations", "account_checks", "model_requests"):
            assert not db.execute("SELECT 1 FROM " + name).fetchone()


def test_trial_replacement_requires_disabled_review_and_same_local_login(lab):
    synthetic(lab)
    grant = trial(lab)
    account = codex_account.inspect(lab.store)
    args = {
        "target": account.tag,
        "model": grant.model,
        "workspace_name": grant.workspace,
        "project_id": grant.project_id,
        "revision_id": grant.revision_id,
        "expires_at": now() + 800000,
    }
    first = codex_account.preview(lab.store)["scope"]
    with pytest.raises(Problem, match="disable_first"):
        codex_account.draft(lab.store, **args, replace_disabled=first)
    codex_account.disable(lab.store)
    with pytest.raises(Problem, match="codex_consent_changed"):
        codex_account.draft(lab.store, **args, replace_disabled=first)
    path = lab.store.root / "secrets/codex.json"
    old = decode(path.read_bytes())
    old.pop("cli_version")
    path.write_text(encode(old))
    review = codex_account.preview(lab.store)
    assert review["reason"] == "codex_binary"
    with pytest.raises(Problem, match="codex_binary"):
        codex_account.enable(lab.store, review["scope"])
    codex_account.draft(lab.store, **args, replace_disabled=review["scope"])
    new = codex_account.preview(lab.store)
    assert new["scope"] != review["scope"] and new["trial"] and not new["enabled"]
    assert new["expires_at"] == args["expires_at"] and new["cli_version"] == VERSION
    path.write_text(encode(decode(path.read_bytes()) | {"user_id": "other"}))
    with pytest.raises(Problem, match="account_mismatch"):
        codex_account.enable(lab.store, codex_account.preview(lab.store)["scope"])
    assert not decode(path.read_bytes())["enabled"]


def test_general_scope_uses_a_sealed_same_principal_trial_and_starts_disabled(lab, monkeypatch):
    from .test_live import exercise_trial

    synthetic(lab)
    grant = trial(lab, limit=5)
    pid = lab.project("new-project")
    rid = lab.pc.revision(pid)
    deadline = now() + 800000
    args = [
        "codex-project",
        "--project-id",
        pid,
        "--revision-id",
        rid,
        "--expires-at",
        str(deadline),
        "--max-tasks",
        "31",
        "--max-requests",
        "80",
        "--scope",
    ]
    codex_account.disable(lab.store)
    scope = codex_account.preview(lab.store)["scope"]
    assert "codex_unverified" in cli(lab, *args, scope).stderr
    codex_account.enable(lab.store, scope)
    for case in ("accept", "decline", "expired", "interrupt", "deliberate"):
        exercise_trial(lab, monkeypatch, case, grant, seal=True)
    codex_account.disable(lab.store)
    before = codex_account.preview(lab.store)
    assert before["trial_verified"] and before["scope"] == scope
    assert before["requests_left"] == before["tasks_left"] == 0
    with pytest.raises(Problem, match="codex_limit"):
        codex_account.enable(lab.store, scope)
    assert cli(lab, *args, scope).returncode == 0
    info = decode(cli(lab, "codex-status").stdout)
    assert info["trial_verified"] and not info["trial"] and not info["enabled"]
    assert info["target"] == before["target"] and info["model"] == before["model"]
    assert info["project_id"] == pid and info["revision_id"] == rid
    assert info["tasks_left"] == 31 and info["requests_left"] == 80
    assert info["expires_at"] == deadline and info["scope"] != scope
    with pytest.raises(Problem, match="codex_disabled"):
        live.load_permit(lab.store)
    codex_account.enable(lab.store, info["scope"])
    active = live.load_permit(lab.store)
    assert active.verified_trial == grant.key and active.principal == grant.principal
    assert active.project_id == pid and not active.trial
    with lab.store.tx() as db:
        assert not db.execute("SELECT 1 FROM conversations WHERE project_id=?", (pid,)).fetchone()
    # A copied reference to a sealed trial does not qualify a different model.
    codex_account.disable(lab.store)
    path = lab.store.root / "secrets/codex.json"
    path.write_text(encode(decode(path.read_bytes()) | {"model": "gpt-different"}))
    changed = codex_account.preview(lab.store)
    assert not changed["trial_verified"]
    with pytest.raises(Problem, match="codex_unverified"):
        codex_account.enable(lab.store, changed["scope"])
    assert not codex_account.preview(lab.store)["enabled"]


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "bad",
        "symlink",
        "link",
        "permissions",
        "key",
        "mismatch",
        "alternate",
        "other_user",
    ],
)
def test_identity_never_uses_ambient_login(lab, case, monkeypatch):
    settings = {}
    if case == "key":
        settings["OPENAI_API_KEY"] = "test-only"
    if case == "alternate":
        settings["auth_mode"] = "apiKey"
    path = synthetic(lab, **settings)
    original = lab.path / "auth.json"
    monkeypatch.setenv("CODEX_HOME", str(lab.path))
    original.write_bytes(path.read_bytes())
    if case == "bad":
        path.write_text('{"tokens":{"id_token":"test-only"}}')
    if case in {"missing", "symlink", "link"}:
        path.unlink()
        if case == "symlink":
            path.symlink_to(original)
        if case == "link":
            os.link(original, path)
    if case == "permissions":
        path.chmod(0o644)
    if case == "mismatch":
        value = decode(path.read_bytes())
        value["tokens"]["account_id"] = "11111111-2222-4333-8444-555555555555"
        path.write_text(encode(value))
    if case == "other_user":
        path.parent.chmod(0o755)
    with pytest.raises(Problem, match="codex_login_required"):
        codex_account.inspect(lab.store)
    if case == "bad":
        result = cli(lab, "codex-account")
        assert result.returncode == 2 and "codex_login_required" in result.stderr
        assert not result.stdout and "test-only" not in result.stderr


def test_untrusted_metadata_cannot_supply_display_or_authorize_a_mismatch(lab, monkeypatch):
    synthetic(lab, plan="secret data\nnot a plan", user="not_the_same")
    grant = trial(lab)
    assert codex_account.inspect(lab.store).public()["plan_hint"] == "unknown"
    monkeypatch.setattr(codex_isolation, "check_isolation", lambda *_: None)
    with pytest.raises(Problem, match="account_mismatch"):
        codex_isolation.authorize(lab.store)
    assert lab.pc.get("/me")["codex_failure"] == "account_mismatch"
    assert lab.phone.get("/me")["codex_failure"] is None
    with pytest.raises(Problem, match="account_mismatch"):
        codex_account.draft(
            lab.store,
            target="something_else",
            model=grant.model,
            workspace_name=None,
            project_id=grant.project_id,
            revision_id=grant.revision_id,
            expires_at=now() + 10000,
        )


def test_null_display_name_is_pinned_not_a_wildcard(monkeypatch):
    response = {
        "requiresOpenaiAuth": True,
        "userId": "test",
        "account": {"type": "chatgpt", "workspaceName": None},
    }

    def rpc(self, method, params, timeout):
        assert timeout >= 15
        assert method == "account/read" and params == {"refreshToken": False}
        return response

    monkeypatch.setattr(Stdio, "call", rpc)
    scope = Scope("test", None, "model", "/work", workspace_id=codex_isolation.PROBE_ID)
    peer = object.__new__(Stdio)
    peer.account(scope)
    for identity in (
        Scope("test", None, "model", "/work"),
        Scope("other", None, "model", "/work", workspace_id=scope.workspace_id),
        Scope("test", "named", "model", "/work", workspace_id=scope.workspace_id),
    ):
        with pytest.raises(ProtocolError, match="account_mismatch"):
            peer.account(identity)
    response["account"] = {"type": "chatgpt", "workspaceName": "other"}
    with pytest.raises(ProtocolError, match="account_mismatch"):
        peer.account(scope)


@pytest.mark.parametrize(
    "case", ["ready", "change", "wrongPlan", "wrongMode", "rpc", "duplicate", "late"]
)
def test_only_initial_routing_ready_is_covered_by_verified_read(monkeypatch, case):
    from collections import deque

    scope = Scope("test", None, "model", "/work", workspace_id=codex_isolation.PROBE_ID)
    peer = object.__new__(Stdio)
    notice = {
        "method": "account/updated",
        "params": {
            "authMode": "apikey" if case == "wrongMode" else "chatgpt",
            "reason": "unknown" if case == "change" else "workspaceRoutingReady",
            "planType": "free" if case == "wrongPlan" else "pro",
        },
    }
    before = {"method": "remoteControl/status/changed", "params": {"status": "disabled"}}
    if case == "rpc":
        notice["id"] = 0
    peer.pending = deque([before, notice] + ([notice] if case == "duplicate" else []))
    monkeypatch.setattr(
        Stdio,
        "call",
        lambda *_, **kw: {
            "requiresOpenaiAuth": True,
            "userId": "test",
            "account": {"type": "chatgpt", "planType": "pro", "workspaceName": None},
        },
    )
    if case == "ready":
        peer.account(scope, initial=True)
        assert list(peer.pending) == [before]
    elif case == "late":
        peer.account(scope)
        assert list(peer.pending) == [before, notice]
    else:
        with pytest.raises(ProtocolError, match="account_changed"):
            peer.account(scope, initial=True)
