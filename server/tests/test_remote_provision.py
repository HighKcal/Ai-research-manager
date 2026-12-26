"""A release or registration is never silently replaced on retries or cancellation."""

from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from airm.common import Problem, digest, now
from airm.db import Store
from airm.remote import provision as pc
from airm.remote.bundle import build
from airm.remote.config import Trial, configured
from airm.remote.service import Mobile
from tests.remote_support import Phone


@pytest.fixture(scope="module")
def releases(tmp_path_factory):
    root = tmp_path_factory.mktemp("publish")
    signer = Ed25519PrivateKey.generate()
    result = []
    for seq in ("1", "2", "3"):
        path = root / seq
        bundle = build(
            "https://airm-sample.web.app",
            "wss://room.user-example.workers.dev",
            seq * 32,
            local=False,
        )
        bundle.save(path, signer)
        result.append(pc.Source(path, signer.public_key(), False))
    return result


@pytest.fixture
def prepare(lab, releases, monkeypatch):
    calls = []

    def static(cfg, bundle):
        assert cfg.app == bundle.app and cfg.options.pin
        calls.append("static")
        return 89

    def relay(cfg):
        assert digest(cfg.credential.encode()) == cfg.options.credential_hash
        calls.append("relay")

    monkeypatch.setattr(pc.probe, "static", static)
    monkeypatch.setattr(pc.probe, "relay", relay)
    return lab.store, releases[0], calls


def test_issue_activate_rotate_and_remove(prepare, lab, monkeypatch, releases):
    store, src, calls = prepare
    pid = lab.project()
    folder = store.root / "secrets"
    (folder / "other-service.key").write_bytes(b"unrelated")
    verifier = pc.issue(store, src)
    assert len(verifier) == 64 and pc.issue(store, src) == verifier
    assert not calls
    with pytest.raises(Problem, match="installation_pending"):
        configured(store)
    with pytest.raises(Problem, match="different_release"):
        pc.issue(store, releases[1])
    with pytest.raises(Problem, match="different_release"):
        pc.activate(store, releases[1])
    assert pc.activate(store, src)["verified_bytes"] == 89
    cfg = configured(store)
    assert pc.issue(store, src) == verifier and cfg.options.credential_hash == verifier
    assert pc.activate(store, src)["state"] == "installed" and calls == ["static", "relay"]
    assert not pc.pending(store)
    assert all((p.stat().st_mode & 0o777) == 0o600 for p in folder.glob("remote*"))
    phone = Phone(lab, cfg, monkeypatch).connect(monkeypatch, pid)
    old = folder / cfg.options.keyfile
    assert old.is_file()
    with pytest.raises(Problem, match="rotation_required"):
        pc.issue(store, releases[1])
    renewed = pc.issue(store, releases[1], rotate=True)
    assert verifier != renewed and not cfg.current()
    assert pc.activate(store, releases[1])["state"] == "installed"
    second = configured(store)
    assert second.secret == cfg.secret and second.options.pin == cfg.options.pin
    assert second.options.credential_hash == renewed and second.credential != cfg.credential
    assert not old.exists() and not (folder / pc.PENDING).exists()
    assert calls == ["static", "relay"] * 2
    assert phone.status()["installation"]["device_id"] == phone.device
    phone.call("session.me", code=403)
    with store.tx() as db:
        assert not db.execute("SELECT 1 FROM remote_sessions").fetchone()
    with pytest.raises(Problem, match="block_remote_first"):
        pc.remove(store)
    pc.block(store)
    with pytest.raises(Problem, match="remote_disabled"):
        Mobile(second)
    pc.remove(store)
    pc.remove(store)
    assert not list(folder.glob("remote*"))
    assert (folder / "other-service.key").read_bytes() == b"unrelated"
    assert lab.pc.get("/me")["role"] == "admin"
    with store.tx() as db:
        assert db.execute("SELECT 1 FROM projects WHERE project_id=?", (pid,)).fetchone()
        assert not db.execute("SELECT 1 FROM remote_installations").fetchone()
    with pytest.raises(Problem, match="remote_disabled"):
        pc.issue(store, releases[2])
    assert pc.issue(store, releases[2], reactivate=True) != renewed
    pc.activate(store, releases[2])
    assert configured(store).options.pin != second.options.pin


def test_registrations_and_locks_are_not_portable(prepare, lab, releases, tmp_path):
    store, src, calls = prepare
    with store.lock("private"), pytest.raises(Problem, match="already_running"):
        pc.issue(store, src)
    with store.lock("maintenance"), pytest.raises(Problem, match="already_running"):
        pc.issue(store, src)
    assert not calls
    pc.issue(store, src)
    unaffiliated = pc.Source(src.folder, Ed25519PrivateKey.generate().public_key(), False)
    with pytest.raises(Problem, match="untrusted_release"):
        pc.activate(store, unaffiliated)
    with pytest.raises(Problem, match="remote_mode"):
        pc.issue(store, src, ca="unexpected")
    pc.activate(store, src)
    other = Store(tmp_path / "other")
    other.initialize()
    for path in (store.root / "secrets").glob("remote*"):
        pc.create_secret(other.root / "secrets" / path.name, path.read_bytes())
    with pytest.raises(Problem, match="different_database"):
        Mobile(configured(other))
    with pytest.raises(Problem, match="different_service"):
        pc.issue(other, releases[1], rotate=True)


@pytest.mark.parametrize("failure", ["transfer", "after_config", "after_commit", "interrupted_key"])
def test_only_original_stage_can_resume(prepare, failure, monkeypatch):
    store, src, calls = prepare
    with monkeypatch.context() as patch:
        if failure == "interrupted_key":
            patch.setattr(pc, "create_secret", lambda *_: (_ for _ in ()).throw(OSError()))
            with pytest.raises(OSError):
                pc.issue(store, src)
        else:
            pc.issue(store, src)

            def fault(path: Path, *args):
                if failure == "after_config":
                    atomic(path, *args)
                raise OSError

            atomic = pc.atomic
            patch.setattr(
                pc.probe if failure == "transfer" else pc,
                {"after_commit": "_erase", "after_config": "atomic", "transfer": "static"}[failure],
                fault,
            )
            if failure == "after_config":
                with pytest.raises(Problem, match="storage_error") as error:
                    pc.activate(store, src)
                assert error.value.status == 503 and isinstance(error.value.__cause__, OSError)
                with store.tx() as db:
                    assert not db.execute("SELECT 1 FROM remote_control").fetchone()
            else:
                with pytest.raises(OSError):
                    pc.activate(store, src)
    pending = pc.pending(store)
    assert pending and pending.token not in repr(pending) and pending.private not in repr(pending)
    with pytest.raises(Problem, match="installation_pending"):
        configured(store)
    assert pc.issue(store, src) == pending.options.credential_hash
    assert pc.activate(store, src)["state"] == "installed"
    assert configured(store).options == pending.options and pc.pending(store) is None
    assert calls[-2:] == ["static", "relay"]


def test_emergency_stop_during_network_verification_wins(prepare, lab, monkeypatch):
    store, src, calls = prepare
    pc.issue(store, src)

    def emergency(_cfg):
        version = lab.pc.get("/remote/status")["version"]
        assert lab.pc.post("/remote/disable", version)["state"] == "disabled"

    monkeypatch.setattr(pc.probe, "relay", emergency)
    with pytest.raises(Problem, match="installation_cancelled"):
        pc.activate(store, src)
    assert not pc.active(store)
    with pytest.raises(Problem, match="installation_cancelled"):
        pc.issue(store, src, reactivate=True)
    assert calls == ["static"]
    pc.remove(store)
    assert lab.pc.get("/remote/status")["state"] == "disabled"


def test_trial_can_never_be_promoted_or_auto_renewed(prepare, lab, releases):
    store, src, _ = prepare
    stamp = now()
    trial = Trial(project_id=lab.project(), start=stamp, until=stamp + 300000)
    pc.issue(store, src, trial=trial)
    with pytest.raises(Problem, match="different_release"):
        pc.issue(store, src)
    pc.activate(store, src)
    with pytest.raises(Problem, match="rotation_required"):
        pc.issue(store, releases[1], rotate=True)
    pc.block(store)
    pc.remove(store)


def test_unmanaged_settings_are_preserved(lab, remote, releases):
    with pytest.raises(Problem, match="unmanaged_remote"):
        pc.issue(lab.store, releases[1], rotate=True)
    with pytest.raises(Problem, match="unmanaged_remote"):
        pc.remove(lab.store)
    assert remote.current()


def test_repeat_block_cancels_a_pending_reactivation(prepare, lab, releases):
    store, src, _ = prepare
    pc.issue(store, src)
    pc.block(store)
    pc.remove(store)
    pc.issue(store, releases[1], reactivate=True)
    pc.block(store)
    version = lab.pc.get("/remote/status")["version"]
    pc.block(store)
    assert lab.pc.get("/remote/status")["version"] == version
    with pytest.raises(Problem, match="installation_cancelled"):
        pc.activate(store, releases[1])
    pc.remove(store)


@pytest.mark.parametrize("block", [False, True])
def test_launcher_retry_while_waiting_never_restarts_blocked_or_quota(prepare, monkeypatch, block):
    """Exercise the installed launcher's Retry during the first 120-second backoff."""
    import asyncio

    from airm.common import uid
    from airm.remote import channel, desktop

    store, src, _ = prepare
    pc.issue(store, src)
    pc.activate(store, src)
    record = desktop.Running(pid=1, fd=0, port=8741, instance=uid())
    launcher = desktop.Desktop(store, record, rehearsal=False, browse=False, until=None)
    launcher.announced = True
    elapsed = 0
    probes = []

    def retry():
        desktop.atomic(store.root / "desktop.retry", record.instance.encode())
        assert not asyncio.run(launcher.on_tick(5))

    def wait(part):
        nonlocal elapsed
        elapsed += part
        if elapsed == 63:
            retry()
            retry()
            if block:
                pc.block(store)
        return launcher.cancel.is_set()

    def unavailable(cfg):
        if not probes:
            monkeypatch.setattr(launcher.cancel, "wait", wait)
        probes.append(elapsed)
        if len(probes) == 8:
            raise Problem(429, "remote_quota")
        raise Problem(503, "remote_unavailable")

    monkeypatch.setattr(channel.secrets, "randbelow", lambda n: 0)
    monkeypatch.setattr(channel.Config, "check_release", unavailable)
    monkeypatch.setattr(
        channel.socket, "create_connection", lambda *_a, **_k: pytest.fail("no WSS")
    )
    launcher.connect(False)
    assert launcher.link
    launcher.link.join(timeout=10)
    assert not launcher.link.is_alive() and not launcher.retry
    assert probes == [0, 1, 3, 7, 15, 31, 61] + ([] if block else [63])
    assert desktop.status(store)["relay"] == ("disabled" if block else "quota")
    with store.tx() as db:
        assert not db.execute("SELECT 1 FROM remote_receipts").fetchone()
