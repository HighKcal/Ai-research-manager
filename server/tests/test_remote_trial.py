"""A bounded read-only trial cannot turn into a research console even with a PC session."""

import pytest

from airm.common import Problem, now, uid
from airm.files import atomic
from airm.remote.actions import ACTIONS
from airm.remote.config import Config, Trial, configured
from airm.remote.service import Mobile
from tests.remote_support import Phone


def setup(remote: Config, pid: str, **changes):
    start = now()
    trial = Trial(project_id=pid, start=start, until=start + 3600000)
    opts = remote.options.model_copy(update={"trial": trial, **changes})
    atomic(remote.store.root / "secrets" / "remote.json", opts.model_dump_json().encode())
    return configured(remote.store)


def test_trial_respects_one_preselected_project(lab, remote, monkeypatch):
    project, second = lab.project(), lab.project("different")
    cfg = setup(remote, project)
    phone = Phone(lab, cfg, monkeypatch)
    role = phone.status()
    assert role["trial"]["project_id"] == project and not role["send_push"]
    for items in (
        phone.grants(second),
        phone.grants(project, second),
        phone.grants(project, logs=True),
        phone.grants(project, codex=True),
        phone.grants(project, experiments=True),
        phone.grants(project, notes=True),
    ):
        lab.pc.post("/remote/pairs", role["version"], projects=items, code=403)
    phone.connect(monkeypatch, project)
    assert [row["project_id"] for row in phone.call("inbox.read")["projects"]] == [project]
    phone.call("project.snapshot", {"project_id": second}, 404)
    for action in (
        *ACTIONS,
        "push.subscribe",
        "push.unsubscribe",
        "confirm.options",
        "confirm.finish",
        "operation.close",
    ):
        phone.call(action, {}, 403)
    status = phone.status()
    lab.pc.post(
        "/remote/devices/" + phone.device + "/grants",
        status["version"],
        projects=phone.grants(project, notes=True),
        code=403,
    )
    assert all(not x for f, x in phone.status()["grants"][0].items() if f != "project_id")
    # Logout remains a user-controlled local protection.
    me = phone.call("session.me")
    assert (
        phone.call("session.logout", {"op_id": uid(), "version": me["version"]})["state"]
        == "revoked"
    )
    phone.call("session.me", code=401)


def test_trial_expiry_stops_reads_and_subsequent_start(lab, remote, monkeypatch):
    project = lab.project()
    cfg = setup(remote, project)
    phone = Phone(lab, cfg, monkeypatch).connect(monkeypatch, project)
    assert cfg.current() and cfg.options.trial
    end = cfg.options.trial.until
    monkeypatch.setattr("airm.remote.config.now", lambda: end)
    assert not cfg.current()
    phone.call("inbox.read", code=403)
    with pytest.raises(Problem, match="trial_expired"):
        configured(lab.store)
    assert phone.status()["state"] == "blocked"
    with pytest.raises(Problem, match="trial_expired"):
        Mobile(cfg)


def test_trial_cannot_reuse_existing_rights_or_send_push(lab, remote, monkeypatch):
    project = lab.project()
    Phone(lab, remote, monkeypatch).connect(monkeypatch, project, codex=True)
    with pytest.raises(Problem, match="push_disabled"):
        setup(remote, project, allow_apple_push=True)
    cfg = setup(remote, project)
    with pytest.raises(Problem, match="trial_read_only"):
        Mobile(cfg)
    with pytest.raises(Problem, match="push_disabled"):
        Mobile(cfg, True)


@pytest.mark.parametrize("start,end", [(1, 2), (-3600001, 0), (-1, 3600000), (-1, -2)])
def test_trial_window_must_be_open_and_bounded(start, end, monkeypatch):
    clock = now()
    monkeypatch.setattr("airm.remote.config.now", lambda: clock)
    with pytest.raises(Problem, match="trial_expired"):
        Trial(project_id=uid(), start=clock + start, until=clock + end).check()
