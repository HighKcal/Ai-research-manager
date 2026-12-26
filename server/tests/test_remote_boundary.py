"""The transport never widens the HTTP credential or admin boundary."""

from dataclasses import replace

import pytest

from airm.access import Boundary, Service, Withdrawal, Write, check_session, login
from airm.api import build
from airm.common import Problem, Record, fingerprint, require, uid
from airm.db import one


def test_disjoint_boundaries(lab):
    pc = lab.app.state.boundary
    vpn = Boundary(lab.store, "https://vpn.invalid", True)
    relay = Boundary(lab.store, "https://airm-demo.web.app", mode="relay")
    assert pc.mode == "loopback" and not pc.private and not pc.mobile
    assert vpn.mode == "vpn" and vpn.mobile and vpn.private and vpn.cookie == "__Host-airm"
    assert relay.mobile and not relay.private and relay.mode == "relay"
    for call in (
        lambda: build(relay),
        lambda: relay.cookie,
        lambda: login(relay, lab.mobile_secret, ""),
    ):
        with pytest.raises(Problem, match="http_only"):
            call()
    with pytest.raises(Problem, match="remote_origin"):
        replace(relay, origin=vpn.origin)
    with pytest.raises(Problem, match="loopback_required"):
        replace(pc, origin=relay.origin)
    with pytest.raises(Problem, match="invalid_mode"):
        Boundary(lab.store, relay.origin, True, mode="relay")


class Probe(Service[Record]):
    def __init__(self, lab):
        super().__init__(Boundary(lab.store, "https://airm-demo.web.app", mode="relay"))
        self.session = lab.phone.auth["session_id"]
        self.stages = []
        self.fail = ""

    @property
    def standalone(self):
        return True

    def auth(self, db, admin=False):
        require(not admin, "admin_only", 403)
        self.stages.append("auth")
        return check_session(db, self.session, by_id=True)

    def signature(self, body):
        return fingerprint(["test", body.model_dump(exclude={"op_id"})])

    def authorize_new(self, db, actor, body, committing):
        self.stages.append("commit" if committing else "plan")
        require(not committing or self.fail != "commit", "expired", 410)

    def recorded(self, db, actor, body, result):
        assert one(db, "SELECT op_id FROM operations WHERE op_id=?", body.op_id)
        self.stages.append("receipt")
        require(self.fail != "receipt", "channel_closed", 401)

    def output(self, db, result, status):
        return result


def test_preparation_rechecks_and_receipt_atomicity(lab):
    service = Probe(lab)
    body = Write(op_id=uid(), version=1)
    with lab.store.tx() as db:
        before = one(db, "SELECT queue_version FROM control")["queue_version"]

    def commit(db, actor):
        service.stages.append("effect")
        db.execute("UPDATE control SET queue_version=queue_version+1")
        return {"state": "ok"}

    def prepare(db, actor):
        return lambda: service.stages.append("outside")

    for phase, code in (("commit", "expired"), ("receipt", "channel_closed")):
        service.fail = phase
        with pytest.raises(Problem, match=code):
            service.write(body, commit, prepare=prepare)
        with lab.store.tx() as db:
            assert not db.execute(
                "SELECT 1 FROM operations WHERE op_id=?", (body.op_id,)
            ).fetchone()
            assert one(db, "SELECT queue_version FROM control")["queue_version"] == before
    service.fail = ""
    service.stages.clear()
    assert service.write(body, commit, prepare=prepare)["operation"] == "recorded"
    assert service.stages == ["auth", "plan", "outside", "auth", "commit", "effect", "receipt"]
    service.stages.clear()
    assert service.write(body, commit, prepare=prepare)["operation"] == "recorded"
    assert service.stages == ["auth"]
    with pytest.raises(Problem, match="admin_only"):
        service.write(Withdrawal(op_id=uid(), version=1, registration_version=1), commit)
    with lab.store.tx() as db:
        assert one(db, "SELECT queue_version FROM control")["queue_version"] == before + 1
