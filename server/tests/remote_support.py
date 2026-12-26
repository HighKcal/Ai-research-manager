"""Test-only isolated registry with real JWS. Browser tests exercise WebAuthn end to end."""

import secrets

from cryptography.hazmat.primitives.asymmetric import ec
from jwt import api_jws
from jwt.algorithms import ECAlgorithm

from airm.common import decode, uid
from airm.remote import proofs
from airm.remote.channel import Peer
from airm.remote.config import Config
from airm.remote.service import Mobile


def signing_key():
    return ec.generate_private_key(ec.SECP256R1())


def prove(key, hello):
    return api_jws.encode(hello["challenge"].encode(), key, "ES256", headers={"typ": None})


def claim(key, hello):
    return {"key": decode(ECAlgorithm.to_jwk(key.public_key())), "proof": prove(key, hello)}


class Phone:
    def __init__(self, lab, remote, monkeypatch, *, send_push=False):
        self.lab = lab
        self.store = lab.store
        self.key = signing_key()
        self.app = Mobile(remote, send_push)
        self.app.status("online")
        self.device = ""
        self.path = ""
        self.version = 0
        self.peer = Peer("")
        monkeypatch.setattr(Config, "check_release", lambda *_: None)

    def status(self):
        return self.lab.pc.get("/remote/status")

    def grants(self, *projects, **flags):
        with self.store.tx() as db:
            return [
                {
                    "project_id": p,
                    "version": db.execute(
                        "SELECT version FROM projects WHERE project_id=?", (p,)
                    ).fetchone()["version"],
                    **flags,
                }
                for p in projects
            ]

    def invite(self, *projects, **flags):
        receipt = self.lab.pc.post(
            "/remote/pairs",
            self.status()["version"],
            projects=self.grants(*projects, **flags),
            code=201,
        )
        self.path = "/remote/pairs/" + receipt["pair_id"]
        self.version = receipt["version"]
        self.alias = self.app.route()[0]
        self.app.status("online")
        return receipt

    def call(self, action, values=None, code=200, *, confirmation=None, peer=None):
        ref = uid()
        packet = {
            "protocol_version": 2,
            "request_ref": ref,
            "action": action,
            "input": values or {},
        }
        if confirmation is not None:
            packet["confirmation"] = confirmation
        response = self.app.handle(peer or self.peer, packet)
        assert response["request_ref"] == ref
        assert response.get("error", {}).get("status", 200) == code, (action, response.get("error"))
        return response["result"] if code < 400 else response["error"]

    def begin(self):
        self.peer = Peer(self.alias)
        hello = self.app.hello(self.peer)
        assert hello["kind"] == "pair"
        result = self.call("pair.begin", claim(self.key, hello))
        self.device = result["candidate"]
        return result

    def mock_registration(self, monkeypatch):
        monkeypatch.setattr(
            proofs,
            "verify_registration",
            lambda *_: {
                "id": secrets.token_urlsafe(32),
                "key": secrets.token_hex(32),
                "counter": 0,
            },
        )
        answer = self.call("pair.register", {"candidate": self.device, "credential": {}})
        self.next_alias = answer["next_alias"]

    def ready(self):
        self.call("pair.ready", {"candidate": self.device, "alias": self.next_alias})

    def confirm(self):
        self.lab.pc.post(self.path + "/confirm", self.version, candidate=self.device)
        assert self.app.route()[0] == self.next_alias != self.alias
        self.app.status("online")

    def reconnect(self):
        self.peer = Peer(self.next_alias)
        hello = self.app.hello(self.peer)
        assert hello["kind"] == "installation"
        proof = {"candidate": self.device, "proof": prove(self.key, hello)}
        assert self.call("install.prove", proof)["state"] == "active"
        return proof

    def mock_login(self, monkeypatch):
        monkeypatch.setattr(
            proofs, "verify_login", lambda _app, _challenge, row, _cred: row["sign_count"] + 1
        )
        options = self.call("login.options")["options"]
        assert options["userVerification"] == "required"
        self.call("login.finish", {"credential": {}})

    def ticket(self, action, values):
        request = {"action": action, "input": values}
        challenge = self.call("confirm.options", request)
        assert challenge["options"]["userVerification"] == "required"
        assert challenge["preview"]["action"] == action
        answer = self.call("confirm.finish", {**request, "credential": {}})
        assert answer["expires_at"] == challenge["expires_at"]
        return answer["confirmation"]

    def submit(self, action, values, **kwargs):
        return self.call(action, values, confirmation=self.ticket(action, values), **kwargs)

    def connect(self, monkeypatch, *projects, **flags):
        self.invite(*projects, **flags)
        self.begin()
        self.mock_registration(monkeypatch)
        self.ready()
        self.confirm()
        self.reconnect()
        self.mock_login(monkeypatch)
        return self


def experiment(lab, name="Conditions"):
    import shutil

    from airm.catalog import Specification, register_root
    from airm.common import PLATFORM

    root = lab.path / name
    root.mkdir()
    (root / "line.txt").write_text("first\n")
    shutil.copy(PLATFORM / "configs/cpu_example.py", root)
    spec = decode((PLATFORM / "configs/project.example.json").read_text())
    spec.update(name=name, root=str(root))
    key = lab.pc.register(register_root(lab.store, Specification.model_validate(spec)))
    return key, lab.pc.revision(key)


def batch(lab, project, revision, *conditions):
    p = lab.pc.view(project)["project"]
    return {
        "op_id": uid(),
        "title": "Two conditions",
        "version": p["version"],
        "scope_hash": p["scope_hash"],
        "conditions": [
            {
                "name": str(n),
                "seed": 17,
                "parameters": {"case": n},
                "device": "cpu",
                "revision_id": revision,
                "baseline": 1,
                "form_version": 1,
            }
            for n in conditions
        ],
    }
