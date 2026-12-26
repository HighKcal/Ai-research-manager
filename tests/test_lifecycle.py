"""Real loopback HTTP, CLI, separate worker and copies. The stdio peer is offline."""

import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier, Event

import httpx
from conftest import SERVER, Services

from airm.common import decode, encode, uid
from tests.support import API
from tests.test_conversations import scope


@contextmanager
def connect(origin, secret):
    with httpx.Client(base_url=origin + API, headers={"origin": origin}, trust_env=False) as client:
        login = client.post("/sessions", json={"secret": secret})
        assert login.status_code == 201
        client.headers["x-csrf-token"] = login.json()["csrf"]
        yield client


def write(client, url, version=1, **fields):
    result = client.post(url, json={"op_id": uid(), "version": version, **fields})
    assert result.is_success, (result.status_code, result.json()["code"])
    return result.json()


def read(client, url):
    response = client.get(url)
    assert response.status_code == 200
    return response.json()


def until(client, url, ready):
    end = time.monotonic() + 10
    while True:
        result = read(client, url)
        if ready(result):
            return result
        assert time.monotonic() < end, (url, result.get("state"), result.get("reason"))
        time.sleep(0.055)


def decide_together(pc, phone, url, item, first=None):
    gate = Barrier(2)
    committed = Event()

    def submit(choice):
        client = pc if choice == "accept" else phone
        data = encode({**scope(item), "decision": choice, "op_id": uid()}).encode()

        def body():
            # Both clients are already sending the same request version. Release
            # both last bytes together, or explicitly test one late completion.
            yield data[:-1]
            gate.wait(timeout=5)
            if first and choice != first:
                assert committed.wait(5)
            yield data[-1:]

        result = client.post(
            url + "/decisions",
            content=body(),
            headers={"Content-Type": "application/json", "Content-Length": str(len(data))},
        )
        if choice == first:
            assert result.status_code == 200
            committed.set()
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, ("accept", "decline")))
    return results


def test_late_ctrl_c_after_worker_shutdown(lab, services, monkeypatch):
    from airm.worker import worker_status

    # uv can forward the terminal's SIGINT after Python resets callable signal
    # handlers. Deliver that second signal during teardown without a timing race.
    program = """
import os, signal
from airm.__main__ import main

class ForwardedInterrupt:
    def __del__(self, kill=os.kill, pid=os.getpid(), sig=signal.SIGINT, write=os.write):
        kill(pid, sig)
        write(1, b'forwarded')

main()
at_shutdown = ForwardedInterrupt()
"""

    def spawn(*argv):
        return subprocess.Popen(
            [sys.executable, "-c", program, *argv],
            cwd=SERVER,
            env=services.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    monkeypatch.setattr(services, "spawn", spawn)
    proc = services.start("worker")
    proc.send_signal(signal.SIGINT)
    stdout, stderr = proc.communicate(timeout=10)
    assert worker_status(lab.store) == ("stopped", None)
    assert proc.returncode == 0
    assert (stdout, stderr) == (b"forwarded", b"")


def test_cli_restart_and_opposite_replies(tmp_path):
    root = tmp_path / "data"
    services = Services(root)

    def cli(*args):
        exit = subprocess.run(
            [sys.executable, "-m", "airm", *args],
            cwd=SERVER,
            env=services.env,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return exit.stdout.split()[-1]

    pc_key = cli("init")
    phone_key = cli("device", "mobile fixture")
    project = tmp_path / "example"
    project.mkdir()
    (project / "line.txt").write_text("demo\n")
    spec = tmp_path / "test.json"
    spec.write_text(
        encode({"root": str(project), "files": ["line.txt"], "name": "P", "simulation": True})
    )
    candidate = cli("allow", spec)
    services.start("api")
    try:
        services.start("worker")
        with connect(services.origin, pc_key) as pc, connect(services.origin, phone_key) as phone:
            snapshot = read(pc, "/snapshot?view=admin")
            target = snapshot["roots"][0]
            assert target["root_id"] == candidate
            project_id = write(
                pc,
                "/projects",
                snapshot["projects_version"],
                root_id=candidate,
                scope_hash=target["scope_hash"],
            )["project_id"]
            parent = "/projects/" + project_id
            revision_id = write(pc, parent + "/revisions")["revision_id"]
            view = "/snapshot?view=project&project_id=" + project_id
            p = read(phone, view)["project"]
            cid = write(
                phone,
                parent + "/conversations",
                p["version"],
                title="review",
                revision_id=revision_id,
                scope_hash=p["scope_hash"],
            )["conversation_id"]
            conversation = "/conversations/" + cid
            work = root / "work" / cid / "line.txt"
            approved = 0
            for first in ("decline", "accept"):
                idle = until(phone, conversation, lambda r: r["state"] == "idle")
                tid = write(
                    phone,
                    conversation + "/tasks",
                    idle["version"],
                    project_id=project_id,
                    text="/wait",
                )["task_id"]
                task = "/tasks/" + tid
                begin = until(phone, task, lambda r: r["state"] == "running")
                write(
                    phone,
                    task + "/steer",
                    begin["control_version"],
                    project_id=project_id,
                    text="승인 accept",
                )
                req = until(pc, "/requests", lambda r: r["requests"])["requests"][0]
                url = "/requests/" + req["request_id"]
                if first == "decline":
                    services.stop("api", abrupt=True)
                    services.start("api")
                item = read(pc, url)
                assert read(phone, task)["turn_id"] == begin["turn_id"]
                assert item["task_id"] == tid and item["state"] == "pending"
                assert work.read_text().count("AIRM checked") == approved
                results = decide_together(pc, phone, url, item, first)
                assert sorted(r.status_code for r in results) == [200, 409]
                winner = next(r.json() for r in results if r.status_code == 200)
                outcome = until(pc, url, lambda r: r["effect"] == "matched")
                expected = {"accept": "accepted", "decline": "declined"}[first]
                assert winner["state"] == outcome["state"] == expected
                assert outcome["delivery"] == "written" and outcome["closed_at"]
                assert outcome["epoch"] == item["epoch"]
                assert read(phone, url)["version"] == outcome["version"]
                # Final file verification and turn completion are distinct commits.
                terminal = until(pc, task, lambda r: r["ended_at"] is not None)
                assert terminal["state"] == "completed"
                approved += int(first == "accept")
                assert work.read_text().count("AIRM checked") == approved
                print(
                    "A",
                    tid[:8],
                    req["request_id"][:8],
                    outcome["state"],
                    [r.status_code for r in results],
                    outcome["delivery"],
                    outcome["effect"],
                )
            idle = until(pc, conversation, lambda r: r["state"] == "idle")
            write(pc, conversation + "/close", idle["version"], project_id=project_id)
            until(pc, conversation, lambda r: r["state"] == "closed")
            services.stop("worker")
            services.stop("api")
            dest = tmp_path / "saved"
            for args in [("backup", dest), ("verify-backup", dest)]:
                assert decode(cli(*args))["read_only"]
            assert decode(cli("migrate"))["schema"] > 0
            services.start("api")
            services.start("worker")
            assert read(phone, view)["revisions"][0]["revision_id"] == revision_id
            assert len(read(pc, conversation)["tasks"]) == 2
            assert read(pc, url)["version"] == outcome["version"]
            assert read(phone, "/requests")["requests"] == []
            assert work.read_text() == "demo\nAIRM checked\n"
            assert (project / "line.txt").read_text() == "demo\n"
    finally:
        for name in list(services.active):
            services.stop(name)
    with socket.socket() as client:
        assert client.connect_ex(("127.0.0.1", services.port)) != 0


def pending_file(lab, services, pc):
    key = lab.project()
    revision = lab.pc.revision(key)
    p = lab.phone.view(key)["project"]
    services.start("worker")
    cid = lab.phone.post(
        "/projects/" + key + "/conversations",
        p["version"],
        title="abrupt",
        revision_id=revision,
        scope_hash=p["scope_hash"],
    )["conversation_id"]
    url = "/conversations/" + cid
    c = until(pc, url, lambda r: r["state"] == "idle")
    tid = lab.phone.post(url + "/tasks", c["version"], project_id=key, text="add")["task_id"]
    rid = until(pc, "/requests", lambda r: r["requests"])["requests"][0]["request_id"]
    return key, cid, tid, rid


def test_simultaneous_http_decisions_commit_once(lab, services):
    with (
        connect(services.origin, lab.admin_secret) as pc,
        connect(services.origin, lab.mobile_secret) as phone,
    ):
        _, cid, tid, rid = pending_file(lab, services, pc)
        detail = "/requests/" + rid
        item = read(pc, detail)
        assert item["state"] == "pending" and read(phone, detail)["version"] == item["version"]
        responses = decide_together(pc, phone, detail, item)
        codes = [r.status_code for r in responses]
        assert sorted(codes) == [200, 409]
        winner = codes.index(200)
        receipt = responses[winner].json()
        final = until(pc, detail, lambda r: r["effect"] == "matched")
        assert receipt["request_id"] == final["request_id"] == rid
        assert receipt["state"] == final["state"] == ("accepted", "declined")[winner]
        assert final["decision_by"] == (lab.pc, lab.phone)[winner].auth["device_id"]
        assert final["epoch"] == item["epoch"] and final["delivery"] == "written"
        assert final["attempted_at"] <= final["written_at"] <= final["closed_at"]
        assert final["item_state"] == ("completed", "declined")[winner]
        assert read(phone, detail)["version"] == final["version"]
        assert until(pc, "/tasks/" + tid, lambda r: r["ended_at"])["state"] == "completed"
        marker = lab.store.root / "work" / cid / "line.txt"
        assert marker.read_text() == "first\n" + ("AIRM checked\n" if winner == 0 else "")
        assert (lab.path / "P/line.txt").read_text() == "first\n"
        with lab.store.tx() as db:
            ops = db.execute(
                "SELECT op_id FROM operations WHERE json_extract(result_json,'$.request_id')=?",
                (rid,),
            ).fetchall()
            assert [op["op_id"] for op in ops] == [receipt["op_id"]]


def test_unattempted_callback_after_worker_death(lab, services):
    with connect(services.origin, lab.admin_secret) as pc:
        key, cid, tid, rid = pending_file(lab, services, pc)
        url = "/conversations/" + cid
        detail = "/requests/" + rid
        request = read(pc, detail)
        services.stop("worker", abrupt=True)
        decision = write(pc, detail + "/decisions", **scope(request), decision="accept")
        assert decision["state"] == "accepted"
        services.start("worker")
        locked = until(pc, url, lambda r: r["state"] == "blocked")
        assert read(pc, "/tasks/" + tid)["state"] == "unknown"
        result = read(pc, detail)
        assert result["delivery"] == "suppressed" and not result["attempted_at"]
        write(pc, url + "/close", locked["version"], project_id=key)
        sealed = until(pc, url, lambda r: r["state"] == "closed")
        assert sealed["sealed_at"]
        assert (lab.store.root / "work" / cid / "line.txt").read_text() == "first\n"
        status = read(pc, "/operations/" + decision["op_id"])
        assert status["request_id"] == rid
        assert not read(pc, detail)["written_at"]
        assert read(pc, "/requests")["requests"] == []
