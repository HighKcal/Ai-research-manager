"""The release shell and PC must use WSS, the pinned Noise key and distinct origins."""

import os
import ssl
import threading
from pathlib import Path

import pytest
from playwright.sync_api import expect
from remote_lab import LocalSite

from airm.common import Problem, now, uid
from airm.remote import channel, proofs
from airm.remote.config import configured
from airm.remote.probe import relay


def listeners(pid):
    sockets = set()
    for entry in Path(f"/proc/{pid}/fd").iterdir():
        try:
            target = os.readlink(entry)
        except FileNotFoundError:
            continue
        if target.startswith("socket:["):
            sockets.add(target[8:-1])
    rows = (
        line.split()
        for table in ("tcp", "tcp6")
        for line in Path(f"/proc/{pid}/net/{table}").read_text().splitlines()[1:]
    )
    return {row[9] for row in rows if row[3] == "0A" and row[9] in sockets}


class Probe:
    def __init__(self):
        self.alias = uid()
        self.until = now() + 90000
        self.ready = threading.Event()
        self.opened = 0
        self.sentinel = uid()

    def status(self, state):
        if state == "online":
            self.ready.set()

    def route(self):
        return self.alias, self.until

    def hello(self, peer):
        self.opened += 1
        return {"kind": "pair", "challenge": self.sentinel}

    def handle(self, peer, request):
        assert request["action"] == "pair.begin" and request["protocol_version"] == 2
        data = request["input"]
        proofs.verify_install(
            proofs.InstallKey.model_validate(data["key"]), data["proof"], self.sentinel
        )
        return {
            "protocol_version": 2,
            "request_ref": request["request_ref"],
            "result": {
                "digits": "123456",
                "options": {},
                "state": "claimed",
                "candidate": uid(),
                "expires_at": self.until,
            },
        }

    def changed(self, peer):
        return None


def test_loopback_encrypted_channel(browser, lab, tmp_path):
    with LocalSite(tmp_path, browser).running() as site:
        cfg = site.install(lab.store)
        with pytest.raises(Problem, match="remote_mode"):
            configured(lab.store)
        assert cfg.app.origin == site.origin and cfg.app.rp == "localhost"
        assert site.relay != site.origin
        cfg.check_release()
        probe = Probe()
        stop = threading.Event()
        service = threading.Thread(target=channel.run, args=(cfg, probe, stop))
        initial = listeners(os.getpid())
        service.start()
        try:
            assert probe.ready.wait(10)
            with site.browser.new_context() as app:
                app.add_init_script("Object.defineProperty(navigator,'standalone',{value:true});")
                phone = app.new_page()
                lengths = []

                def observe(ws):
                    def check(data):
                        if isinstance(data, bytes):
                            assert probe.sentinel.encode() not in data
                            assert b"protocol_version" not in data
                            lengths.append(len(data))
                        else:
                            assert probe.sentinel not in data

                    ws.on("framesent", check)
                    ws.on("framereceived", check)

                phone.on("websocket", observe)
                phone.goto(site.origin + "/#pair/2/" + probe.alias + "/" + cfg.options.pin)
                expect(phone.locator("#root")).to_contain_text("PC 보안 연결 확인", timeout=10000)
                assert probe.opened == 1
                assert phone.url == site.origin + "/"
                assert listeners(os.getpid()) == initial
                assert len(lengths) == 6 and lengths[0:2] == [64, 64] and max(lengths) <= 32768
                assert all(
                    probe.sentinel.encode() not in b
                    and cfg.credential.encode() not in b
                    and b"/api/v1/" not in b
                    for b in site.files.values()
                )
                assert all(probe.alias not in p and cfg.options.pin not in p for p in site.requests)
                assert phone.evaluate("""async () => {
                  await navigator.serviceWorker.ready;
                  const files=(await Promise.all((await caches.keys()).map(async k=>
                      (await (await caches.open(k)).keys()).map(r=>new URL(r.url).pathname)))).flat();
                  return files.some(p=>p.endsWith(".wasm")) && files.every(p=>p.startsWith("/assets/"));
                }""")
                phone.goto("about:blank")
            with site.browser.new_context() as fresh:
                fresh.add_init_script("Object.defineProperty(navigator,'standalone',{value:true});")
                phone = fresh.new_page()
                phone.goto(site.origin + "/#pair/2/" + probe.alias + "/" + "A" * 43)
                expect(phone.locator("#root")).to_contain_text("원격 연결 불가", timeout=10000)
                assert probe.opened == 1
            site.files["/release.json"] = b"{}"
            with pytest.raises(Problem, match="release_changed"):
                cfg.check_release()
            (lab.store.root / "secrets" / "remote-x25519.key").write_bytes(os.urandom(32))
            assert not cfg.current()
            service.join(6)
            assert not service.is_alive()
        finally:
            stop.set()
            service.join(10)
            assert not service.is_alive()


def test_repeated_probe_uses_one_tls_owner_per_connection(browser, lab, tmp_path, monkeypatch):
    # Count operations and thread identities only. Leave real certificate and WSS checks on.
    attempts = []
    original = channel.Config.tls

    def instrument(config):
        context = original(config)
        counts = set()
        owners = set()
        attempts.append((counts, owners))

        def track(name):
            counts.add(name)
            owners.add(threading.current_thread())

        class Observed(ssl.SSLObject):
            def do_handshake(self):
                track("handshake")
                return super().do_handshake()

            def read(self, *args, **kwargs):
                track("read")
                return super().read(*args, **kwargs)

            def write(self, *args, **kwargs):
                track("write")
                return super().write(*args, **kwargs)

            def unwrap(self):
                track("shutdown")
                return super().unwrap()

        context.sslobject_class = Observed
        return context

    with LocalSite(tmp_path, browser).running() as site:
        cfg = site.install(lab.store)
        monkeypatch.setattr(channel.Config, "tls", instrument)
        initial = listeners(os.getpid())
        for _ in range(16):
            relay(cfg)
        assert listeners(os.getpid()) == initial
        assert len(attempts) == 16
        for counts, owners in attempts:
            assert {"handshake", "read", "write"} <= counts
            assert len(owners) == 1
            assert not next(iter(owners)).is_alive()
