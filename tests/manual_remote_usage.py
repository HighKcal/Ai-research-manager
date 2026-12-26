"""Count local application traffic without logging headers, payloads, URLs or keys.

Run separately because the idle sample crosses the real 45-second refresh interval.
These are local workload measurements, never a provider's usage statement.
"""

import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from playwright.sync_api import expect
from remote_lab import LocalSite
from remote_phone import Home, heading

from airm.db import one
from airm.remote import channel, service


def measure(site, home, monkeypatch):
    pc = Counter()
    phone = Counter()
    outgoing = channel.outgoing
    send = channel.ClientConnection.send

    @asynccontextmanager
    async def connect(cfg):
        async with outgoing(cfg) as ws:
            pc["upgrades"] += 1
            yield ws

    async def transmit(ws, frame, *args, **kwargs):
        await send(ws, frame, *args, **kwargs)
        pc["messages"] += 1
        pc["bytes"] += len(frame.encode() if isinstance(frame, str) else frame)

    def observe(ws):
        phone["upgrades"] += 1

        def submitted(frame):
            phone["messages"] += 1
            phone["bytes"] += len(frame.encode() if isinstance(frame, str) else frame)

        ws.on("framesent", submitted)

    monkeypatch.setattr(channel, "outgoing", connect)
    monkeypatch.setattr(channel.ClientConnection, "send", transmit)
    home.page.on("websocket", observe)

    def counts():
        hits = list(site.requests)
        return Counter(
            get=len(hits),
            static=sum(len(site.files[path]) for path in hits if path in site.files),
            pc=pc["upgrades"],
            mobile=phone["upgrades"],
            from_pc=pc["messages"],
            from_mobile=phone["messages"],
            payload=pc["bytes"] + phone["bytes"],
        )

    return counts


def test_local_free_plan_workload(tmp_path, lab, browser, services, monkeypatch):
    lab.project()
    with (
        LocalSite(tmp_path, browser).running() as site,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        site.install(lab.store)
        home = Home(site, lab, services)
        page = home.page
        counts = measure(site, home, monkeypatch)
        stop = threading.Event()
        serving = pool.submit(service.serve, lab.store, True, shutdown=stop)
        try:
            deadline = time.monotonic() + 14
            while True:
                if serving.done():
                    serving.result()
                    raise AssertionError("PC stopped before setup")
                with lab.store.tx() as db:
                    if db.execute("SELECT 1 FROM remote_control WHERE state='online'").fetchone():
                        break
                assert time.monotonic() < deadline
                time.sleep(0.05)
            home.connect()
            expect(page.get_by_text("대기 중인 요청이 없습니다", exact=True)).to_be_visible()
            setup = counts()
            print("qr-and-login", dict(setup))
            assert setup["pc"] == 1 and setup["mobile"] == 2
            assert 0 < setup["static"] < 10_000_000
            elapsed = []
            for _ in range(10):
                page.goto("about:blank")
                start = time.monotonic()
                page.goto(site.origin + "/#inbox")
                expect(heading(page, "받은함")).to_be_visible(timeout=12000)
                expect(page.get_by_text("대기 중인 요청이 없습니다", exact=True)).to_be_visible()
                elapsed.append(round(1000 * (time.monotonic() - start)))
            opened = counts()
            reopen = opened - setup
            print("ten-opens", dict(reopen))
            print(
                "inbox-ms min median max",
                min(elapsed),
                statistics.median(elapsed),
                max(elapsed),
            )
            assert not reopen["pc"] and reopen["mobile"] == 10
            assert 0 < reopen["static"] < 50_000_000
            assert 0 < reopen["from_mobile"] + reopen["from_pc"] < 500

            page.wait_for_timeout(50_000)
            idle = counts() - opened
            print("visible-idle-50s", dict(idle))
            assert not idle["pc"] and not idle["mobile"]
            assert 0 < idle["from_mobile"] <= 6 and 0 < idle["from_pc"] <= 6
            assert not home.errors
            with lab.store.tx() as db:
                assert (
                    one(
                        db,
                        "SELECT COUNT(*) n FROM sessions WHERE device_id=?",
                        home.device,
                    )["n"]
                    == 1
                )
                assert not db.execute("SELECT 1 FROM remote_receipts").fetchone()
        finally:
            stop.set()
            home.context.close()
            home.admin.close()
            serving.result(timeout=16)
