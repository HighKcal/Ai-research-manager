"""Explicitly requested 1 + 3 CUDA check. Never a pytest fixture or an automatic retry."""

import argparse
import itertools
import os
from pathlib import Path

from conftest import Services
from manual_cuda import check_runtime, finish
from playwright.sync_api import sync_playwright
from research_flow import CASES, browser_submit, project, validate
from test_queue import clean_exit, wait_for

from airm import devices, occupancy, units
from airm.common import PLATFORM, require
from airm.db import overlaps
from airm.jobs import TERMINAL, run_row, slot
from airm.worker import exclusive_worker
from tests.live_gpu import target
from tests.support import TEST_WAIT_SECONDS, integration_turn, make_lab


def submit(lab, services, key):
    groups = []
    with sync_playwright() as tool:
        browser = tool.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            chromium_sandbox=True,
            args=[
                "--disable-background-networking",
                "--disable-gpu",
                "--no-first-run",
                "--disable-sync",
            ],
        )
        try:
            for indices in ([0], [1, 2, 3]):
                page = browser.new_page(
                    viewport={"width": 375 if len(indices) > 1 else 1280, "height": 820}
                )
                try:
                    groups.append(
                        browser_submit(lab, services, page, key, indices, gpu=True, trial=True)
                    )
                finally:
                    page.close()
        finally:
            browser.close()
    return groups


def checked_plans(lab, keys, uuid):
    require(len(set(keys)) == len(keys) == len(CASES) == 4, "run_count")
    with lab.store.tx() as db:
        require(not slot(db)["run_id"], "slot_busy")
        require(
            {r["run_id"] for r in db.execute("SELECT run_id FROM runs")} == set(keys), "run_count"
        )
        rows = [run_row(db, key) for key in keys]
    for r, case in zip(rows, CASES, strict=True):
        plan = r["plan"]
        settings = plan["research"]
        require(
            r["state"] == "queued"
            and not r["consumed_at"]
            and r["device"] == "gpu"
            and plan["gpu_uuid"] == uuid
            and plan["min_vram_mib"] == settings["min_vram_mib"] == 4096
            and settings["timeout_s"] == 90
            and settings["vram_limit_mib"] == 2048
            and settings["sharing"] == "desktop"
            and not settings["exclusive"]
            and plan["seed"] == case[0]
            and plan["parameters"] == {"degree": case[1], "lr": case[2], "steps": str(case[3])}
            and plan["environment"]["research"]["versions"]["torch"] == "2.16.0+cu132",
            "trial_scope",
        )
    require(
        rows[0]["batch_id"] != rows[1]["batch_id"] == rows[2]["batch_id"] == rows[3]["batch_id"],
        "groups",
    )
    return rows[0]["plan"]


def inspect(lab, groups, rev):
    keys = list(itertools.chain.from_iterable(groups))
    clean_exit(lab, keys)
    losses = validate(lab, groups[0], rev, "cuda", [0]) + validate(
        lab, groups[1], rev, "cuda", [1, 2, 3]
    )
    rows = [lab.pc.get("/runs/" + k) for k in keys]
    assert len({r["invocation"] for r in rows}) == 4
    assert all(a["ended_ns"] <= b["started_ns"] for a, b in itertools.pairwise(rows))
    for r, loss in zip(rows, losses, strict=True):
        d = r["actual"]["device"]
        w = d["window"]
        peak = max(sum(s["gpu"]["run_vram_bytes"].values()) for s in r["resources"])
        print(
            r["run_id"][:8],
            d["admission"],
            d["desktop_count"],
            w["duration_ms"],
            "ms",
            w["peak_percent"],
            "%",
            w["min_free_bytes"] >> 20,
            "MiB free",
            round((r["ended_ns"] - r["started_ns"]) / 1e9, 3),
            "s",
            round(peak / 2**20, 1),
            "MiB peak",
            "mse",
            loss,
            flush=True,
        )
    print("4 unique runs, concurrency 1, 4 valid, no remaining slot", flush=True)


def exercise(directory: Path, offline: bool, applications: list[str]):
    require(
        __debug__
        and directory.is_absolute()
        and directory.resolve() == directory
        and not directory.exists()
        and not overlaps(directory, PLATFORM),
        "private_directory",
    )
    check_runtime()
    with exclusive_worker():
        require(not units.units(), "other_service")
    uuid = "GPU-00000000-0000-0000-0000-000000000000" if offline else target()
    directory.mkdir(mode=0o700)
    lab = make_lab(directory)
    pid, rev = project(lab, uuid, desktop_apps=applications)
    services = Services(lab.store.root)
    try:
        services.start("api")
        groups = submit(lab, services, pid)
        services.stop("api")
        keys = list(itertools.chain.from_iterable(groups))
        plan = checked_plans(lab, keys, uuid)
        print("registration verified, 1 + 3, no worker or GPU starts", flush=True)
        if not offline:
            devices.desktop_reading(plan, occupancy.Admission(plan))
            with exclusive_worker():
                require(not units.units(), "other_service")
            services.start("worker")
            for k in keys:
                row = wait_for(lab, k, TERMINAL, seconds=180)
                print(
                    k[:8],
                    row["state"],
                    row["reason"],
                    row["collection"],
                    row["collection_reason"],
                    flush=True,
                )
                require(
                    row["state"] == "succeeded" and row["collection"] == "valid", "trial_failed"
                )
            inspect(lab, groups, rev)
    finally:
        try:
            if "worker" in services.active:
                services.stop("worker")
        finally:
            try:
                if "api" in services.active:
                    services.stop("api")
            finally:
                finish(lab)
    if offline:
        with lab.store.tx() as db:
            require(
                all(
                    run_row(db, k)["state"] == "cancelled" and not run_row(db, k)["consumed_at"]
                    for k in keys
                )
                and not list((lab.store.root / "runs").iterdir()),
                "unexpected_execution",
            )
        print("4 cancelled, 0 starts", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-in", type=Path, help="offline UI exercise, no worker or GPU")
    mode.add_argument("--run-four-in", type=Path, help="requires separate hardware consent")
    parser.add_argument(
        "--desktop-app", action="append", default=[], help="additional verified desktop executable"
    )
    args = parser.parse_args()
    offline = args.check_in is not None
    with integration_turn(TEST_WAIT_SECONDS if offline else 0):
        exercise(args.check_in or args.run_four_in, offline, args.desktop_app)
