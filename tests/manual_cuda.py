"""Separate, manual PC exercise. Never run by pytest or the normal worker."""

import argparse
import os
import subprocess
from pathlib import Path

from conftest import Services, reconcile_test_services
from playwright.sync_api import sync_playwright
from test_queue import clean_exit, wait_for
from train_flow import browser_batch, check_pair, example

from airm import devices, training, units
from airm.common import PLATFORM, require
from airm.db import overlaps
from airm.isolate import PYTHON, isolation
from airm.jobs import TERMINAL, run_row, slot
from airm.worker import exclusive_worker
from tests import desktop_trial
from tests.live_gpu import target
from tests.support import TEST_WAIT_SECONDS, integration_turn, make_lab


def idle(uuid: str, desktop: Path | None = None):
    if desktop is not None:
        consent = desktop_trial.preflight(desktop, "cuda", uuid)
    else:
        consent = None
        state = devices.probe({"device": "gpu", "gpu_uuid": uuid, "min_vram_mib": 1536})
        require(state["state"] == "idle", state["state"])
        training.verify_device(state)
    with exclusive_worker():
        require(not units.units(), "other_service")
    return consent


def finish(lab):
    # This new, private DB contains only the manual exercise. The batch can have
    # committed even if the browser lost the receipt before returning any IDs.
    with lab.store.tx() as db:
        keys = [row["run_id"] for row in db.execute("SELECT run_id FROM runs")]
    for k in keys:
        row = lab.pc.get("/runs/" + k)
        if row["state"] in ("queued", "held"):
            lab.pc.post("/runs/" + k + "/cancel", row["version"])
    require(reconcile_test_services(lab.store, 90), "unfinished_service")


def check_runtime():
    """Use the real locked wheels but never bind a device or initialize CUDA."""
    code = """
import os,socket,sys
from pathlib import Path
assert not list(Path('/dev').glob('nvidia*'))
assert socket.if_nameindex() == [(1, 'lo')]
assert not os.access('/packages', os.W_OK)
sys.path.insert(0, '/packages')
import torch
assert torch.__version__ == '2.16.0+cu132' and torch.version.cuda == '13.2'
assert 'sm_120' in torch._C._cuda_getArchFlags().split()
assert not torch.cuda.is_initialized()
"""
    subprocess.run(
        [
            *isolation(),
            "--ro-bind",
            str(training.packages("cuda")),
            "/packages",
            "--chdir",
            "/tmp",
            "--remount-ro",
            "/",
            PYTHON,
            "-ISc",
            code,
        ],
        check=True,
        timeout=30,
        cwd="/",
        env={},
    )
    print("PyTorch 2.16.0+cu132, sm_120, isolated import without device", flush=True)


def check_held(lab, keys):
    for key in keys:
        row = wait_for(lab, key, {"held"})
        require(
            row["reason"] == "training_held"
            and not row["token"]
            and not row["consumed_at"]
            and row["plan"]["environment"]["training"]["torch"] == "2.16.0+cu132",
            "expected_unarmed_pair",
        )
    with lab.store.tx() as db:
        require(
            not slot(db)["run_id"] and not db.execute("SELECT 1 FROM training_permits").fetchone(),
            "unexpected_permission",
        )


def main(directory: Path, *, offline: bool, desktop: Path | None = None):
    # Dry checks can follow another suite. Never defer a live GPU authorization.
    with integration_turn(TEST_WAIT_SECONDS if offline else 0):
        exercise(directory, offline=offline, desktop=desktop)


def exercise(directory: Path, *, offline: bool, desktop: Path | None = None):
    require(
        directory.is_absolute()
        and directory.resolve() == directory
        and not directory.exists()
        and not overlaps(directory, PLATFORM),
        "private_directory",
    )
    consent = None
    if offline:
        require(desktop is None, "offline_only")
        check_runtime()
        uuid = "GPU-00000000-0000-0000-0000-000000000000"
        require(not units.units(), "other_service")
    else:
        uuid = target()
        consent = idle(uuid, desktop)
    directory.mkdir(mode=0o700)
    lab = make_lab(directory)
    project, revision = example(lab, uuid)
    services = Services(lab.store.root)
    keys = []
    try:
        services.start("api")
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
                page = browser.new_page()
                batch, keys = browser_batch(lab, services, page, project, "cuda")
                if offline:
                    services.start("worker")
                    check_held(lab, keys)
                else:
                    require(idle(uuid, desktop) == consent, "gpu_unverified")
                    with desktop_trial.issue(lab.store, keys, consent, "cuda"):
                        services.start("worker", "--cuda-batch", batch)
                        for key in keys:
                            row = wait_for(lab, key, TERMINAL | {"held"}, seconds=100)
                            require(
                                row["state"] == "succeeded" and row["collection"] == "valid",
                                row["reason"] or row["collection_reason"] or "cuda_failed",
                            )
                        clean_exit(lab, keys)
                        check_pair(lab, page, keys, revision, "cuda", desktop=bool(consent))
                        desktop_trial.verify(lab, keys, consent, "cuda")
            finally:
                browser.close()
    finally:
        try:
            if "api" in services.active:
                services.stop("api")
        finally:
            try:
                if "worker" in services.active:
                    services.stop("worker")
            finally:
                finish(lab)
    if offline:
        with lab.store.tx() as db:
            require(
                len(keys) == 2
                and all(
                    run_row(db, k)["state"] == "cancelled" and not run_row(db, k)["consumed_at"]
                    for k in keys
                )
                and not list((lab.store.root / "runs").iterdir()),
                "unexpected_execution",
            )
        print("unarmed registration", [k[:8] for k in keys], "2 held, 2 cancelled, 0 starts")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-in", type=Path, help="isolated import and unarmed registration only")
    mode.add_argument("--run-two-in", type=Path, help="two separately authorized CUDA runs")
    parser.add_argument(
        "--desktop-trial", type=Path, help="separate, single-use local hardware approval"
    )
    args = parser.parse_args()
    main(
        args.check_in or args.run_two_in,
        offline=args.check_in is not None,
        desktop=args.desktop_trial,
    )
