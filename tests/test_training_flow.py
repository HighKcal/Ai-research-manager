"""The automatic full-stack flow executes the locked CPU build only."""

from test_queue import clean_exit, wait_for
from train_flow import browser_batch, check_pair, example

from airm import training, units
from airm.common import decode, encode
from airm.jobs import TERMINAL, run_row
from airm.results import collect


def test_training_pair(lab, services, browser):
    p, rev = example(lab)
    with browser.new_context(
        viewport={"width": 375, "height": 800}, has_touch=True, is_mobile=True
    ) as context:
        page = context.new_page()
        _, keys = browser_batch(lab, services, page, p, "cpu")
        services.start("worker")
        first = wait_for(lab, keys[0], {"running"})
        assert units.inspect(first["unit"])["SubState"] == "running"
        services.stop("worker", abrupt=True)
        services.start("worker")
        wait_for(lab, keys[1], TERMINAL, seconds=60)
        clean_exit(lab, keys)
        check_pair(lab, page, keys, rev, "cpu")
        assert (
            training.allowed_inputs()
            == lab.pc.get("/runs/" + keys[0])["actual"]["revision"]["files"]
        )
    with lab.store.tx() as db:
        row = run_row(db, keys[0])
    original = lab.store.root / "runs" / keys[0] / "out"
    # A different intermediate value can leave the checkpoint and final MSE intact.
    # Use fresh copies as if the worker first saw them after a restart.
    for field in ("gradient", "train_loss", "loss"):
        copy = lab.path / field
        copy.mkdir()
        for f in original.iterdir():
            (copy / f.name).write_bytes(f.read_bytes())
        log = copy / "observations.jsonl"
        observations = [decode(line) for line in log.read_bytes().splitlines()]
        observations[12][field] += 0.1
        log.write_text("".join(encode(x) + "\n" for x in observations))
        invalid = collect(row | {"provisional": None}, copy)
        assert invalid["collection"] == "invalid" and invalid["metrics"] is None
        assert invalid["collection_reason"] == "training_trajectory"
