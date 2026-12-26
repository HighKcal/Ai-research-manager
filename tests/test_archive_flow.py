"""Offline export and import must agree with the original supervisor and the ledger."""

import pytest
from test_queue import batch_body, clean_exit, example, wait_for

from airm import archive
from airm.common import Problem, decode, digest, encode


def test_backup_checks_start_exit_streams_and_plan_before_migration(lab, services):
    p, rev = example(lab)
    a, b = lab.pc.post(f"/projects/{p}/batches", **batch_body(lab, p, rev, [1, 2]))["run_ids"]
    services.start("worker")
    wait_for(lab, b, {"succeeded"})
    clean_exit(lab, [a, b])
    services.stop("worker")
    services.stop("api")
    backup = lab.path / "intact"
    report = archive.offline(lab.store, backup)
    first, second = [lab.store.root / "runs" / k for k in (a, b)]
    unchanged = {n.name: n.read_bytes() for n in first.iterdir() if n.is_file()}
    for path, error in (
        ("stdout", "archive_stream_missing"),
        ("stderr", "archive_stream_missing"),
        ("start.json", "evidence_missing"),
        ("end.json", "evidence_missing"),
        ("plan.json", "archive_plan"),
    ):
        saved = (first / path).rename(lab.path / "offline")
        with pytest.raises(Problem, match=error):
            archive.offline(lab.store, lab.path / ("missing-" + path), migrate=True)
        saved.rename(first / path)

    for path in ("start.json", "end.json", "supervisor.json", "plan.json", "actual.json"):
        original = first / path
        other = (second / path).read_bytes()
        original.write_bytes(other)
        error = (
            "archive_content_changed"
            if path in ("plan.json", "actual.json")
            else "evidence_conflict"
        )
        with pytest.raises(Problem, match=error):
            archive.offline(lab.store, lab.path / ("wrong-" + path), migrate=True)
        assert original.read_bytes() == other
        original.write_bytes(unchanged[path])

    assert archive.verify(backup) == report
    assert {n.name: n.read_bytes() for n in first.iterdir() if n.is_file()} == unchanged
    # A file inventory made after conflicting records appeared is internally
    # consistent. The independent DB check still has to catch the discrepancy.
    relative = f"runs/{a}/end.json"
    other = (second / "end.json").read_bytes()
    (backup / relative).write_bytes(other)
    inventory = backup / "inventory.json"
    contents = decode(inventory.read_bytes())
    contents["files"][relative] = digest(other)
    inventory.write_text(encode(contents))
    with pytest.raises(Problem, match="evidence_conflict"):
        archive.verify(backup)
