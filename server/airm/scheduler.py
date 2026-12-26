"""Global admission, reconciliation and finalization. No timeout is evidence of exit."""

import signal
import stat
import time
from collections.abc import Callable
from pathlib import Path

from . import (
    desktop,
    devices,
    gpu_failures,
    gpu_plans,
    gpu_profile,
    gpu_profiles,
    gpu_queue,
    gpu_reports,
    gpu_resume,
    occupancy,
    training,
    units,
)
from .actor import ticks
from .common import Problem, Record, boot_id, decode, encode, now, require, uid
from .db import DB, Store, all_rows, available, control, event, expect
from .files import optional, root_handle
from .jobs import (
    DEVICE_HOLDS,
    OCCUPIED,
    InputDrift,
    block,
    dependency_state,
    failure_reason,
    owned,
    reserve,
    run_row,
    slot,
    update,
    verify_environment,
    verify_sources,
)
from .results import collect

SERVICE_HOLDS = {"service_query", "unattributed_service"}
GUARD_REASONS = {
    "time_limit",
    "monitor_lost",
    "external_compute",
    "vram_limit",
    "supervisor_lost",
    "memory_limit",
}


def check_gpu(
    plan: Record, blocked: dict[str, str], trial: devices.Observer | None = None
) -> Record | None:
    """Share only device-wide negative readings during this tick. Never cache an idle grant."""
    uuid = plan["gpu_uuid"]
    if isinstance(trial, occupancy.Admission):
        scope = (
            uuid
            + "/"
            + plan["research"]["sharing"]
            + "/"
            + encode(plan["research"].get("desktop_apps", []))
        )
        if scope in blocked:
            raise Problem(409, blocked[scope])
        try:
            return devices.desktop_reading(plan, trial)
        except Problem as exc:
            if exc.code in ("busy", "gpu_load", "probe_error", "absent"):
                blocked[scope] = exc.code
            raise
        return
    if trial:
        devices.desktop_reading(plan, trial)
        return
    if uuid in blocked:
        raise Problem(409, blocked[uuid])
    status = devices.probe(plan)
    state = status["state"]
    if state != "idle":
        # Free memory requirements differ between runs, even on the same device.
        if state in {"busy", "absent", "probe_error"}:
            blocked[uuid] = state
        raise Problem(409, state)
    if plan.get("training") == "cuda":
        training.verify_device(status)


def boot_check(store: Store):
    current = boot_id()
    with store.tx() as db:
        if control(db)["boot"] == current:
            return
    with store.tx(True) as db:
        if control(db)["boot"] != current:
            from .gpu_plans import stop_all

            stop_all(db, "boot_changed")
            db.execute(
                "UPDATE control SET boot=?,paused=1,queue_version=queue_version+1,generation=?",
                (current, uid()),
            )
            db.execute(
                "UPDATE sessions SET revoked_at=?,token_hash=NULL,version=version+1 "
                "WHERE boot!=? AND revoked_at IS NULL",
                (now(), current),
            )
            event(db, "queue", "boot", control(db)["queue_version"])


def mark_unknown(db: DB, row: Record, reason: str):
    # A supervisor may have committed its exit while we were checking /proc.
    # Ignore this observation only if the reservation changed in the meantime.
    current = db.execute(
        "SELECT r.* FROM runs r JOIN slot s USING(run_id,token) "
        "WHERE r.run_id=? AND r.token=? AND r.version=?",
        (row["run_id"], row["token"], row["version"]),
    ).fetchone()
    if not current:
        return
    current = block(db, current, reason)
    if current["state"] != "unknown" or current["reason"] != reason:
        update(db, current, "unknown", reason=reason)


def evidence_directory(path: Path) -> bool:
    # Path.exists() also returns false for I/O and permission errors on Python 3.14.
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        raise Problem(503, "evidence_unavailable") from None
    require(stat.S_ISDIR(info.st_mode), "evidence_conflict", 503)
    return True


def evidence_file(fd: int, name: str, row: Record) -> Record | None:
    raw = optional(fd, name + ".json")
    if raw is None:
        return None
    try:
        proof = decode(raw)
    except ValueError, RecursionError:
        raise Problem(503, "evidence_conflict") from None
    require(
        isinstance(proof, dict)
        and row["consumed_at"]
        and row["invocation"]
        and all(proof.get(k) == row[k] for k in ("run_id", "invocation")),
        "evidence_conflict",
        503,
    )
    if name == "supervisor":
        # Launcher and body exit statuses are independent.
        status = proof.get("launcher_exit")
        valid = type(status) is int and -signal.NSIG < status <= 255
        fields = ("at",)
    elif name == "start":
        valid = proof.get("boot") == row["boot"]
        fields = ("pid", "pid_ticks", "ns_pid", "started_at", "started_ns")
    else:
        code, sig = proof.get("exit_code"), proof.get("signal")
        valid = (
            proof.get("boot") == row["boot"]
            and "exit_code" in proof
            and "signal" in proof
            and (
                (type(code) is int and 0 <= code <= 255 and sig is None)
                or (code is None and type(sig) is int and 0 < sig < signal.NSIG)
            )
        )
        fields = ("ended_at", "ended_ns")
    require(
        valid and all(type(proof.get(k)) is int and 0 < proof[k] < 2**63 for k in fields),
        "evidence_conflict",
        503,
    )
    return proof


def read_evidence(root: Path, row: Record) -> Record:
    """Recover file-before-DB commits only if the internal identity and facts agree."""
    if not evidence_directory(root):
        require(not row["started_at"], "lost_directory", 503)
        return {}
    changes = {}
    with root_handle(root) as fd:
        for name, keys in (
            ("start", ("pid", "pid_ticks", "ns_pid", "started_at", "started_ns")),
            ("end", ("exit_code", "signal", "ended_at", "ended_ns")),
        ):
            proof = evidence_file(fd, name, row)
            if proof is None:
                require(
                    row["started_at" if name == "start" else "ended_at"] is None,
                    "evidence_missing",
                    503,
                )
                continue
            if name == "end":
                guard = proof.get("guard")
                if row["reason"] in GUARD_REASONS:
                    require(row["reason"] == guard, "evidence_conflict", 503)
                if guard is not None:
                    # Both B4 diagnostics and training run under the PID 1 guard.
                    require(
                        (
                            row["device"] == "gpu"
                            or row["plan"].get("training")
                            or row["plan"].get("research")
                        )
                        and isinstance(guard, str)
                        and guard in GUARD_REASONS
                        and proof["signal"] == 9
                        and proof["exit_code"] is None,
                        "evidence_conflict",
                        503,
                    )
                    changes["reason"] = guard
            for key in keys:
                if row[key] is not None:
                    require(row[key] == proof[key], "evidence_conflict", 503)
                else:
                    changes[key] = proof[key]
        # A crash may precede this file. A present but contradictory record is never ignored.
        evidence_file(fd, "supervisor", row)
    combined = {**row, **changes}
    if combined["ended_at"]:
        require(
            combined["started_at"]
            and combined["started_ns"] <= combined["ended_ns"]
            and ((combined["exit_code"] is None) != (combined["signal"] is None)),
            "evidence_conflict",
            503,
        )
    return changes


def finalize(store: Store, row: Record, evidence: Record):
    """One terminal order for normal operation, boot changes and prior-worker recovery."""
    key = row["run_id"]
    # Discard stale callbacks before sealing files or rescanning a long trace.
    with store.tx() as db:
        expect(owned(db, key, row["token"]), row["version"])
        headroom = gpu_profile.margin(db, row)
    folder = store.root / "runs" / key
    changes = read_evidence(folder, row)
    guard = changes.pop("reason", None)
    facts = {**row, **changes}
    if row["ended_at"] is not None and facts["signal"] == 9:
        # A failed reconciliation replaces the current reason with the hold reason.
        # The supervisor's first finalizing transition still records why PID 1 stopped.
        with store.tx() as db:
            original = db.execute(
                "SELECT reason FROM run_history WHERE run_id=? AND state='finalizing' "
                "ORDER BY version LIMIT 1",
                (key,),
            ).fetchone()
        require(original and original["reason"] == (guard or "signal_9"), "evidence_conflict", 503)
    data: Record = {
        "files": {},
        "metrics": None,
        "collection": None,
        "collection_reason": None,
        "differences": {},
    }
    if not facts["consumed_at"]:
        reason = facts["blocked_reason"] or "lost_before_start"
        final = "cancelled" if reason == "device_revoked" else "failed"
        changes.update(blocked_at=facts["blocked_at"] or now(), blocked_reason=reason)
    else:
        if evidence_directory(folder / "out"):
            data = collect(facts, folder / "out")
        else:
            require(not facts["ended_at"], "lost_output", 503)
        if facts["ended_at"] is None:
            final, reason = "interrupted", "missing_exit"
        elif facts["exit_code"] == 0:
            final, reason = "succeeded", None
        else:
            final = "failed"
            reason = guard or (
                "signal_" + str(facts["signal"])
                if facts["signal"]
                else "exit_" + str(facts["exit_code"])
            )
    observation = None
    if gpu_profile.eligible(facts) and facts["started_at"] and facts["ended_at"]:
        report = gpu_reports.collect(facts, folder, data) if facts["plan"].get("gpu") else None
        observation = gpu_profile.observe(
            folder, facts, data.get("cuda_trace_id"), headroom_mib=headroom
        )
        if report:
            gpu_reports.attach(facts, observation, report)
        if (
            final == "failed" and (guard or not report or report["status"] != "checkpoint_exit")
        ) or (report and report["status"] == "failed"):
            observation["details"]["failure"] = gpu_failures.classify(
                facts, evidence, observation, guard, folder, bool(data.get("cuda_trace_id"))
            )
        if data.get("cuda_trace_id") and observation["details"].get("reason") in (
            "trace_changed",
            "trace_missing",
            "unsafe_file",
            "unsafe_path",
        ):
            data.update(collection="invalid", collection_reason="cuda_evidence", metrics=None)
    if facts["plan"].get("gpu", {}).get("purpose") == "probe":
        data.update(collection=None, collection_reason=None, metrics=None)
    with store.tx(True) as db:
        current = owned(db, key, row["token"])
        expect(current, row["version"])
        require(current["state"] in OCCUPIED, "invalid_transition", 409)
        artifact_ids: dict[str, str] = {}
        if observation is not None:
            summary = observation["details"].get("report") or {}
            if summary.get("checkpoint"):
                artifact_ids = {name[4:]: uid() for name in gpu_resume.hashes(summary)}
                summary["checkpoint"]["artifact_ids"] = artifact_ids
            gpu_queue.match_probes(db, facts, observation)
            gpu_profile.save(db, facts, observation)
        for name, entry in data["files"].items():
            db.execute(
                "INSERT INTO artifacts VALUES(?,?,?,?,?)",
                (artifact_ids.get(name) or uid(), key, name, entry["size"], entry["sha256"]),
            )
        update(
            db,
            current,
            final,
            **changes,
            reason=reason,
            metrics_json=encode(data["metrics"]),
            training_json=encode(data.get("training")),
            collection=data["collection"],
            collection_reason=data["collection_reason"],
            observations_json=encode(data["differences"]),
            collected_at=now(),
            released_at=now(),
            unit_result_json=encode(evidence),
        )
        require(
            db.execute(
                "UPDATE slot SET run_id=NULL,token=NULL WHERE run_id=? AND token=?",
                (key, row["token"]),
            ).rowcount
            == 1,
            "lost_slot",
            503,
        )


def observe_current(store: Store, row: Record):
    if row["boot"] != boot_id():
        finalize(store, row, {"confirmed": "boot_changed", "current_boot": boot_id()})
        return
    props = units.inspect(row["unit"])
    if not row["invocation"]:
        require(
            not row["consumed_at"]
            and props["ActiveState"] in ("activating", "active")
            and props["SubState"] in ("start", "running"),
            "unbound_service",
            503,
        )
        return
    if units.finished(row, props):
        finalize(store, row, props)
        return
    if row["ended_at"]:
        target = "finalizing"
    elif row["started_at"]:
        try:
            live = ticks(row["pid"]) == row["pid_ticks"]
            group = Path(f"/proc/{row['pid']}/cgroup").read_text().strip()
            live = live and group == "0::" + row["cgroup"]
        except OSError, ValueError, IndexError:
            live = False
        require(live, "child_unconfirmed", 503)
        target = "running"
    elif row["consumed_at"]:
        raise Problem(503, "launch_unconfirmed")
    else:
        return
    if row["state"] != target:
        with store.tx(True) as db:
            current = owned(db, row["run_id"], row["token"])
            expect(current, row["version"])
            update(db, current, target, reason=None)


class Scheduler:
    def __init__(
        self,
        store: Store,
        *,
        cuda_batch: str | None = None,
        stopping: Callable[[], bool] | None = None,
    ):
        self.store = store
        self.cuda_batch = cuda_batch
        self.stopping = stopping
        self.next_device = 0.0
        self.gpu = gpu_queue.Dispatch(store, stopping)
        self.reading: Record | None = None

    def recover(self, row: Record):
        try:
            observe_current(self.store, row)
        except (OSError, ValueError, TypeError, KeyError, Problem) as exc:
            if isinstance(exc, Problem) and exc.code == "stale":
                return
            with self.store.tx(True) as db:
                mark_unknown(db, row, failure_reason(exc))

    def clear_services(self) -> bool:
        # Unknown services prevent dispatch. They must not strand our own proven,
        # already released services based on enumeration order.
        # A previous worker may have removed a unit immediately before dying.
        # Only reconcile runs already released *before* this inventory, with
        # their saved, independently validated terminal service evidence.
        with self.store.tx() as db:
            released = all_rows(
                db,
                "SELECT * FROM runs WHERE released_at IS NOT NULL AND cleaned_at IS NULL AND boot=?",
                boot_id(),
            )
        present = units.units()
        clear = True
        for row in released:
            if row["unit"] in present:
                continue
            proof = row["unit_result"] or {}
            try:
                known = (
                    not row["invocation"]
                    and not row["consumed_at"]
                    and proof.get("confirmed") == "service_not_created"
                ) or units.finished(row, proof)
            except Problem, ValueError, TypeError, KeyError:
                known = False
            if not known:
                clear = False
                continue
            with self.store.tx(True) as db:
                db.execute(
                    "UPDATE runs SET cleaned_at=? WHERE run_id=? AND token=? AND released_at=? AND cleaned_at IS NULL",
                    (now(), row["run_id"], row["token"], row["released_at"]),
                )
        for unit in present:
            with self.store.tx() as db:
                row = db.execute(
                    "SELECT * FROM runs WHERE unit=? AND released_at IS NOT NULL "
                    "AND cleaned_at IS NULL AND boot=?",
                    (unit, boot_id()),
                ).fetchone()
            if not row:
                clear = False
                continue
            units.cleanup(row)
            with self.store.tx(True) as db:
                db.execute(
                    "UPDATE runs SET cleaned_at=? WHERE run_id=? AND token=?",
                    (now(), row["run_id"], row["token"]),
                )
        return clear

    def readiness(self, row: Record, blocked: dict[str, str]) -> Problem | None:
        self.reading = None
        try:
            available(self.store.root)
            plan = row["plan"]
            cuda = plan.get("training") == "cuda"
            if cuda:
                require(row["batch_id"] == self.cuda_batch, "training_held", 403)
                with self.store.tx() as db:
                    training.permission(db, row)
            trial: devices.Observer | None = desktop.for_run(self.store, row)
            if row["device"] == "gpu" and plan.get("research"):
                require(trial is None, "research_form", 409)
                trial = occupancy.Admission(plan)
                check_gpu(plan, blocked, trial)
            manifest = verify_sources(self.store, row)
            if row["device"] == "gpu":
                devices.require_gpu_scope(self.store, row, manifest)
                if cuda:
                    # A held GPU must not make the CPU queue wait for a multi-GiB hash.
                    check_gpu(plan, blocked, trial)
            verify_environment(plan)
            if row["device"] == "gpu":
                fresh = check_gpu(plan, blocked, trial)
                if plan.get("gpu"):
                    require(fresh, "gpu_unverified", 409)
                    assert fresh
                    self.reading = fresh | {
                        "host": gpu_profiles.host_budget(self.store.root, plan),
                        "observed_ns": fresh.get("observed_ns", time.monotonic_ns()),
                    }
                    with self.store.tx() as db:
                        gpu_queue.check_start(db, row, self.reading)
        except Problem as exc:
            if failure_reason(exc) == "storage_busy":
                # SQLite contention is retried by the worker, not recorded as GPU usage.
                raise
            return exc
        except OSError, ValueError, KeyError:
            return Problem(503, "probe_error")
        return None

    def reevaluate(self, r: Record, issue: Problem | None) -> Record:
        with self.store.tx(True) as db:
            current = run_row(db, r["run_id"])
            expect(current, r["version"])
            require(
                current["state"] in ("queued", "held") and not current["token"],
                "cannot_requeue",
                409,
            )
            return update(
                db,
                current,
                "held" if issue else "queued",
                reason=issue.code if issue else None,
                drift=issue.changes if isinstance(issue, InputDrift) else None,
                reconcile_at=None,
            )

    def tick(self):
        with self.store.tx() as db:
            holder = slot(db)
            if holder["run_id"]:
                occupied = owned(db, holder["run_id"], holder["token"])
            else:
                occupied = None
            state = control(db)
            delegated = gpu_queue.active(db)
            if (
                not delegated
                and not occupied
                and not db.execute(
                    "SELECT 1 FROM runs WHERE state IN ('queued','held') OR "
                    "(released_at IS NOT NULL AND cleaned_at IS NULL AND boot=?) LIMIT 1",
                    (state["boot"],),
                ).fetchone()
            ):
                return
        if delegated:
            with self.store.tx(True) as db:
                gpu_plans.expire(db)
        if occupied:
            self.recover(occupied)
            self.next_device = 0
            return
        try:
            hold = None if self.clear_services() else "unattributed_service"
        except Problem as exc:
            if exc.code not in {
                "service_query",
                "service_identity",
                "wrong_cgroup",
                "cgroup_unavailable",
                "exit_uncertain",
                "cleanup_blocked",
            }:
                raise
            hold = "service_query"
        if delegated and (state["paused"] or hold or state["boot"] != boot_id()):
            with self.store.tx(True) as db:
                gpu_queue.process(db, stopped_only=True)
        if state["paused"] or state["boot"] != boot_id():
            return
        if hold:
            # Only new, eligible work changes state. Preserve drift and existing
            # device holds, and never expose another database's unit identity.
            with self.store.tx() as db:
                waiting = all_rows(db, "SELECT * FROM runs WHERE state='queued' AND token IS NULL")
                ready = [row for row in waiting if dependency_state(db, row) == "ready"]
            for row in ready:
                self.reevaluate(row, Problem(409, hold))
            return
        if delegated:
            self.gpu.advance()
        with self.store.tx() as db:
            rows = all_rows(
                db, "SELECT * FROM runs WHERE state IN ('queued','held') ORDER BY rowid"
            )
        retry_devices = time.monotonic() >= self.next_device
        if retry_devices:
            self.next_device = time.monotonic() + 10
        gpu_blocked: dict[str, str] = {}
        for r in rows:
            if self.stopping and self.stopping():
                return
            with self.store.tx() as db:
                condition = dependency_state(db, r)
            if condition == "wait":
                continue
            if condition == "skip":
                with self.store.tx(True) as db:
                    update(db, r, "skipped", reason="dependency_failed")
                continue
            if (
                r["state"] == "held"
                and not r["reconcile_at"]
                and r["reason"] not in SERVICE_HOLDS
                and (r["reason"] not in DEVICE_HOLDS or not retry_devices)
            ):
                continue
            issue = self.readiness(r, gpu_blocked)
            if issue:
                if r["plan"].get("gpu") and issue.code in (
                    "gpu_probe_time",
                    "gpu_meter",
                    "gpu_expired",
                    "profile_changed",
                    "gpu_limit",
                    "gpu_consent",
                    "gpu_recovery_proof",
                    "gpu_probe_changed",
                    "gpu_checkpoint",
                ):
                    with self.store.tx(True) as db:
                        current = run_row(db, r["run_id"])
                        expect(current, r["version"])
                        update(db, current, "cancelled", reason=issue.code)
                    continue
                if r["reason"] != issue.code or r["reconcile_at"]:
                    self.reevaluate(r, issue)
                continue
            if r["state"] == "held":
                r = self.reevaluate(r, None)
            with self.store.tx(True) as db:
                # Input verification can outlive an interactive owner (large datasets).
                # Once a reservation exists it must follow normal recovery, even on stop.
                if self.stopping and self.stopping():
                    return
                chosen = reserve(db, r, cuda_batch=self.cuda_batch, gpu_reading=self.reading)
            if self.stopping and self.stopping():
                with self.store.tx(True) as db:
                    chosen = block(db, chosen, "worker_stopped")
                finalize(self.store, chosen, {"confirmed": "service_not_created"})
                return
            try:
                units.start(self.store, chosen)
            except Problem as exc:
                if exc.code == "creator_missing":
                    with self.store.tx(True) as db:
                        chosen = block(db, chosen, exc.code)
                    finalize(self.store, chosen, {"confirmed": "service_not_created"})
                else:
                    with self.store.tx(True) as db:
                        mark_unknown(db, chosen, "creation_uncertain")
            return
