"""One bounded request per simulated L3 training run. No message can specify new parameters."""

from pathlib import Path

from .common import Record, digest, encode, fingerprint, require
from .files import beneath, read_fd, root_handle
from .gpu_checkpoint import PAUSE, identifier

PATH = "control/request.json"
ERR = "gpu_boundary"


def spec(row: Record) -> Record:
    plan = row["plan"]
    tag, values = plan["gpu"], plan["parameters"]
    if "online" not in tag:
        return {}
    target = tag["online"]
    save = target["action"] == "save_and_exit"
    pair = target["pair"]
    require(
        tag.get("level") == "L3"
        and tag["purpose"] == "train"
        and tag["checkpoint"]["pause_at"] is None
        and set(target)
        == {"source", "headroom_b", "action", "candidate_id", "pair", "valid_until_update"}
        and target["source"] == "simulated"
        and type(target["headroom_b"]) is int
        and 0 < target["headroom_b"] <= 2**51
        and type(target["valid_until_update"]) is int
        and target["valid_until_update"] == (PAUSE if save else 9)
        and identifier(target["candidate_id"], 64)
        and row["plan_hash"] == fingerprint(plan)
        and identifier(row["run_id"], 32)
        and isinstance(pair, list)
        and len(pair) == 2
        and all(type(n) is int and n > 0 for n in pair)
        and pair[0] * pair[1] == 16
        and (
            pair == [values["mb"], values["ga"]]
            if save
            else target["action"] == "shrink_next" and pair[0] < values["mb"]
        ),
        ERR,
    )
    return {"online": target}


def request(row: Record) -> bytes:
    target = spec(row)["online"]
    require(
        row["plan"]["device"] == "cpu"
        or row["plan"]["device"] == "gpu"
        and ((row.get("actual") or {}).get("device") or {}).get("source") == "simulated",
        ERR,
    )
    return encode(
        {
            "run_id": row["run_id"],
            "plan_hash": row["plan_hash"],
            "seq": 1,
            "action": target["action"],
            "candidate_id": target["candidate_id"],
            "valid_until_update": target["valid_until_update"],
        }
    ).encode()


def read(folder: Path) -> bytes | None:
    with root_handle(folder) as root, beneath(root, "control", directory=True) as directory:
        try:
            with beneath(directory, "request.json") as fd:
                return read_fd(fd, 1024)
        except FileNotFoundError:
            return None


class Receipt:
    """Reconstruct only from the frozen plan, supervisor file and ordered step records."""

    def __init__(self, row: Record, folder: Path, params: Record):
        self.target = params["online"]
        self.initial = params["pair"]
        self.raw = read(folder)
        self.matches = self.raw == request(row)
        self.save = self.target["action"] == "save_and_exit"
        self.ack: Record | None = None
        self.split: int | None = None

    def step(self, current: Record, phase: str, before: int, paused: bool) -> Record:
        if "control" not in current:
            return {}
        require(
            self.raw is not None
            and self.ack is None
            and 1 <= before <= 9
            and (not self.save or before >= PAUSE),
            "gpu_control_ack",
        )
        expired = before > self.target["valid_until_update"]
        applies = self.matches and not expired
        stop = applies and self.save
        require(
            (phase == "checkpoint" and paused) if stop else phase == "update", "gpu_control_ack"
        )
        ack = {
            "seq": 1 if self.matches else None,
            "after_update": before,
            "applied_update": (before if stop else before + 1) if applies else None,
            "reason": "mismatch" if not self.matches else "expired" if expired else None,
        }
        if not self.matches:
            assert self.raw is not None
            ack["request_hash"] = digest(self.raw)
        require(encode(current["control"]) == encode(ack), "gpu_control_ack")
        self.ack = ack
        if applies and not stop:
            self.split = before
        return {"control": ack}

    def finish(self, paused: bool) -> Record:
        require(self.raw is None or self.ack is not None, "gpu_control_unknown")
        applied = self.ack is not None and self.ack["reason"] is None
        require(paused == (self.save and applied), "gpu_control_ack")
        return {
            "state": "applied" if applied else "rejected" if self.ack else "idle",
            "action": self.target["action"],
            "request_hash": digest(self.raw) if self.raw is not None else None,
            "ack": self.ack,
        }

    def segments(self, update: int) -> Record:
        if self.split is None:
            return {}
        return {
            "segments": [
                {"start": 1, "end": self.split, "pair": self.initial},
                {"start": self.split + 1, "end": update, "pair": self.target["pair"]},
            ]
        }


def qualify(row: Record, observation: Record, report: Record):
    """Never present an adapter receipt alone as evidence of a supervisor action."""
    target = row["plan"]["gpu"]["online"]
    outcome = report.get("control") or {}
    pressure = observation["details"].get("pressure") or {}
    trusted = (
        observation["quality"] == "complete"
        and observation["source"]
        == (row.get("actual") or {}).get("device", {}).get("source")
        == "simulated"
        and (
            outcome.get("state") != "applied"
            or isinstance(pressure, dict)
            and type(pressure.get("headroom_b")) is int
            and pressure["headroom_b"] == target["headroom_b"]
            and type(pressure.get("episodes")) is int
            and pressure["episodes"] > 0
        )
    )
    if not trusted and report["status"] in ("verified", "checkpoint_exit"):
        report.update(status="unverified", reason="gpu_control_evidence")
    if not trusted or report["status"] == "unverified":
        report["control"] = {
            "state": "unknown",
            "action": target["action"],
            "request_hash": outcome.get("request_hash"),
        }
        report.pop("segments", None)
