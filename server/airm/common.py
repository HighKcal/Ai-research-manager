"""Shared wire/storage primitives. Private details never enter an HTTP error."""

import hashlib
import json
import math
import secrets
import time
from pathlib import Path
from typing import Any, NoReturn

type Record = dict[str, Any]
PLATFORM = Path(__file__).resolve().parents[2]


class Problem(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        target_id: str | None = None,
        current_version: int | None = None,
    ):
        super().__init__(code)
        self.status = status
        self.code = code
        self.payload: Record = {"code": code, "can_refresh": status in (409, 410, 503)}
        if target_id is not None:
            self.payload["target_id"] = target_id
        if current_version is not None:
            self.payload["current_version"] = current_version


def require(condition: object, code: str, status: int = 422) -> None:
    if not condition:
        raise Problem(status, code)


def uid() -> str:
    return secrets.token_hex(16)


def now() -> int:
    return time.time_ns() // 1_000_000


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def encode(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _unique(pairs: list[tuple[str, Any]]) -> Record:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate_key")
    return result


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non_finite")
    return number


def _reject(value: str) -> NoReturn:
    raise ValueError("invalid_json")


def decode(raw: bytes | str) -> Any:
    return json.loads(raw, parse_constant=_reject, parse_float=_finite, object_pairs_hook=_unique)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(value: Any) -> str:
    return digest(encode(value).encode())
