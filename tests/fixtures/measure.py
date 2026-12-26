"""Small CPU workload with an independent record of actual entries and exits."""

import json
import os
import sys
import time
from decimal import Decimal
from pathlib import Path

out = Path(os.environ["AIRM_OUTPUT"])
key = os.environ["AIRM_RUN_ID"]
offset, seed, label = sys.argv[1:]


def record(event):
    with (out / "observations.jsonl").open("a") as stream:
        entry = {
            "event": event,
            "boot": os.environ["AIRM_BOOT_ID"],
            "pid": os.getpid(),
            "ns": time.monotonic_ns(),
            "run_id": key,
            "seed": seed,
            "label": label,
        }
        stream.write(json.dumps(entry) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def measure(rows, bias):
    errors = [abs(2 * x + bias - target) for x, target in rows]
    return sum(errors) / len(errors)


record("start")
assert os.environ["AIRM_BACKEND"] == "cpu" and seed == os.environ["AIRM_SEED"]
assert Path.cwd() == Path("/code/src") and label == "  실험 A  "
data = Path(os.environ["AIRM_DATA"]) / "validation" / "rows.txt"
rows = [list(map(Decimal, line.split())) for line in data.read_text().splitlines()]
print(key, "측정🌱μ=둘\n" * 1400, "기록 끝", flush=True)
if offset == "fail":
    time.sleep(1.8)
    print("의도한 오류", key, file=sys.stderr)
    record("end")
    sys.exit(7)
if offset == "3.60":
    time.sleep(2.0)
value = measure(rows, Decimal(offset))
(out / "result.txt").write_text(f"{key} {value}")
(out / "metrics.json").write_text(
    json.dumps(
        {
            "schema": 1,
            "run_id": key,
            "observations": [{**json.loads(os.environ["AIRM_EVALUATION"]), "value": float(value)}],
        }
    )
)
record("end")
