"""Small repeatable fixture. Its independent append log counts every actual entry."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

root = Path(os.environ["AIRM_OUTPUT"])
key = os.environ["AIRM_RUN_ID"]
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--case", type=int, required=True)
opts = parser.parse_args()


def record(event):
    with (root / "observations.jsonl").open("a") as stream:
        entry = {
            "event": event,
            "boot": os.environ["AIRM_BOOT_ID"],
            "pid": os.getpid(),
            "ns": time.monotonic_ns(),
            "run_id": key,
            "seed": opts.seed,
        }
        stream.write(json.dumps(entry) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


record("start")
print("run", key, "seed", opts.seed, flush=True)
time.sleep(1.6)
value = [0.40, 0.35, 0.48, 0, 0.39, 0.33][opts.case - 1]
(root / "metrics.json").write_text(
    json.dumps(
        {
            "schema": 1,
            "run_id": key,
            "observations": [{**json.loads(os.environ["AIRM_EVALUATION"]), "value": value}],
        }
    )
)
(root / "result.txt").write_text(key)
record("end")
if opts.case == 3:
    print("deliberate fixture failure", file=sys.stderr)
    sys.exit(3)
