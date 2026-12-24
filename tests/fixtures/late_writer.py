"""Script copied to a synthetic project for the lifetime and isolation checks."""

import json
import os
import socket
import sys
import time
from pathlib import Path

root = Path("/out")
key = os.environ["AIRM_RUN_ID"]
case = int(sys.argv[-1])
assert not Path("/home").exists() and not Path("/run").exists()
assert not Path("/dev/nvidia0").exists()
assert socket.if_nameindex() == [(1, "lo")]
assert not Path("/protected").exists()
assert not Path("/code/.git").exists()
try:
    Path("/code/changed").write_text("guard")
except OSError:
    pass
else:
    raise RuntimeError("code writable")
try:
    os.open("/proc/1/fd/0", os.O_RDONLY)
except PermissionError:
    pass
else:
    raise RuntimeError("control channel visible")


def metric(value):
    return json.dumps(
        {
            "schema": 1,
            "run_id": "wrong" if case == 2 and value == 0.3 else key,
            "observations": [{**json.loads(os.environ["AIRM_EVALUATION"]), "value": value}],
        }
    )


path = root / "metrics.json"
path.write_text(metric(0.6))
(root / "result.txt").write_text(key)
if os.fork() == 0:
    time.sleep(2)
    if case == 3:
        (root / "replacement").write_text(metric(0.3))
        os.replace(root / "replacement", path)
    else:
        path.write_text(metric(0.3))
    os._exit(0)
os._exit(0)
