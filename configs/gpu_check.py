"""Opt-in non-training check. One 1 MiB device fill and a 16-byte readback."""

import ctypes
import json
import os
import time
from pathlib import Path

out = Path(os.environ["AIRM_OUTPUT"])
key = os.environ["AIRM_RUN_ID"]


def note(event):
    with (out / "observations.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {
                    "event": event,
                    "run_id": key,
                    "boot": os.environ["AIRM_BOOT_ID"],
                    "pid": os.getpid(),
                    "ns": time.monotonic_ns(),
                }
            )
            + "\n"
        )


def check(code: int):
    if code != 0:
        raise RuntimeError(f"CUDA status {code}")


note("start")
lib = ctypes.CDLL("libcuda.so.1")
check(lib.cuInit(0))
count = ctypes.c_int()
check(lib.cuDeviceGetCount(ctypes.byref(count)))
if count.value != 1:
    raise RuntimeError("Expected one visible device")
device = ctypes.c_int()
check(lib.cuDeviceGet(ctypes.byref(device), 0))
context = ctypes.c_void_p()
check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(context), device))
check(lib.cuCtxSetCurrent(context))
ptr = ctypes.c_uint64()
check(lib.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(1048576)))
check(lib.cuMemsetD8_v2(ptr, 31, ctypes.c_size_t(1048576)))
check(lib.cuCtxSynchronize())
value = ctypes.create_string_buffer(16)
check(lib.cuMemcpyDtoH_v2(value, ptr, ctypes.c_size_t(16)))
if value.raw != bytes([31]) * 16:
    raise RuntimeError("Incorrect GPU readback")
time.sleep(2.5)
check(lib.cuMemFree_v2(ptr))
check(lib.cuDevicePrimaryCtxRelease_v2(device))
(out / "metrics.json").write_text(
    json.dumps(
        {
            "run_id": key,
            "schema": 1,
            "observations": [{**json.loads(os.environ["AIRM_EVALUATION"]), "value": 16}],
        }
    )
)
note("end")
