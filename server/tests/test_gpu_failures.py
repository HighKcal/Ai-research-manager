"""Structured failure reports and independent service evidence. No GPU calls."""

from collections import Counter

import pytest

from airm.common import decode, encode
from tests.test_gpu_planner import MIB
from tests.test_gpu_queue import Rig


def failed(out, end, *, stage="backward", code="cuda_out_of_memory", updates=1):
    """Transform the independent synthetic success fixture at a specific boundary."""
    report = decode((out / "airm-report.json").read_bytes())
    path = out / "airm-steps.jsonl"
    steps = [decode(line) for line in path.read_bytes().splitlines()]
    if stage in {"validation", "save"}:
        updates = report["updates"]
    if stage == "load":
        updates = 0
        steps = []
    else:
        steps = steps[: 1 + updates + int(stage == "save")]
    path.write_text("".join(encode(s) + "\n" for s in steps))
    (out / "model.json").unlink()
    (out / "metrics.json").unlink(missing_ok=True)
    end.update(exit_code=1)
    fault = {
        "code": code,
        "exception": {
            "cuda_out_of_memory": "torch.cuda.OutOfMemoryError",
            "host_oom": "MemoryError",
            "runtime": "RuntimeError",
            "storage": "OSError",
            "numeric": "ArithmeticError",
            "data": "ValueError",
        }[code],
        "backend": "cuda",
        "device": report["device"],
        "phase": stage,
        "last_update": updates,
        "last_checkpoint": None,
        "shape_bucket": 0 if stage in {"save", "load"} else 16 if updates else 8,
        "requested_b": 512 * MIB if code == "cuda_out_of_memory" else None,
        "free_b": 128 * MIB,
        "allocated_b": report["allocated_peak_b"],
        "reserved_b": report["reserved_peak_b"],
        "allocated_peak_b": report["allocated_peak_b"],
        "reserved_peak_b": report["reserved_peak_b"],
        "seq": len(steps) + 1,
        "elapsed_ms": 0.25,
    }
    report.update(
        phases=dict(Counter(s["phase"] for s in steps)),
        updates=updates,
        last_seq=len(steps),
        samples=updates * 16,
        tokens=sum(s["valid_units"] for s in steps if s["optimizer_applied"]),
        status="failed",
        model_hash=None,
        failure=fault,
    )
    (out / "airm-report.json").write_text(encode(report))
    if code == "cuda_out_of_memory":
        (out.parent / "stderr").write_bytes(b"AIRM: torch.cuda.OutOfMemoryError\n")
    return report


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("backward", "cuda_oom_confirmed"),
        ("validation", "cuda_oom_confirmed"),
        ("save", "cuda_oom_confirmed"),
        ("load", "cuda_oom_confirmed"),
        ("stderr", "suspected_oom"),
        ("signal", "unknown_failure"),
        ("signal_with_report", "unknown_failure"),
        ("host_oom", "host_oom"),
        ("oom_kill", "host_oom"),
        ("oom", "host_oom"),
        ("runtime", "runtime"),
        ("numeric", "numeric"),
        ("data", "data"),
        ("storage", "storage"),
        ("vram_limit", "policy_stop"),
        ("memory_limit", "policy_stop"),
        ("time_limit", "policy_stop"),
        ("monitor_lost", "policy_stop"),
        ("external_compute", "policy_stop"),
        ("wrong_code", "unknown_failure"),
        ("device", "unknown_failure"),
        ("phase", "unknown_failure"),
        ("short", "unknown_failure"),
        ("bad_event", "unknown_failure"),
        ("partial", "unknown_failure"),
        ("zero", "unknown_failure"),
        ("tamper", "unknown_failure"),
        ("status_zero", "unknown_failure"),
        ("shape", "unknown_failure"),
        ("service_failure", "unknown_failure"),
        ("main_status", "unknown_failure"),
        ("driver_log", "unknown_failure"),
        ("driver_init", "unknown_failure"),
        ("numeric_conflict", "unknown_failure"),
        ("long_stderr", "unknown_failure"),
        ("stderr_missing", "unknown_failure"),
        ("stderr_unsafe", "unknown_failure"),
        ("device_size", "unknown_failure"),
        ("empty_stderr", "unknown_failure"),
        ("other_stderr", "unknown_failure"),
        ("device_missing", "unknown_failure"),
        ("bad_current", "unknown_failure"),
        ("bad_extreme", "unknown_failure"),
        ("bad_seq", "unknown_failure"),
        ("bad_exception", "unknown_failure"),
        ("extra", "unknown_failure"),
        ("malformed", "unknown_failure"),
        ("out_of_order", "unknown_failure"),
        ("bad_code", "unknown_failure"),
        ("wrong_status", "unknown_failure"),
        ("unreported_alloc", "unknown_failure"),
    ],
)
def test_t14_t15_classification_without_metrics(lab, monkeypatch, case, expected):
    rig = Rig(lab, monkeypatch, {"mode": "reproduce"})

    def inject(row, out, end, samples):
        report = failed(
            out,
            end,
            stage=case if case in {"validation", "save", "load"} else "backward",
            code=case
            if case in {"host_oom", "runtime", "numeric", "data", "storage"}
            else "cuda_out_of_memory",
        )
        if case in {"oom_kill", "oom"}:
            samples[-1]["memory_events"][case] = 1
        elif case == "service_failure":
            rig.services[row["unit"]].update(Result="timeout")
        elif case == "main_status":
            rig.services[row["unit"]].update(ExecMainStatus="1")
        elif case == "driver_log":
            (out.parent / "stderr").write_text(
                "CUDA error: an illegal memory access was encountered.\n"
            )
        elif case == "driver_init":
            (out.parent / "stderr").write_text("CUDA driver initialization failed\n")
        elif case == "numeric_conflict":
            (out.parent / "stderr").write_text("FloatingPointError: loss is NaN\n")
        elif case == "long_stderr":
            (out.parent / "stderr").write_bytes(
                b"illegal memory access\n" + b" " * 16384 + b"AIRM: torch.cuda.OutOfMemoryError\n"
            )
        elif case == "stderr_missing":
            (out.parent / "stderr").unlink()
        elif case == "stderr_unsafe":
            (out.parent / "stderr").unlink()
            (out.parent / "stderr").symlink_to(out / "airm-report.json")
        elif case == "empty_stderr":
            (out.parent / "stderr").write_text("")
        elif case == "other_stderr":
            (out.parent / "stderr").write_text("indeterminate\nAIRM: torch.cuda.OutOfMemoryError\n")
        elif case == "device_size":
            for sample in samples:
                sample["gpu"].update(total_bytes=16384 * MIB)
        elif case == "device_missing":
            for sample in samples:
                sample["gpu"].update(state="absent", run_vram_bytes={})
        elif case == "bad_current":
            report["failure"]["allocated_b"] = report["reserved_peak_b"] + 1
        elif case == "bad_extreme":
            report["failure"]["free_b"] = row["actual"]["device"]["total_bytes"]
        elif case == "bad_seq":
            report["failure"]["seq"] = 1
        elif case == "bad_exception":
            report["failure"]["exception"] = "torch.OutOfMemoryError"
        elif case == "extra":
            report["failure"]["trace"] = "never expose"
        elif case == "malformed":
            report["failure"] = []
        elif case == "out_of_order":
            report["failure"]["last_update"] = 2
        elif case == "bad_code":
            report["failure"]["code"] = {}
        elif case == "wrong_status":
            end.update(exit_code=137)
        elif case == "unreported_alloc":
            report["failure"]["allocated_b"] = None
        elif case == "partial":
            samples[1]["gpu"]["run_vram_bytes"] = {}
        elif case == "zero":
            for s in samples:
                s["gpu"]["run_vram_bytes"] = {"101": 0}
        elif case == "bad_event":
            for s in samples[4:]:
                s["memory_events"] = None
        elif case == "short":
            (out / "airm-steps.jsonl").write_text("")
        elif case == "status_zero":
            end.update(exit_code=0)
        elif case in {"signal", "signal_with_report"}:
            end.update(exit_code=None, signal=9)
        elif case in {
            "memory_limit",
            "vram_limit",
            "time_limit",
            "monitor_lost",
            "external_compute",
        }:
            end.update(exit_code=None, signal=9, guard=case)
        elif case == "wrong_code":
            report["failure"]["exception"] = "RuntimeError"
        elif case == "device":
            report["failure"]["device"] = "cpu"
        elif case == "phase":
            report["failure"]["phase"] = "validation"
        elif case == "shape":
            report["failure"]["shape_bucket"] = 17
        elif case == "tamper":
            report["failure"]["last_update"] = True
        path = out / "airm-report.json"
        if case in {"stderr", "signal"}:
            path.unlink()
            if case == "stderr":
                (out.parent / "stderr").write_text("CUDA out of memory.\n")
        else:
            path.write_text(encode(report))

    rig.damage = inject
    p = rig.run()
    assert p["state"] == "review" and p["issued"] == 1 and len(rig.starts) == 1
    r = lab.pc.get("/runs/" + rig.starts[0])
    assert r["collection"] == "missing" and not r["metrics"]
    failure = r["gpu_summary"]["details"]["failure"]
    assert failure["class"] == expected
    assert r["gpu_summary"]["source"] == "simulated"
    if expected == "policy_stop":
        assert r["reason"] == failure["guard"] == case
    if expected == "cuda_oom_confirmed":
        assert failure["phase"] == case and failure["requested_b"] == 512 * MIB
        assert failure["cuda_evidence"]
        assert failure["reducible"] == (case == "backward")


def test_t16_pressure_has_hysteresis_and_missing_samples_reset_streaks():
    from airm.gpu_failures import Pressure

    trend = Pressure(768 * MIB)
    for n in [500, 500, None, 500, 500]:
        trend.feed(None if n is None else n * MIB, 100 * MIB)
        assert not trend.active
    trend.feed(700 * MIB, 600 * MIB)
    assert trend.active
    for n in [1000, 1024, 1024, 1023, 1025, 1025]:
        trend.feed(n * MIB, 100 * MIB)
        assert trend.active
    trend.feed(1024 * MIB, 100 * MIB)
    assert not trend.active and trend.episodes == 1 and trend.external_jump_b == 500 * MIB


def test_t16_pressure_episode_and_rising_usage_do_not_change_parameters(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, {"mode": "reproduce", "headroom_mib": 1024})

    def inject(row, out, end, samples):
        failed(out, end, updates=5)
        path = out / "airm-steps.jsonl"
        steps = [decode(raw) for raw in path.read_bytes().splitlines()]
        for i, s in enumerate(steps):
            if s["phase"] == "update":
                s["allocated_peak_b"] = (1 + i) * MIB
        path.write_text("".join(encode(s) + "\n" for s in steps))
        for sample in samples[1:]:
            sample["gpu"].update(free_bytes=900 * MIB, external_vram_bytes=5000 * MIB)

    rig.damage = inject
    p = rig.run()
    assert p["issued"] == 1 and len(rig.starts) == 1 and p["state"] == "review"
    r = lab.pc.get("/runs/" + rig.starts[0])
    details = r["gpu_summary"]["details"]
    assert details["failure"]["rising"] and not details["failure"]["reducible"]
    assert details["pressure"] == {
        "headroom_b": 1024 * MIB,
        "active": True,
        "episodes": 1,
        "external_baseline_b": 2000 * MIB,
        "external_jump_b": 3000 * MIB,
    }
    assert r["plan"]["parameters"] == rig.row["parameters"]


def test_t16_external_return_can_also_be_a_surge():
    from airm.gpu_failures import Pressure

    trend = Pressure(768 * MIB)
    for n in (2048, 100, 2048):
        trend.feed(2000 * MIB, n * MIB)
    assert trend.external_jump_b == 1948 * MIB


@pytest.mark.parametrize(
    ("payload", "confirmed"),
    [
        ("CUDA out of memory.", True),
        (
            "CUDA out of memory. Tried to allocate 512.00 MiB. GPU 0 has a total capacity of 8.00 GiB.",
            True,
        ),
        ("CUDA out of memory.\nCUDA error: an illegal memory access was encountered", False),
        (
            "CUDA out of memory. Tried to allocate 512.00 MiB. CUDA driver initialization failed",
            False,
        ),
        ("CUDA out of memory. Tried to allocate 512.00 MiB. loss was NaN", False),
        ("CUDA out of memory. Mixed failure", False),
        ("DefaultCPUAllocator: not enough memory", False),
        ("wrapped", False),
    ],
)
def test_t15_exact_mock_cuda_exception_from_pinned_adapter(tmp_path, payload, confirmed):
    """The child has only standard library modules and test doubles. No CUDA runtime installed."""
    import subprocess
    import sys

    from airm.common import PLATFORM, digest
    from airm.gpu_failures import OOM_MARKER
    from airm.gpu_reports import ENTRY_HASH

    path = PLATFORM / "configs/gpu/adapter.py"
    assert digest(path.read_bytes()) == ENTRY_HASH
    script = """
import sys,runpy,types,os
class Fault(RuntimeError):pass
def allocate(*args,**kw):
    text=os.environ['INJECT']
    if text=='wrapped':
        raise Fault('CUDA out of memory.') from ValueError('unrelated')
    raise Fault(text)
obj=types.SimpleNamespace
done=lambda *a:None
cuda=obj(OutOfMemoryError=Fault, is_initialized=lambda:True, current_device=lambda:0,
         device_count=lambda:1, manual_seed=done, synchronize=done, reset_peak_memory_stats=done,
         mem_get_info=lambda:(16,64),memory_allocated=lambda:4,memory_reserved=lambda:8,
         max_memory_allocated=lambda:8,max_memory_reserved=lambda:16)
sys.modules['torch']=obj(cuda=cuda,set_num_threads=done,tensor=allocate,__version__='2.16.0+cu132',
                         random=obj(default_generator=obj(manual_seed=done)))
sys.modules['numpy']=obj(random=obj(default_rng=done))
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-ISB",
            "-c",
            script,
            str(path),
            "--mb",
            "4",
            "--ga",
            "4",
            "--phase",
            "train",
        ],
        cwd=tmp_path,
        env={
            "AIRM_BACKEND": "cuda",
            "AIRM_RUN_ID": "fixture",
            "AIRM_OUTPUT": str(tmp_path),
            "CUDA_VISIBLE_DEVICES": "",
            "AIRM_SEED": "42",
            "INJECT": payload,
        },
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 1
    assert (result.stderr == OOM_MARKER) == confirmed
    report = decode((tmp_path / "airm-report.json").read_bytes())
    fault = report["failure"]
    assert fault["phase"] == "load" and fault["seq"] == 1 and report["status"] == "failed"
    assert (fault["code"] == "cuda_out_of_memory") == confirmed
    assert payload not in encode(report)


def test_t16_running_warning_uses_the_accepted_margin_without_stopping(lab, monkeypatch):
    rig = Rig(lab, monkeypatch, {"mode": "reproduce", "headroom_mib": 1152})
    observed = []

    def inspect(row, out, end, samples):
        path = out.parent / "resources.jsonl"
        with path.open("x") as f:
            for i, sample in enumerate(samples):
                sample["gpu"].update(free_bytes=(1100 if i < 3 else 1410) * MIB)
                f.write(encode(sample) + "\n")
                f.flush()
                value = lab.pc.get("/runs/" + row["run_id"])
                assert value["state"] == "running"
                observed.append(value["recent_pressure"])
        path.unlink()

    rig.damage = inspect
    assert rig.run()["state"] == "completed"
    assert [p["active"] for p in observed] == [False, False, True, True, True, False]
    final = lab.pc.get("/runs/" + rig.starts[0])
    assert not final.get("recent_pressure")
    assert final["gpu_summary"]["details"]["pressure"]["episodes"] == 1
