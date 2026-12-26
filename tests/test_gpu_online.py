"""T18. Control is a private, one-way mount. The output cannot issue commands."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import pytest
from test_gpu_checkpoint import generation, isolated_cpu, l3, read_steps, reference, scope

from airm import gpu_online, gpu_reports
from airm.common import Problem, decode, digest, encode, fingerprint, uid
from airm.files import atomic


def online(root, *, save=False):
    case = l3(root, scope())
    out, row, env, _ = case
    target = {
        "source": "simulated",
        "headroom_b": 768 << 20,
        "action": "save_and_exit" if save else "shrink_next",
        "candidate_id": fingerprint("current" if save else "smaller"),
        "pair": [4, 4] if save else [2, 8],
        "valid_until_update": 4 if save else 9,
    }
    row["plan"]["gpu"]["online"] = target
    row["plan_hash"] = fingerprint(row["plan"])
    request = {
        "run_id": row["run_id"],
        "plan_hash": row["plan_hash"],
        "seq": 1,
        "action": target["action"],
        "candidate_id": target["candidate_id"],
        "valid_until_update": target["valid_until_update"],
    }
    env["AIRM_GPU_SPEC"] = encode(
        decode(env["AIRM_GPU_SPEC"]) | {"online": target, "plan_hash": row["plan_hash"]}
    )
    control = out.parent / "control"
    control.mkdir()
    return case, control, request


def during_backward(case, control, request, part):
    """Publish while a partial gradient exists. No browser or network is connected."""
    out = case[0]
    setup = f"""
import torch, time, pathlib, errno
trigger = pathlib.Path("/out/ready")
original = torch.Tensor.backward
calls = 0
def backward(*a, **kw):
    global calls
    original(*a, **kw)
    calls += 1
    if calls == {part}:
        trigger.touch()
        deadline = time.monotonic()+10
        while not pathlib.Path("/control/request.json").exists():
            assert time.monotonic() < deadline
            time.sleep(.01)
        try:
            pathlib.Path("/control/request.json").write_text("forbidden")
        except OSError as exc:
            assert exc.errno == errno.EROFS
        else:
            raise AssertionError
        trigger.unlink()
torch.Tensor.backward = backward
old_clip = torch.nn.utils.clip_grad_norm_
boundary = updates = 0
def clip(*a, **kw):
    global boundary, updates
    updates += 1
    assert calls - boundary == (8 if {request["action"] == "shrink_next"} and updates > ({part}+3)//4 else 4)
    boundary = calls
    return old_clip(*a,**kw)
torch.nn.utils.clip_grad_norm_ = clip
"""

    with ExitStack() as stack, ThreadPoolExecutor(1) as pool:
        handle = gpu_online.handle(control.parent, stack)
        task = pool.submit(isolated_cpu, case, mounts={"/control": handle}, setup=setup)
        deadline = time.monotonic() + 20
        while not (out / "ready").exists():
            if task.done():
                task.result()
                pytest.fail("partial gradient not reached")
            assert time.monotonic() < deadline
            time.sleep(0.01)
        atomic(control / "request.json", encode(request).encode())
        return task.result()


def test_t18_pressure_arrives_during_accumulation(tmp_path):
    case, control, request = online(tmp_path)
    files = during_backward(case, control, request, 5)
    out, row, *_ = case
    units = [s for s in read_steps(out) if s["optimizer_applied"]]
    assert [s["micro"] for s in units] == [4, 4] + [2] * 8
    assert [s["accum"] for s in units] == [4, 4] + [8] * 8
    assert [s["update"] for s in units] == list(range(1, 11))
    assert [s["sample_hash"] for s in units] == [
        fingerprint(group) for group in gpu_reports.groups(row["plan"]["seed"])
    ]
    ack = {"seq": 1, "after_update": 2, "applied_update": 3, "reason": None}
    # The same request remains visible through the end of training.
    assert [s["control"] for s in read_steps(out) if "control" in s] == [ack]
    assert units[2]["control"] == ack
    segments = [{"start": 1, "end": 2, "pair": [4, 4]}, {"start": 3, "end": 10, "pair": [2, 8]}]
    state = decode((generation(out, 10) / "state.json").read_bytes())
    assert state["segments"] == segments
    assert state["pending_gradients"] == 0 and state["sampler"]["cursor"] == 160
    assert gpu_reports.spec(row) == decode(case[2]["AIRM_GPU_SPEC"])
    result = gpu_reports.check(row, out, files)
    assert result["segments"] == segments
    assert result["segment_work"] == [
        {"updates": 2, "samples": 32, "tokens": sum(v["valid_units"] for v in units[:2])},
        {"updates": 8, "samples": 128, "tokens": sum(v["valid_units"] for v in units[2:])},
    ]
    assert result["control"]["state"] == "applied"
    assert result["control"]["ack"] == ack
    assert result["control"]["request_hash"] == digest(encode(request).encode())
    (control / "request.json").unlink()
    with pytest.raises(Problem, match="gpu_control"):
        gpu_reports.check(row, out, files)


def test_t18_save_on_pressure_only_at_approved_boundary(tmp_path):
    case, control, request = online(tmp_path, save=True)
    out, row, *_ = case
    atomic(control / "request.json", encode(request).encode())
    files = isolated_cpu(case, controls=control, code=75)
    steps = read_steps(out)
    assert steps[-1]["phase"] == "checkpoint"
    assert steps[-1]["control"] == {
        "seq": 1,
        "after_update": 4,
        "applied_update": 4,
        "reason": None,
    }
    result = gpu_reports.check(row, out, files)
    assert result["status"] == "checkpoint_exit" and result["control"]["state"] == "applied"
    resumed = l3(tmp_path, row["plan"]["gpu"]["checkpoint"]["scope"], resume=reference(out, row))
    isolated_cpu(resumed, generation(out, 4))
    assert [s["update"] for s in steps + read_steps(resumed[0]) if s["optimizer_applied"]] == list(
        range(1, 11)
    )


@pytest.mark.parametrize(
    "change",
    [
        {"seq": 0},
        {"seq": True},
        {"seq": 2},
        {"run_id": uid()},
        {"plan_hash": fingerprint("old")},
        {"candidate_id": fingerprint("outside")},
        {"action": "save_and_exit"},
        {"valid_until_update": 10},
        {"other": "noop"},
    ],
)
def test_t18_unrelated_request_never_mutates_recipe(tmp_path, change):
    case, control, request = online(tmp_path)
    out, row, *_ = case
    atomic(control / "request.json", encode(request | change).encode())
    files = isolated_cpu(case, controls=control)
    steps = read_steps(out)
    assert all(s["micro"] == s["accum"] == 4 for s in steps)
    assert [s["control"]["reason"] for s in steps if "control" in s] == ["mismatch"]
    result = gpu_reports.check(row, out, files)
    assert result["control"]["state"] == "rejected"
    assert "segments" not in result


def test_t18_expired_save_is_rejected_and_bound_to_run(tmp_path):
    case, control, request = online(tmp_path, save=True)
    files = during_backward(case, control, request, 17)
    out, row, *_ = case
    assert read_steps(out)[6]["control"] == {
        "seq": 1,
        "after_update": 5,
        "applied_update": None,
        "reason": "expired",
    }
    result = gpu_reports.check(row, out, files)
    assert result["control"]["state"] == "rejected"
    assert result["updates"] == 10


@pytest.mark.parametrize("save", [False, True])
def test_t18_no_request_letter_arriving_after_exit_is_not_an_ack(tmp_path, save):
    case, control, request = online(tmp_path, save=save)
    files = isolated_cpu(case, controls=control)
    out, row, *_ = case
    result = gpu_reports.check(row, out, files)
    assert result["updates"] == 10 and result["control"]["state"] == "idle"
    assert "segments" not in result and "control" not in read_steps(out)[-1]
    atomic(control / "request.json", encode(request).encode())
    with pytest.raises(Problem, match="gpu_control_unknown"):
        gpu_reports.check(row, out, files)


def test_t18_interrupted_publication_never_confirms_save(tmp_path):
    case, control, request = online(tmp_path, save=True)
    out, row, *_ = case
    atomic(control / "request.json", encode(request).encode())
    setup = """
import os, pathlib
old = pathlib.Path.replace
def replace(self, dest):
    if dest.name == "manifest.json":
        os._exit(86)
    return old(self,dest)
pathlib.Path.replace = replace
"""
    files = isolated_cpu(case, controls=control, setup=setup, code=86)
    assert "checkpoint-000004/state.json" in files
    assert "checkpoint-000004/manifest.json" not in files and "airm-report.json" not in files
    assert all("control" not in s for s in read_steps(out))
    with pytest.raises(Problem, match="path_missing"):
        gpu_reports.check(row, out, files)


def test_t18_last_valid_shrink_boundary(tmp_path):
    case, control, request = online(tmp_path)
    files = during_backward(case, control, request, 36)
    out, row, *_ = case
    result = gpu_reports.check(row, out, files)
    assert result["segments"][-1] == {"start": 10, "end": 10, "pair": [2, 8]}
    assert result["control"]["ack"]["after_update"] == 9


@pytest.mark.parametrize(
    "change",
    [
        {"source": "measured"},
        {"action": "grow"},
        {"pair": [8, 2]},
        {"pair": [2, 16]},
        {"pair": [True, 16]},
        {"valid_until_update": 10},
    ],
)
def test_t18_invalid_spec_fails_before_first_update(tmp_path, change):
    case, control, _ = online(tmp_path)
    out, _, env, _ = case
    spec = decode(env["AIRM_GPU_SPEC"])
    spec["online"].update(change)
    env["AIRM_GPU_SPEC"] = encode(spec)
    assert isolated_cpu(case, controls=control, code=1) == {}
    assert not (out / "airm-steps.jsonl").exists()


def test_t18_no_control_for_fixed_run_even_if_file_exists(tmp_path):
    case = l3(tmp_path, scope())
    out, row, *_ = case
    control = tmp_path / "control"
    control.mkdir()
    atomic(
        control / "request.json",
        encode({"run_id": row["run_id"], "action": "save_and_exit"}).encode(),
    )
    files = isolated_cpu(case, controls=control)
    result = gpu_reports.check(row, out, files)
    assert result["updates"] == 10 and "control" not in result
    assert all(s["micro"] == 4 and "control" not in s for s in read_steps(out))


def test_t18_replaced_rejected_command_cannot_be_attributed(tmp_path):
    case, control, request = online(tmp_path)
    out, row, *_ = case
    atomic(control / "request.json", encode(request | {"seq": 0}).encode())
    files = isolated_cpu(case, controls=control)
    atomic(control / "request.json", encode(request | {"seq": 2}).encode())
    with pytest.raises(Problem, match="gpu_control_ack"):
        gpu_reports.check(row, out, files)


def test_t18_simulated_policy_rejects_cuda_before_framework_import(tmp_path):
    case, control, _ = online(tmp_path)
    setup = """
import os, json
module = runpy.run_path("/adapter.py",run_name="inspect_only")
os.environ["AIRM_BACKEND"]="cuda"
try:
    module["online_contract"](json.loads(os.environ["AIRM_GPU_SPEC"]))
except ValueError:
    raise SystemExit(0)
raise AssertionError("accepted unsupported backend")
"""
    assert isolated_cpu(case, controls=control, setup=setup) == {}


@pytest.mark.parametrize("stop", [False, True])
def test_t18_delayed_meter_ack_never_applies_stale_change(tmp_path, stop):
    """Exercise the real boundary reader with synthetic stamps, no CUDA runtime."""
    case, control, request = online(tmp_path, save=stop)
    atomic(control / "request.json", encode(request).encode())
    setup = """
import time,json,os,types
adapter=runpy.run_path('/adapter.py',run_name='inspect_only')
spec=json.loads(os.environ['AIRM_GPU_SPEC'])
spec['cuda_trial']='bounded-v1'
spec['online'].update(source="measured",cuda_control="margin",headroom_b=1536<<20,deadline_ns=time.monotonic_ns()+10**10,expires_at=time.time_ns()//10**6+10000)
os.environ['AIRM_BACKEND']='cuda'
adapter['online_contract'](spec)
journal=adapter['Journal']
for elapsed in (1_600_000_000,1_000_000):
    item=journal.__new__(journal)
    item.online=spec['online']
    item.key={"run_id":os.environ["AIRM_RUN_ID"],"plan_hash":spec["plan_hash"]}
    item.update=4
    item.received=False
    item.meter=True
    item.stage='optimizer'
    item.micro,item.accum=spec['pair']
    item.edges=[[5,"update",1,time.monotonic_ns()-elapsed]]
    stop=item.boundary(types.SimpleNamespace(grad=None))
    applied=elapsed<1_500_000_000
    save=spec['online']['action']=='save_and_exit'
    assert stop==(applied and save)
    assert item.ack['reason']==(None if applied else 'expired')
    assert [item.micro,item.accum]==(spec['online']['pair'] if applied else spec['pair'])
    assert not item.boundary(types.SimpleNamespace(grad=None))
raise SystemExit(0)
"""
    assert isolated_cpu(case, controls=control, setup=setup) == {}
