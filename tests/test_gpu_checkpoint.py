"""T17. Exercise the real CPU adapter in its own read-only runtime and output tree."""

import subprocess
import time

import pytest
from test_gpu_adapter import PYTHON, ROOT, cpu_case

from airm.common import decode, digest, encode, fingerprint, uid
from airm.isolate import isolation
from airm.results import inventory


def scope():
    return {
        "project_id": uid(),
        "revision_id": uid(),
        "gpu_plan_id": uid(),
        "content_hash": fingerprint("revision"),
        "environment_hash": fingerprint("environment"),
        "profile_hash": fingerprint("profile"),
        "consent_hash": fingerprint("receipt"),
    }


def l3(root, binding, *, pause=False, resume=None, probe=False, micro=4):
    out, row, env, args = cpu_case(root, "probe" if probe else "train", micro)
    checkpoint = {"scope": binding, "pause_at": 4 if pause else None, "restore": resume}
    plan = row["plan"]
    plan["environment"]["research"]["versions"]["numpy"] = "2.5.5"
    tag = plan["gpu"]
    tag.update(level="L3", checkpoint=checkpoint)
    if resume:
        tag.update(purpose="resume", ordinal=2)
    row["plan_hash"] = fingerprint(plan)
    env["AIRM_GPU_SPEC"] = encode(
        decode(env["AIRM_GPU_SPEC"]) | tag | {"plan_hash": row["plan_hash"]}
    )
    return out, row, env, args


def isolated_cpu(case, source=None, *, code=0, controls=None, setup=None):
    out, row, env, args = case
    assert env["AIRM_BACKEND"] == "cpu" and not env["CUDA_VISIBLE_DEVICES"]
    cmd = [
        *isolation(),
        "--ro-bind",
        str(PYTHON.parent.parent),
        "/venv",
        "--ro-bind",
        str(ROOT / "adapter.py"),
        "/adapter.py",
        "--bind",
        str(out),
        "/out",
        "--chdir",
        "/out",
    ]
    for path, target in ((source, "/resume"), (controls, "/control")):
        if path is not None:
            cmd.extend(["--ro-bind", str(path), target])
    for key, value in (env | {"AIRM_OUTPUT": "/out", "HOME": "/tmp"}).items():
        cmd.extend(["--setenv", key, value])
    cmd.extend(["--remount-ro", "/", "/venv/bin/python", "-IBu"])
    if setup:
        cmd.extend(
            [
                "-c",
                "import sys,runpy\nsys.argv=sys.argv[1:]\n"
                + setup
                + "\nrunpy.run_path(sys.argv[0],run_name='__main__')",
            ]
        )
    cmd.extend(["/adapter.py", *args[3:]])
    row["started_ns"] = time.monotonic_ns()
    r = subprocess.run(cmd, cwd=out, env={}, capture_output=True, timeout=30, check=False)
    row["ended_ns"] = time.monotonic_ns()
    row.update(exit_code=r.returncode, signal=None)
    assert r.returncode == code, (r.returncode, r.stderr[-500:])
    return inventory(out, True, large=True)[0]


def read_steps(out):
    return [decode(line) for line in (out / "airm-steps.jsonl").read_bytes().splitlines()]


def generation(out, update):
    return out / f"checkpoint-{update:06d}"


def reference(out, row):
    return {
        "run_id": row["run_id"],
        "plan_hash": row["plan_hash"],
        "manifest_hash": digest((generation(out, 4) / "manifest.json").read_bytes()),
        "next_update": 5,
    }


def test_t17_exact_cpu_continuation(tmp_path):
    binding = scope()
    first = l3(tmp_path, binding, pause=True)
    files = isolated_cpu(first, code=75)
    prefix, row, *_ = first
    assert "model.json" not in files and "metrics.json" not in files
    assert decode((prefix / "airm-report.json").read_bytes())["status"] == "checkpoint_exit"
    manifest = decode((generation(prefix, 4) / "manifest.json").read_bytes())
    assert manifest["next_update"] == 5 and manifest["scope"] == binding
    full = l3(tmp_path, binding)
    isolated_cpu(full)
    resumed = l3(tmp_path, binding, resume=reference(prefix, row))
    isolated_cpu(resumed, generation(prefix, 4))
    after, uninterrupted = resumed[0], full[0]
    assert inventory(prefix, large=True)[0] == files

    def state(path):
        return decode((generation(path, 10) / "state.json").read_bytes())

    assert state(uninterrupted) == state(after)
    saved = state(after)
    assert {"weights", "ema", "optimizer", "rng", "sampler", "scheduler", "scaler"} <= saved.keys()
    assert saved["sampler"]["cursor"] == 160
    for name in ("model.json", "metrics.json"):
        a, b = [decode((place / name).read_bytes()) for place in (after, uninterrupted)]
        if name == "metrics.json":
            assert a.pop("run_id") == resumed[1]["run_id"]
            assert b.pop("run_id") == full[1]["run_id"]
        assert a == b

    def applied(path):
        return [
            (s["update"], s["sample_hash"], s["valid_units"], s["loss"])
            for s in read_steps(path)
            if s["optimizer_applied"]
        ]

    seq = applied(prefix) + applied(after)
    assert seq == applied(uninterrupted)
    assert [s[0] for s in seq] == list(range(1, 11))
    assert len({s[1] for s in seq}) == 10


def test_t17_corruption_never_restarts_from_zero(tmp_path):
    import shutil

    binding = scope()
    first = l3(tmp_path, binding, pause=True)
    isolated_cpu(first, code=75)
    prefix, row = first[:2]
    original = generation(prefix, 4)
    ref = reference(prefix, row)
    for name in (
        "seed",
        "rng",
        "sampler",
        "scheduler",
        "ema",
        "weights",
        "optimizer",
        "manifest",
        "partial",
        "revision",
        "missing",
    ):
        source = tmp_path / name
        shutil.copytree(original, source)
        source.chmod(0o700)
        scope_used = binding
        if name == "partial":
            (source / "manifest.json").rename(source / "manifest.tmp")
        elif name == "manifest":
            target = source / "manifest.json"
            target.chmod(0o600)
            target.write_text(encode(decode(target.read_bytes()) | {"next_update": 4}))
        elif name == "missing":
            (source / "state.json").unlink()
        elif name == "revision":
            scope_used = binding | {"revision_id": uid()}
        else:
            target = source / "state.json"
            target.chmod(0o600)
            value = decode(target.read_bytes())
            if name == "seed":
                value["config"]["seed"] = "0"
            elif name == "rng":
                value["rng"]["cpu"] = "ff" + value["rng"]["cpu"][2:]
            elif name == "sampler":
                value["sampler"]["order"].reverse()
            elif name == "scheduler":
                value["scheduler"]["next_lr"] = 0.001
            elif name == "optimizer":
                value["optimizer"]["velocity"][0] = 12345.0
            else:
                value[name][0] = 12345.0
            target.write_text(encode(value))
        case = l3(tmp_path, scope_used, resume=ref)
        files = isolated_cpu(case, source, code=1)
        assert not (files.keys() & {"metrics.json", "model.json"})
        assert not read_steps(case[0])
        assert decode((case[0] / "airm-report.json").read_bytes())["status"] == "failed"


def test_t17_cpu_verified_reports(tmp_path):
    from airm import gpu_reports

    binding = scope()
    first = l3(tmp_path, binding, pause=True)
    previous = None
    for case in (l3(tmp_path, binding, probe=True), first):
        out, row, env, _ = case
        assert gpu_reports.spec(row) == decode(env["AIRM_GPU_SPEC"])
        files = isolated_cpu(case, code=75 if case is first else 0)
        result = gpu_reports.check(row, out, files)
        assert result["status"] == ("checkpoint_exit" if case is first else "verified")
        assert result["checkpoint"]["next_update"] == (5 if case is first else 4)
        previous = result
    assert previous and previous["updates"] == 4
    case = l3(tmp_path, binding, resume=reference(*first[:2]))
    out, row, env, _ = case
    assert gpu_reports.spec(row) == decode(env["AIRM_GPU_SPEC"])
    result = gpu_reports.check(row, out, isolated_cpu(case, generation(first[0], 4)))
    assert result["first_update"] == 5 and result["updates"] == 10
    assert result["timed_units"] + previous["tokens"] == result["tokens"]
    assert result["checkpoint"]["next_update"] == 11


@pytest.fixture
def saved_cpu(tmp_path):
    binding = scope()
    first = l3(tmp_path, binding, pause=True)
    isolated_cpu(first, code=75)
    return binding, first


@pytest.mark.parametrize(
    ("stage", "count", "kind"),
    [
        ("backward", 4, "host_oom"),
        ("checkpoint", 10, "storage"),
        ("validation", 10, "numeric"),
        ("save", 10, "storage"),
        ("replace", 10, "storage"),
    ],
)
def test_t17_resumed_failure_is_counted_from_the_first_local_step(
    tmp_path, saved_cpu, stage, count, kind
):
    from airm.gpu_reports import check

    binding, first = saved_cpu
    case = l3(tmp_path, binding, resume=reference(*first[:2]))
    setup = f"""
from pathlib import Path
import torch
stage = {stage!r}
def broken(self,*args,**kwargs):
    if stage=="backward":
        raise MemoryError
    raise ArithmeticError
if stage=="backward":
    torch.Tensor.backward=broken
elif stage=="validation":
    torch.Tensor.sin=broken
elif stage=="replace":
    original=Path.replace
    def publish(self, *args, **kw):
        if self.name=="metrics.tmp":
            raise OSError("replace")
        return original(self,*args,**kw)
    Path.replace=publish
else:
    original=Path.open
    def publish(self, *args, **kw):
        if self.name == ("manifest.tmp" if stage=="checkpoint" else "metrics.tmp"):
            raise OSError("temporary storage")
        return original(self,*args,**kw)
    Path.open=publish
"""
    files = isolated_cpu(case, generation(first[0], 4), code=1, setup=setup)
    if stage == "replace":
        stage = "save"
    result = check(case[1], case[0], files)
    assert result["status"] == "failed" and result["updates"] == count
    failure = result["failure"]
    assert failure["code"] == kind and failure["phase"] == stage
    assert failure["last_update"] == count
    assert failure["seq"] == len(read_steps(case[0])) + 1
    if stage in ("validation", "save"):
        assert failure["last_checkpoint"] == result["checkpoint"]["manifest_hash"]
    else:
        assert failure["last_checkpoint"] is None and "checkpoint" not in result
    assert ("model.json" in files) == (stage == "save")
    assert "metrics.tmp" not in files


def test_t17_mounted_generation_requires_the_matching_resume_contract(tmp_path, saved_cpu):
    binding, first = saved_cpu
    for kind in ("omitted", "train", "probe"):
        case = l3(tmp_path, binding, probe=kind == "probe")
        if kind == "omitted":
            case[2].pop("AIRM_GPU_SPEC")
        assert not isolated_cpu(case, generation(first[0], 4), code=2)
    ordinary = l3(tmp_path, binding)
    ordinary[2].pop("AIRM_GPU_SPEC")
    files = isolated_cpu(ordinary)
    assert "model.json" in files and "metrics.json" in files
