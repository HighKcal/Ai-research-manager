"""Manual B4 diagnostic. Never collected by pytest. No background retries after this exits."""

import argparse
import os
import shutil
import time
from pathlib import Path

from airm import devices, occupancy, units
from airm.catalog import Evaluation, Specification, register_root
from airm.common import PLATFORM, Problem, Record, decode, encode, require
from airm.jobs import TERMINAL, run_row, slot
from airm.scheduler import Scheduler
from airm.secrets import create_secret
from airm.worker import exclusive_worker
from tests import desktop_trial
from tests.support import Lab, integration_turn, make_lab


def target() -> str:
    import pynvml as nv

    nv.nvmlInit()
    try:
        require(nv.nvmlDeviceGetCount() == 1, "single_device_required")
        device = nv.nvmlDeviceGetHandleByIndex(0)
        require(nv.nvmlDeviceGetName(device) == "NVIDIA GeForce RTX 5060 Ti", "target_mismatch")
        return nv.nvmlDeviceGetUUID(device)
    finally:
        nv.nvmlShutdown()


def create_pair(lab: Lab, uuid: str) -> list[str]:
    home = lab.path / "source"
    home.mkdir()
    shutil.copyfile(PLATFORM / "configs/gpu_check.py", home / "gpu_check.py")
    config = Specification(
        name="GPU diagnostic",
        root=str(home),
        gpu_uuid=uuid,
        files=["gpu_check.py"],
        entry="gpu_check.py",
        evaluation=Evaluation(
            metric="verified_bytes",
            unit="bytes",
            denominator=16,
            aggregation="count",
            source="measured",
            direction="higher",
        ),
        required_outputs=["observations.jsonl"],
    )
    p = lab.pc.register(register_root(lab.store, config))
    version = lab.pc.revision(p)
    project = lab.pc.view(p)["project"]
    keys = lab.pc.post(
        f"/projects/{p}/batches",
        project["version"],
        title="B4",
        conditions=[
            {
                "revision_id": version,
                "name": f"fill {i}",
                "seed": i,
                "device": "gpu",
                "parameters": {},
                "form_version": 1,
                "baseline": 1,
            }
            for i in (1, 2)
        ],
        scope_hash=project["scope_hash"],
    )["run_ids"]
    create_secret(
        lab.store.root / "secrets/gpu-test", encode({"gpu_uuid": uuid, "run_ids": keys}).encode()
    )
    return keys


def inspect_results(lab: Lab, keys: list[str]):
    require(len(keys) == len(set(keys)) == 2, "diagnostic_pair")
    previous = -1
    for key in keys:
        r = lab.pc.get("/runs/" + key)
        print(key[:8], r["state"], r["reason"], r["collection"], len(r["resources"]))
        require(
            r["state"] == "succeeded"
            and r["collection"] == "valid"
            and r["exit_code"] == 0
            and r["consumed_at"]
            and r["released_at"]
            and r["unit_result"]["InvocationID"] == r["invocation"]
            and r["metrics"]["source"] == "measured"
            and r["metrics"]["value"] == 16,
            "diagnostic_failed",
        )
        samples = r["resources"]
        require(
            any(
                r["started_ns"] <= s["mono_ns"] <= r["ended_ns"]
                and s["gpu"]["run_vram_bytes"].get(str(r["pid"]))
                for s in samples
            )
            and all(
                s["run_id"] == key
                and not s["errors"]
                and s["gpu"]["uuid"] == r["plan"]["gpu_uuid"]
                and set(s["gpu"]["run_vram_bytes"]) <= {str(r["pid"])}
                for s in samples
            ),
            "samples",
        )
        folder = lab.store.root / "runs" / key / "out"
        lines = [decode(line) for line in (folder / "observations.jsonl").read_text().splitlines()]
        start = decode((folder.parent / "start.json").read_bytes())
        end = decode((folder.parent / "end.json").read_bytes())
        require(
            [e["event"] for e in lines] == ["start", "end"]
            and all(e["run_id"] == key and e["boot"] == r["boot"] for e in [*lines, start, end])
            and all(e["pid"] == r["ns_pid"] for e in lines)
            and start["invocation"] == end["invocation"] == r["invocation"]
            and start["pid"] == r["pid"]
            and end["exit_code"] == 0
            and previous
            <= start["started_ns"]
            <= lines[0]["ns"]
            < lines[1]["ns"]
            <= end["ended_ns"],
            "overlap_or_duplicate",
        )
        previous = end["ended_ns"]
        print(
            "verified",
            16,
            "bytes",
            "duration ms",
            (previous - lines[0]["ns"]) // 10**6,
            "per-run VRAM samples",
            sum(bool(s["gpu"]["run_vram_bytes"]) for s in samples),
        )
    with lab.store.tx() as db:
        require(slot(db)["run_id"] is None, "slot_not_released")


def research_status(plan: Record, data: Record) -> str:
    """Use the same reading and admission logic as an unrestricted research run."""
    default = plan | {"min_vram_mib": 0, "research": {"sharing": "available"}}
    try:
        warnings: list[str] = occupancy.Admission(default).review(data)["warnings"]
    except Problem as exc:
        return "보류 · " + exc.code
    labels = {
        "gpu_coexistence": "다른 앱 사용 중",
        "low_vram": "여유 VRAM 적음",
        "gpu_pressure": "사용률 높음",
        "gpu_telemetry": "사용률 또는 온도 미확인",
    }
    if warnings:
        return "장치 조건 충족 · 경고 · " + ", ".join(labels.get(w, w) for w in warnings)
    return "장치 조건 충족"


def check(directory: Path | None, *, desktop: Path | None = None, explain: bool = False) -> int:
    import pynvml as nv

    require(not explain or (directory is None and desktop is None), "read_only")
    try:
        uuid = target()
    except (nv.NVMLError, Problem) as exc:
        reason = exc.code if isinstance(exc, Problem) else "probe_error"
        print(reason, "· 대상 GPU 한 장을 확인할 수 없습니다.")
        return 2
    plan = {"device": "gpu", "gpu_uuid": uuid, "min_vram_mib": 512}
    data = devices.probe(plan, graphics=True) if explain else devices.probe(plan)
    if data["state"] in {"absent", "probe_error"}:
        print(data["state"], "· GPU 계산 점유와 여유 메모리를 확인할 수 없습니다.")
        return 2
    load = data.get("utilization_percent")
    print(
        data["name"],
        data["driver"],
        data["total_bytes"] // 2**20,
        "MiB",
        "free MiB",
        data["free_bytes"] // 2**20,
        "compute",
        len(data["compute"]),
        data["state"],
        "· GPU 전체 사용률",
        f"{load}%" if load is not None else "미확인",
    )
    consent = None
    if explain:
        shared = len(set(data["compute"]).intersection(data["graphics"]))
        print(
            f"계산과 그래픽 양쪽에 표시된 프로세스 {shared}개 · "
            f"계산에만 표시된 프로세스 {len(data['compute']) - shared}개"
        )
        print("전체 사용률만으로 개별 프로그램의 연산 여부를 판단할 수 없습니다.")
        print("GPU 점유는 AIRM 기동과 독립적인 CPU 작업을 막지 않습니다.")
    if directory is None:
        print("일반 연구 기본값 ·", research_status(plan, data))
        print("실제 시작 전에 선택한 여유 VRAM·공유 설정과 AIRM 단일 슬롯을 다시 확인합니다.")
    if desktop is not None:
        require(directory is not None, "private_directory")
        consent = desktop_trial.preflight(desktop, "b4", uuid)
    elif data["state"] == "busy":
        print("기본 진단과 고정 합성 시험은 계산 프로세스 0개가 필요합니다.")
    if not directory or (not consent and data["state"] != "idle"):
        return 0 if not directory else 2
    with integration_turn(0), exclusive_worker():
        require(not units.units(), "unattributed_service")
        require(
            directory.is_absolute()
            and directory.resolve() == directory
            and not directory.is_relative_to(PLATFORM),
            "private_directory",
        )
        directory.mkdir(mode=0o700)
        lab = make_lab(directory)
        scheduler = Scheduler(lab.store)
        keys = create_pair(lab, uuid)
        try:
            with desktop_trial.issue(lab.store, keys, consent, "b4"):
                until = time.monotonic() + 60
                while time.monotonic() < until:
                    scheduler.tick()
                    with lab.store.tx() as db:
                        rows = [run_row(db, k) for k in keys]
                    if all(r["state"] in TERMINAL for r in rows):
                        require(scheduler.clear_services(), "unattributed_service")
                        inspect_results(lab, keys)
                        desktop_trial.verify(lab, keys, consent, "b4")
                        return 0
                    if any(r["state"] == "held" for r in rows):
                        print("held", [r["reason"] for r in rows])
                        return 2
                    time.sleep(0.2)
                return 3
        finally:
            (lab.store.root / "secrets" / "gpu-test").unlink(missing_ok=True)
            for key in keys:
                r = lab.pc.get("/runs/" + key)
                if r["state"] in ("queued", "held"):
                    lab.pc.post("/runs/" + key + "/cancel", r["version"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-two-in", type=Path, metavar="NEW_PRIVATE_DIRECTORY")
    mode.add_argument(
        "--explain", action="store_true", help="read-only aggregate compute and graphics counts"
    )
    parser.add_argument(
        "--desktop-trial", type=Path, help="separate, single-use local hardware approval"
    )
    args = parser.parse_args()
    if args.desktop_trial is not None and args.run_two_in is None:
        parser.error("--desktop-trial requires --run-two-in")
    raise SystemExit(check(args.run_two_in, desktop=args.desktop_trial, explain=args.explain))
