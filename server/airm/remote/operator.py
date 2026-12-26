"""One-time personal service setup. Only explicit, interactive actions may reach providers."""

import argparse
import getpass
import os
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .. import notices
from ..common import Problem, Record, digest, require
from ..db import Store, all_rows, control, one, private_directory
from ..files import atomic
from ..private import push_credentials
from . import desktop, provision, trial
from .bundle import Bundle, build
from .config import Trial, configured
from .deployment import Journal, Plan
from .provider import dry_run, login
from .targets import select, worker_accounts
from .workers import Worker

ACTIONS = (
    "install",
    "resume",
    "rotate",
    "rollback",
    "withdraw",
    "trial",
    "trial-resume",
    "trial-withdraw",
    "push-allow",
    "push-revoke",
)
GUIDANCE = {
    "push_keys_invalid": "기존 VAPID와 구독 보관 키를 확인하세요. 둘 다 없는 새 PC에서만 vapid-init을 사용하세요.",
    "vapid_contact": "운영자가 Apple과 공유할 수 있는 mailto: 연락처가 필요합니다.",
    "push_revoke_first": "기존 발송 설정과 구독을 먼저 push-revoke로 철회하세요.",
    "push_declined": "알림 설정을 변경하지 않았습니다.",
    "operator_tools": "운영용 gcloud와 잠금 파일의 Wrangler를 먼저 준비하세요.",
    "operator_browser": "기본 HTTPS 브라우저를 임시 환경에서 확인할 수 없어 로그인을 열지 않았습니다.",
    "operator_cli": "운영자 로그인 또는 도구 실행을 확인하세요. 개인 설정과 분리한 브라우저 로그인이 필요합니다.",
    "operator_permission": "프로젝트 조회 또는 게시 권한을 확인하세요. 결제 권한을 추가하지 마세요.",
    "operator_logout": "계정의 연결된 앱에서 일회 배포 권한 철회를 확인하세요.",
    "spark_required": "결제 연결이 없는 Firebase Hosting Spark만 지원합니다.",
    "free_required": "유료 구독이 없는 Workers Free 전용 계정인지 확인하세요.",
    "no_firebase_project": "전용 Firebase Spark 프로젝트를 준비한 후 다시 시작하세요.",
    "trial_account_scope": "Wrangler 승인 화면에서 전용 시험 계정 하나만 선택하세요. 기존 배포 회수에는 trial-withdraw를 사용하세요.",
    "no_workers_account": "Workers Free 전용 계정과 workers.dev 기본 주소를 먼저 준비하세요.",
    "dedicated_site_required": "다른 사이트가 없는 전용 기본 Hosting 프로젝트가 필요합니다.",
    "dedicated_worker_required": "다른 Worker가 없는 전용 계정이 필요합니다.",
    "different_service": "기록된 사이트·중계·서명자와 일치하지 않습니다.",
    "already_configured": "기존 설치가 있습니다. 상태를 확인한 뒤 재개 또는 철회하세요.",
    "already_running": "실행 중인 설치 또는 사설 접속을 확인하세요.",
    "initialize_first": "PC에서 최초 설정을 완료한 후 다시 시작하세요.",
    "trial_closed": "이미 종료한 시험입니다. 이 기록에서 다시 등록할 수 없습니다.",
    "trial_expired": "시험 기한이 지났습니다. 시험 철회를 실행하세요.",
    "remote_disabled": "긴급 차단 상태입니다. 재허용 범위를 확인하세요.",
    "installation_cancelled": "PC가 차단되거나 권한이 바뀌었습니다. 이번 배포를 철회하세요.",
    "publication_declined": "게시 동의를 받지 못했습니다.",
    "provider_unconfirmed": "사업자 응답을 확인하지 못했습니다. 상태 확인 후 같은 건으로 재개하거나 철회하세요.",
    "provider_rejected": "사업자 계정, 무료 프로젝트와 엔드포인트의 준비 상태를 확인하세요.",
    "withdrawal_unconfirmed": "회수를 확인하지 못한 자원이 있습니다. 같은 대상의 철회를 재개하세요.",
    "remote_quota": "무료 한도를 확인하세요. 유료 전환 없이 원격 사용을 멈춥니다.",
}


def example(output: Path):
    """Reproducible public inputs only. Discard the demonstration private key on return."""
    private_directory(output.parent, True)
    require(not output.exists(), "destination_exists")
    output.mkdir(mode=0o700)
    signer = Ed25519PrivateKey.generate()
    demo = build(
        "https://airm-sample.web.app", "wss://room.user-example.workers.dev", "0" * 32, local=False
    )
    demo.save(output / "release", signer)
    pub = signer.public_key().public_bytes_raw()
    atomic(output / "publisher.pub", pub)
    return verify(output, digest(pub))


def verify(output: Path, trust: str):
    private_directory(output)
    pub = (output / "publisher.pub").read_bytes()
    require(digest(pub) == trust, "untrusted_release", 403)
    bundle = Bundle.verify(output / "release", Ed25519PublicKey.from_public_bytes(pub), local=False)
    inventory = bundle.inventory()
    print("로컬 검증 완료 · 게시·계정 연결 없음")
    print("검증 공개키 SHA-256", trust)
    print(
        "정적 파일",
        len(bundle.public),
        "개 ·",
        inventory["public_bytes"],
        "바이트 · gzip",
        inventory["gzip_bytes"],
        "바이트 · 중계",
        dry_run(bundle),
        "바이트",
    )
    return inventory


def choose(title: str, values: list[str]) -> int:
    print(title, "전용 대상을 선택하세요.")
    for ix, value in enumerate(values, 1):
        require(
            value.isascii() and value.replace("-", "").isalnum(),
            "operator_listing",
        )
        print(ix, value)
    value = input("번호를 입력하세요. 취소하려면 Enter를 누르세요. ").strip()
    require(value.isdecimal() and 1 <= int(value) <= len(values), "publication_declined", 403)
    return int(value) - 1


def consent(message: str) -> bool:
    return input(message + " [y/N] ").strip().lower() == "y"


def summary(plan: Plan):
    print("앱·패스키 RP", plan.target.origin, "· 중계", plan.target.relay)
    print("현재 단계", plan.phase, "· 판본", plan.release)
    if plan.trial:
        print(
            "합성 자료 하나의 읽기 전용 시험 · 종료",
            datetime.fromtimestamp(plan.trial.until / 1000).astimezone().isoformat(),
        )
    else:
        print("개인용 상시 배포 · PC 관리에서 사용자가 별도로 허용한 프로젝트와 동작만 사용")


def approve(plan: Plan, inventory: Record, billing_read: bool) -> bool:
    summary(plan)
    print(
        "Firebase는 다음 주소에도 같은 공개 파일을 제공합니다.",
        f"https://{plan.target.project}.firebaseapp.com",
    )
    print("QR 등록과 패스키는 위의 web.app 주소에서만 동작합니다.")
    print(
        "공개 대상 · 전용 앱 HTML·JS·CSS·WASM·아이콘·서비스 워커·판본 정보",
        inventory["public_bytes"],
        "바이트와 Worker 한 개, SQLite 방 한 개",
    )
    print(
        "정적 앱 사업자는 요청 IP·시간·공개 힌트를, 중계 사업자는 접속 IP·시간·크기·별칭·암호문을 볼 수 있습니다."
    )
    print("이 PC 한 대만 등록합니다. 실계정 실행·푸시 발송·자동 시작은 별도 동의가 필요합니다.")
    print(
        "Google · 결제 연결 없음 · https://console.firebase.google.com/project/"
        + plan.target.project
        + "/usage"
    )
    print(
        "Cloudflare ·",
        "구독 없음" if billing_read else "구독 조회 권한 없음 · 운영자 직접 확인 필요",
        "· https://dash.cloudflare.com/" + plan.target.account,
    )
    print(
        "정적 전송 예산 250 MB/일과 7 GB/월 · Workers 및 방 각각 10만 요청/일 · 방 13,000 GB-s/일"
    )
    print(
        "서비스 이용 조건과 남은 무료 한도, 결제수단 미연결을 두 계정에서 확인하세요. 불명확하면 취소하세요."
    )
    if plan.trial:
        print(
            "시험 PC를 열 때만 로그인 비밀을 발급합니다. 재개하면 이전 시험 PC 로그인은 종료됩니다."
        )
    if plan.reactivate:
        print("이전 긴급 차단을 해제합니다. iPhone은 새로 등록해야 합니다.")
    if not consent(
        "전용 Hosting Spark와 Workers Free에서 결제 미연결·한도·이용 조건을 직접 확인했습니까?"
    ):
        return False
    if plan.trial:
        return consent("위 공개·PC 등록과 시험 종료 시 회수 범위에 동의하고 진행합니까?")
    return consent("운영자가 회수할 때까지 위 앱과 중계를 상시 공개하고 이 PC를 등록합니까?")


def journal_path(test: bool):
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return (base / ("airm-operator-test" if test else "airm-operator")).absolute()


def status():
    for test in (False, True):
        print("합성 시험" if test else "개인 서비스")
        journal = Journal(journal_path(test))
        if journal.path.exists():
            with journal.lock():
                plan = journal.read()
                if plan:
                    summary(plan)
                    continue
        print("로컬 배포 기록 없음")
    print("로컬 기록만 조회했습니다. 외부 공개 여부와 잔여량은 사업자에서 확인하세요.")


def _pause(store: Store):
    if not desktop.signal_pc(store, "pause"):
        return
    end = time.monotonic() + 25
    while True:
        try:
            with store.lock("private"):
                return
        except Problem as exc:
            if exc.code != "already_running" or time.monotonic() >= end:
                raise
            time.sleep(0.1)


def push_policy(journal: Journal, plan: Plan, *, allow: bool):
    """A local opt-in for this installed PC. This never starts the sender."""
    require(plan.phase == "ready" and not plan.trial, "not_installed", 409)
    store = Store.configured()
    require(store.path.exists(), "initialize_first", 409)
    cfg = configured(store)
    opts = cfg.options
    require(
        not opts.trial
        and opts.binding
        and opts.binding.signer == plan.signer
        and opts.binding.database == plan.database
        and opts.app.origin == plan.target.origin
        and opts.app.relay == plan.target.relay
        and opts.app.release == plan.release,
        "different_service",
        409,
    )
    print("대상 홈 앱", opts.app.origin, "· 이 PC에서만 적용합니다.")
    if allow:
        print("Apple에 운영자 연락처, 기기 구독 주소, 발송 시각과 크기가 전달될 수 있습니다.")
        print("실제 발송은 remote --send-push 실행과 홈 앱의 별도 동의가 필요합니다.")
        require(consent("이 판본의 원격 알림 발송 설정을 허용합니까?"), "push_declined", 403)
        contact = getpass.getpass("Apple에 알릴 운영자 연락처 (mailto: 형식) ").strip()
    else:
        require(
            consent("원격 발송 허용과 해당 홈 앱의 구독·미발송 알림을 철회합니까?"),
            "push_declined",
            403,
        )
        contact = None
    with provision.exclusive(store), store.tx(True) as db:
        require(
            journal.read() == plan and cfg.current() and control(db)["generation"] == plan.database,
            "deployment_changed",
            409,
        )
        devices = all_rows(
            db,
            "SELECT DISTINCT device_id FROM subscriptions JOIN remote_installations USING(device_id) "
            "WHERE subscriptions.state='active'",
        )
        if allow:
            one(
                db,
                "SELECT 1 FROM remote_control WHERE enabled=1 AND release=? AND origin=? AND pin=?",
                plan.release,
                opts.app.origin,
                opts.pin,
                code="remote_disabled",
                status=403,
            )
            require(not devices and not opts.allow_apple_push, "push_revoke_first", 409)
            push_credentials(store, contact or "")
        else:
            for item in devices:
                notices.disable(db, item["device_id"], "operator_revoked")
        updated = opts.model_copy(update={"allow_apple_push": allow, "vapid_contact": contact})
        atomic(store.root / "secrets" / provision.ACTIVE, updated.model_dump_json().encode())
    print("발송 설정 허용 완료 · 발송은 시작하지 않았습니다." if allow else "원격 알림 철회 완료")


def operate(
    journal: Journal,
    action: str,
    *,
    reactivate=False,
    trial_check: Callable[[Store, Trial, str], None] | None = None,
):
    # An attended, in-memory check may replace only a fresh synthetic trial console.
    require(trial_check is None or action == "trial", "trial_only", 403)
    previous = journal.read()
    test = action.startswith("trial")
    initial = action in ("install", "trial")
    removing = action in ("withdraw", "trial-withdraw")
    if initial:
        require(not previous or previous.phase == "retired", "already_configured", 409)
    elif not previous or previous.phase == "retired" or bool(previous.trial) != test:
        raise Problem(409, "not_installed")
    cutoff = None
    if trial_check is not None and previous:
        # One attended check per journal. A retired staging failure can only use the
        # original target and remaining time. Never restore a revoked local key.
        if not previous.trial or previous.tag:
            raise Problem(409, "trial_closed")
        previous.trial.check()
        cutoff = previous.trial.until
    if action in ("push-allow", "push-revoke"):
        assert previous
        return push_policy(journal, previous, allow=action == "push-allow")
    if test and not initial:
        assert previous and previous.trial
        store = trial.existing(journal.folder, previous.trial)
    else:
        store = Store.configured()
        if not test:
            require(store.path.exists(), "initialize_first", 409)
    if removing:
        assert previous
        summary(previous)
        require(
            consent("PC를 차단하고 해당 Worker·방과 이 앱의 배포를 회수합니까?"),
            "publication_declined",
            403,
        )
        journal.stop(store, previous)
        if previous.trial:
            trial.close(journal.folder, previous.trial)
        print("PC 차단 완료 · 외부 회수를 확인합니다.")
        with login(print) as auth:
            journal.withdraw(store, auth.for_project(previous.target.project), previous)
        print("회수 완료")
        return
    if previous and previous.trial and not initial:
        require(previous.phase != "withdraw", "deployment_closed", 409)
        previous.trial.check()
    print(
        "개인 서비스 준비 · 전용 Firebase Hosting Spark 기본 프로젝트와 Workers Free 계정이 필요합니다."
    )
    print(
        "처음 준비할 때만 https://console.firebase.google.com 과 https://dash.cloudflare.com 에서 무료 조건을 확인하세요."
    )
    print("기존 계정·프로젝트를 사용합니다. 새 프로젝트, 카드 등록, 유료 전환은 하지 않습니다.")
    require(
        consent("두 운영자 계정에 로그인하여 배포 대상과 무료 플랜을 확인합니까?"),
        "publication_declined",
        403,
    )
    print("결제 상태를 매번 새로 확인합니다. 조회 간격을 두므로 몇 분 걸릴 수 있습니다.")
    with login(print) as auth:
        if initial:
            target = select(auth, choose, trial=test)
        else:
            assert previous
            target = previous.target
            if test:
                require(
                    worker_accounts(auth, trial=True) == [target.account], "different_service", 409
                )
        if trial_check is not None and previous:
            require(previous.target == target, "different_service", 409)
        auth = auth.for_project(target.project)
        if initial:

            def allow_site():
                Worker(auth, target).current(set(), "")
                print("전용 Hosting 기본 사이트 없음 · 고정 앱 주소", target.origin)
                print(
                    "예약한 기본 주소는 철회 후에도 남습니다. 이 단계에서는 파일을 게시하지 않습니다."
                )
                return consent("두 계정의 무료 조건·결제 미연결을 확인하고 기본 주소를 준비합니까?")

            target.initial(auth, allow_site)
        scope = None
        if action == "trial":
            store, scope = trial.prepare(journal.folder, until=cutoff)
        elif previous and test:
            scope = previous.trial
        try:
            if initial:
                plan = journal.prepare(store, target, trial=scope, reactivate=reactivate)
            elif action in ("rotate", "rollback"):
                plan = journal.prepare(store, target, action=action, reactivate=reactivate)
            else:
                assert previous
                plan = previous
                require(plan.phase != "ready" or test, "already_configured", 409)

            def consent_to_plan(item: Plan, inventory: Record, billing_read: bool):
                if not approve(item, inventory, billing_read):
                    return False
                if item.previous:
                    _pause(store)
                return True

            journal.publish(store, auth, plan, consent_to_plan)
            print("두 서비스와 PC 등록 확인 완료 · PC 관리 → 내 iPhone 연결")
            if scope:
                if trial_check is not None:
                    trial_check(store, scope, trial.console(journal.folder, scope))
                    return
                password = trial.console(journal.folder, scope)
                print("시험 PC 로그인 비밀 (이번 한 번만 표시)", password, flush=True)
                del password
                print("종료하려면 Ctrl+C 또는 PC의 원격 긴급 차단을 사용하세요.")
                desktop.start(store, until=scope.until, port=0)
            else:
                desktop.signal_pc(store, "retry")
                print("PC가 꺼져 있으면 AIRM PC를 여세요. 계정별 사용량을 확인하세요.")
        finally:
            if scope:
                active = journal.read()
                if active and active.trial == scope and active.phase != "retired":
                    journal.stop(store, active)
                    trial.close(journal.folder, scope)
                    journal.withdraw(store, auth, active)
                    print("시험 연결·기기·키·방·배포 회수 확인 완료")
                else:
                    trial.close(journal.folder, scope)
                    (journal.folder / "secrets" / "publisher.key").unlink(missing_ok=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="airm-operator", description="개인 서비스 준비")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")
    commands.add_parser("example").add_argument("output", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("output", type=Path)
    check.add_argument("--trusted-sha256", required=True)
    for action in ACTIONS:
        cmd = commands.add_parser(action)
        if action in ("install", "rotate", "rollback"):
            cmd.add_argument("--reactivate", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "example":
            example(args.output.absolute())
        elif args.action == "verify":
            verify(args.output.absolute(), args.trusted_sha256)
        elif args.action == "status":
            status()
        else:
            require(
                sys.stdin.isatty() and sys.stdout.isatty(), "interactive_operator_required", 403
            )
            with Journal(journal_path(args.action.startswith("trial"))).lock() as journal:
                operate(journal, args.action, reactivate=getattr(args, "reactivate", False))
    except Problem as exc:
        parser.error(GUIDANCE.get(exc.code, "현재 단계를 확인하세요.") + " (" + exc.code + ")")
    except KeyboardInterrupt, EOFError:
        print("작업 종료 · status에서 회수 여부를 확인하세요.")
    except ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError:
        parser.error(
            "설정·서명·도구와 응답을 확인하세요. 완료가 불명확하면 같은 건의 상태를 먼저 조회하세요."
        )


if __name__ == "__main__":
    main()
