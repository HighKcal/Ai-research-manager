"""Operator-only commands. No service listens beyond the loopback interface."""

import argparse
import os
import signal
import sqlite3
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from pydantic import ValidationError

from .access import Boundary, create_device
from .api import build
from .catalog import Specification, register_root
from .common import Problem, decode, encode, require
from .db import Store, one


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="python -m airm")
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("init")
    work = commands.add_parser("worker")
    work.add_argument(
        "--cuda-batch", metavar="ID", help="allow only this registered pair of synthetic CUDA runs"
    )
    work.add_argument(
        "--codex", action="store_true", help="require a PC permit and an isolated managed login"
    )
    work.add_argument(
        "--user-service",
        action="store_true",
        help="pair the local actor with a transient user queue service",
    )
    commands.add_parser("codex-check").add_argument("--user-service", action="store_true")
    commands.add_parser("codex-account", help="local masked hints for the dedicated login")
    commands.add_parser("codex-status", help="review the PC scope, counters and sealed trial")
    commands.add_parser("codex-disable", help="disable new attempts without deleting the login")
    enable = commands.add_parser("codex-enable", help="enable just the reviewed PC scope")
    enable.add_argument("--scope", required=True)
    draft = commands.add_parser("codex-trial", help="write a disabled local trial draft")
    project = commands.add_parser("codex-project", help="draft a scope from a verified trial")
    project.add_argument("--scope", required=True)
    for command in (draft, project):
        command.add_argument("--project-id", required=True)
        command.add_argument("--revision-id", required=True)
        command.add_argument("--expires-at", type=int, required=True, help="Unix milliseconds")
        command.add_argument("--max-tasks", type=int, default=8, required=command is project)
        command.add_argument("--max-requests", type=int, default=24, required=command is project)
    draft.add_argument("--target", required=True)
    draft.add_argument("--model", required=True)
    draft.add_argument("--replace-disabled", metavar="SCOPE")
    caption = draft.add_mutually_exclusive_group(required=True)
    caption.add_argument("--workspace-name")
    caption.add_argument("--unnamed-workspace", action="store_true")
    commands.add_parser("proxy-check")
    commands.add_parser("vapid-init")
    commands.add_parser("private").add_argument(
        "--send-push", action="store_true", help="require separate Apple delivery consent"
    )
    remote = commands.add_parser("remote", help="outbound encrypted iPhone connection")
    remote.add_argument("--rehearsal", action="store_true", help="loopback rehearsal only")
    remote.add_argument(
        "--send-push", action="store_true", help="require separate Apple delivery consent"
    )
    commands.add_parser("migrate").add_argument("--backup-to", type=Path)
    commands.add_parser("backup").add_argument("destination", type=Path)
    commands.add_parser("verify-backup").add_argument("archive", type=Path)
    commands.add_parser("device").add_argument("name")
    commands.add_parser("allow").add_argument("spec", type=Path)
    commands.add_parser("serve").add_argument("--port", type=int, default=8741)
    options = parser.parse_args()
    store = Store.configured()
    try:
        if options.command == "init":
            require(not store.path.exists(), "already_initialized")
            store.initialize()
            with store.lock("maintenance", shared=True), store.tx(True) as db:
                require(
                    not one(db, "SELECT count(*) AS n FROM devices")["n"], "already_initialized"
                )
                _, password = create_device(db, "admin", "PC")
            print("PC 로그인 비밀 (이번 한 번만 표시)", password)
        elif options.command in ("migrate", "backup", "verify-backup"):
            from .archive import offline, verify

            if options.command == "verify-backup":
                print(encode(verify(options.archive)))
            elif options.command == "backup":
                print(encode(offline(store, options.destination)))
            else:
                print(encode(offline(store, options.backup_to, migrate=True)))
        elif options.command == "device":
            require(0 < len(options.name.strip()) <= 64, "invalid_name")
            with store.lock("maintenance", shared=True), store.tx(True) as db:
                _, password = create_device(db, "mobile", options.name.strip())
            print("기기 로그인 비밀 (이번 한 번만 표시)", password)
        elif options.command == "allow":
            spec = Specification.model_validate(decode(options.spec.read_text()))
            with store.lock("maintenance", shared=True):
                print("등록 후보", register_root(store, spec))
        elif options.command == "worker":
            from .worker import run

            run(
                store,
                codex=options.codex,
                cuda_batch=options.cuda_batch,
                user_service=options.user_service,
            )
            # uv can forward Ctrl+C again after the whole group handled it.
            # Keep that late signal from interrupting interpreter teardown.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        elif options.command.startswith("codex-") and options.command != "codex-check":
            from . import codex_account

            if options.command == "codex-account":
                print(encode(codex_account.inspect(store).public()))
            elif options.command == "codex-status":
                with store.lock("maintenance", shared=True):
                    print(encode(codex_account.preview(store)))
            else:
                with store.lock("maintenance", shared=True), store.lock("codex-settings"):
                    if options.command == "codex-disable":
                        codex_account.disable(store)
                        print("전송 꺼짐 · 이미 시도한 요청의 상태와 작업자 종료를 확인하세요")
                        return
                    with store.lock("worker"):
                        if options.command == "codex-enable":
                            codex_account.enable(store, options.scope)
                            print("전송 범위 설정 완료 · 실제 작업자는 별도로 시작하세요")
                            return
                        args = vars(options).copy()
                        args.pop("command")
                        if options.command == "codex-trial":
                            args.pop("unnamed_workspace")
                            codex_account.draft(store, **args)
                        else:
                            codex_account.project_draft(store, **args)
                        print("전용 설정 초안 저장 · 실제 기동과 전송 꺼짐")
        elif options.command == "codex-check":
            from .codex_isolation import check_isolation, report
            from .user_service import check_service

            with store.lock("maintenance", shared=True):
                try:
                    if options.user_service:
                        check_service(store)
                    else:
                        check_isolation(store)
                except Problem as exc:
                    report(store, exc.code)
                    raise
                report(store, "ok")
            print(
                "offline sandbox OK" + (" · paired user service OK" if options.user_service else "")
            )
        elif options.command == "vapid-init":
            from .private import generate_keys

            generate_keys(store)
            print("푸시 키 생성 완료 · 발송은 별도로 허용해야 합니다")
        elif options.command == "private":
            from .private import configured, serve

            policy, transport = configured(store, options.send_push)
            if options.send_push:
                host = urlsplit(policy.origin).hostname
                require(host and not host.endswith(".invalid"), "test_origin", 403)
            serve(policy, transport)
        elif options.command == "remote":
            try:
                from .remote.service import serve as outbound
            except ImportError:
                raise Problem(503, "remote_build_required") from None
            outbound(store, options.rehearsal, options.send_push)
        elif options.command == "proxy-check":
            from .private import TEST_ORIGIN, serve

            serve(Boundary(store, TEST_ORIGIN, True))
        elif options.command == "serve":
            require(1024 <= options.port <= 65535, "port")
            with store.lock("maintenance", shared=True), store.lock("api"):
                with store.tx():
                    pass
                boundary = Boundary(store, f"http://127.0.0.1:{options.port}")
                uvicorn.run(
                    build(boundary),
                    host="127.0.0.1",
                    port=options.port,
                    proxy_headers=False,
                    access_log=False,
                    server_header=False,
                )
    except Problem as exc:
        parser.error(exc.code)
    except ValidationError, ValueError, OSError, sqlite3.Error, KeyError, TypeError:
        parser.error("설정과 파일 권한을 확인하세요")


if __name__ == "__main__":
    main()
