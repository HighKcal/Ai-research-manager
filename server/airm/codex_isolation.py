"""An opt-in App Server lives in a separate home with exactly one model relay."""

import hashlib
import os
import select
import socket
import subprocess
import tempfile
from pathlib import Path

from .codex_account import credential
from .common import Problem, decode, encode, require
from .db import Store
from .files import atomic
from .isolate import PYTHON, RUNTIME
from .live import Active, Permit, load_permit
from .model_relay import BASE, limit_offers, relay_address, validate
from .protocol import VERSION, Scope, managed_requirements
from .relay_tls import loopback_tls
from .secrets import local_file

CLI = Path("/usr/lib/chatgpt/resources/codex")
PEER = "/usr/libexec/airm/codex"
CLI_HASH = "80b151d2cfd5870be61ffc168c2b001fa34cd10ed6421e3416f9bb70e82e2ceb"
PROBE_MODEL = "gpt-isolation-probe"
PROBE_ID = "00000000-0000-4000-8000-000000000000"


def configuration(model: str, workspace_id: str, *, catalog: bool = False) -> str:
    source = 'model_catalog_json = "/state/models.json"\n' if catalog else ""
    return (
        source
        + f'''model = {encode(model)}
model_provider = "airm"
chatgpt_base_url = "{BASE}/backend-api"
forced_login_method = "chatgpt"
forced_chatgpt_workspace_id = {encode(workspace_id)}
cli_auth_credentials_store = "file"
web_search = "disabled"
developer_instructions = "AIRM uses Codex file-change approvals. To propose an edit at the user's request, use the provided apply_patch tool. The workspace is read-only until Codex obtains approval for the exact change. Do not assume approval or use any alternative write method. Stop on rejection."
approval_policy = "on-request"
approvals_reviewer = "user"
default_permissions = "airm"
check_for_update_on_startup = false
[model_providers.airm]
name = "AIRM local model relay"
base_url = "{BASE}/backend-api/codex"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
[analytics]
enabled = false
[shell_environment_policy]
inherit = "none"
set = {{ PATH = "/usr/bin" }}
[permissions.airm.filesystem]
":root" = "deny"
":minimal" = "read"
"/work" = "read"
"/state" = "deny"
"/model.sock" = "deny"
"/lease" = "deny"
"/tmp" = "deny"
[permissions.airm.network]
enabled = false
[agents]
enabled = false
[features]
shell_tool = false
shell_snapshot = false
hooks = false
apps = false
plugins = false
memories = false
enable_request_compression = false
browser_use = false
computer_use = false
image_generation = false
code_mode_host = false
guardian_approval = false
'''
    )


def check_binary():
    try:
        with CLI.open("rb") as f:
            require(
                CLI.resolve() == CLI
                and not os.fstat(f.fileno()).st_mode & 0o022
                and hashlib.file_digest(f, "sha256").hexdigest() == CLI_HASH,
                "codex_binary",
                403,
            )
    except OSError:
        raise Problem(403, "codex_binary") from None


def base(
    work: Path, cwd: str, config: Path, auth: Path, relay: Path, *, lease: Path | None = None
) -> list[str]:
    # config.parent is always a fresh private TemporaryDirectory. The empty mount
    # point lives only until the peer/validation resources are closed.
    root = tempfile.mkdtemp(dir=config.parent)
    bindings = [(item, item) for item in (*RUNTIME, "/usr/bin/bwrap", "/usr/bin/setpriv")]
    bindings.extend(
        [
            (str(CLI), PEER),
            (str(Path(__file__).with_name("bridge.py")), "/bridge.py"),
            (str(config), "/state/config.toml"),
            (str(auth), "/state/auth.json"),
            (str(relay), "/model.sock"),
        ]
    )
    ca = config.parent / "relay-ca.pem"
    if ca.is_file():
        bindings.append((str(ca), "/state/relay-ca.pem"))
    catalog = config.parent / "models.json"
    if catalog.is_file():
        bindings.append((str(catalog), "/state/models.json"))
    if lease:
        bindings.append((str(lease), "/lease"))
    return [
        PYTHON,
        "-ISB",
        str(Path(__file__).with_name("codex_namespace.py")),
        str(os.getpid()),
        str(lease) if lease else "",
        root,
        str(work),
        cwd,
        encode(bindings),
    ]


def bridged(*args: str) -> list[str]:
    return [PYTHON, "-ISu", "/bridge.py", PEER, *args]


def direct_catalog(raw: bytes, model: str) -> bytes:
    """Use only the exact bundled model, with direct tools and no experimental hosts."""
    selected = [m for m in decode(raw)["models"] if m["slug"] == model]
    require(
        len(selected) == 1
        and selected[0].get("apply_patch_tool_type") in ("freeform", "function")
        and selected[0].get("use_responses_lite") is True,
        "codex_catalog",
        403,
    )
    entry = {**selected[0], "tool_mode": "direct", "experimental_supported_tools": []}
    return encode({"models": [entry]}).encode()


def check_offers(raw: bytes, model: str):
    wire = decode(raw)
    require(isinstance(wire, list) and wire, "codex_catalog", 403)
    # Debug prompt-input includes annotations the HTTP client omits.
    # Never remove these from network requests to make validation pass.
    for item in wire:
        require(isinstance(item, dict), "codex_catalog", 403)
        item.pop("internal_chat_message_metadata_passthrough", None)
    request = limit_offers(
        encode({"model": model, "input": wire, "store": False, "stream": True}).encode()
    )
    validate(request, model)
    tools = decode(request)["input"][0].get("tools", [])
    require(
        any(
            t.get("name") == "functions"
            and any(tool.get("name") == "apply_patch" for tool in t.get("tools", []))
            for t in tools
        ),
        "codex_catalog",
        403,
    )


def check_isolation(store: Store, permit: Permit | None = None) -> bytes | None:
    """Offline CLI sandbox only. The canary is synthetic. No login, model or App Server."""
    check_binary()
    with (
        tempfile.TemporaryDirectory(dir=store.root / "secrets") as folder,
        socket.socket(socket.AF_UNIX) as sink,
    ):
        path = Path(folder)
        work = path / "work"
        work.mkdir()
        (work / "line.txt").write_text("first\n")
        auth = path / "auth.json"
        auth.write_text('{"canary":true}')
        config = path / "config.toml"
        config.write_text(
            configuration(
                permit.model if permit else PROBE_MODEL, permit.workspace_id if permit else PROBE_ID
            )
        )
        relay = path / "mock.sock"
        atomic(path / "relay-ca.pem", loopback_tls()[1])
        with relay_address(relay) as address:
            sink.bind(address)
        sink.listen(1)
        lease = path / "lease"
        lease.touch(mode=0o600)
        outer = base(work, "/work", config, auth, relay, lease=lease)
        parent = """import socket,os
from pathlib import Path
assert socket.if_nameindex()==[(1,'lo')] and os.getpid()==1 and os.getuid()!=0
status=dict(line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
assert int(status["NoNewPrivs"])==1
assert all(int(status[k],16)==0 for k in ("CapInh","CapPrm","CapEff","CapBnd","CapAmb"))
assert not any(Path(n).exists() for n in ('/home','/run','/sys','/etc','/airm.sqlite3'))
assert not list(Path('/dev').glob('nvidia*'))
assert Path('/state/auth.json').read_text()=='{"canary":true}'
assert os.environ['CODEX_CA_CERTIFICATE']=='/state/relay-ca.pem'
assert not os.access('/state/relay-ca.pem', os.W_OK)
assert Path('/work/line.txt').read_text()=='first\\n'
assert Path('/model.sock').is_socket() and os.access('/work/line.txt',os.W_OK)
assert all(not os.access(p,os.W_OK) for p in ('/','/usr','/state/auth.json','/state/config.toml','/usr/bin/bwrap'))
assert 'OUTER_SECRET' not in os.environ and os.environ['CODEX_HOME']=='/state'
with socket.socket() as listener:
    listener.bind(('127.0.0.1',18453))
print('ok')
"""
        tool = """from pathlib import Path
import errno, socket, os
assert Path('/work/line.txt').read_text()=='first\\n'
assert not os.access('/work/line.txt',os.W_OK)
assert not any(os.access(n,os.R_OK) for n in (
    '/dev/nvidia0','/state/auth.json','/state/relay-ca.pem','/lease','/model.sock','/state/config.toml','/proc/1/root/state/auth.json'))
assert 'OUTER_SECRET' not in os.environ
for name,flags in [('/work/line.txt',os.O_WRONLY),('/work/new',os.O_CREAT|os.O_EXCL|os.O_WRONLY),
                   ('/state/auth.json',os.O_RDONLY),('/proc/1/root/state/auth.json',os.O_RDONLY)]:
    try:
        os.close(os.open(name,flags))
    except OSError as exc:
        assert exc.errno in (errno.EPERM,errno.EACCES,errno.EROFS,errno.ENOENT)
    else:
        raise AssertionError()
for family,target,codes in [
    (socket.AF_INET,('127.0.0.1',18453),(errno.EPERM,errno.EACCES)),
    (socket.AF_UNIX,'/model.sock',(errno.EPERM,errno.EACCES,errno.ENOENT))
]:
    try:
        with socket.socket(family) as sock:
            sock.settimeout(1)
            sock.connect(target)
    except OSError as exc:
        assert exc.errno in codes
    else:
        raise AssertionError()
print('ok')
"""
        catalog = None
        for args, reason in [
            ([PYTHON, "-ISc", parent], "codex_outer_isolation"),
            *([([PEER, "debug", "models", "--bundled"], "codex_catalog")] if permit else []),
            # Validation-only subcommand. No server, login, transport or model call.
            (
                [PEER, "app-server", "--print-startup-config", "--strict-config"],
                "codex_config_mismatch",
            ),
            *([([PEER, "debug", "prompt-input", "offline"], "codex_catalog")] if permit else []),
            (
                bridged("sandbox", "-P", "airm", "--", PYTHON, "-ISc", tool),
                "codex_tool_isolation",
            ),
            (bridged("sandbox", "--", PYTHON, "-ISc", tool), "codex_tool_isolation"),
        ]:
            try:
                p = subprocess.run(
                    [*outer, *args],
                    cwd="/",
                    env={"OUTER_SECRET": "fixture"},
                    timeout=12,
                    check=False,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                )
                if (
                    reason == "codex_outer_isolation"
                    and p.returncode
                    and p.stderr.startswith(b"unshare:")
                ):
                    raise Problem(403, "codex_namespace_denied")
                require(p.returncode == 0, reason, 403)
                require(not select.select([sink], [], [], 0)[0], reason, 403)
                require(
                    (work / "line.txt").read_bytes() == b"first\n" and not (work / "new").exists(),
                    reason,
                    403,
                )
                if reason == "codex_catalog" and permit:
                    if args[-1] == "--bundled":
                        catalog = direct_catalog(p.stdout, permit.model)
                        atomic(path / "models.json", catalog)
                        config.write_text(
                            configuration(permit.model, permit.workspace_id, catalog=True)
                        )
                        outer = base(work, "/work", config, auth, relay, lease=lease)
                    else:
                        check_offers(p.stdout, permit.model)
                elif reason == "codex_config_mismatch":
                    result = decode(p.stdout)
                    require(
                        isinstance(result, dict)
                        and result.get("appServerVersion") == VERSION
                        and managed_requirements(result.get("configRequirements")),
                        reason,
                        403,
                    )
                else:
                    require(p.stdout == b"ok\n", reason, 403)
            except (
                subprocess.SubprocessError,
                OSError,
                ValueError,
                RecursionError,
                KeyError,
                TypeError,
            ):
                raise Problem(403, reason) from None
        return catalog


def check_report(store: Store) -> str | None:
    try:
        reason = local_file(store, "codex-check", 64).decode()
        if reason in {
            "codex_tool_isolation",
            "codex_outer_isolation",
            "codex_namespace_denied",
            "worker_service",
            "worker_service_stop",
            "codex_login_required",
            "account_mismatch",
            "codex_config_mismatch",
            "codex_catalog",
            "codex_relay_tls",
            "codex_binary",
            "codex_config",
            "codex_unverified",
            "codex_expired",
        }:
            return reason
    except OSError, ValueError, Problem:
        pass
    return None


def report(store: Store, reason: str):
    atomic(store.root / "secrets" / "codex-check", reason.encode())


def authorize(store: Store) -> Active:
    try:
        active = prepare(store)
    except Problem as exc:
        report(store, exc.code)
        raise
    report(store, "ok")
    return active


def prepare(store: Store) -> Active:
    permit = load_permit(store)
    with store.tx() as db:
        permit.check(db)
    catalog = check_isolation(store, permit)
    credential(store, permit)
    return Active(store, permit, catalog)


def command(
    active: Active, work: Path, scope: Scope, folder: Path, relay: Path, lease: Path
) -> list[str]:
    check_binary()
    config = folder / "config.toml"
    require((folder / "relay-ca.pem").is_file(), "codex_relay_tls", 403)
    if not active.catalog:
        raise Problem(403, "codex_catalog")
    atomic(folder / "models.json", active.catalog)
    config.write_text(configuration(scope.model, active.permit.workspace_id, catalog=True))
    return [
        *base(work, scope.cwd, config, credential(active.store, active.permit), relay, lease=lease),
        *bridged("app-server", "--strict-config", "--stdio"),
    ]
