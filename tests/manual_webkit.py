"""Additional Ubuntu WebKit tests. Run this file explicitly with the isolated tools in VALIDATION.

The actual WebKit page, service worker, cookie and HTTP boundary are exercised over
nginx. Playwright exposes worker targets only in Chrome here. WebKit gets the message
or URL at the page boundary, never a real push. Both suites use the same assertions.
"""

import os
import shlex
from contextlib import contextmanager
from pathlib import Path

import pytest
from private_tls import HOST, nginx_config, temporary_identity
from test_phone_https import authenticated_phone
from test_phone_https import test_cold_notification_offline_and_expired_session as test_cold_link
from test_phone_https import (
    test_cold_reconnect_before_private_route_is_ready as test_early_online,
)
from test_phone_https import test_denial_offline_and_local_unsubscribe as test_denial
from test_phone_https import test_gone_then_reopt_in_and_lost_device as test_lost_device
from test_phone_https import (
    test_prior_origin_requires_explicit_server_revocation as test_origin_change,
)
from test_phone_https import test_private_review_from_encrypted_hint as test_review_message
from test_phone_https import test_subscription_change_cancels_an_older_prompt as test_stale_prompt
from test_phone_https import (
    test_subscription_survives_unrelated_project_refresh as test_prompt_refresh,
)

from tests.private_service import TEST_ORIGINS

__all__ = [
    "test_cold_link",
    "test_denial",
    "test_early_online",
    "test_lost_device",
    "test_origin_change",
    "test_prompt_refresh",
    "test_review_message",
    "test_stale_prompt",
]

# Everything below runs inside a fresh mount/PID/network namespace. nginx must
# not inherit Playwright's inspector pipes. No trust store or host name on the
# PC changes, and closing the browser destroys this namespace.
ENTRY = """#!/bin/bash
set -eu
umask 077
mkdir /tmp/nginx /tmp/runtime /tmp/home
cp /fixture/*.conf /tmp/nginx/
/nginx -e stderr -p /tmp/nginx/ -c nginx.conf -t >&2
/nginx -e stderr -p /tmp/nginx/ -c nginx.conf 3>&- 4>&- </dev/null >&2 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || :; wait "$server" || :' EXIT
/usr/bin/python3 -ISc '
import socket,ssl,time
assert socket.if_nameindex()==[(1,"lo")]
host="phone.airm.invalid"
for _ in range(100):
    try:
        client=socket.create_connection((host,8443),timeout=2)
        break
    except ConnectionRefusedError:
        time.sleep(.03)
else:
    raise RuntimeError("local test proxy unavailable")
with client:
    assert client.getpeername()[0]=="127.0.0.1"
    ctx=ssl.create_default_context(cafile="/fixture/test.pem")
    with ctx.wrap_socket(client,server_hostname=host) as s:
        s.sendall(b"GET / HTTP/1.1\\r\\nHost: phone.airm.invalid:8443\\r\\nConnection: close\\r\\n\\r\\n")
        assert b" 200 " in s.makefile("rb").readline(100)
'
/browser/pw_run.sh "$@"
"""


def launcher(browser, lab, origin):
    assert origin == f"https://{HOST}:8443" and browser.browser_type.name == "webkit"
    directory = Path(browser.browser_type.executable_path).parent.resolve(strict=True)
    nginx = Path(os.environ["AIRM_TEST_NGINX"])
    assert nginx.is_absolute() and nginx.is_file() and (directory / "pw_run.sh").is_file()
    fixture = lab.path / "wpe"
    fixture.mkdir(mode=0o700)
    temporary_identity(fixture)
    nginx_config(fixture, "/mobile.sock", 8443, origin, cert_dir=Path("/fixture"))
    (fixture / "hosts").write_text(f"127.0.0.1 localhost {HOST}\n")
    (fixture / "passwd").write_text(f"tester:x:{os.getuid()}:{os.getgid()}::/tmp:/bin/sh\n")
    (fixture / "group").write_text(f"tester:x:{os.getgid()}:\n")
    (fixture / "entry.sh").write_text(ENTRY)

    args = shlex.split("""/usr/bin/bwrap --unshare-all --unshare-user --disable-userns --die-with-parent
        --new-session --clearenv --cap-drop ALL --symlink usr/lib /lib --symlink usr/lib64 /lib64
        --symlink usr/bin /bin --proc /proc --dev /dev --tmpfs /tmp --tmpfs /run --tmpfs /var
        --dir /var/cache --setenv LANG C.UTF-8 --setenv PATH /usr/bin:/bin
        --setenv GIO_USE_NETWORK_MONITOR base --setenv HOME /tmp/home
        --setenv XDG_RUNTIME_DIR /tmp/runtime --setenv XDG_CACHE_HOME /tmp/home/.cache
        --setenv LIBGL_ALWAYS_SOFTWARE 1 --setenv WEBKIT_DISABLE_DMABUF_RENDERER 1""")
    mounts = {
        name: name for name in ("/usr", "/etc/fonts", "/etc/ld.so.cache", "/etc/ssl/openssl.cnf")
    }
    mounts.update(
        {
            "/etc/hosts": str(fixture / "hosts"),
            "/etc/passwd": str(fixture / "passwd"),
            "/etc/group": str(fixture / "group"),
            "/etc/ssl/certs/ca-certificates.crt": str(fixture / "test.pem"),
            "/fixture": str(fixture),
            "/browser": str(directory),
            "/nginx": str(nginx),
            "/mobile.sock": str(lab.store.root / "mobile.sock"),
        }
    )
    for target, source in mounts.items():
        args.extend(["--ro-bind", source, target])
    args.extend(["--chdir", "/tmp", "--remount-ro", "/", "/bin/bash", "/fixture/entry.sh"])
    script = fixture / "launch"
    script.write_text("#!/bin/sh\nexec " + shlex.join(args) + ' "$@"\n')
    script.chmod(0o700)
    return script


@contextmanager
def isolated_webkit(browser, lab, origin):
    with (
        browser.browser_type.launch(
            executable_path=str(launcher(browser, lab, origin)), headless=True, timeout=15000
        ) as webkit,
        webkit.new_context(
            viewport={"width": 375, "height": 750}, has_touch=True, is_mobile=True
        ) as mobile,
    ):
        # The isolated namespace has no default route. Explicitly exercise online
        # state without adding an interface or modifying the PC's routing table.
        mobile.set_offline(True)
        mobile.set_offline(False)
        yield mobile


def webkit_tap(page, origin):
    def tap(ref, *, cold=False):
        if cold:
            return [origin + "/#notice//" + ref]
        page.evaluate(
            """ref => {
            const source = navigator.serviceWorker.controller;
            if (!source) throw Error("uncontrolled");
            navigator.serviceWorker.dispatchEvent(new MessageEvent("message", {
                source, data: {type: "airm.notice", ref}
            }));
        }""",
            ref,
        )
        return []

    return tap


@pytest.fixture
def phone(lab, services, browser):
    with authenticated_phone(
        lab, services, browser, TEST_ORIGINS[1], isolated_webkit, webkit_tap
    ) as session:
        yield session
