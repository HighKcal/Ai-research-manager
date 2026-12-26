/* global immutable,cacheName,integrity */
self.addEventListener("install", (event) => {
  event.waitUntil(
    (async () => {
      const cache = await caches.open(cacheName);
      await cache.addAll(
        immutable.map(
          (path) =>
            new Request(path, {
              credentials: "omit",
              integrity: integrity[path],
              cache: "no-store",
              redirect: "error",
            }),
        ),
      );
    })(),
  );
});
self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      for (const name of await caches.keys())
        if (name.startsWith("airm-assets-") && name !== cacheName)
          await caches.delete(name);
      await self.clients.claim();
    })(),
  );
});
// The network shell and API are never cached. This document has no session, request
// details, forms or mutation code. A retry reloads the original GET and preserves its fragment.
function offline() {
  const nonce = crypto.randomUUID().replaceAll("-", "");
  const html = `<!doctype html><html lang="ko"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>AIRM · 연결 대기</title>
    <style nonce="${nonce}">
      body{font:1rem/1.6 system-ui;margin:12vh auto;padding:1.5rem;max-width:28rem;color:#153e39;background:#f5f7f7}
      button{font:inherit;padding:.7rem 1.2rem;border:0;border-radius:.65rem;background:#153e39;color:white}
    </style>
    <main><strong>AIRM</strong><h1>연결이 끊겼습니다</h1>
    <p>사설망 연결 후 최신 상태를 다시 조회합니다. 변경을 자동으로 제출하지 않습니다.</p>
    <button type="button">다시 조회</button></main>
    <script nonce="${nonce}">
      // AIRM recovery boundary
      let loading=false;
      function reload(recheck){
        if(loading || !navigator.onLine || document.hidden) return;
        loading=true;
        history.replaceState(recheck ? {airmRecheck:true} : null,"");
        location.reload();
      }
      const retry=()=>reload(true);
      // The online event can beat recovery of the private route. If that GET
      // returned this offline page again, allow one more visible GET, never a loop.
      if(history.state?.airmRecheck===true){
        history.replaceState(null,"");
        setTimeout(()=>reload(false),750);
      }
      document.querySelector("button").addEventListener("click",retry);
      window.addEventListener("online",retry);
      document.addEventListener("visibilitychange",retry);
      // AIRM recovery boundary
      navigator.serviceWorker.addEventListener("message",event=>{
        const source=navigator.serviceWorker.controller;
        if(!source || event.source!==source || event.data?.type!=="airm.notice") return;
        const ref=event.data.ref;
        const valid=typeof ref==="string" && /^[0-9a-f]{32}$/.test(ref);
        history.replaceState(null,"",valid?"#notice//"+ref:"#inbox");
        retry();
      });
    </script></html>`;
  return new Response(html, {
    status: 503,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      "Referrer-Policy": "no-referrer",
      "Content-Security-Policy":
        "default-src 'none'; script-src 'nonce-" +
        nonce +
        "'; style-src 'nonce-" +
        nonce +
        "'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    },
  });
}

self.addEventListener("fetch", (event) => {
  const r = event.request;
  const url = new URL(r.url);
  if (r.method !== "GET" || url.origin !== self.location.origin) return;
  if (!url.search && immutable.includes(url.pathname)) {
    event.respondWith(
      caches
        .open(cacheName)
        .then(async (cache) => (await cache.match(r)) || fetch(r)),
    );
  } else if (r.mode === "navigate" && url.pathname === "/") {
    event.respondWith(fetch(r, { cache: "no-store" }).catch(offline));
  }
});

function reference(ref) {
  return typeof ref === "string" && /^[0-9a-f]{32}$/.test(ref) ? ref : null;
}
self.addEventListener("push", (event) => {
  let ref = null;
  try {
    ref = reference(event.data.json().ref);
  } catch {
    /* Generic notice only. */
  }
  event.waitUntil(
    self.registration.showNotification("AIRM", {
      body: "확인할 요청이 있습니다. 앱에서 확인하세요.",
      data: { ref },
    }),
  );
});
self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const ref = reference(event.notification.data?.ref);
  const route = ref ? "#notice//" + ref : "#inbox";
  const url = new URL("/" + route, self.location.origin).href;
  event.waitUntil(
    (async () => {
      const windows = await self.clients.matchAll({
        type: "window",
        includeUncontrolled: false,
      });
      const current = windows.find((client) => {
        const u = new URL(client.url);
        return u.origin === self.location.origin && u.pathname === "/";
      });
      if (current) {
        try {
          current.postMessage({ type: "airm.notice", ref });
          await current.focus();
          return;
        } catch {
          // The client can close between matchAll, postMessage and focus.
        }
      }
      await self.clients.openWindow(url);
    })(),
  );
});
