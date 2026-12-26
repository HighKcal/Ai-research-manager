import assert from "node:assert/strict";
import test from "node:test";
import { once } from "node:events";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { WebSocket } from "ws";
import { randomBytes, createHash } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import { runtime } from "./runtime.mjs";

const origin = "https://airm.invalid";
const release = "a".repeat(32);
const url = "https://room.invalid/v2/" + release;
const secret = randomBytes(32).toString("base64url");
const auth = { Authorization: "Bearer " + secret };
const browser = { Origin: origin };

function setup(t, tls = {}, bindings = {}) {
  const mf = runtime(
    {
      ...bindings,
      APP_ORIGIN: origin,
      RELEASE: release,
      PC_SHA256: createHash("sha256").update(secret).digest("hex"),
    },
    tls,
  );
  const active = [];
  t.after(async () => {
    for (const ws of active) {
      try {
        ws.close();
      } catch {}
    }
    await mf.dispose();
  });
  const connect = async (headers, status = 101, path = url) => {
    const reply = await mf.dispatchFetch(path, {
      headers: { Upgrade: "websocket", ...headers },
    });
    assert.equal(reply.status, status);
    if (status !== 101) return;
    const ws = reply.webSocket;
    active.push(ws);
    const events = [];
    let resolve;
    ws.addEventListener("message", (event) => {
      events.push(
        typeof event.data === "string"
          ? JSON.parse(event.data)
          : Buffer.from(event.data),
      );
      resolve?.();
    });
    ws.addEventListener("close", (event) => {
      events.push({ closed: event.code });
      resolve?.();
    });
    ws.accept();
    return {
      send: (m) => ws.send(Buffer.isBuffer(m) ? m : JSON.stringify(m)),
      next: async () => {
        const missing = new Error("missing event");
        if (!events.length)
          await new Promise((done, fail) => {
            const timer = setTimeout(() => fail(missing), 3000);
            resolve = () => {
              clearTimeout(timer);
              done();
            };
          });
        return events.shift();
      },
    };
  };
  return { mf, connect };
}

async function joined(connect) {
  const pc = await connect(auth);
  const initial = await pc.next();
  assert.equal(initial.type, "ready");
  const alias = randomBytes(16).toString("hex");
  pc.send({ type: "join", alias, until: Date.now() + 90000 });
  assert.deepEqual(await pc.next(), { type: "join", alias });
  const app = await connect(browser);
  app.send({ type: "join", alias });
  const ready = await app.next();
  assert.equal(ready.generation, initial.generation);
  assert.equal(ready.type, "ready");
  assert.deepEqual(await pc.next(), ready);
  const opaque = Buffer.concat([
    Buffer.from(ready.channel, "hex"),
    randomBytes(32752),
  ]);
  return { pc, app, ready, opaque };
}

test("an optional one-hour trial closes quiet peers and refuses both roles after expiry", async (t) => {
  const { connect } = setup(t, {}, { TRIAL_UNTIL: String(Date.now() + 1800) });
  const { pc, app } = await joined(connect);
  const [left, right] = await Promise.all([pc.next(), app.next()]);
  assert.deepEqual(left, { closed: 4008 });
  assert.deepEqual(right, { closed: 4008 });
  await connect(auth, 410);
  await connect(browser, 410);
  for (const bad of ["", "bogus", String(Date.now() + 7200000)]) {
    await setup(t, {}, { TRIAL_UNTIL: bad }).connect(auth, 410);
  }
});

test("one personal room accepts the configured origins and credentials only", async (t) => {
  const { mf, connect } = setup(t);
  assert.equal((await mf.dispatchFetch(url)).status, 404);
  await connect(browser, 503);
  await connect({ ...browser, ...auth }, 403);
  await connect({ Origin: "https://other.invalid" }, 403);
  await connect({ Authorization: "Bearer " + "b".repeat(43) }, 403);
  await connect({ ...auth }, 404, url + "?target=example");
  await connect({ ...auth }, 404, url + "x");
  await connect({ "X-Role": "pc" }, 403);
  const pc = await connect(auth);
  await pc.next();
  const first = await connect(browser);
  const second = await connect(browser);
  await connect(browser, 429);
  first.send({ type: "join", alias: "0".repeat(32) });
  assert.equal((await first.next()).closed, 4003);
  second.send({ type: "other" });
  assert.equal((await second.next()).closed, 4000);
});

test("forward opaque frames, replace the PC, discard the old generation", async (t) => {
  const { connect } = setup(t);
  const { pc, app, ready, opaque } = await joined(connect);
  app.send(opaque);
  assert.deepEqual(await pc.next(), opaque);
  pc.send(opaque);
  assert.deepEqual(await app.next(), opaque);
  const replacement = await connect(auth);
  assert.notEqual((await replacement.next()).generation, ready.generation);
  assert.equal((await pc.next()).closed, 4001);
  assert.equal((await app.next()).closed, 4001);
  const late = await connect(browser);
  late.send({ type: "join", alias: ready.alias });
  assert.equal((await late.next()).closed, 4003);
});

test("one phone at a time, obsolete channel and oversized frames never delivered", async (t) => {
  const { connect } = setup(t);
  const { pc, app, ready, opaque } = await joined(connect);
  const replacement = await connect(browser);
  replacement.send({ type: "join", alias: ready.alias });
  assert.equal((await app.next()).closed, 4001);
  assert.equal((await pc.next()).type, "close");
  const current = await pc.next();
  assert.deepEqual(await replacement.next(), current);
  assert.notEqual(current.channel, ready.channel);
  pc.send(opaque);
  replacement.send({ type: "health" });
  assert.deepEqual(await replacement.next(), { type: "health" });
  replacement.send(Buffer.alloc(32769));
  assert.equal((await replacement.next()).closed, 4000);
  assert.deepEqual(await pc.next(), {
    type: "close",
    channel: current.channel,
  });
});

test("a quiet connection survives the hibernation window, aliases are retractable", async (t) => {
  const dir = mkdtempSync(join(tmpdir(), "airm-room-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  execFileSync(
    "openssl",
    [
      "req",
      "-x509",
      "-newkey",
      "ec",
      "-pkeyopt",
      "ec_paramgen_curve:prime256v1",
      "-nodes",
      "-keyout",
      "test.key",
      "-out",
      "test.pem",
      "-days",
      "1",
      "-subj",
      "/CN=localhost",
      "-addext",
      "subjectAltName=DNS:localhost,IP:127.0.0.1",
    ],
    { cwd: dir, stdio: "ignore" },
  );
  const cert = readFileSync(join(dir, "test.pem"), "utf8");
  const { mf, connect } = setup(t, {
    httpsKey: readFileSync(join(dir, "test.key"), "utf8"),
    httpsCert: cert,
  });
  const { pc, app, opaque } = await joined(connect);
  const endpoint = new URL("/v2/" + release, await mf.ready);
  endpoint.protocol = "wss:";
  const waiting = new WebSocket(endpoint, { ca: cert, origin });
  t.after(() => waiting.terminate());
  const closed = once(waiting, "close", { signal: AbortSignal.timeout(35000) });
  await once(waiting, "open");
  await delay(11500);
  // Close frame at 10s, the local simulator can hold the TCP FIN for a further 10s.
  assert.ok(
    waiting.readyState === WebSocket.CLOSING ||
      waiting.readyState === WebSocket.CLOSED,
  );
  assert.equal((await closed)[0], 4008);
  app.send(opaque);
  assert.deepEqual(await pc.next(), opaque);
  pc.send({ type: "join", alias: "", until: 0 });
  assert.equal((await app.next()).closed, 4001);
  assert.equal((await pc.next()).type, "close");
  assert.equal((await pc.next()).alias, "");
});

test("per phone quota shuts down only the phone", async (t) => {
  const { connect } = setup(t);
  const { pc, app, opaque } = await joined(connect);
  for (let i = 0; i < 256; i++) {
    app.send(opaque);
    if (i < 255) assert.equal((await pc.next()).length, 32768);
  }
  assert.equal((await app.next()).closed, 4029);
  assert.equal((await pc.next()).type, "close");
  pc.send({ type: "health" });
  assert.deepEqual(await pc.next(), { type: "health" });
});
