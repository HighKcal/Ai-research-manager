// A private loopback rehearsal. Never contacts Cloudflare or loads operator credentials.
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { runtime } from "./runtime.mjs";

const input = createInterface({ input: process.stdin });
let engine;
try {
  for await (const line of input) {
    if (engine) break;
    const { port, origin, release, hash, packaged, until } = JSON.parse(line);
    engine = runtime(
      {
        APP_ORIGIN: origin,
        RELEASE: release,
        PC_SHA256: hash,
        ...(until ? { TRIAL_UNTIL: String(until) } : {}),
      },
      {
        port,
        ...(packaged ? { script: readFileSync("room.js", "utf8") } : {}),
        httpsCert: readFileSync("test.pem", "utf8"),
        httpsKey: readFileSync("test.key", "utf8"),
      },
    );
    const url = await engine.ready;
    if (
      url.hostname !== "127.0.0.1" ||
      +url.port !== port ||
      url.protocol !== "https:"
    )
      throw Error("local only");
    console.log("ready");
  }
} finally {
  await engine?.dispose();
  input.close();
}
