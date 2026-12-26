import { convertV4MiniflareOptions, Miniflare, Log, LogLevel } from "miniflare";
import { readFileSync } from "node:fs";

export function runtime(bindings, tls = {}) {
  return new Miniflare(
    convertV4MiniflareOptions({
      modules: true,
      script: readFileSync(new URL("../dist/room.js", import.meta.url), "utf8"),
      host: "127.0.0.1",
      port: 0,
      cf: false,
      log: new Log(LogLevel.ERROR),
      compatibilityDate: "2026-12-01",
      durableObjects: { ROOM: { className: "PersonalRoom", useSQLite: true } },
      outboundService: () => new Response(null, { status: 403 }),
      bindings,
      ...tls,
    }),
  );
}
