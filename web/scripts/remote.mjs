// Inputs are public origins only. This entry point never imports the PC application.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { build } from "vite";
import react from "@vitejs/plugin-react";

const [origin, relay, ...rest] = process.argv.slice(2);
const local = rest[0] === "--local";
if (local) rest.shift();
const generation = rest.shift() ?? "";
const validPort = (value) => {
  const port = Number(new URL(value).port);
  return port >= 1024 && port <= 65535;
};
if (
  !origin ||
  !relay ||
  rest.length ||
  (generation && !/^[a-f0-9]{32}$/.test(generation)) ||
  (local
    ? !/^https:\/\/localhost:\d{4,5}$/.test(origin) ||
      !/^wss:\/\/127\.0\.0\.1:\d{4,5}$/.test(relay) ||
      !validPort(origin) ||
      !validPort(relay)
    : !/^https:\/\/[a-z][a-z0-9-]{4,28}[a-z0-9]\.web\.app$/.test(origin) ||
      !/^wss:\/\/[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.workers\.dev$/.test(
        relay,
      ))
) {
  throw Error(
    "Expected fixed Hosting and Worker origins, or two loopback origins and --local",
  );
}

const out = "remote-dist";
await build({
  root: "remote",
  configFile: false,
  publicDir: false,
  envDir: false,
  plugins: [react()],
  define: {
    __AIRM_ORIGIN__: JSON.stringify(origin),
    __AIRM_RELAY__: JSON.stringify(relay),
  },
  build: {
    outDir: "../" + out,
    emptyOutDir: true,
    assetsInlineLimit: 0,
    sourcemap: false,
  },
});
execFileSync(process.execPath, ["scripts/pwa.mjs", "--remote"]);
const page = out + "/index.html";
let pins = 0;
const shell = readFileSync(page, "utf8").replace(
  /crossorigin (src|href)="(\/assets\/index-[\w-]+\.(?:js|css))"/g,
  (_, attr, path) => {
    pins++;
    const digest = createHash("sha256")
      .update(readFileSync(out + path))
      .digest("base64");
    return `crossorigin integrity="sha256-${digest}" ${attr}="${path}"`;
  },
);
if (pins !== 2) throw Error("Unpinned app entry");
writeFileSync(page, shell);
const files = readdirSync(out, { recursive: true, withFileTypes: true })
  .filter((e) => !e.isDirectory())
  .map((e) => e.parentPath + "/" + e.name)
  .sort();
const hash = createHash("sha256");
// Public PC credential generation, never the bearer or its verifier.
if (generation) hash.update("airm-generation " + generation + "\n");
for (const file of files) {
  if (
    !/^remote-dist\/(?:index\.html|manifest\.webmanifest|sw\.js|assets\/[\w-]+\.(?:js|css|png|wasm))$/.test(
      file,
    )
  )
    throw Error("Unexpected public file");
  const data = readFileSync(file);
  if (
    data.includes("/api/v1/") ||
    data.includes("PC_SHA256") ||
    data.includes("sourceMappingURL=")
  )
    throw Error("Non-public data");
  hash.update(file + "\n").update(createHash("sha256").update(data).digest());
}
const release = hash
  .update(readFileSync("relay/dist/room.js"))
  .digest("hex")
  .slice(0, 32);
writeFileSync(
  page,
  readFileSync(page, "utf8").replace(
    "</head>",
    '<meta name="airm-release" content="' + release + '"/></head>',
  ),
);
writeFileSync(
  out + "/release.json",
  JSON.stringify({ protocol_version: 2, origin, relay, release }),
);
console.log("AIRM", local ? "loopback" : "Hosting", release);
