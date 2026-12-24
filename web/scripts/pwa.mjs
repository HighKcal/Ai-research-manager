import { createHash } from "node:crypto";
import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { Resvg } from "@resvg/resvg-js";

const mark =
  '<svg width="512" height="512" viewBox="0 0 52 52" xmlns="http://www.w3.org/2000/svg"><rect width="52" height="52" fill="#153e39"/><path transform="translate(6 7)" d="M4 30 16 8h8L12 30m10-16 10 16H21l-4-6" fill="none" stroke="#99ebd3" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/></svg>';
const hash = (x) => createHash("sha256").update(x).digest("hex").slice(0, 16);
const icons = [180, 192, 512].map((width) => {
  const bytes = new Resvg(mark, { fitTo: { mode: "width", value: width } })
    .render()
    .asPng();
  const src = "/assets/mark-" + width + "-" + hash(bytes) + ".png";
  writeFileSync("dist" + src, bytes);
  return { src, sizes: width + "x" + width, type: "image/png", purpose: "any" };
});
const manifest = {
  id: "/",
  start_url: "/#inbox",
  scope: "/",
  name: "AIRM 연구 작업실",
  short_name: "AIRM",
  lang: "ko",
  display: "standalone",
  background_color: "#f5f7f7",
  theme_color: "#153e39",
  icons,
};
writeFileSync("dist/manifest.webmanifest", JSON.stringify(manifest));
const html = readFileSync("dist/index.html", "utf8");
writeFileSync(
  "dist/index.html",
  html.replace(
    "</head>",
    '<link rel="apple-touch-icon" href="' +
      icons[0].src +
      '"/><link rel="icon" href="' +
      icons[1].src +
      '"/></head>',
  ),
);
const assets = readdirSync("dist/assets")
  .filter((f) => /-[A-Za-z0-9_-]{8,}\.(js|css|png|woff2)$/.test(f))
  .map((f) => "/assets/" + f)
  .sort();
if (
  !assets.some((f) => f.endsWith(".js")) ||
  !assets.some((f) => f.endsWith(".css"))
)
  throw Error("Missing immutable app assets");
const source = readFileSync("scripts/worker.js", "utf8");
const prefix =
  "const immutable = " +
  JSON.stringify(assets) +
  ", cacheName = 'airm-assets-" +
  hash(source + JSON.stringify(assets)) +
  "';\n";
writeFileSync("dist/sw.js", prefix + source);
