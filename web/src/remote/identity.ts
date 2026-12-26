import { CompactSign } from "jose";
import { bytes, origin, parseHint, type Hint } from "./link";

type Public = { kty: string; crv: string; x: string; y: string };
export type Device = Hint & {
  key: CryptoKey;
  publicKey: Public;
  candidate?: string;
  next?: string;
  active: boolean;
  expires?: number;
};
const cookie = "__Host-airm_pair";
const path = "; Path=/; SameSite=Strict; Secure";
export const home = () =>
  matchMedia("(display-mode: standalone)").matches ||
  (navigator as Navigator & { standalone?: boolean }).standalone === true;

export function initial() {
  const hint = parseHint(location.href);
  const ref = location.hash.match(/^#notice\/\/([0-9a-f]{32})$/)?.[1];
  history.replaceState(null, "", "/");
  if (location.origin !== origin || !isSecureContext || window.top !== window)
    return null;
  if (!home()) {
    if (hint)
      document.cookie =
        cookie + "=" + hint.alias + "/" + hint.pin + path + "; Max-Age=180";
    return { hint };
  }
  const transferred = document.cookie
    .split("; ")
    .find((p) => p.startsWith(cookie + "="))
    ?.slice(cookie.length + 1);
  document.cookie = cookie + "=" + path + "; Max-Age=0";
  return {
    hint:
      hint ??
      (transferred ? parseHint(origin + "/#pair/2/" + transferred) : null),
    ref,
  };
}

// Resolve only after the transaction commits. A failed store must stop the outbound write.
function vault<T>(
  mode: IDBTransactionMode,
  fn: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open("airm-remote", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("install");
    open.onerror = open.onblocked = () =>
      reject(Error("기기 저장소를 열 수 없습니다."));
    open.onsuccess = () => {
      const db = open.result;
      try {
        const tx = db.transaction("install", mode, { durability: "strict" });
        const req = fn(tx.objectStore("install"));
        tx.oncomplete = () => resolve(req.result);
        tx.onabort = () => reject(Error("기기 저장소에 기록하지 못했습니다."));
      } catch (e) {
        reject(e);
      } finally {
        db.close();
      }
    };
  });
}
export const device = () =>
  vault("readonly", (s) => s.get("pc")) as Promise<Device | undefined>;
export const save = (item: Device) =>
  vault("readwrite", (s) => s.put(item, "pc"));
export const forget = () => vault("readwrite", (s) => s.delete("pc"));
export const outstanding = (install: string) =>
  vault("readonly", (s) => s.get("op:" + install)) as Promise<
    string | undefined
  >;
export const reserve = (install: string, op: string) =>
  vault("readwrite", (s) => s.add(op, "op:" + install));
export const resolveOp = (install: string, op: string) =>
  vault("readwrite", (s) => {
    const key = "op:" + install;
    const found = s.get(key);
    found.onsuccess = () => {
      if (found.result === op) s.delete(key);
    };
    return found;
  });

export async function generate(hint: Hint): Promise<Device> {
  const keys = await crypto.subtle.generateKey(
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign", "verify"],
  );
  const { x, y } = await crypto.subtle.exportKey("jwk", keys.publicKey);
  if (!x || !y || keys.privateKey.extractable) throw Error();
  const item = {
    ...hint,
    key: keys.privateKey,
    publicKey: { kty: "EC", crv: "P-256", x, y },
    active: false,
    expires: Date.now() + 180000,
  };
  await save(item);
  const stored = await device();
  if (
    !stored ||
    stored.key.extractable ||
    stored.publicKey.x !== x ||
    stored.publicKey.y !== y
  )
    throw Error();
  return stored;
}

export const sign = (item: Device, challenge: string) =>
  new CompactSign(new TextEncoder().encode(challenge))
    .setProtectedHeader({ alg: "ES256" })
    .sign(item.key);

function base64(data: ArrayBuffer | null) {
  if (!data) return null;
  return btoa(
    Array.from(new Uint8Array(data), (n) => String.fromCharCode(n)).join(""),
  )
    .replaceAll("+", "-")
    .replaceAll("/", "_")
    .replaceAll("=", "");
}
type Descriptor = Omit<PublicKeyCredentialDescriptor, "id"> & { id: string };
export type Options = {
  challenge: string;
  timeout: number;
  rpId: string;
  allowCredentials: Descriptor[];
  rp: PublicKeyCredentialRpEntity;
  user: Omit<PublicKeyCredentialUserEntity, "id"> & { id: string };
  pubKeyCredParams: PublicKeyCredentialParameters[];
};
export async function passkey(
  options: Options,
  create: boolean,
  signal: AbortSignal,
) {
  const challenge = bytes(options.challenge);
  const result = create
    ? await navigator.credentials.create({
        signal,
        publicKey: {
          rp: options.rp,
          user: { ...options.user, id: bytes(options.user.id) },
          pubKeyCredParams: options.pubKeyCredParams,
          timeout: options.timeout,
          challenge,
          attestation: "none",
          authenticatorSelection: {
            authenticatorAttachment: "platform",
            userVerification: "required",
            requireResidentKey: true,
            residentKey: "required",
          },
        },
      })
    : await navigator.credentials.get({
        signal,
        publicKey: {
          challenge,
          rpId: options.rpId,
          timeout: options.timeout,
          userVerification: "required",
          allowCredentials: options.allowCredentials.map((d) => ({
            ...d,
            id: bytes(d.id),
          })),
        },
      });
  if (!(result instanceof PublicKeyCredential)) throw Error();
  const r = result.response;
  const clientDataJSON = base64(r.clientDataJSON);
  const response =
    r instanceof AuthenticatorAttestationResponse
      ? { clientDataJSON, attestationObject: base64(r.attestationObject) }
      : r instanceof AuthenticatorAssertionResponse
        ? {
            clientDataJSON,
            authenticatorData: base64(r.authenticatorData),
            signature: base64(r.signature),
            userHandle: base64(r.userHandle),
          }
        : null;
  if (!response) throw Error();
  return {
    id: result.id,
    rawId: base64(result.rawId),
    type: result.type,
    response,
  };
}

export async function scan(file: File): Promise<Hint> {
  if (!file || file.size > 20 * 1024 * 1024 || !file.type.startsWith("image/"))
    throw Error();
  const { default: read } = await import("jsqr");
  const image = await createImageBitmap(file);
  try {
    const scale = Math.min(1, 1600 / Math.max(image.width, image.height));
    const canvas = document.createElement("canvas");
    const w = (canvas.width = Math.round(image.width * scale)),
      h = (canvas.height = Math.round(image.height * scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) throw Error();
    ctx.drawImage(image, 0, 0, w, h);
    const result = read(ctx.getImageData(0, 0, w, h).data, w, h);
    const hint = result && parseHint(result.data);
    if (!hint) throw Error();
    return hint;
  } finally {
    image.close();
  }
}
