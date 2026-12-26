import init, { Initiator } from "../../noise/channel.js";

declare const __AIRM_ORIGIN__: string;
declare const __AIRM_RELAY__: string;
const FRAME = 32768 - 16;
const encoder = new TextEncoder();
const id = /^[a-f0-9]{32}$/;
const release =
  document.querySelector<HTMLMetaElement>('meta[name="airm-release"]')
    ?.content ?? "";
export const origin = __AIRM_ORIGIN__;
const relay = __AIRM_RELAY__;

export type Hint = { pin: string; alias: string };
export type Hello = { challenge: string; kind: "pair" | "installation" };
type Packet = {
  protocol_version: number;
  request_ref: string;
  result?: unknown;
  error?: { status: number; code: string };
  type?: string;
  as_of_seq?: number;
  generation?: string;
  server_time?: number;
};
export class RemoteError extends Error {
  readonly status: number;
  readonly fromPC: boolean;
  constructor(status: number, code: string, fromPC = false) {
    super(code);
    this.status = status;
    this.fromPC = fromPC;
  }
}
export const uid = () => crypto.randomUUID().replaceAll("-", "");
export function parseHint(url: string): Hint | null {
  if (location.origin !== origin || !url.startsWith(origin + "/#pair/2/"))
    return null;
  const [alias, pin, ...rest] = url
    .slice((origin + "/#pair/2/").length)
    .split("/");
  if (!id.test(alias) || !/^[\w-]{43}$/.test(pin ?? "") || rest.length)
    return null;
  return { alias, pin };
}
export function bytes(value: string) {
  return Uint8Array.from(
    atob(value.replaceAll("-", "+").replaceAll("_", "/")),
    (c) => c.charCodeAt(0),
  );
}
export async function checkRelease() {
  if (
    origin !== location.origin ||
    !id.test(release) ||
    !window.isSecureContext
  )
    throw new RemoteError(403, "remote_origin");
  const response = await fetch("/release.json", {
    cache: "no-store",
    credentials: "omit",
    redirect: "error",
    signal: AbortSignal.timeout(6000),
  }).catch(() => {
    throw new RemoteError(503, "remote_unavailable");
  });
  if (response.status === 429 || response.status >= 500)
    throw new RemoteError(
      response.status === 429 ? 429 : 503,
      "remote_unavailable",
    );
  if (!response.ok) throw new RemoteError(409, "release_changed");
  const descriptor = await response.json().catch(() => null);
  if (
    descriptor?.origin !== origin ||
    descriptor.relay !== relay ||
    descriptor.protocol_version !== 2 ||
    descriptor.release !== release
  )
    throw new RemoteError(409, "release_changed");
}

export class Link {
  private ws: WebSocket;
  private noise?: Initiator;
  private tag: Uint8Array = new Uint8Array();
  private pending?: {
    ref: string;
    accept: (v: Packet) => void;
    reject: (e: RemoteError) => void;
  };
  private waiting?: {
    accept: (v: Hello) => void;
    reject: (e: RemoteError) => void;
  };
  private serial: Promise<void> = Promise.resolve();
  private timer = 0;
  private ready = false;
  private closed = false;
  private last = 0;
  private generation?: string;
  private clock = 0;
  private sampled = 0;
  get checkpoint() {
    if (!this.generation) throw new RemoteError(503, "invalid_channel");
    return { generation: this.generation, after: this.last };
  }
  get serverTime() {
    return this.clock + Math.floor(performance.now() - this.sampled);
  }
  onlost?: (reason: RemoteError) => void;
  onchanged?: (seq: number) => void;
  private constructor(hint: Hint) {
    this.ws = new WebSocket(relay + "/v2/" + release);
    this.ws.binaryType = "arraybuffer";
    this.ws.onopen = () =>
      this.ws.send(JSON.stringify({ type: "join", alias: hint.alias }));
    this.ws.onclose = (event) =>
      this.close(
        new RemoteError(
          event.code === 4029
            ? 429
            : event.code === 4003
              ? 403
              : event.code === 4008
                ? 410
                : 503,
          event.code === 4001 ? "connection_replaced" : "channel_closed",
        ),
      );
    this.ws.onmessage = (event) => {
      if (this.closed) return;
      try {
        this.receive(hint, event.data);
      } catch {
        this.close(new RemoteError(503, "invalid_channel"));
      }
    };
  }

  static async open(
    hint: Hint,
    signal: AbortSignal,
  ): Promise<{ link: Link; hello: Hello }> {
    await Promise.all([checkRelease(), init()]);
    signal.throwIfAborted();
    const link = new Link(hint);
    signal.addEventListener("abort", () => link.close(), { once: true });
    const hello = await new Promise<Hello>((accept, reject) => {
      link.waiting = { accept, reject };
      link.watch(15000);
    });
    return { link, hello };
  }

  private watch(ms: number) {
    clearTimeout(this.timer);
    this.timer = window.setTimeout(() => this.close(), ms);
  }
  private frame(payload: Uint8Array) {
    if (
      this.closed ||
      this.ws.readyState !== WebSocket.OPEN ||
      this.ws.bufferedAmount > 2 * 1024 * 1024
    )
      throw new RemoteError(503, "channel_closed");
    const out = new Uint8Array(16 + payload.length);
    out.set(this.tag);
    out.set(payload, 16);
    this.ws.send(out);
  }
  private send(value: object) {
    const body = encoder.encode(JSON.stringify(value));
    if (body.length > 1024 * 1024)
      throw new RemoteError(413, "message_too_large");
    const encrypted = this.noise!.seal(body);
    for (let i = 0; i < encrypted.length; i += FRAME)
      this.frame(encrypted.subarray(i, i + FRAME));
  }
  private receive(hint: Hint, data: string | ArrayBuffer) {
    if (typeof data === "string") {
      const msg = JSON.parse(data);
      if (
        msg.type !== "ready" ||
        this.noise ||
        msg.alias !== hint.alias ||
        !id.test(msg.generation) ||
        !id.test(msg.channel)
      )
        throw Error();
      this.tag = Uint8Array.from((msg.channel as string).match(/../g)!, (s) =>
        parseInt(s, 16),
      );
      const ctx = [
        "airm/2",
        origin,
        release,
        msg.generation,
        msg.channel,
        hint.alias,
      ].join("\n");
      this.noise = new Initiator(bytes(hint.pin), encoder.encode(ctx));
      this.frame(this.noise.handshake([]));
      return;
    }
    const packet = new Uint8Array(data);
    if (
      !this.noise ||
      packet.length > 32768 ||
      !this.tag.every((v, i) => packet[i] === v)
    )
      throw Error();
    if (!this.ready) {
      if (this.noise.handshake(packet.subarray(16)).length) throw Error();
      this.ready = true;
      this.send({ type: "hello", release, protocol_version: 2 });
      return;
    }
    const raw = this.noise.open(packet.subarray(16));
    if (!raw.length) return;
    const msg = JSON.parse(
      new TextDecoder("utf-8", { fatal: true }).decode(raw),
    );
    if (msg.protocol_version !== 2) throw Error();
    if (this.waiting) {
      if (
        msg.type !== "hello" ||
        typeof msg.challenge !== "string" ||
        !["pair", "installation"].includes(msg.kind)
      )
        throw Error();
      clearTimeout(this.timer);
      this.waiting.accept(msg);
      this.waiting = undefined;
    } else if (msg.type === "changed") {
      if (
        !this.generation ||
        msg.generation !== this.generation ||
        !Number.isSafeInteger(msg.as_of_seq)
      )
        throw Error();
      // The detail response may have seen a change that the preceding inbox missed.
      if (msg.as_of_seq >= this.last) this.onchanged?.(msg.as_of_seq);
    } else {
      const current = this.pending;
      if (!current || current.ref !== msg.request_ref) throw Error();
      if (msg.generation) {
        if (
          !id.test(msg.generation) ||
          !Number.isSafeInteger(msg.server_time) ||
          (this.generation && this.generation !== msg.generation) ||
          !Number.isSafeInteger(msg.as_of_seq) ||
          msg.as_of_seq < this.last
        )
          throw Error();
        this.last = msg.as_of_seq;
        this.generation = msg.generation;
        this.clock = msg.server_time;
        this.sampled = performance.now();
      }
      clearTimeout(this.timer);
      this.pending = undefined;
      if (msg.error)
        current.reject(new RemoteError(msg.error.status, msg.error.code, true));
      else current.accept(msg);
    }
  }

  async request<T>(
    action: string,
    input: object = {},
    confirmation?: string,
  ): Promise<T> {
    const ref = uid();
    const roundtrip = this.serial.then(
      () =>
        new Promise<Packet>((accept, reject) => {
          if (
            this.closed ||
            this.waiting ||
            document.hidden ||
            !navigator.onLine
          )
            throw new RemoteError(503, "channel_closed");
          this.pending = { ref, accept, reject };
          this.watch(30000);
          try {
            this.send({
              protocol_version: 2,
              request_ref: ref,
              action,
              input,
              confirmation,
            });
          } catch (e) {
            this.close(e instanceof RemoteError ? e : undefined);
          }
        }),
    );
    this.serial = roundtrip.then(
      () => {},
      () => {},
    );
    return (await roundtrip).result as T;
  }
  close(reason = new RemoteError(503, "channel_closed")) {
    if (this.closed) return;
    this.closed = true;
    clearTimeout(this.timer);
    this.waiting?.reject(reason);
    this.pending?.reject(reason);
    this.pending = undefined;
    this.waiting = undefined;
    this.ws.close();
    this.noise?.free();
    this.noise = undefined;
    this.onlost?.(reason);
  }
}
